"""
Standalone experiment runner for the full Approach 1 ablation grid.

Runs the 24-cell comparison over
    reactant_tokens   {ind, comb}
    x attention_on    {reactants, none}
    x reactant_pooling {mean, sum, rn}
    x head            {linear, mlp}
on Buchwald-Hartwig (10 FullCV 1-10 split_70 and the 4 out-of-sample Test1-4
sets) and Suzuki-Miyaura (split_0..split_9), always with the same seed and
hyperparameters. Cells are labelled "<tokens>-<attention>-<pooling>-<head>" and
grouped into named approaches:

    baseline   ind/reactants/mean/linear
    control    ind/none/mean/{linear,mlp}
    A          ind/none/rn/{linear,mlp}
    B          ind/reactants/rn/{linear,mlp}
    approach_1 comb/reactants/rn/{linear,mlp}
    approach_2 comb/reactants/mean/mlp
    approach_3 comb/reactants/mean/linear
    unlabeled  the remaining cells (still run)

`--cells report16` selects the 16 cells of the original report (the mean/rn
pooling cells; the sum-pooling cells were added later):
    G1  ind-reactants-mean-linear   G2  ind-reactants-mean-mlp
    G3  ind-none-mean-linear        G4  ind-none-mean-mlp
    G5  ind-none-rn-linear          G6  ind-none-rn-mlp
    G7  ind-reactants-rn-linear     G8  ind-reactants-rn-mlp
    G9  comb-reactants-mean-linear  G10 comb-reactants-mean-mlp
    G11 comb-reactants-rn-linear    G12 comb-reactants-rn-mlp
    G13 comb-none-mean-linear       G14 comb-none-mean-mlp
    G15 comb-none-rn-linear         G16 comb-none-rn-mlp

Supports both fast smoke testing and full cluster execution with resumption.

By default, only G10, G6 and G16 are run, each with GINE and D-MPNN.
The prepared 90/10 train/validation split is retained for best-epoch selection.
"""

import argparse
import copy
import gc
import itertools
import json
import logging
import os
import tempfile
import traceback
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from artifact_io import atomic_output_path
from data import ConcatGraphDataset, GraphDataset
from finetune import _build_model, finetune, last_state_path
from main_finetune import build_parser
from model import HEADS, REACTANT_POOLINGS, REACTANT_TOKENS, model
from multi_gpu import resolve_gpu_ids
from recipe import target_scaler_from_checkpoint
from utils import collate_reaction_graphs, set_seed, setup_logging
from validation import validation

# Named approaches of the grid, keyed by (tokens, attention, pooling, head).
# Any combination not listed here is "unlabeled".
APPROACHES = {
    ("ind", "reactants", "mean", "linear"): "baseline",
    ("ind", "none", "mean", "linear"): "control",
    ("ind", "none", "mean", "mlp"): "control",
    ("ind", "none", "rn", "linear"): "A",
    ("ind", "none", "rn", "mlp"): "A",
    ("ind", "reactants", "rn", "linear"): "B",
    ("ind", "reactants", "rn", "mlp"): "B",
    ("comb", "reactants", "rn", "linear"): "approach_1",
    ("comb", "reactants", "rn", "mlp"): "approach_1",
    ("comb", "reactants", "mean", "mlp"): "approach_2",
    ("comb", "reactants", "mean", "linear"): "approach_3",
}


def _build_cells() -> List[dict]:
    """Builds the 24 historical cells from the model constants."""
    cells = []
    for tokens, attention_on, pooling, head in itertools.product(
        REACTANT_TOKENS, ("reactants", "none"), REACTANT_POOLINGS, HEADS
    ):
        cells.append(
            {
                "label": "%s-%s-%s-%s" % (tokens, attention_on, pooling, head),
                "approach": APPROACHES.get(
                    (tokens, attention_on, pooling, head), "unlabeled"
                ),
                "reactant_tokens": tokens,
                "attention_on": attention_on,
                "reactant_pooling": pooling,
                "head": head,
            }
        )
    return cells


CELLS = _build_cells()

# Requested comparison, in the order shown in the experiment shortlist.
SELECTED_CELLS = (
    "comb-reactants-mean-mlp",  # G10
    "ind-none-rn-mlp",  # G6
    "comb-none-rn-mlp",  # G16
)

METRICS = [
    "train_r2",
    "train_mae",
    "train_rmse",
    "test_r2",
    "test_mae",
    "test_rmse",
    "test_r2_det",
    "test_mae_det",
    "test_rmse_det",
    "best_epoch",
    "val_loss",
    "trainable_parameters",
    "epochs_ran",
    "train_runtime_sec",
    "seconds_per_epoch",
    "peak_gpu_memory_mb",
]

# Cells of the original report: sum pooling did not exist yet.
REPORT16_POOLINGS = ("mean", "rn")

# Four representative report cells used by the light laptop smoke test
# (G1, G6, G10, G12: baseline, best BH cell, best BH test cell, best Suzuki cell).
LIGHT_CELLS = (
    "ind-reactants-mean-linear",
    "ind-none-rn-mlp",
    "comb-reactants-mean-mlp",
    "comb-reactants-rn-mlp",
)

# Recipe settings copied into every result row (not part of METRICS: they are
# configuration labels, not per-run measurements).
RECIPE_COLUMNS = [
    "epochs",
    "loss",
    "target_scaling",
    "lr_scheduler",
    "lr_milestones",
    "weight_decay",
    "shuffle_train",
    "merge_valid_into_train",
    "checkpoint_select",
    "mc_dropout_passes",
    "clip_predictions",
]

# These settings also determine whether an existing result can be reused.
RUN_CONFIG_DEFAULTS = {
    "layer": 3,
    "emb_dim": 384,
    "attention_layer": 1,
    "num_heads": 1,
    "reaction_combine": "concat",
    "dropout": 0.1,
    "batch_size": 128,
    "lr": 1e-3,
    "lr_gamma": 0.1,
    "patience": 0,
    "valid_ratio": 0.1,
    "smoke": False,
}


def _slice_npz(src_path: str, dst_path: str, n_samples: int) -> None:
    """Creates a temporary NPZ file holding only the first n_samples."""
    with np.load(src_path, allow_pickle=True) as data:
        rmol = list(data["rmol"])
        pmol = list(data["pmol"])
        reaction = data["reaction"].item()

        total = len(reaction["y"])
        n = min(n_samples, total)

        sliced_rmol = []
        for slot_dict in rmol:
            n_nodes = slot_dict["n_node"][:n]
            tot_nodes = int(np.sum(n_nodes))
            n_edges = slot_dict["n_edge"][:n]
            tot_edges = int(np.sum(n_edges))
            sliced_rmol.append(
                {
                    "n_node": n_nodes,
                    "n_edge": n_edges,
                    "dummy": slot_dict["dummy"][:n],
                    "node_attr": slot_dict["node_attr"][:tot_nodes],
                    "edge_attr": slot_dict["edge_attr"][:tot_edges],
                    "src": slot_dict["src"][:tot_edges],
                    "dst": slot_dict["dst"][:tot_edges],
                }
            )

        sliced_pmol = []
        for slot_dict in pmol:
            n_nodes = slot_dict["n_node"][:n]
            tot_nodes = int(np.sum(n_nodes))
            n_edges = slot_dict["n_edge"][:n]
            tot_edges = int(np.sum(n_edges))
            sliced_pmol.append(
                {
                    "n_node": n_nodes,
                    "n_edge": n_edges,
                    "dummy": slot_dict["dummy"][:n],
                    "node_attr": slot_dict["node_attr"][:tot_nodes],
                    "edge_attr": slot_dict["edge_attr"][:tot_edges],
                    "src": slot_dict["src"][:tot_edges],
                    "dst": slot_dict["dst"][:tot_edges],
                }
            )

        sliced_reaction = {
            "y": reaction["y"][:n],
            "rsmi": reaction["rsmi"][:n],
        }

        extra = {}
        if "sample_ids" in data:
            extra["sample_ids"] = data["sample_ids"][:n]
        if "source_row_indices" in data:
            extra["source_row_indices"] = data["source_row_indices"][:n]

        np.savez_compressed(
            dst_path,
            rmol=sliced_rmol,
            pmol=sliced_pmol,
            reaction=sliced_reaction,
            **extra,
        )


def _prepare_smoke_data(
    base_data_folder: str,
    bh_split: str,
    suzuki_split: str,
    temp_dir: str,
    datasets: str = "all",
    include_bh_test: bool = True,
) -> Dict[str, str]:
    """Slices small smoke datasets for BH (CV split and test1) and Suzuki."""
    splits = {}

    if datasets in ("bh", "all"):
        bh_tables = [("bh", bh_split)]
        if include_bh_test:
            bh_tables.append(("bh_test", "test1"))
        for key, split in bh_tables:
            src_dir = os.path.join(base_data_folder, "npz", "bh", split)
            dst_dir = os.path.join(temp_dir, "bh", split)
            os.makedirs(dst_dir, exist_ok=True)
            _slice_npz(
                os.path.join(src_dir, "train.npz"),
                os.path.join(dst_dir, "train.npz"),
                64,
            )
            _slice_npz(
                os.path.join(src_dir, "valid.npz"),
                os.path.join(dst_dir, "valid.npz"),
                32,
            )
            _slice_npz(
                os.path.join(src_dir, "test.npz"),
                os.path.join(dst_dir, "test.npz"),
                32,
            )
            splits[key] = dst_dir

    if datasets in ("suzuki", "all"):
        suz_src = os.path.join(base_data_folder, "processed", "suzuki", "npz", suzuki_split)
        suz_dst = os.path.join(temp_dir, "suzuki", suzuki_split)
        os.makedirs(suz_dst, exist_ok=True)
        _slice_npz(os.path.join(suz_src, "train.npz"), os.path.join(suz_dst, "train.npz"), 64)
        _slice_npz(os.path.join(suz_src, "valid.npz"), os.path.join(suz_dst, "valid.npz"), 32)
        _slice_npz(os.path.join(suz_src, "test.npz"), os.path.join(suz_dst, "test.npz"), 32)
        splits["suzuki"] = suz_dst

    return splits


def _new_row(
    base_args: argparse.Namespace,
    dataset_name: str,
    split_name: str,
    split_kind: str,
    cell: dict,
) -> dict:
    """Empty result row, including the recipe settings of this run."""
    return {
        "dataset": dataset_name,
        "split": split_name,
        "split_kind": split_kind,
        "cell": cell["label"],
        "approach": cell.get("approach", ""),
        "reactant_tokens": cell["reactant_tokens"],
        "attention_on": cell["attention_on"],
        "reactant_pooling": cell["reactant_pooling"],
        "head": cell["head"],
        "encoder": getattr(base_args, "encoder", "gine"),
        "seed": base_args.seed,
        **{
            key: getattr(base_args, key, default)
            for key, default in RUN_CONFIG_DEFAULTS.items()
        },
        "smoke_profile": (
            getattr(base_args, "smoke_profile", "full")
            if getattr(base_args, "smoke", False) else "off"
        ),
        "n_train": None,
        "n_valid": None,
        "n_test": None,
        "best_epoch": None,
        "val_loss": None,
        "epochs": base_args.epochs,
        "loss": getattr(base_args, "loss", "huber"),
        "target_scaling": getattr(base_args, "target_scaling", "none"),
        "lr_scheduler": getattr(base_args, "lr_scheduler", "plateau"),
        "lr_milestones": " ".join(
            str(m) for m in getattr(base_args, "lr_milestones", [400, 450])
        ),
        "weight_decay": base_args.weight_decay,
        "shuffle_train": bool(getattr(base_args, "shuffle_train", False)),
        "merge_valid_into_train": bool(
            getattr(base_args, "merge_valid_into_train", False)
        ),
        "checkpoint_select": getattr(base_args, "checkpoint_select", "best_val"),
        "mc_dropout_passes": int(getattr(base_args, "mc_dropout_passes", 0)),
        "clip_predictions": bool(getattr(base_args, "clip_predictions", False)),
        "train_r2": None,
        "train_mae": None,
        "train_rmse": None,
        "test_r2": None,
        "test_mae": None,
        "test_rmse": None,
        "test_r2_det": None,
        "test_mae_det": None,
        "test_rmse_det": None,
        "trainable_parameters": None,
        "epochs_ran": None,
        "train_runtime_sec": None,
        "seconds_per_epoch": None,
        "peak_gpu_memory_mb": None,
        "status": "failed",
        "error": "",
    }


def _prepare_cell_artifacts(base_args, expected, run_dir):
    """Keep a matching interrupted run's best/latest pair, or reset both."""
    os.makedirs(run_dir, exist_ok=True)
    checkpoint_file = os.path.join(run_dir, "model.pt")
    state_file = last_state_path(checkpoint_file)
    config_file = os.path.join(run_dir, "run_config.json")
    try:
        with open(config_file, "r", encoding="utf-8") as handle:
            saved_config = json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        saved_config = None

    resume = (
        getattr(base_args, "save_last_state", False)
        and not getattr(base_args, "rerun_successful", False)
        and saved_config == expected
        and os.path.isfile(checkpoint_file)
        and os.path.isfile(state_file)
    )
    if not resume:
        for path in (checkpoint_file, state_file):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
    with atomic_output_path(config_file) as temporary_path:
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(expected, handle, indent=2)
    return checkpoint_file


def run_cell(
    base_args: argparse.Namespace,
    dataset_name: str,
    split_name: str,
    split_kind: str,
    cell: dict,
    npz_dir: str,
    run_dir: str,
    device: torch.device,
    logger: logging.Logger,
) -> dict:
    """Runs a single cell of the experiment grid."""
    row = _new_row(base_args, dataset_name, split_name, split_kind, cell)

    run_opts = copy.copy(base_args)
    run_opts.reactant_tokens = cell["reactant_tokens"]
    run_opts.reactant_pooling = cell["reactant_pooling"]
    run_opts.head = cell["head"]
    run_opts.attention_on = cell["attention_on"]
    run_opts.model_path = os.path.join(run_dir, "")
    run_opts.model_name = "model.pt"
    run_opts.monitor_folder = os.path.join(run_dir, "monitor", "")
    run_opts.image_folder = os.path.join(run_dir, "images", "")
    run_opts.Data_folder = os.path.dirname(os.path.abspath(npz_dir)) + os.sep
    run_opts.npz_folder = os.path.basename(os.path.abspath(npz_dir))

    logger.info(
        "=== RUNNING: dataset=%s split=%s kind=%s encoder=%s cell=%s "
        "(tokens=%s, attention_on=%s, pooling=%s, head=%s) ==="
        % (
            dataset_name,
            split_name,
            split_kind,
            run_opts.encoder,
            cell["label"],
            cell["reactant_tokens"],
            cell["attention_on"],
            cell["reactant_pooling"],
            cell["head"],
        )
    )

    try:
        checkpoint_file = _prepare_cell_artifacts(base_args, row, run_dir)
        os.makedirs(run_opts.monitor_folder, exist_ok=True)
        os.makedirs(run_opts.image_folder, exist_ok=True)
        set_seed(run_opts.seed)
        if device.type == "cuda":
            # Older Torch versions need an initialized allocator for peak stats.
            torch.empty(1, device=device)
            torch.cuda.reset_peak_memory_stats(device)
        try:
            result = finetune(run_opts, save_embedding=False)
        finally:
            # finetune() reconfigures the root logger to the cell's monitor.log;
            # point it back at the grid log so later cells keep logging here.
            setup_logging(
                log_filename=os.path.join(base_args.output_dir, "grid.log")
            )

        # Evaluate on the data actually trained on (train + valid when merged).
        train_set = GraphDataset(os.path.join(npz_dir, "train.npz"))
        if getattr(run_opts, "merge_valid_into_train", False):
            train_set = ConcatGraphDataset(
                [train_set, GraphDataset(os.path.join(npz_dir, "valid.npz"))]
            )
        node_dim = train_set.rmol_node_attr[0].shape[1]
        edge_dim = train_set.rmol_edge_attr[0].shape[1]

        # Reload the selected checkpoint to evaluate on the complete train set
        checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=False)
        if "model_config" in checkpoint:
            eval_net = model.from_config(checkpoint["model_config"]).to(device)
        else:
            eval_net = _build_model(run_opts, node_dim, edge_dim).to(device)
        eval_net.load_state_dict(checkpoint["model_state_dict"])
        eval_net.eval()
        y_mean, y_std = target_scaler_from_checkpoint(checkpoint)

        trainable_params = sum(
            p.numel() for p in eval_net.parameters() if p.requires_grad
        )

        train_loader = DataLoader(
            dataset=train_set,
            batch_size=int(np.min([run_opts.batch_size, len(train_set)])),
            shuffle=False,
            collate_fn=collate_reaction_graphs,
            num_workers=run_opts.num_workers,
        )
        train_res = validation(
            run_opts, eval_net, train_loader, device, loss_fn=None,
            y_mean=y_mean, y_std=y_std,
        )
        train_metrics = train_res[0] if isinstance(train_res, tuple) else train_res

        peak_gpu_memory_mb = (
            torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda"
            else None
        )

        del eval_net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        history_path = os.path.join(run_opts.monitor_folder, "history.json")
        epochs_ran = 0
        if os.path.isfile(history_path):
            with open(history_path, "r") as f:
                h = json.load(f)
                epochs_ran = len(h.get("epoch", []))
        if epochs_ran == 0:
            epochs_ran = max(1, result.get("best_epoch", 0) + 1)

        train_runtime = result["train_runtime_sec"]
        sec_per_epoch = train_runtime / epochs_ran if epochs_ran > 0 else 0.0

        test_m = result["test_metrics"]
        test_det = result.get("test_metrics_det", test_m)
        row.update(
            {
                "status": "success",
                "n_train": len(train_set),
                "n_valid": result["n_valid"],
                "n_test": result["n_test"],
                "best_epoch": result["best_epoch"],
                "val_loss": result["val_loss"],
                "train_r2": train_metrics.get("r2"),
                "train_mae": train_metrics.get("mae"),
                "train_rmse": train_metrics.get("rmse"),
                "test_r2": test_m.get("r2"),
                "test_mae": test_m.get("mae"),
                "test_rmse": test_m.get("rmse"),
                "test_r2_det": test_det.get("r2"),
                "test_mae_det": test_det.get("mae"),
                "test_rmse_det": test_det.get("rmse"),
                "trainable_parameters": trainable_params,
                "epochs_ran": epochs_ran,
                "train_runtime_sec": train_runtime,
                "seconds_per_epoch": sec_per_epoch,
                "peak_gpu_memory_mb": peak_gpu_memory_mb,
            }
        )
        logger.info(
            "--- Cell %s DONE: test MAE=%.4f RMSE=%.4f R2=%s | sec/epoch=%.2f"
            % (
                cell["label"],
                test_m["mae"],
                test_m["rmse"],
                "n/a" if test_m["r2"] is None else "%.4f" % test_m["r2"],
                sec_per_epoch,
            )
        )
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        logger.error("--- Cell %s FAILED: %s" % (cell["label"], row["error"]))
        logger.error(traceback.format_exc())

    return row


def summarize_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Group by dataset, split kind and cell to produce mean and sample std (ddof=1)."""
    success = df[df["status"] == "success"]
    rows = []
    group_cols = [
        "dataset",
        "split_kind",
        "encoder",
        "cell",
        "approach",
        "reactant_tokens",
        "attention_on",
        "reactant_pooling",
        "head",
    ]
    actual_cols = [c for c in group_cols if c in success.columns]
    for keys, group in success.groupby(actual_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        entry = dict(zip(actual_cols, keys))
        entry["n_successful"] = len(group)
        for m in METRICS:
            if m in group.columns:
                vals = pd.to_numeric(group[m], errors="coerce").dropna()
                entry[f"{m}_mean"] = float(np.mean(vals)) if len(vals) else np.nan
                entry[f"{m}_std"] = (
                    float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
                )
        rows.append(entry)
    return pd.DataFrame(rows)


def _resolve_data_folder(data_folder: str) -> str:
    """Finds valid Data directory from possible repo locations."""
    if os.path.exists(os.path.join(data_folder, "npz")):
        return data_folder
    candidates = [
        "Data/",
        "../Data/",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Data"),
    ]
    for candidate in candidates:
        if os.path.exists(os.path.join(candidate, "npz")):
            return candidate
    return data_folder


def _bh_split_names(args: argparse.Namespace) -> List[str]:
    """BH split folder names selected by --bh_splits or --cv_ids/--test_ids."""
    if args.bh_splits is not None:
        return list(args.bh_splits)
    names = []
    for cv_id in args.cv_ids:
        for column in args.split_columns:
            suffix = column.replace("split_", "").replace(".", "_")
            names.append("fullcv%02d_split%s" % (cv_id, suffix))
    for test_id in args.test_ids:
        names.append("test%d" % test_id)
    return names


def _suzuki_split_names(args: argparse.Namespace) -> List[str]:
    """Suzuki split folder names selected by --suzuki_splits or --split_ids."""
    if args.suzuki_splits is not None:
        return list(args.suzuki_splits)
    return ["split_%d" % i for i in args.split_ids]


def _resolve_eval_datasets(
    args: argparse.Namespace,
    temp_splits: Optional[Dict[str, str]] = None,
) -> List[Tuple[str, str, str, str, str, str]]:
    """Builds (dataset, split, split_kind, npz_dir, rxn_col, y_col) tuples.

    split_kind is "test" for the BH out-of-sample Test<id> folders and "cv"
    for the BH FullCV folders and all Suzuki splits.
    """
    eval_datasets = []
    if args.smoke and temp_splits is not None:
        if args.datasets in ("bh", "all") and "bh" in temp_splits:
            eval_datasets.append(
                ("bh", "fullcv01_split70", "cv", temp_splits["bh"], "rxn", "Output")
            )
        if args.datasets in ("bh", "all") and "bh_test" in temp_splits:
            eval_datasets.append(
                ("bh", "test1", "test", temp_splits["bh_test"], "rxn", "Output")
            )
        if args.datasets in ("suzuki", "all") and "suzuki" in temp_splits:
            eval_datasets.append(
                ("suzuki", "split_0", "cv", temp_splits["suzuki"], "rxn", "y")
            )
        return eval_datasets

    if args.datasets in ("bh", "all"):
        for s in _bh_split_names(args):
            npz_dir = os.path.join(args.Data_folder, "npz", "bh", s)
            split_kind = "test" if s.startswith("test") else "cv"
            eval_datasets.append(("bh", s, split_kind, npz_dir, "rxn", "Output"))

    if args.datasets in ("suzuki", "all"):
        for s in _suzuki_split_names(args):
            npz_dir = os.path.join(args.Data_folder, "processed", "suzuki", "npz", s)
            eval_datasets.append(("suzuki", s, "cv", npz_dir, "rxn", "y"))

    return eval_datasets


def _load_existing_results(per_split_csv: str) -> List[dict]:
    """Load existing results if resuming."""
    if os.path.isfile(per_split_csv):
        df_existing = pd.read_csv(per_split_csv, dtype={"lr_milestones": str})
        if "encoder" not in df_existing:
            df_existing["encoder"] = "gine"
        df_existing["encoder"] = df_existing["encoder"].fillna("gine")
        return df_existing.to_dict("records")
    return []


def _write_csv_atomic(frame: pd.DataFrame, path: str) -> None:
    """Writes a CSV through a temp file so a killed job cannot corrupt it."""
    temp_path = path + ".tmp"
    frame.to_csv(temp_path, index=False)
    os.replace(temp_path, path)


def _save_results(
    results: List[dict],
    per_split_csv: str,
    summary_csv: str,
    is_smoke: bool = False,
    output_dir: str = "",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Saves per-split and summary CSV files."""
    df_results = pd.DataFrame(results)
    _write_csv_atomic(df_results, per_split_csv)
    summary_df = summarize_grid(df_results)
    _write_csv_atomic(summary_df, summary_csv)

    if is_smoke and output_dir:
        smoke_res_csv = os.path.join(output_dir, "approach1_smoke_results.csv")
        smoke_sum_csv = os.path.join(output_dir, "approach1_smoke_summary.csv")
        _write_csv_atomic(df_results, smoke_res_csv)
        _write_csv_atomic(summary_df, smoke_sum_csv)

    return df_results, summary_df


def build_grid_parser() -> argparse.ArgumentParser:
    """Builds the grid parser on top of the shared finetuning options."""
    parser = build_parser()
    parser.set_defaults(split_ids=list(range(10)))

    parser.add_argument(
        "--encoders",
        nargs="+",
        choices=["gine", "dmpnn"],
        default=["gine", "dmpnn"],
        help="molecular encoders to compare (default: gine dmpnn); "
        "use this option instead of the single-run --encoder",
    )

    # Grid evaluation specific arguments
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run fast smoke test on tiny subsets (1 BH CV split, BH test1, "
        "1 Suzuki split, 2 epochs)",
    )
    parser.add_argument(
        "--smoke_profile",
        type=str,
        default="full",
        choices=["full", "light"],
        help="with --smoke: 'full' runs every selected cell on BH CV, BH test1 "
        "and Suzuki; 'light' keeps four representative cells (G1, G6, G10, "
        "G12), drops the BH test set, caps MC dropout at 3 passes and respects "
        "--epochs 1, so it finishes quickly on a laptop",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="all",
        choices=["bh", "suzuki", "all"],
        help="which datasets to run: 'bh', 'suzuki', or 'all' (default: 'all')",
    )
    parser.add_argument(
        "--cv_ids",
        type=int,
        nargs="*",
        default=list(range(1, 11)),
        help="BH FullCV ids (1..10)",
    )
    parser.add_argument(
        "--test_ids",
        type=int,
        nargs="*",
        default=[1, 2, 3, 4],
        help="BH Test ids (1..4)",
    )
    parser.add_argument(
        "--split_columns",
        type=str,
        nargs="*",
        default=["split_70"],
        help="BH split columns (e.g. split_70)",
    )
    parser.add_argument(
        "--bh_splits",
        type=str,
        nargs="*",
        default=None,
        help="explicit BH split folder names (overrides --cv_ids / --test_ids if passed)",
    )
    parser.add_argument(
        "--suzuki_splits",
        type=str,
        nargs="*",
        default=None,
        help="explicit Suzuki split folder names (overrides --split_ids if passed)",
    )
    parser.add_argument(
        "--cells",
        type=str,
        nargs="*",
        default=["selected3"],
        help="which cells to run: 'selected3' (default: G10, G6, G16), "
        "'all', 'report16' (the 16 mean/rn cells of "
        "the original report), any cell label (e.g. comb-reactants-rn-mlp), or "
        "any approach name (e.g. approach_1)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="../logs/selected3_validation/",
        help="directory to write logs, checkpoints and CSV results",
    )
    parser.add_argument(
        "--rerun_successful",
        action="store_true",
        help="retrain cells that already have a successful result in the CSV",
    )
    return parser


def _select_cells(selected: List[str]) -> List[dict]:
    """Resolves --cells (all / report16 / labels / approach names) to grid cells."""
    if "all" in selected:
        return list(CELLS)
    if selected == ["selected3"]:
        return [next(c for c in CELLS if c["label"] == label) for label in SELECTED_CELLS]
    wanted = set(selected)
    chosen = [
        c
        for c in CELLS
        if c["label"] in wanted
        or c["approach"] in wanted
        or ("selected3" in wanted and c["label"] in SELECTED_CELLS)
        or ("report16" in wanted and c["reactant_pooling"] in REPORT16_POOLINGS)
    ]
    if not chosen:
        raise ValueError("no grid cell matches --cells %s" % selected)
    return chosen


def _light_smoke_cells(cells: List[dict]) -> List[dict]:
    """Keeps the light-profile cells, or the first selected cells if none match."""
    if all(c["label"] in SELECTED_CELLS for c in cells):
        return list(cells)
    light = [c for c in cells if c["label"] in LIGHT_CELLS]
    return light or list(cells)[:2]


def _configure_smoke(args, active_cells, logger):
    """Creates tiny smoke data and shrinks the run; returns (temp_dir, splits, cells)."""
    logger.info("Setting up smoke test configuration...")
    temp_dir_obj = tempfile.TemporaryDirectory()
    include_bh_test = (
        any(name.startswith("test") for name in args.bh_splits)
        if args.bh_splits is not None
        else bool(args.test_ids)
    )
    temp_splits = _prepare_smoke_data(
        args.Data_folder,
        "fullcv01_split70",
        "split_0",
        temp_dir_obj.name,
        datasets=args.datasets,
        include_bh_test=include_bh_test,
    )
    # Override parameters for fast smoke execution. Keep a user-requested
    # shorter run (--epochs 1) in the light profile.
    requested_epochs = args.epochs
    args.epochs = 2
    args.batch_size = 8
    args.num_workers = 0
    args.layer = 1
    args.emb_dim = 32
    if args.smoke_profile == "light":
        args.epochs = min(requested_epochs, 2)
        active_cells = _light_smoke_cells(active_cells)
        # 500-epoch milestones would never fire in a two-epoch smoke.
        args.lr_milestones = [1]
        if args.mc_dropout_passes > 0:
            args.mc_dropout_passes = min(args.mc_dropout_passes, 3)
        logger.info(
            "--- light smoke profile: %d cells, MC passes %d, no BH test set"
            % (len(active_cells), args.mc_dropout_passes)
        )
    return temp_dir_obj, temp_splits, active_cells


def _keep_light_datasets(eval_datasets):
    """Drops the BH test set from the light smoke run, if something remains."""
    cv_only = [item for item in eval_datasets if item[2] != "test"]
    return cv_only or eval_datasets


def _run_key(row):
    """A molecular encoder is part of the identity of an experiment."""
    return (
        row.get("dataset"),
        row.get("split"),
        row.get("cell", row.get("label")),
        row.get("encoder", "gine"),
    )


def _successful_run(row, expected):
    """Do not reuse a last-epoch or differently configured training result."""
    return (
        _run_key(row) == _run_key(expected)
        and row.get("status") == "success"
        and row.get("seed") == expected["seed"]
        and all(row.get(column) == expected[column] for column in RECIPE_COLUMNS)
        and all(row.get(column) == expected[column] for column in RUN_CONFIG_DEFAULTS)
        and row.get("smoke_profile") == expected["smoke_profile"]
    )


def main():
    parser = build_grid_parser()
    args = parser.parse_args()

    if getattr(args, "log_dir", None) and args.log_dir != "../logs/suzuki_regression/":
        args.output_dir = args.log_dir

    if len(resolve_gpu_ids(args)) > 1:
        parser.error(
            "the grid runner runs on a single GPU only; DistributedDataParallel "
            "would hide the per-cell peak GPU memory"
        )

    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logging(log_filename=os.path.join(args.output_dir, "grid.log"))
    logger.info("Starting Approach 1 Grid Runner (smoke=%s, datasets=%s)" % (args.smoke, args.datasets))

    args.Data_folder = _resolve_data_folder(args.Data_folder)

    device = torch.device(
        f"cuda:{args.device}" if torch.cuda.is_available() and args.device >= 0 else "cpu"
    )

    per_split_csv = os.path.join(args.output_dir, "approach1_per_split.csv")
    summary_csv = os.path.join(args.output_dir, "approach1_summary.csv")

    active_cells = _select_cells(args.cells)

    temp_dir_obj = None
    try:
        temp_splits = None
        if args.smoke:
            temp_dir_obj, temp_splits, active_cells = _configure_smoke(
                args, active_cells, logger
            )

        eval_datasets = _resolve_eval_datasets(args, temp_splits)
        if args.smoke and args.smoke_profile == "light":
            eval_datasets = _keep_light_datasets(eval_datasets)
        results = _load_existing_results(per_split_csv)

        experiments = itertools.product(dict.fromkeys(args.encoders), eval_datasets)
        for encoder, dataset in experiments:
            dataset_name, split_name, split_kind, npz_dir, rxn_col, y_col = dataset
            dataset_args = copy.copy(args)
            dataset_args.reaction_column = rxn_col
            dataset_args.y_column = y_col
            dataset_args.encoder = encoder

            for cell in active_cells:
                expected = _new_row(
                    dataset_args, dataset_name, split_name, split_kind, cell
                )
                already_done = any(_successful_run(r, expected) for r in results)
                if already_done and not args.rerun_successful:
                    logger.info(
                        "--- %s / %s / %s / %s: already successful, skipping"
                        % (encoder, dataset_name, split_name, cell["label"])
                    )
                    continue

                run_dir = os.path.join(
                    args.output_dir, "runs", encoder, dataset_name, split_name, cell["label"]
                )
                os.makedirs(run_dir, exist_ok=True)
                row = run_cell(
                    dataset_args,
                    dataset_name,
                    split_name,
                    split_kind,
                    cell,
                    npz_dir,
                    run_dir,
                    device,
                    logger,
                )

                existing_idx = next(
                    (
                        i
                        for i, r in enumerate(results)
                        if _run_key(r) == _run_key(row)
                    ),
                    None,
                )
                if existing_idx is not None:
                    results[existing_idx] = row
                else:
                    results.append(row)

                _save_results(results, per_split_csv, summary_csv, is_smoke=args.smoke, output_dir=args.output_dir)

        if len(results):
            df_results, summary_df = _save_results(
                results, per_split_csv, summary_csv, is_smoke=args.smoke, output_dir=args.output_dir
            )
            logger.info("=== GRID COMPLETE ===")
            logger.info("Per-split CSV: %s" % per_split_csv)
            logger.info("Summary CSV:   %s" % summary_csv)
            print("\nSummary Results:\n", summary_df.to_string())

    finally:
        if temp_dir_obj is not None:
            temp_dir_obj.cleanup()


if __name__ == "__main__":
    main()
