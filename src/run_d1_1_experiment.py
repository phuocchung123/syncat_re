"""Frozen 30-fit runner for D1_1 (graph-only [n_h1, n_h2, n_h3plus] on all molecules) vs M0.

Matrix: 5 BH splits x 2 arms (M0, D1_1) x 3 paired seeds (42, 43, 44) = 30 fits (15 pairs):
  - bh/fullcv01_split70  (pool 2,768, exclude 0, fit 2,768, test 1,187)
  - bh_ood/test1         (pool 3,058, exclude 1, fit 3,057, test   897)
  - bh_ood/test2         (pool 3,056, exclude 1, fit 3,055, test   899)
  - bh_ood/test3         (pool 3,059, exclude 1, fit 3,058, test   896)
  - bh_ood/test4         (pool 3,056, exclude 1, fit 3,055, test   899)

Completely role-free, SMARTS-free, and isolated from legacy D1 / chemical-fusion runners.
Split integrity uses the SHA-256-verified frozen manifest ``d1-1-bh-splits.json``; group
IDs never enter the model, feature extraction, losses, or scalers.
Final outer-test evaluation is DISABLED by default and requires explicit ``--final-test``.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import numpy as np
import pandas as pd
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch

from artifact_io import atomic_output_path
from chemical_fusion_model import ChemicalFusionConfig, ChemicalFusionG16Model, build_experiment_config
from d1_1_all_compounds import (
    D1_1_DESCRIPTOR_NAMES,
    DEFAULT_D1_1_ARMS,
    DEFAULT_D1_1_DATASETS,
    DEFAULT_D1_1_SEEDS,
    EXPECTED_REF_CSV_SHA256,
    EXPECTED_SPLITS_MANIFEST_SHA256,
    FROZEN_D1_1_SPLITS,
    compute_both_side_coverage,
    d1_1_schema_hash,
    load_and_verify_splits_manifest,
    make_grouped_indices_from_ids,
    sha256_file,
    verify_hydrogen_reference_csv,
)
from jepa_auxiliary import hash_row_order, hash_state_dict
from recipe import target_upper_bound
from run_chemical_fusion import _collect_environment_info, _setup_run_logger
from run_role_aware import (
    _atomic_csv_dump,
    _atomic_json_dump,
    _load_outer_pool_and_test,
    _resolve_device,
    config_fingerprint,
    fit_training_scaler,
    get_git_provenance,
    make_random_inner_folds,
)
from training import _restore_rng, _rng_state
from utils import set_seed
from validation import clip_yields, compute_regression_metrics, enable_mc_dropout

EVAL_STAGE_INNER_GROUPED = "inner_val_grouped"
EVAL_STAGE_INNER_RANDOM = "inner_val_random"
EVAL_STAGE_OUTER_TEST = "outer_test"
REQUIRED_FIT_FILES: Tuple[str, ...] = (
    "summary.json",
    "config.json",
    "environment.json",
    "split_metadata.json",
    "predictions.csv",
    "training_history.csv",
    "console.log",
)
SKIP_MANIFEST_EXTS = frozenset({".pt", ".pth", ".tmp", ".zip"})
DEFAULT_REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class IndexedGraphDataset(Dataset):
    """Minimal role-free index-sliced GraphDataset returning PyG graphs, masks, y, rsmi, rid."""

    def __init__(self, base_dataset, indices: Sequence[int], reaction_ids: Sequence[int]) -> None:
        self.base = base_dataset
        self.indices = [int(i) for i in indices]
        self.reaction_ids = [int(r) for r in reaction_ids]
        self.rmol_max_cnt = int(base_dataset.rmol_max_cnt)
        self.pmol_max_cnt = int(base_dataset.pmol_max_cnt)
        self.node_dim = int(base_dataset.rmol_node_attr[0].shape[1])
        self.edge_dim = int(base_dataset.rmol_edge_attr[0].shape[1])
        self.y = np.asarray([base_dataset.y[i] for i in self.indices], dtype=float)
        self.rsmi = [base_dataset.rsmi[i] for i in self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple:
        item = self.base[self.indices[idx]]
        rmols = item[: self.rmol_max_cnt]
        pmols = item[self.rmol_max_cnt: self.rmol_max_cnt + self.pmol_max_cnt]
        return (rmols, pmols, item[-4], item[-3], float(item[-2]), item[-1], self.reaction_ids[idx])


def _collate_graphs(samples: list) -> Dict[str, Any]:
    r_cnt = len(samples[0][0])
    p_cnt = len(samples[0][1])
    rmols = [Batch.from_data_list([s[0][j] for s in samples]) for j in range(r_cnt)]
    pmols = [Batch.from_data_list([s[1][j] for s in samples]) for j in range(p_cnt)]
    return {
        "rmols": rmols,
        "pmols": pmols,
        "r_mask": torch.as_tensor(np.asarray([s[2] for s in samples], dtype=bool)),
        "p_mask": torch.as_tensor(np.asarray([s[3] for s in samples], dtype=bool)),
        "labels": torch.tensor([s[4] for s in samples], dtype=torch.float32),
        "rsmis": [s[5] for s in samples],
        "reaction_ids": [s[6] for s in samples],
    }


def _to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        "rmols": [g.to(device, non_blocking=True) for g in batch["rmols"]],
        "pmols": [g.to(device, non_blocking=True) for g in batch["pmols"]],
        "r_mask": batch["r_mask"].to(device, non_blocking=True),
        "p_mask": batch["p_mask"].to(device, non_blocking=True),
        "labels": batch["labels"].to(device, non_blocking=True),
        "rsmis": batch["rsmis"],
        "reaction_ids": batch["reaction_ids"],
    }


def resolve_d1_1_matrix(
    data_folder: str,
    datasets: Sequence[str] = DEFAULT_D1_1_DATASETS,
    bh_cv_ids: Sequence[int] = (1,),
    bh_test_ids: Sequence[int] = (1, 2, 3, 4),
    seeds: Sequence[int] = DEFAULT_D1_1_SEEDS,
    arms: Sequence[str] = DEFAULT_D1_1_ARMS,
) -> List[Dict[str, Any]]:
    """Expand and validate the exact frozen 30-fit D1_1 matrix."""
    if list(datasets) != list(DEFAULT_D1_1_DATASETS):
        raise ValueError("D1_1 requires datasets=['bh', 'bh_ood'], got %s" % (list(datasets),))
    if list(bh_cv_ids) != [1] or list(bh_test_ids) != [1, 2, 3, 4]:
        raise ValueError(
            "D1_1 requires bh_cv_ids=[1], bh_test_ids=[1,2,3,4]; got cv=%s test=%s"
            % (list(bh_cv_ids), list(bh_test_ids))
        )
    if list(seeds) != list(DEFAULT_D1_1_SEEDS):
        raise ValueError("D1_1 requires seeds=[42, 43, 44], got %s" % (list(seeds),))
    if list(arms) != list(DEFAULT_D1_1_ARMS):
        raise ValueError("D1_1 requires arms=['M0', 'D1_1'], got %s" % (list(arms),))

    data_root = os.path.abspath(data_folder)
    rows: List[Dict[str, Any]] = []
    for spec in FROZEN_D1_1_SPLITS:
        inp_dir = os.path.join(data_root, *spec["rel_dir"].split("/"))
        for seed in seeds:
            for arm in arms:
                rows.append(
                    {
                        "dataset": spec["dataset"],
                        "split": spec["split"],
                        "input_dir": inp_dir,
                        "arm": arm,
                        "d1_1_active": bool(arm == "D1_1"),
                        "seed": int(seed),
                        "expected_pooled": int(spec["pooled"]),
                        "expected_exclude": int(spec["exclude"]),
                        "expected_fit": int(spec["fit"]),
                        "expected_test": int(spec["test"]),
                    }
                )
    if len(rows) != 30:
        raise RuntimeError("Expected 30 matrix cells, got %d" % len(rows))
    return rows


def build_d1_1_model_config(
    args, arm: str, node_dim: int, edge_dim: int
) -> ChemicalFusionConfig:
    if arm not in DEFAULT_D1_1_ARMS:
        raise ValueError("Unsupported D1_1 arm %r (expected M0 or D1_1)" % (arm,))
    return build_experiment_config(
        "M0",
        node_in_feats=int(node_dim),
        edge_in_feats=int(edge_dim),
        encoder="dmpnn",
        num_layer=int(args.depth),
        emb_dim=int(args.hidden),
        drop_ratio=float(args.dropout),
        use_d1_isoxazole_h=False,
        use_d1_1_all_compounds=bool(arm == "D1_1"),
    )


def _select_smoke_subset_by_groups(
    fit_indices: Sequence[int], pool_group_ids: Sequence[int], max_rows: int, n_folds: int = 3
) -> Tuple[List[int], List[int], Dict[int, List[int]]]:
    """Select deterministic training-side grouped holdout subset using anonymous IDs only."""
    kept_groups = [int(pool_group_ids[i]) for i in fit_indices]
    unique_groups = sorted(set(kept_groups))
    # Choose smallest prefix of distinct groups covering at least n_folds groups & ~max_rows.
    chosen: List[int] = []
    chosen_g: List[int] = []
    for gid in unique_groups:
        g_rows = [fit_indices[pos] for pos, g in enumerate(kept_groups) if g == gid]
        if len(chosen_g) >= n_folds and len(chosen) >= max_rows:
            break
        chosen.extend(g_rows[: max(2, max_rows // max(n_folds, 1))])
        chosen_g.append(gid)
    # Re-index local group IDs matching chosen rows cleanly.
    pos_groups = [int(pool_group_ids[i]) for i in chosen]
    folds, fold_groups = make_grouped_indices_from_ids(pos_groups, n_folds=n_folds)
    val_pos = set(folds[0])
    train_idx = [chosen[p] for p in range(len(chosen)) if p not in val_pos]
    val_idx = [chosen[p] for p in folds[0]]
    return train_idx, val_idx, fold_groups


def _prepare_split_data(
    verified_split: Dict[str, Any],
    final_test: bool,
    smoke: bool,
    smoke_train_rows: int = 64,
    smoke_val_rows: int = 32,
    n_folds: int = 3,
    cv_seed: int = 42,
) -> Dict[str, Any]:
    pool, test_ds = _load_outer_pool_and_test(verified_split["input_dir"])
    fit_indices = list(verified_split["fit_pool_indices"])
    is_ood = verified_split["dataset"] == "bh_ood"
    fold_groups: Optional[Dict[int, List[int]]] = None

    if final_test:
        if smoke:
            raise ValueError("--smoke cannot be combined with --final-test")
        train_indices = fit_indices
        eval_base = test_ds
        eval_indices = list(range(len(test_ds)))
        eval_kind = EVAL_STAGE_OUTER_TEST
    elif smoke:
        if is_ood:
            train_indices, eval_indices, fold_groups = _select_smoke_subset_by_groups(
                fit_indices,
                verified_split["pool_group_ids"],
                max_rows=max(18, int(smoke_train_rows) + int(smoke_val_rows)),
                n_folds=n_folds,
            )
            tr_g = {verified_split["pool_group_ids"][i] for i in train_indices}
            ev_g = {verified_split["pool_group_ids"][i] for i in eval_indices}
            if tr_g & ev_g:
                raise RuntimeError("Smoke grouped holdout leaked group IDs: %s" % sorted(tr_g & ev_g))
            eval_kind = EVAL_STAGE_INNER_GROUPED
        else:
            sub_n = min(len(fit_indices), max(12, int(smoke_train_rows) + int(smoke_val_rows)))
            sub_idx = fit_indices[:sub_n]
            folds = make_random_inner_folds(len(sub_idx), n_folds=n_folds, seed=cv_seed)
            val_pos = set(folds[0])
            train_indices = [sub_idx[p] for p in range(len(sub_idx)) if p not in val_pos]
            eval_indices = [sub_idx[p] for p in folds[0]]
            eval_kind = EVAL_STAGE_INNER_RANDOM
        eval_base = pool
    else:
        if is_ood:
            kept_g = [verified_split["pool_group_ids"][i] for i in fit_indices]
            folds, fold_groups = make_grouped_indices_from_ids(kept_g, n_folds=n_folds)
            eval_kind = EVAL_STAGE_INNER_GROUPED
        else:
            folds = make_random_inner_folds(len(fit_indices), n_folds=n_folds, seed=cv_seed)
            eval_kind = EVAL_STAGE_INNER_RANDOM
        val_pos = set(folds[0])
        train_indices = [fit_indices[p] for p in range(len(fit_indices)) if p not in val_pos]
        eval_indices = [fit_indices[p] for p in folds[0]]
        eval_base = pool

    if not final_test and (set(train_indices) & set(eval_indices)):
        raise RuntimeError("Train and inner validation indices overlap")

    train_ds = IndexedGraphDataset(pool, train_indices, train_indices)
    eval_ds = IndexedGraphDataset(eval_base, eval_indices, eval_indices)
    tr_cov = compute_both_side_coverage(pool, train_indices)
    ev_cov = compute_both_side_coverage(eval_base, eval_indices)
    if tr_cov["reactant_coverage_ratio"] != 1.0 or tr_cov["product_coverage_ratio"] != 1.0:
        raise RuntimeError("Incomplete training D1_1 coverage: %s" % (tr_cov,))
    if ev_cov["reactant_coverage_ratio"] != 1.0 or ev_cov["product_coverage_ratio"] != 1.0:
        raise RuntimeError("Incomplete eval D1_1 coverage: %s" % (ev_cov,))

    split_meta = {
        "dataset": verified_split["dataset"],
        "split": verified_split["split"],
        "input_dir": verified_split["input_dir"],
        "input_file_hashes": verified_split["file_hashes"],
        "final_test": bool(final_test),
        "smoke": bool(smoke),
        "evaluation_stage": eval_kind,
        "n_pooled": verified_split["n_pooled"],
        "excluded_pool_indices": verified_split["excluded_pool_indices"],
        "n_fit_eligible": verified_split["n_fit"],
        "n_train": len(train_indices),
        "n_eval": len(eval_indices),
        "n_outer_test_total": verified_split["n_test"],
        "zero_group_overlap_verified": verified_split["zero_group_overlap_verified"],
        "smoke_fold_groups": fold_groups,
        "coverage_train": tr_cov,
        "coverage_eval": ev_cov,
    }
    return {"train_ds": train_ds, "eval_ds": eval_ds, "split_meta": split_meta}


def _save_d1_1_checkpoint(
    path: str,
    net: ChemicalFusionG16Model,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.MultiStepLR,
    epochs_completed: int,
    y_mean: float,
    y_std: float,
    fp: str,
    arm: str,
    seed: int,
    provenance: Dict[str, Any],
    loader_gen: torch.Generator,
    history_rows: List[Dict[str, Any]],
    elapsed_train_sec: float,
    ep0_hash: str,
    manifest_sha256: str,
) -> None:
    payload = {
        "experiment": "d1_1_all_compounds",
        "arm": arm,
        "d1_1_active": bool(net.d1_1_proj is not None),
        "d1_1_descriptor_order": list(D1_1_DESCRIPTOR_NAMES) if net.d1_1_proj is not None else [],
        "d1_1_schema_hash": d1_1_schema_hash(),
        "splits_manifest_sha256": manifest_sha256,
        "epoch": max(0, int(epochs_completed) - 1),
        "epochs_completed": int(epochs_completed),
        "model_state_dict": net.state_dict(),
        "model_config": net.config,
        "target_scaler": {"mean": float(y_mean), "std": float(y_std)},
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scheduler_type": "multistep",
        "loader_rng_state": loader_gen.get_state(),
        "rng": _rng_state(),
        "history_rows": history_rows,
        "elapsed_train_sec": float(elapsed_train_sec),
        "first_epoch_row_order_hash": ep0_hash,
        "config_fingerprint": fp,
        "seed": int(seed),
        "provenance": provenance,
    }
    with atomic_output_path(path) as tmp:
        torch.save(payload, tmp)


def _verify_and_restore_d1_1_resume(
    resume: bool,
    last_state_path: str,
    net: ChemicalFusionG16Model,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.MultiStepLR,
    loader_gen: torch.Generator,
    fp: str,
    arm: str,
    manifest_sha256: str,
    code_sha256: str,
    logger,
) -> Tuple[int, List[Dict[str, Any]], float, str]:
    if not (resume and os.path.isfile(last_state_path)):
        return 0, [], 0.0, ""
    ckpt = torch.load(last_state_path, map_location="cpu", weights_only=False)
    if ckpt.get("experiment") != "d1_1_all_compounds":
        raise RuntimeError("Incompatible resume checkpoint experiment: %r" % (ckpt.get("experiment"),))
    if ckpt.get("arm") != arm:
        raise RuntimeError("Resume arm mismatch: saved=%r != current=%r" % (ckpt.get("arm"), arm))
    if ckpt.get("d1_1_schema_hash") != d1_1_schema_hash():
        raise RuntimeError("Resume d1_1_schema_hash mismatch")
    if ckpt.get("splits_manifest_sha256") != manifest_sha256:
        raise RuntimeError("Resume splits_manifest_sha256 mismatch")
    if ckpt.get("config_fingerprint") != fp:
        raise RuntimeError(
            "Resume fingerprint mismatch: %s != %s" % (ckpt.get("config_fingerprint"), fp)
        )
    saved_code = (ckpt.get("provenance") or {}).get("code_sha256")
    if code_sha256 and saved_code and saved_code != code_sha256:
        raise RuntimeError("Resume code_sha256 mismatch: %s != %s" % (saved_code, code_sha256))
    net.verify_checkpoint_config(ckpt.get("model_config"))
    net.load_state_dict(ckpt["model_state_dict"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if ckpt.get("loader_rng_state") is not None:
        loader_gen.set_state(ckpt["loader_rng_state"].cpu())
    _restore_rng(ckpt.get("rng"))
    start_ep = int(ckpt.get("epochs_completed", 0))
    hist = list(ckpt.get("history_rows") or [])
    prev_sec = float(ckpt.get("elapsed_train_sec", 0.0))
    ep0_hash = str(ckpt.get("first_epoch_row_order_hash", "") or "")
    logger.info("Resuming D1_1 mid-run from epoch %d in %s", start_ep, last_state_path)
    return start_ep, hist, prev_sec, ep0_hash


def _eval_det(
    net: ChemicalFusionG16Model,
    loader: DataLoader,
    device: torch.device,
    y_mean: float,
    y_std: float,
    loss_fn: Optional[torch.nn.Module] = None,
) -> Dict[str, Any]:
    net.eval()
    losses: List[float] = []
    labels_all: List[float] = []
    preds_all: List[float] = []
    rids_all: List[int] = []
    n_real_r: List[int] = []
    n_real_p: List[int] = []
    with torch.no_grad():
        for raw_b in loader:
            b = _to_device(raw_b, device)
            pred = net(b["rmols"], b["pmols"], b["r_mask"], b["p_mask"])
            if loss_fn is not None:
                losses.append(float(loss_fn(pred, (b["labels"] - y_mean) / y_std).item()))
            labels_all.extend(b["labels"].cpu().tolist())
            preds_all.extend((pred * y_std + y_mean).cpu().tolist())
            rids_all.extend(b["reaction_ids"])
            n_real_r.extend(b["r_mask"].sum(dim=1).cpu().tolist())
            n_real_p.extend(b["p_mask"].sum(dim=1).cpu().tolist())
    return {
        "loss": float(np.mean(losses)) if losses else None,
        "metrics": compute_regression_metrics(labels_all, preds_all),
        "labels": labels_all,
        "preds": preds_all,
        "reaction_ids": rids_all,
        "n_real_reactants": n_real_r,
        "n_real_products": n_real_p,
    }


def _eval_mc(
    net: ChemicalFusionG16Model,
    loader: DataLoader,
    device: torch.device,
    passes: int,
    y_mean: float,
    y_std: float,
    y_max: Optional[float],
) -> Tuple[List[float], Dict[str, Optional[float]]]:
    labels_all: List[float] = []
    preds_all: List[float] = []
    enable_mc_dropout(net)
    try:
        with torch.no_grad():
            for raw_b in loader:
                b = _to_device(raw_b, device)
                stack = [
                    net(b["rmols"], b["pmols"], b["r_mask"], b["p_mask"])
                    for _ in range(passes)
                ]
                mean_pred = torch.stack(stack, dim=0).mean(dim=0)
                labels_all.extend(b["labels"].cpu().tolist())
                preds_all.extend((mean_pred * y_std + y_mean).cpu().tolist())
    finally:
        net.eval()
    if y_max is not None:
        preds_all = clip_yields(preds_all, y_max)
    return preds_all, compute_regression_metrics(labels_all, preds_all)


def verify_completed_fit_outputs(
    run_dir: str,
    expected_epochs: int,
    expected_eval_rows: Optional[int] = None,
    expected_fp: Optional[str] = None,
) -> Dict[str, Any]:
    """Read back and validate every required artifact on disk/Drive before skip/cleanup."""
    for fn in REQUIRED_FIT_FILES:
        fp = os.path.join(run_dir, fn)
        if not os.path.isfile(fp) or os.path.getsize(fp) == 0:
            raise RuntimeError("Missing or empty required fit output: %s" % fp)
    with open(os.path.join(run_dir, "summary.json"), "r", encoding="utf-8") as handle:
        summary = json.load(handle)
    if summary.get("status") != "success":
        raise RuntimeError("Fit summary status != success in %s: %s" % (run_dir, summary.get("status")))
    if expected_fp and summary.get("config_fingerprint") != expected_fp:
        raise RuntimeError(
            "Completed fit fingerprint mismatch in %s: %s != %s"
            % (run_dir, summary.get("config_fingerprint"), expected_fp)
        )
    hist = pd.read_csv(os.path.join(run_dir, "training_history.csv"))
    if len(hist) != int(expected_epochs):
        raise RuntimeError(
            "Incomplete training_history.csv in %s: %d != %d" % (run_dir, len(hist), expected_epochs)
        )
    preds = pd.read_csv(os.path.join(run_dir, "predictions.csv"))
    if expected_eval_rows is not None and len(preds) != int(expected_eval_rows):
        raise RuntimeError(
            "Prediction row count mismatch in %s: %d != %d" % (run_dir, len(preds), expected_eval_rows)
        )
    for col in ("true_yield", "predicted_yield", "predicted_yield_det"):
        if not np.all(np.isfinite(preds[col].to_numpy(dtype=np.float64))):
            raise RuntimeError("Non-finite values in %s column %s" % (run_dir, col))
    return summary


def _safe_remove_resume_state(resume_path: str) -> None:
    if os.path.isfile(resume_path):
        os.unlink(resume_path)
    parent = os.path.dirname(resume_path)
    if os.path.isdir(parent) and not os.listdir(parent):
        try:
            os.rmdir(parent)
        except OSError:
            pass


def _build_fingerprint_payload(
    args,
    model_cfg: ChemicalFusionConfig,
    verified_split: Dict[str, Any],
    arm: str,
    seed: int,
    eval_stage: str,
    smoke: bool,
    manifest_sha256: str,
    provenance: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "experiment": "d1_1_all_compounds",
        "arm": arm,
        "d1_1_active": bool(arm == "D1_1"),
        "d1_1_descriptor_order": list(D1_1_DESCRIPTOR_NAMES) if arm == "D1_1" else [],
        "d1_1_schema_hash": d1_1_schema_hash(),
        "model_config": model_cfg.to_dict(),
        "dataset": verified_split["dataset"],
        "split": verified_split["split"],
        "input_file_hashes": verified_split["file_hashes"],
        "splits_manifest_sha256": manifest_sha256,
        "evaluation_stage": eval_stage,
        "seed": int(seed),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "lr_milestones": [int(m) for m in args.lr_milestones],
        "lr_gamma": float(args.lr_gamma),
        "mc_passes": int(args.mc_passes),
        "clip_predictions": True,
        "smoke": bool(smoke),
        "code_sha256": provenance.get("code_sha256", ""),
    }


def _train_d1_1_epochs(
    net: ChemicalFusionG16Model,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.MultiStepLR,
    loss_fn: torch.nn.Module,
    loader_gen: torch.Generator,
    device: torch.device,
    y_mean: float,
    y_std: float,
    start_ep: int,
    eff_epochs: int,
    eff_log_every: int,
    eff_ckpt_every: int,
    final_test: bool,
    resume_state_path: str,
    fp: str,
    arm: str,
    seed: int,
    provenance: Dict[str, Any],
    history_rows: List[Dict[str, Any]],
    prev_sec: float,
    ep0_hash: str,
    manifest_sha256: str,
) -> Tuple[float, str, Optional[float]]:
    t_start = time.perf_counter()
    d1_1_grad_ep0: Optional[float] = None
    for hrow in history_rows:
        if hrow.get("d1_1_proj_grad_norm_ep0") is not None:
            d1_1_grad_ep0 = float(hrow["d1_1_proj_grad_norm_ep0"])
            break

    for epoch in range(start_ep, eff_epochs):
        ep_start = time.perf_counter()
        net.train()
        losses: List[float] = []
        y_tr_all: List[float] = []
        p_tr_all: List[float] = []
        ep_rids: List[int] = []
        for b_idx, raw_b in enumerate(train_loader):
            if epoch == 0:
                ep_rids.extend(int(r) for r in raw_b["reaction_ids"])
            b = _to_device(raw_b, device)
            pred = net(b["rmols"], b["pmols"], b["r_mask"], b["p_mask"])
            loss = loss_fn(pred, (b["labels"] - y_mean) / y_std)
            optimizer.zero_grad()
            loss.backward()
            if epoch == 0 and b_idx == 0 and net.d1_1_proj is not None and net.d1_1_proj.weight.grad is not None:
                d1_1_grad_ep0 = float(net.d1_1_proj.weight.grad.detach().norm().item())
            optimizer.step()
            losses.append(float(loss.detach().item()))
            y_tr_all.extend(b["labels"].detach().cpu().tolist())
            p_tr_all.extend((pred.detach() * y_std + y_mean).cpu().tolist())
        if epoch == 0:
            ep0_hash = hash_row_order(ep_rids)
        lr_now = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        tr_m = compute_regression_metrics(y_tr_all, p_tr_all)
        row: Dict[str, Any] = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "train_mae": tr_m["mae"], "train_rmse": tr_m["rmse"], "train_r2": tr_m["r2"],
            "lr": lr_now, "epoch_sec": time.perf_counter() - ep_start,
            "peak_gpu_memory_mb": (
                float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else np.nan
            ),
        }
        if net.d1_1_proj is not None:
            if epoch == 0 and d1_1_grad_ep0 is not None:
                row["d1_1_proj_grad_norm_ep0"] = d1_1_grad_ep0
            row["d1_1_proj_weight_norm"] = float(net.d1_1_proj.weight.detach().norm().item())
        if (not final_test) and (epoch == 0 or (epoch + 1) % eff_log_every == 0 or epoch == eff_epochs - 1):
            vm = _eval_det(net, eval_loader, device, y_mean, y_std, loss_fn=loss_fn)
            row["val_loss"] = vm["loss"]
            row["val_mae"] = vm["metrics"]["mae"]
            row["val_rmse"] = vm["metrics"]["rmse"]
            row["val_r2"] = vm["metrics"]["r2"]
        history_rows.append(row)
        if ((epoch + 1) % eff_ckpt_every == 0) or (epoch == eff_epochs - 1):
            _save_d1_1_checkpoint(
                resume_state_path, net, optimizer, scheduler, epoch + 1,
                y_mean, y_std, fp, arm, int(seed), provenance, loader_gen,
                history_rows, prev_sec + (time.perf_counter() - t_start), ep0_hash, manifest_sha256,
            )
    return prev_sec + (time.perf_counter() - t_start), ep0_hash, d1_1_grad_ep0


def _run_single_fit(
    args,
    verified_split: Dict[str, Any],
    manifest_sha256: str,
    arm: str,
    seed: int,
    run_dir: str,
    resume_state_path: str,
    final_test: bool,
    smoke: bool,
    provenance: Dict[str, Any],
) -> Dict[str, Any]:
    os.makedirs(run_dir, exist_ok=True)
    logger = _setup_run_logger(run_dir)
    eval_stage = EVAL_STAGE_OUTER_TEST if final_test else (
        EVAL_STAGE_INNER_GROUPED if verified_split["dataset"] == "bh_ood" else EVAL_STAGE_INNER_RANDOM
    )
    eff_epochs = min(int(args.epochs), 2) if smoke else int(args.epochs)
    eff_bs = min(int(args.batch_size), 32) if smoke else int(args.batch_size)
    eff_hidden = min(int(args.hidden), 32) if smoke else int(args.hidden)
    eff_mc = min(int(args.mc_passes), 2) if smoke else int(args.mc_passes)
    eff_ckpt_every = 1 if (smoke or eff_epochs <= 20) else max(1, int(args.checkpoint_every))
    eff_log_every = 1 if smoke else max(1, int(args.log_every))

    # Build a local namespace carrying effective run hyperparams for config/fingerprint.
    eff_args = argparse.Namespace(**vars(args))
    eff_args.epochs = eff_epochs
    eff_args.batch_size = eff_bs
    eff_args.hidden = eff_hidden
    eff_args.mc_passes = eff_mc

    data_pack = _prepare_split_data(
        verified_split,
        final_test=final_test,
        smoke=smoke,
        smoke_train_rows=int(args.smoke_train_rows),
        smoke_val_rows=int(args.smoke_test_rows),
        n_folds=3,
        cv_seed=42,
    )
    train_ds = data_pack["train_ds"]
    eval_ds = data_pack["eval_ds"]
    split_meta = data_pack["split_meta"]

    model_cfg = build_d1_1_model_config(eff_args, arm, train_ds.node_dim, train_ds.edge_dim)
    fp = config_fingerprint(
        _build_fingerprint_payload(
            eff_args, model_cfg, verified_split, arm, seed, eval_stage, smoke, manifest_sha256, provenance
        )
    )
    if args.resume and os.path.isfile(os.path.join(run_dir, "summary.json")):
        verified = verify_completed_fit_outputs(
            run_dir, expected_epochs=eff_epochs, expected_eval_rows=len(eval_ds), expected_fp=fp
        )
        _safe_remove_resume_state(resume_state_path)
        logger.info("Resuming: verified completed fit on disk/Drive, skipping %s", run_dir)
        return verified

    set_seed(int(seed))
    device = _resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
        torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    net = ChemicalFusionG16Model(model_cfg).to(device)
    shared_weights_hash = hash_state_dict(net.shared_state_dict())
    d1_1_params = net.d1_1_parameter_count()
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    y_mean, y_std = fit_training_scaler(train_ds.y)
    y_max = target_upper_bound(train_ds.y)

    loader_gen = torch.Generator()
    loader_gen.manual_seed(int(seed))
    bs_tr = max(1, min(eff_bs, len(train_ds)))
    train_loader = DataLoader(
        train_ds, batch_size=bs_tr, shuffle=True, generator=loader_gen,
        collate_fn=_collate_graphs, drop_last=(len(train_ds) > bs_tr),
    )
    eval_loader = DataLoader(
        eval_ds, batch_size=max(1, min(eff_bs, len(eval_ds))), shuffle=False,
        collate_fn=_collate_graphs, drop_last=False,
    )
    loss_fn = torch.nn.MSELoss()
    optimizer = Adam(net.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(m) for m in args.lr_milestones], gamma=float(args.lr_gamma)
    )
    env_info = _collect_environment_info(device, provenance)
    full_cfg = {
        "experiment": "d1_1_all_compounds",
        "arm": arm,
        "d1_1_active": bool(arm == "D1_1"),
        "d1_1_descriptor_order": list(D1_1_DESCRIPTOR_NAMES) if arm == "D1_1" else [],
        "d1_1_schema_hash": d1_1_schema_hash(),
        "splits_manifest_sha256": manifest_sha256,
        "config_fingerprint": fp,
        "cli_command": " ".join(sys.argv),
        "provenance": provenance,
        "model_config": model_cfg.to_dict(),
        "trainable_parameters": n_params,
        "d1_1_param_count": d1_1_params,
        "shared_weights_hash": shared_weights_hash,
        "training": {
            "epochs": eff_epochs,
            "batch_size": eff_bs,
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "lr_milestones": [int(m) for m in args.lr_milestones],
            "lr_gamma": float(args.lr_gamma),
            "seed": int(seed),
            "device": str(device),
            "mc_passes": eff_mc,
            "clip_predictions": True,
            "target_scaler": {"mean": y_mean, "std": y_std},
            "y_max_clip": y_max,
        },
    }
    _atomic_json_dump(os.path.join(run_dir, "config.json"), full_cfg)
    _atomic_json_dump(os.path.join(run_dir, "environment.json"), env_info)
    _atomic_json_dump(os.path.join(run_dir, "split_metadata.json"), split_meta)

    start_ep, history_rows, prev_sec, ep0_hash = _verify_and_restore_d1_1_resume(
        bool(args.resume), resume_state_path, net, optimizer, scheduler, loader_gen,
        fp, arm, manifest_sha256, provenance.get("code_sha256", ""), logger,
    )
    train_sec, ep0_hash, d1_1_grad_ep0 = _train_d1_1_epochs(
        net, train_loader, eval_loader, optimizer, scheduler, loss_fn, loader_gen,
        device, y_mean, y_std, start_ep, eff_epochs, eff_log_every, eff_ckpt_every,
        final_test, resume_state_path, fp, arm, int(seed), provenance,
        history_rows, prev_sec, ep0_hash, manifest_sha256,
    )
    eval_start = time.perf_counter()
    det_res = _eval_det(net, eval_loader, device, y_mean, y_std, loss_fn=loss_fn)
    mc_preds, mc_metrics = _eval_mc(net, eval_loader, device, eff_mc, y_mean, y_std, y_max)
    eval_sec = time.perf_counter() - eval_start

    pred_df = pd.DataFrame(
        {
            "reaction_id": det_res["reaction_ids"],
            "true_yield": det_res["labels"],
            "predicted_yield": mc_preds,
            "predicted_yield_det": det_res["preds"],
            "absolute_error": np.abs(np.asarray(det_res["labels"]) - np.asarray(mc_preds)),
            "absolute_error_det": np.abs(np.asarray(det_res["labels"]) - np.asarray(det_res["preds"])),
            "dataset": verified_split["dataset"],
            "split": verified_split["split"],
            "evaluation_stage": eval_stage,
            "seed": int(seed),
            "arm": arm,
            "n_real_reactants": det_res["n_real_reactants"],
            "n_real_products": det_res["n_real_products"],
        }
    )
    _atomic_csv_dump(os.path.join(run_dir, "predictions.csv"), pred_df)
    _atomic_csv_dump(os.path.join(run_dir, "training_history.csv"), pd.DataFrame(history_rows))
    peak_gpu_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else None
    )
    d1_1_w_norm = float(net.d1_1_proj.weight.detach().norm().item()) if net.d1_1_proj is not None else 0.0
    summary = {
        "status": "success",
        "experiment": "d1_1_all_compounds",
        "dataset": verified_split["dataset"],
        "split": verified_split["split"],
        "evaluation_stage": eval_stage,
        "arm": arm,
        "d1_1_active": bool(arm == "D1_1"),
        "d1_1_descriptor_order": list(D1_1_DESCRIPTOR_NAMES) if arm == "D1_1" else [],
        "d1_1_schema_hash": d1_1_schema_hash(),
        "splits_manifest_sha256": manifest_sha256,
        "seed": int(seed),
        "smoke": bool(smoke),
        "config_fingerprint": fp,
        "git_commit": provenance["git_commit"],
        "code_sha256": provenance["code_sha256"],
        "n_train": split_meta["n_train"],
        "n_eval": split_meta["n_eval"],
        "trainable_parameters": n_params,
        "d1_1_param_count": d1_1_params,
        "r2": mc_metrics["r2"],
        "mae": mc_metrics["mae"],
        "rmse": mc_metrics["rmse"],
        "pearson": mc_metrics["pearson"],
        "r2_det": det_res["metrics"]["r2"],
        "mae_det": det_res["metrics"]["mae"],
        "rmse_det": det_res["metrics"]["rmse"],
        "pearson_det": det_res["metrics"]["pearson"],
        "train_runtime_sec": train_sec,
        "inference_runtime_sec": eval_sec,
        "sec_per_epoch": train_sec / max(1, eff_epochs),
        "peak_gpu_memory_mb": peak_gpu_mb,
        "shared_weights_hash": shared_weights_hash,
        "first_epoch_row_order_hash": ep0_hash,
        "d1_1_proj_grad_norm_ep0": d1_1_grad_ep0,
        "d1_1_proj_weight_norm_last": d1_1_w_norm,
        "d1_1_proj_updated": bool(d1_1_w_norm > 0.0),
    }
    _atomic_json_dump(os.path.join(run_dir, "summary.json"), summary)
    logger.info("Done %s | R2=%s MAE=%.4f RMSE=%.4f", arm,
                "n/a" if summary["r2"] is None else "%.4f" % summary["r2"],
                summary["mae"], summary["rmse"])
    return summary


def _verify_pair_alignment(m0_sum: Dict[str, Any], d11_sum: Dict[str, Any], split: str, seed: int) -> Dict[str, Any]:
    init_match = bool(m0_sum.get("shared_weights_hash")) and (
        m0_sum.get("shared_weights_hash") == d11_sum.get("shared_weights_hash")
    )
    order_match = bool(m0_sum.get("first_epoch_row_order_hash")) and (
        m0_sum.get("first_epoch_row_order_hash") == d11_sum.get("first_epoch_row_order_hash")
    )
    grad_ok = d11_sum.get("d1_1_proj_grad_norm_ep0") is not None and float(d11_sum["d1_1_proj_grad_norm_ep0"]) > 0.0
    updated_ok = bool(d11_sum.get("d1_1_proj_updated", False))
    res = {
        "split": split,
        "seed": int(seed),
        "shared_weights_hash_match": init_match,
        "first_epoch_row_order_match": order_match,
        "m0_trainable_params": int(m0_sum.get("trainable_parameters", 0)),
        "d1_1_trainable_params": int(d11_sum.get("trainable_parameters", 0)),
        "d1_1_param_count": int(d11_sum.get("d1_1_param_count", 0)),
        "d1_1_grad_norm_ep0": d11_sum.get("d1_1_proj_grad_norm_ep0"),
        "d1_1_weight_norm_last": d11_sum.get("d1_1_proj_weight_norm_last"),
        "d1_1_grad_ok": grad_ok,
        "d1_1_updated_ok": updated_ok,
    }
    if not (init_match and order_match and grad_ok and updated_ok):
        raise RuntimeError("Pair alignment check failed on %s seed %d: %s" % (split, seed, res))
    return res


def run_preflight_audit(args, out_dir: str, provenance: Dict[str, Any]) -> Dict[str, Any]:
    """Verify frozen manifest, NPZ hashes, exclusions, reference CSV, and graph coverage."""
    audit_dir = os.path.join(out_dir, "audit")
    os.makedirs(audit_dir, exist_ok=True)
    manifest = load_and_verify_splits_manifest(
        args.splits_manifest, args.data_folder, expected_sha256=EXPECTED_SPLITS_MANIFEST_SHA256
    )
    ref_audit = verify_hydrogen_reference_csv(
        args.hydrogen_ref,
        manifest["splits"]["fullcv01_split70"]["input_dir"],
        expected_sha256=EXPECTED_REF_CSV_SHA256,
    )
    split_summaries: List[Dict[str, Any]] = []
    for spec in FROZEN_D1_1_SPLITS:
        sp = manifest["splits"][spec["split"]]
        pool, test_ds = _load_outer_pool_and_test(sp["input_dir"])
        tr_cov = compute_both_side_coverage(pool, sp["fit_pool_indices"])
        te_cov = compute_both_side_coverage(test_ds, list(range(len(test_ds))))
        if tr_cov["reactant_coverage_ratio"] != 1.0 or tr_cov["product_coverage_ratio"] != 1.0:
            raise RuntimeError("Audit incomplete train coverage for %s: %s" % (sp["split"], tr_cov))
        if te_cov["reactant_coverage_ratio"] != 1.0 or te_cov["product_coverage_ratio"] != 1.0:
            raise RuntimeError("Audit incomplete test coverage for %s: %s" % (sp["split"], te_cov))
        split_summaries.append(
            {
                "dataset": sp["dataset"],
                "split": sp["split"],
                "file_hashes": sp["file_hashes"],
                "row_counts": sp["row_counts"],
                "n_pooled": sp["n_pooled"],
                "excluded_pool_indices": sp["excluded_pool_indices"],
                "n_fit": sp["n_fit"],
                "n_test": sp["n_test"],
                "n_unique_fit_groups": sp["n_unique_fit_groups"],
                "n_unique_test_groups": sp["n_unique_test_groups"],
                "zero_group_overlap_verified": sp["zero_group_overlap_verified"],
                "coverage_train_fit": tr_cov,
                "coverage_outer_test": te_cov,
            }
        )

    audit_payload = {
        "experiment": "d1_1_all_compounds",
        "arms": list(DEFAULT_D1_1_ARMS),
        "descriptor_order": list(D1_1_DESCRIPTOR_NAMES),
        "d1_1_schema_hash": d1_1_schema_hash(),
        "seeds": list(DEFAULT_D1_1_SEEDS),
        "matrix_size": 30,
        "role_free": True,
        "splits_manifest_sha256": manifest["manifest_sha256"],
        "reference_csv_audit": ref_audit,
        "recipe": {
            "encoder": "dmpnn",
            "hidden": int(args.hidden),
            "depth": int(args.depth),
            "dropout": float(args.dropout),
            "batch_size": int(args.batch_size),
            "epochs": int(args.epochs),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "lr_milestones": [int(m) for m in args.lr_milestones],
            "lr_gamma": float(args.lr_gamma),
            "checkpoint_select": "last",
            "mc_passes": int(args.mc_passes),
            "clip_predictions": True,
        },
        "provenance": provenance,
        "splits": split_summaries,
    }
    raw_bytes = json.dumps(audit_payload, sort_keys=True, default=str).encode("utf-8")
    audit_payload["audit_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    _atomic_json_dump(os.path.join(audit_dir, "d1_1_audit.json"), audit_payload)
    if hasattr(os, "sync"):
        os.sync()
    return audit_payload


def run_smoke_phase(args, out_dir: str, provenance: Dict[str, Any]) -> Dict[str, Any]:
    """Run 2-epoch CPU/device smoke tests for both arms on all 5 splits (final_test=False)."""
    manifest = load_and_verify_splits_manifest(
        args.splits_manifest, args.data_folder, expected_sha256=EXPECTED_SPLITS_MANIFEST_SHA256
    )
    smoke_dir = os.path.join(out_dir, "smoke")
    os.makedirs(smoke_dir, exist_ok=True)
    pair_checks: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []
    exp_epochs = min(int(args.epochs), 2)

    for spec in FROZEN_D1_1_SPLITS:
        sp = manifest["splits"][spec["split"]]
        by_arm: Dict[str, Dict[str, Any]] = {}
        for arm in DEFAULT_D1_1_ARMS:
            rdir = os.path.join(smoke_dir, sp["dataset"], sp["split"], arm, "seed42")
            lsp = os.path.join(
                out_dir, "_resume_state", "smoke", sp["dataset"], sp["split"], arm, "seed42", "last_state.pt"
            )
            _run_single_fit(
                args, sp, manifest["manifest_sha256"], arm, 42, rdir, lsp,
                final_test=False, smoke=True, provenance=provenance,
            )
            verified = verify_completed_fit_outputs(rdir, expected_epochs=exp_epochs)
            _safe_remove_resume_state(lsp)
            by_arm[arm] = verified
            summaries.append(verified)
        pair_checks.append(_verify_pair_alignment(by_arm["M0"], by_arm["D1_1"], sp["split"], 42))

    report = {
        "final_test": False,
        "n_splits": len(FROZEN_D1_1_SPLITS),
        "n_runs": len(summaries),
        "pair_checks": pair_checks,
        "summaries": summaries,
    }
    _atomic_json_dump(os.path.join(smoke_dir, "smoke_report.json"), report)
    if hasattr(os, "sync"):
        os.sync()
    return report


def _update_progress_manifest(
    out_dir: str, rows: List[Dict[str, Any]], pair_checks: List[Dict[str, Any]]
) -> None:
    _atomic_csv_dump(os.path.join(out_dir, "progress_manifest.csv"), pd.DataFrame(rows))
    n_ok = sum(1 for r in rows if r.get("status") == "success")
    n_fail = sum(1 for r in rows if r.get("status") == "failed")
    _atomic_json_dump(
        os.path.join(out_dir, "progress_manifest.json"),
        {
            "total_expected": 30,
            "completed_success": n_ok,
            "failed": n_fail,
            "remaining": 30 - n_ok - n_fail,
            "pair_checks": pair_checks,
            "rows": rows,
        },
    )
    if hasattr(os, "sync"):
        os.sync()


def run_final_phase(args, out_dir: str, provenance: Dict[str, Any]) -> Dict[str, Any]:
    """Run all 30 frozen outer-test fits writing directly to ``out_dir`` (Drive)."""
    if not args.final_test:
        raise RuntimeError(
            "Outer-test evaluation is disabled by default; pass --final-test explicitly for the 30-fit matrix."
        )
    matrix = resolve_d1_1_matrix(
        args.data_folder,
        datasets=args.datasets,
        bh_cv_ids=args.bh_cv_ids,
        bh_test_ids=args.bh_test_ids,
        seeds=args.seeds,
        arms=args.arms,
    )
    manifest = load_and_verify_splits_manifest(
        args.splits_manifest, args.data_folder, expected_sha256=EXPECTED_SPLITS_MANIFEST_SHA256
    )
    outer_root = os.path.join(out_dir, "outer_test")
    resume_root = os.path.join(out_dir, "_resume_state")
    os.makedirs(outer_root, exist_ok=True)
    os.makedirs(resume_root, exist_ok=True)

    progress_rows: List[Dict[str, Any]] = []
    pair_checks: List[Dict[str, Any]] = []
    pair_cache: Dict[Tuple[str, str, int, str], Dict[str, Any]] = {}

    for idx, cell in enumerate(matrix, start=1):
        ds, sp_name, arm, seed = cell["dataset"], cell["split"], cell["arm"], int(cell["seed"])
        sp = manifest["splits"][sp_name]
        run_dir = os.path.join(outer_root, ds, sp_name, arm, "seed%d" % seed)
        lsp = os.path.join(resume_root, ds, sp_name, arm, "seed%d" % seed, "last_state.pt")
        try:
            _run_single_fit(
                args, sp, manifest["manifest_sha256"], arm, seed, run_dir, lsp,
                final_test=True, smoke=False, provenance=provenance,
            )
            verified = verify_completed_fit_outputs(
                run_dir, expected_epochs=int(args.epochs), expected_eval_rows=int(cell["expected_test"])
            )
            _safe_remove_resume_state(lsp)
            pair_cache[(ds, sp_name, seed, arm)] = verified
            if arm == "D1_1" and (ds, sp_name, seed, "M0") in pair_cache:
                pair_checks.append(
                    _verify_pair_alignment(pair_cache[(ds, sp_name, seed, "M0")], verified, sp_name, seed)
                )
            row = dict(cell)
            row.update(
                {
                    "status": "success",
                    "error": "",
                    "r2": verified.get("r2"),
                    "r2_det": verified.get("r2_det"),
                    "mae": verified.get("mae"),
                    "rmse": verified.get("rmse"),
                    "trainable_parameters": verified.get("trainable_parameters"),
                    "d1_1_param_count": verified.get("d1_1_param_count"),
                    "train_runtime_sec": verified.get("train_runtime_sec"),
                    "peak_gpu_memory_mb": verified.get("peak_gpu_memory_mb"),
                    "shared_weights_hash": verified.get("shared_weights_hash"),
                    "first_epoch_row_order_hash": verified.get("first_epoch_row_order_hash"),
                    "run_dir": run_dir,
                }
            )
            progress_rows.append(row)
            print(
                "[%02d/30] DONE %s/%s %s seed=%d R2=%s"
                % (idx, ds, sp_name, arm, seed, "n/a" if verified.get("r2") is None else "%.4f" % verified["r2"]),
                flush=True,
            )
        except Exception as exc:
            os.makedirs(run_dir, exist_ok=True)
            with open(os.path.join(run_dir, "error.log"), "w", encoding="utf-8") as handle:
                handle.write(traceback.format_exc())
            row = dict(cell)
            row.update({"status": "failed", "error": "%s: %s" % (type(exc).__name__, exc), "run_dir": run_dir})
            progress_rows.append(row)
            print("[%02d/30] FAIL %s/%s %s seed=%d: %s" % (idx, ds, sp_name, arm, seed, exc), flush=True)
        _update_progress_manifest(out_dir, progress_rows, pair_checks)

    return {"completed_success": sum(1 for r in progress_rows if r["status"] == "success"), "rows": progress_rows}


def build_file_manifest_and_zip(out_dir: str, zip_name: str) -> Dict[str, Any]:
    """Write SHA-256 manifest and verified ZIP excluding ``_resume_state/`` and all ``.pt`` files."""
    manifest_rows: List[Dict[str, Any]] = []
    zip_path = os.path.join(out_dir, zip_name)
    file_paths: List[Tuple[str, str]] = []
    for root, dirs, files in os.walk(out_dir):
        dirs[:] = sorted(d for d in dirs if d != "_resume_state")
        for fn in sorted(files):
            ext = os.path.splitext(fn)[1].lower()
            if ext in SKIP_MANIFEST_EXTS or fn in ("file_manifest.csv", "file_manifest.json"):
                continue
            fp = os.path.join(root, fn)
            rel = os.path.relpath(fp, out_dir).replace("\\", "/")
            file_paths.append((fp, rel))
            manifest_rows.append(
                {"rel_path": rel, "size_bytes": int(os.path.getsize(fp)), "sha256": sha256_file(fp)}
            )

    _atomic_csv_dump(os.path.join(out_dir, "file_manifest.csv"), pd.DataFrame(manifest_rows))
    _atomic_json_dump(
        os.path.join(out_dir, "file_manifest.json"),
        {"n_files": len(manifest_rows), "files": manifest_rows},
    )
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp, rel in file_paths:
            zf.write(fp, arcname=rel)
        for mname in ("file_manifest.csv", "file_manifest.json"):
            zf.write(os.path.join(out_dir, mname), arcname=mname)

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError("ZIP integrity check failed on member: %s" % bad)
        pt_members = [n for n in zf.namelist() if os.path.splitext(n)[1].lower() in (".pt", ".pth")]
        if pt_members:
            raise RuntimeError("Forbidden weight files found in ZIP: %s" % pt_members)
    return {
        "n_files": len(manifest_rows),
        "zip_path": zip_path,
        "zip_size_bytes": int(os.path.getsize(zip_path)),
        "zip_sha256": sha256_file(zip_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run frozen 30-fit D1_1 all-compounds H benchmark vs M0.")
    parser.add_argument("--data-folder", type=str, default="./Data")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument(
        "--splits-manifest",
        type=str,
        default=os.path.join(DEFAULT_REPO_DIR, "output", "d1-1-bh-splits.json"),
    )
    parser.add_argument(
        "--hydrogen-ref",
        type=str,
        default=os.path.join(DEFAULT_REPO_DIR, "output", "d1-1-bh-hydrogen-reference.csv"),
    )
    parser.add_argument(
        "--phase", type=str, default="audit", choices=["audit", "smoke", "final", "all", "analyze"]
    )
    parser.add_argument("--datasets", type=str, nargs="+", default=list(DEFAULT_D1_1_DATASETS))
    parser.add_argument("--bh-cv-ids", type=int, nargs="+", default=[1])
    parser.add_argument("--bh-test-ids", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--arms", type=str, nargs="+", default=list(DEFAULT_D1_1_ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_D1_1_SEEDS))
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--lr-milestones", type=int, nargs="+", default=[400, 450])
    parser.add_argument("--lr-gamma", type=float, default=0.1)
    parser.add_argument("--mc-passes", type=int, default=30)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-train-rows", type=int, default=64)
    parser.add_argument("--smoke-test-rows", type=int, default=32)
    parser.add_argument("--zip-name", type=str, default="d1_1_all_compounds.zip")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    provenance = get_git_provenance(DEFAULT_REPO_DIR)
    device = _resolve_device(args.device)
    _atomic_json_dump(os.path.join(out_dir, "environment.json"), _collect_environment_info(device, provenance))
    _atomic_json_dump(
        os.path.join(out_dir, "runner_config.json"),
        {"cli_command": " ".join(sys.argv), "args": vars(args), "provenance": provenance},
    )

    if args.phase in ("audit", "all"):
        run_preflight_audit(args, out_dir, provenance)
    if args.phase in ("smoke", "all"):
        run_smoke_phase(args, out_dir, provenance)
    if args.phase in ("final", "all"):
        run_final_phase(args, out_dir, provenance)
    if args.phase in ("analyze", "all"):
        from analyze_d1_1 import analyze_d1_1_experiment

        analyze_d1_1_experiment(
            out_dir,
            splits_manifest_path=args.splits_manifest,
            data_folder=args.data_folder,
            expected_epochs=int(args.epochs),
        )
        build_file_manifest_and_zip(out_dir, args.zip_name)
        if hasattr(os, "sync"):
            os.sync()


if __name__ == "__main__":
    main()
