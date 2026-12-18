"""Controlled multi-seed experiment grid runner for Role-Aware ablation stages A-D.

Executes controlled configurations across BH random, BH OOD Tests 1-4 (with
3-fold grouped-by-additive inner CV and clean overlap removal), and Suzuki-Miyaura,
writing atomic aggregate CSVs for per-split results, summaries, ablations,
per-additive errors, paired seed differences, and role-pair interaction stats.
"""

import argparse
import os
import traceback
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from role_assignment import extract_bh_additive_smiles
from run_role_aware import (
    _atomic_csv_dump,
    build_parser as build_single_parser,
    run_experiment,
)


def build_experiment_catalog(
    selected_role_embedding: str = "film",
    selected_interaction: str = "bilinear",
    selected_bilinear_mode: str = "shared",
    selected_gating: bool = True,
    selected_rank: int = 32,
) -> Dict[str, Dict]:
    """Return the controlled Stages A-D experiment specification dictionary."""
    base_b = {"role_embedding": selected_role_embedding}
    best_b = {
        "role_embedding": selected_role_embedding,
        "interaction": selected_interaction,
        "bilinear_mode": selected_bilinear_mode,
        "role_pair_gating": selected_gating,
        "interaction_rank": selected_rank,
    }
    return {
        # Stage A — Baselines and role embeddings
        "E0": {
            "stage": "A",
            "reactant_tokens": "comb",
            "role_embedding": "none",
            "interaction": "shared_rn",
            "pooling": "rn",
        },
        "E1": {
            "stage": "A",
            "reactant_tokens": "ind",
            "role_embedding": "none",
            "interaction": "shared_rn",
            "pooling": "rn",
        },
        "E2": {"stage": "A", "role_embedding": "add", "interaction": "shared_rn"},
        "E3": {"stage": "A", "role_embedding": "concat", "interaction": "shared_rn"},
        "E4": {"stage": "A", "role_embedding": "film", "interaction": "shared_rn"},
        # Stage B — Role-dependent molecular interactions
        "E5": {"stage": "B", **base_b, "interaction": "role_mlp"},
        "E6_shared": {
            "stage": "B",
            **base_b,
            "interaction": "bilinear",
            "bilinear_mode": "shared",
            "interaction_rank": selected_rank,
            "role_pair_gating": False,
        },
        "E6": {
            "stage": "B",
            **base_b,
            "interaction": "bilinear",
            "bilinear_mode": "residual",
            "interaction_rank": selected_rank,
            "role_pair_gating": False,
        },
        "E7_shared": {
            "stage": "B",
            **base_b,
            "interaction": "bilinear",
            "bilinear_mode": "shared",
            "interaction_rank": selected_rank,
            "role_pair_gating": True,
        },
        "E7": {
            "stage": "B",
            **base_b,
            "interaction": "bilinear",
            "bilinear_mode": "residual",
            "interaction_rank": selected_rank,
            "role_pair_gating": True,
        },
        # Stage C — Conditional advanced mechanisms
        "E8": {
            "stage": "C",
            **base_b,
            "interaction": "role_attention",
            "interaction_layers": 1,
            "interaction_heads": 8,
            "pooling": "sum",
        },
        "E9": {
            "stage": "C",
            **base_b,
            "interaction": "heterogeneous",
            "interaction_layers": 1,
            "pooling": "sum",
        },
        "E10": {
            "stage": "C",
            **base_b,
            "interaction": "bilinear",
            "bilinear_mode": "shared",
            "interaction_rank": selected_rank,
            "role_pair_gating": True,
            "prediction_head": "additive_scalar",
            "pair_l2_weight": 1e-3,
        },
        "E11": {
            "stage": "C",
            **best_b,
            "interaction_dropout": 0.2,
        },
        # Stage D — Scientific controls
        "C1": {
            "stage": "D",
            "role_embedding": "none",
            "interaction": "shared_rn",
            "capacity_match_hidden": 416,
        },
        "C2": {"stage": "D", **best_b, "role_control": "shared_role"},
        "C3": {"stage": "D", **best_b, "role_control": "permuted"},
        "C4": {"stage": "D", **base_b, "interaction": "none"},
        "C5": {
            "stage": "D",
            **best_b,
            "ablate_role_pairs": ["ARYL_HALIDE__ADDITIVE"],
        },
        "C6": {"stage": "D", **best_b, "ablate_role_pairs": ["LIGAND__ADDITIVE"]},
        "C7": {"stage": "D", **best_b, "ablate_role_pairs": ["BASE__ADDITIVE"]},
        "C8": {"stage": "D", **best_b, "no_product_branch": True},
    }


STAGE_GROUPS = {
    "stage_a": ("E0", "E1", "E2", "E3", "E4"),
    "stage_b": ("E5", "E6_shared", "E6", "E7_shared", "E7"),
    "stage_c": ("E8", "E9", "E10", "E11"),
    "stage_d": ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"),
    "smoke_core": ("E0", "E1", "E4", "E5", "E7_shared"),
}


def resolve_experiment_ids(requested: Sequence[str], catalog: Dict[str, Dict]) -> List[str]:
    """Expand stage aliases (e.g. ``stage_a``) and explicit IDs preserving order."""
    out: List[str] = []
    for item in requested:
        key = str(item).strip()
        if key.lower() in STAGE_GROUPS:
            for exp_id in STAGE_GROUPS[key.lower()]:
                if exp_id not in out:
                    out.append(exp_id)
        elif key in catalog:
            if key not in out:
                out.append(key)
        else:
            raise ValueError(
                "Unknown experiment/stage %r (choices: %s + %s)"
                % (item, sorted(STAGE_GROUPS), sorted(catalog))
            )
    return out


def resolve_split_targets(args) -> List[Tuple[str, str, str]]:
    """Return list of ``(dataset, split_name, npz_dir)`` tuples."""
    data_root = os.path.abspath(args.data_folder)
    targets: List[Tuple[str, str, str]] = []
    datasets = (
        ["bh_ood", "bh", "suzuki"]
        if args.datasets == ["all"]
        else list(args.datasets)
    )
    if args.smoke:
        if "bh_ood" in datasets:
            targets.append(
                ("bh_ood", "test3", os.path.join(data_root, "npz", "bh", "test3"))
            )
        if "bh" in datasets:
            targets.append(
                (
                    "bh",
                    "fullcv01_split70",
                    os.path.join(data_root, "npz", "bh", "fullcv01_split70"),
                )
            )
        if "suzuki" in datasets:
            targets.append(
                (
                    "suzuki",
                    "split_0",
                    os.path.join(data_root, "processed", "suzuki", "npz", "split_0"),
                )
            )
        return targets

    if "bh_ood" in datasets:
        for tid in args.bh_test_ids:
            sname = "test%d" % int(tid)
            targets.append(("bh_ood", sname, os.path.join(data_root, "npz", "bh", sname)))
    if "bh" in datasets:
        for cid in args.bh_cv_ids:
            sname = "fullcv%02d_split70" % int(cid)
            targets.append(("bh", sname, os.path.join(data_root, "npz", "bh", sname)))
    if "suzuki" in datasets:
        for sid in args.suzuki_split_ids:
            sname = "split_%d" % int(sid)
            targets.append(
                ("suzuki", sname, os.path.join(data_root, "processed", "suzuki", "npz", sname))
            )
    return targets


def _build_single_args(
    grid_args,
    exp_id: str,
    exp_spec: Dict,
    dataset: str,
    split_name: str,
    npz_dir: str,
    fold: Optional[int],
    seed: int,
    run_dir: str,
) -> argparse.Namespace:
    single = build_single_parser().parse_args(
        ["--dataset", dataset, "--input", npz_dir, "--out", run_dir]
    )
    single.experiment_id = exp_id
    single.split_name = split_name
    single.encoder = grid_args.encoder
    single.hidden = grid_args.hidden
    single.depth = grid_args.depth
    single.dropout = grid_args.dropout
    single.role_dim = grid_args.role_dim
    single.epochs = grid_args.epochs
    single.batch_size = grid_args.batch_size
    single.lr = grid_args.lr
    single.weight_decay = grid_args.weight_decay
    single.seed = int(seed)
    single.device = grid_args.device
    single.mc_passes = grid_args.mc_passes
    single.resume = bool(grid_args.resume)
    single.smoke = bool(grid_args.smoke)
    single.save_diagnostics = bool(grid_args.save_diagnostics)
    single.final_test = bool(grid_args.final_test)
    single.fold = 0 if fold is None else int(fold)
    single.n_folds = int(grid_args.n_folds)
    single.suzuki_strict_local = bool(grid_args.suzuki_strict_local)
    single.val_log_every = 1 if grid_args.smoke else 25

    for key, val in exp_spec.items():
        if key == "stage":
            continue
        setattr(single, key, val)

    if grid_args.smoke:
        single.epochs = min(single.epochs, 2)
        single.batch_size = min(single.batch_size, 16)
        single.mc_passes = min(single.mc_passes, 2)
    return single


def compute_paired_differences(
    per_split_df: pd.DataFrame, baseline_id: str = "E0"
) -> pd.DataFrame:
    """Compute paired candidate-minus-baseline R2/MAE/RMSE differences across seeds."""
    ok = per_split_df[per_split_df["status"] == "success"].copy()
    if ok.empty or baseline_id not in set(ok["experiment_id"]):
        return pd.DataFrame(
            columns=[
                "dataset",
                "split",
                "experiment_id",
                "baseline_id",
                "n_paired_seeds",
                "delta_r2_mean",
                "delta_r2_std",
                "delta_mae_mean",
                "delta_rmse_mean",
            ]
        )

    join_keys = ["dataset", "split", "fold", "seed"]
    base = ok[ok["experiment_id"] == baseline_id][
        join_keys + ["r2", "mae", "rmse"]
    ].rename(columns={"r2": "base_r2", "mae": "base_mae", "rmse": "base_rmse"})

    merged = ok.merge(base, on=join_keys, how="inner")
    merged["delta_r2"] = merged["r2"] - merged["base_r2"]
    merged["delta_mae"] = merged["mae"] - merged["base_mae"]
    merged["delta_rmse"] = merged["rmse"] - merged["base_rmse"]

    # Average paired deltas over inner folds per seed first, then mean/SD across seeds
    per_seed = (
        merged.groupby(["dataset", "split", "experiment_id", "seed"], as_index=False)[
            ["delta_r2", "delta_mae", "delta_rmse"]
        ]
        .mean()
    )
    rows = []
    for (ds, sp, eid), grp in per_seed.groupby(["dataset", "split", "experiment_id"]):
        rows.append(
            {
                "dataset": ds,
                "split": sp,
                "experiment_id": eid,
                "baseline_id": baseline_id,
                "n_paired_seeds": len(grp),
                "delta_r2_mean": float(grp["delta_r2"].mean()),
                "delta_r2_std": (
                    float(grp["delta_r2"].std(ddof=1)) if len(grp) > 1 else np.nan
                ),
                "delta_mae_mean": float(grp["delta_mae"].mean()),
                "delta_rmse_mean": float(grp["delta_rmse"].mean()),
            }
        )
    return pd.DataFrame(rows)


def aggregate_grid_outputs(
    out_dir: str,
    run_rows: List[Dict],
    run_dirs: List[str],
    baseline_id: str = "E0",
) -> Dict[str, pd.DataFrame]:
    """Write all six aggregate CSV artifacts atomically into ``out_dir``."""
    per_split_df = pd.DataFrame(run_rows)
    _atomic_csv_dump(os.path.join(out_dir, "role_aware_per_split.csv"), per_split_df)

    ok = per_split_df[per_split_df["status"] == "success"].copy()
    summary_rows = []
    if not ok.empty:
        for (ds, eid), grp in ok.groupby(["dataset", "experiment_id"]):
            # Seed-level average across splits/folds, separating seed vs split spread
            by_seed = grp.groupby("seed", as_index=False)[
                ["r2", "r2_det", "mae", "rmse", "pearson"]
            ].mean()
            summary_rows.append(
                {
                    "dataset": ds,
                    "experiment_id": eid,
                    "n_runs": len(grp),
                    "n_seeds": len(by_seed),
                    "r2_mean": float(by_seed["r2"].mean()),
                    "r2_seed_std": (
                        float(by_seed["r2"].std(ddof=1)) if len(by_seed) > 1 else np.nan
                    ),
                    "r2_det_mean": float(by_seed["r2_det"].mean()),
                    "mae_mean": float(by_seed["mae"].mean()),
                    "rmse_mean": float(by_seed["rmse"].mean()),
                    "pearson_mean": float(by_seed["pearson"].mean()),
                    "trainable_parameters": int(grp["trainable_parameters"].iloc[0]),
                    "train_runtime_sec_mean": float(grp["train_runtime_sec"].mean()),
                    "peak_gpu_memory_mb_max": (
                        float(grp["peak_gpu_memory_mb"].dropna().max())
                        if grp["peak_gpu_memory_mb"].notna().any()
                        else np.nan
                    ),
                    "role_coverage_mean": float(grp["role_assignment_coverage"].mean()),
                }
            )
    summary_df = pd.DataFrame(summary_rows)
    _atomic_csv_dump(os.path.join(out_dir, "role_aware_summary.csv"), summary_df)

    # Ablation comparison table ordered by dataset & experiment_id
    ablation_df = summary_df.sort_values(["dataset", "experiment_id"]) if not summary_df.empty else summary_df
    _atomic_csv_dump(os.path.join(out_dir, "role_aware_ablation.csv"), ablation_df)

    paired_df = compute_paired_differences(per_split_df, baseline_id=baseline_id)
    _atomic_csv_dump(
        os.path.join(out_dir, "role_aware_paired_differences.csv"), paired_df
    )

    per_add_df = _aggregate_per_additive_errors(run_dirs)
    _atomic_csv_dump(os.path.join(out_dir, "role_aware_per_additive.csv"), per_add_df)

    inter_df = _aggregate_interaction_statistics(run_dirs)
    _atomic_csv_dump(
        os.path.join(out_dir, "role_aware_interaction_summary.csv"), inter_df
    )

    return {
        "per_split": per_split_df,
        "summary": summary_df,
        "ablation": ablation_df,
        "paired": paired_df,
        "per_additive": per_add_df,
        "interactions": inter_df,
    }


def _aggregate_per_additive_errors(run_dirs: Sequence[str]) -> pd.DataFrame:
    """Compute per-additive MAE/RMSE/bias across BH prediction CSVs."""
    frames = []
    for rdir in run_dirs:
        pfile = os.path.join(rdir, "predictions.csv")
        if not os.path.isfile(pfile):
            continue
        df = pd.read_csv(pfile)
        if df.empty or df["dataset"].iloc[0] not in ("bh", "bh_ood"):
            continue
        df = df.copy()
        df["additive_smiles"] = df["reaction_smiles"].apply(extract_bh_additive_smiles)
        df["signed_error"] = df["predicted_yield"] - df["true_yield"]
        frames.append(df)
    if not frames:
        return pd.DataFrame(
            columns=[
                "dataset",
                "split",
                "experiment_id",
                "additive_smiles",
                "n_rows",
                "mae",
                "rmse",
                "mean_signed_error",
            ]
        )
    all_df = pd.concat(frames, ignore_index=True)
    rows = []
    for (ds, sp, eid, add), grp in all_df.groupby(
        ["dataset", "split", "experiment_id", "additive_smiles"]
    ):
        err = grp["signed_error"].to_numpy(dtype=float)
        rows.append(
            {
                "dataset": ds,
                "split": sp,
                "experiment_id": eid,
                "additive_smiles": add,
                "n_rows": len(grp),
                "mae": float(np.mean(np.abs(err))),
                "rmse": float(np.sqrt(np.mean(err**2))),
                "mean_signed_error": float(np.mean(err)),
            }
        )
    return pd.DataFrame(rows)


def _aggregate_interaction_statistics(run_dirs: Sequence[str]) -> pd.DataFrame:
    """Aggregate per-role-pair interaction diagnostics across completed runs."""
    frames = []
    for rdir in run_dirs:
        ifile = os.path.join(rdir, "interaction_statistics.csv")
        sfile = os.path.join(rdir, "summary.json")
        if not (os.path.isfile(ifile) and os.path.isfile(sfile)):
            continue
        idf = pd.read_csv(ifile)
        if idf.empty:
            continue
        smeta = pd.read_json(sfile, typ="series")
        idf = idf.copy()
        idf["dataset"] = smeta.get("dataset", "")
        idf["experiment_id"] = smeta.get("experiment_id", "")
        idf["seed"] = smeta.get("seed", np.nan)
        frames.append(idf)
    if not frames:
        return pd.DataFrame(
            columns=[
                "dataset",
                "experiment_id",
                "role_pair_id",
                "role_pair_name",
                "mean_pair_norm",
                "mean_gate",
                "mean_scalar_contrib",
            ]
        )
    combined = pd.concat(frames, ignore_index=True)
    return (
        combined.groupby(
            ["dataset", "experiment_id", "role_pair_id", "role_pair_name"],
            as_index=False,
        )[["valid_pair_count", "mean_pair_norm", "mean_gate", "mean_scalar_contrib"]]
        .mean()
    )


def run_grid(args) -> Dict[str, pd.DataFrame]:
    """Execute every requested ``(experiment, dataset/split, fold, seed)`` cell."""
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    catalog = build_experiment_catalog(
        selected_role_embedding=args.selected_role_embedding,
        selected_interaction=args.selected_interaction,
        selected_bilinear_mode=args.selected_bilinear_mode,
        selected_gating=bool(args.selected_gating),
        selected_rank=int(args.selected_rank),
    )
    exp_ids = resolve_experiment_ids(args.experiments, catalog)
    targets = resolve_split_targets(args)
    folds: List[Optional[int]] = [None] if args.final_test else list(args.folds)
    seeds = [args.seeds[0]] if args.smoke else list(args.seeds)

    run_rows: List[Dict] = []
    run_dirs: List[str] = []

    for exp_id in exp_ids:
        exp_spec = catalog[exp_id]
        for dataset, split_name, npz_dir in targets:
            for fold in folds:
                fold_tag = "final" if fold is None else "fold%d" % int(fold)
                for seed in seeds:
                    run_dir = os.path.join(
                        out_dir,
                        "runs",
                        exp_id,
                        dataset,
                        split_name,
                        fold_tag,
                        "seed%d" % int(seed),
                    )
                    single_args = _build_single_args(
                        args,
                        exp_id,
                        exp_spec,
                        dataset,
                        split_name,
                        npz_dir,
                        fold,
                        seed,
                        run_dir,
                    )
                    try:
                        summary = run_experiment(single_args)
                        summary["error"] = ""
                    except Exception as exc:
                        summary = {
                            "status": "failed",
                            "experiment_id": exp_id,
                            "dataset": dataset,
                            "split": split_name,
                            "fold": fold_tag,
                            "seed": int(seed),
                            "error": "%s: %s" % (type(exc).__name__, exc),
                            "traceback": traceback.format_exc(),
                        }
                    run_rows.append(summary)
                    if summary.get("status") == "success":
                        run_dirs.append(run_dir)
                    # Persist progress after every completed run
                    aggregate_grid_outputs(
                        out_dir, run_rows, run_dirs, baseline_id=args.baseline_id
                    )

    return aggregate_grid_outputs(
        out_dir, run_rows, run_dirs, baseline_id=args.baseline_id
    )


def build_grid_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run controlled multi-seed Role-Aware ablation grids."
    )
    parser.add_argument(
        "--experiments",
        type=str,
        nargs="+",
        default=["stage_a"],
        help="Experiment IDs or stage aliases (stage_a, stage_b, stage_c, stage_d, smoke_core)",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=["bh_ood"],
        choices=["bh_ood", "bh", "suzuki", "all"],
    )
    parser.add_argument("--data-folder", type=str, default="../Data")
    parser.add_argument("--out", type=str, default="../logs/role_aware/validation")
    parser.add_argument("--bh-test-ids", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--bh-cv-ids", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--suzuki-split-ids", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--n-folds", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--baseline-id", type=str, default="E0")
    parser.add_argument("--selected-role-embedding", type=str, default="film")
    parser.add_argument("--selected-interaction", type=str, default="bilinear")
    parser.add_argument("--selected-bilinear-mode", type=str, default="shared")
    parser.add_argument("--selected-gating", action="store_true")
    parser.add_argument("--selected-rank", type=int, default=32)
    parser.add_argument("--encoder", type=str, default="dmpnn", choices=["dmpnn", "gine"])
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--role-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--mc-passes", type=int, default=30)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--suzuki-strict-local", action="store_true")
    parser.add_argument("--save-diagnostics", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_grid_parser().parse_args(argv)
    if args.smoke:
        args.hidden = min(args.hidden, 32)
        args.role_dim = min(args.role_dim, 8)
        args.selected_rank = min(args.selected_rank, 8)
        args.folds = [0]
        args.save_diagnostics = True
    run_grid(args)


if __name__ == "__main__":
    main()
