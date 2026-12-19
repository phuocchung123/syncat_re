"""Controlled multi-seed experiment grid runner for G16 Chemical Feature Fusion.

Supports separate Stage A (``M0-M3``) and Stage B (``M4-M7``) execution,
Presets 1-5 (``correctness``, ``pilot``, ``validation``, ``confirmation``,
``final_test``), strict separation of inner validation vs outer test outputs,
paired seed comparisons against matched ``M0``, resume/skip-completed behavior,
failed-run reporting, and complete aggregate CSV/JSON provenance.

Stage B never starts automatically after Stage A. Final outer-test evaluation
is disabled by default and requires explicit ``--final-test``.
"""

import argparse
import json
import os
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from chemical_fusion_model import EXPERIMENT_CONFIGS, STAGE_CONFIGS
from role_assignment import extract_bh_additive_smiles
from run_chemical_fusion import (
    _collect_environment_info,
    build_parser as build_single_parser,
    run_experiment,
)
from run_role_aware import _atomic_csv_dump, _atomic_json_dump, _resolve_device, get_git_provenance

PRESET_NAMES = ("custom", "correctness", "pilot", "validation", "confirmation", "final_test")

PER_SPLIT_COLUMNS = [
    "status", "error", "preset", "experiment_id", "dataset", "split", "evaluation_stage",
    "fold", "seed", "smoke", "n_train", "n_eval", "trainable_parameters",
    "use_morgan", "use_physchem", "use_electronic",
    "r2", "mae", "rmse", "pearson", "r2_det", "mae_det", "rmse_det", "pearson_det",
    "train_r2_last", "feature_extraction_sec", "train_runtime_sec",
    "inference_runtime_sec", "sec_per_epoch", "peak_gpu_memory_mb",
    "train_electronic_cov", "eval_electronic_cov", "train_physchem_cov",
    "eval_physchem_cov", "train_morgan_cov", "eval_morgan_cov",
    "git_commit", "code_sha256", "cli_command", "config_fingerprint",
]


def resolve_experiment_ids(requested: Sequence[str]) -> List[str]:
    """Expand ``stage_a`` / ``stage_b`` / ``all_stages`` or explicit ``M0``-``M7`` IDs."""
    if not requested:
        raise ValueError("At least one experiment ID or stage alias must be provided")
    out: List[str] = []
    for raw in requested:
        key = str(raw).strip()
        low = key.lower()
        up = key.upper()
        if low in STAGE_CONFIGS:
            for exp_id in STAGE_CONFIGS[low]:
                if exp_id not in out:
                    out.append(exp_id)
        elif low == "all_stages":
            for exp_id in STAGE_CONFIGS["stage_a"] + STAGE_CONFIGS["stage_b"]:
                if exp_id not in out:
                    out.append(exp_id)
        elif up in EXPERIMENT_CONFIGS:
            if up not in out:
                out.append(up)
        else:
            raise ValueError(
                "Unknown experiment/stage %r (choices: %s + %s)"
                % (raw, sorted(STAGE_CONFIGS), sorted(EXPERIMENT_CONFIGS))
            )
    return out


def _apply_val_or_conf_preset(args, preset: str) -> None:
    if not args.experiments:
        raise ValueError("Preset %r requires explicit user-approved --experiments" % preset)
    args.folds = [0, 1, 2] if args.folds is None else list(args.folds)
    default_seeds = [42, 43, 44] if preset == "validation" else [42, 43, 44, 45, 46]
    args.seeds = default_seeds if args.seeds is None else list(args.seeds)


def _apply_correctness_preset(args) -> None:
    args.experiments = list(args.experiments or ["all_stages"])
    args.smoke = True
    args.hidden = min(int(args.hidden), 32)
    args.morgan_hidden = min(int(args.morgan_hidden), 16)
    args.physchem_hidden = min(int(args.physchem_hidden), 16)
    args.electronic_hidden = min(int(args.electronic_hidden), 16)
    args.batch_size = min(int(args.batch_size), 16)
    args.epochs = min(int(args.epochs), 2)
    args.mc_passes = min(int(args.mc_passes), 2)
    args.folds = [0]
    args.seeds = [int(args.seeds[0])] if args.seeds else [42]


def _apply_final_test_preset(args) -> None:
    if not args.experiments:
        raise ValueError("Preset 'final_test' requires explicit frozen --experiments")
    if not args.final_test:
        raise ValueError("Preset 'final_test' is disabled by default; pass --final-test explicitly")
    args.folds = [0] if args.folds is None else list(args.folds)
    args.seeds = [42, 43, 44] if args.seeds is None else list(args.seeds)


def apply_preset(args) -> None:
    """Apply Preset 1-5 defaults while respecting explicit user --folds/--seeds overrides."""
    preset = str(getattr(args, "preset", "custom")).strip().lower()
    if preset == "custom":
        args.folds = [0, 1, 2] if args.folds is None else list(args.folds)
        args.seeds = [42] if args.seeds is None else list(args.seeds)
    elif preset == "correctness":
        _apply_correctness_preset(args)
    elif preset == "pilot":
        args.experiments = list(args.experiments or STAGE_CONFIGS["stage_a"])
        args.folds = [0] if args.folds is None else list(args.folds)
        args.seeds = [42] if args.seeds is None else list(args.seeds)
    elif preset in ("validation", "confirmation"):
        _apply_val_or_conf_preset(args, preset)
    elif preset == "final_test":
        _apply_final_test_preset(args)
    else:
        raise ValueError("Unknown preset %r (expected one of %s)" % (preset, list(PRESET_NAMES)))


def resolve_split_targets(args) -> List[Tuple[str, str, str]]:
    """Return ordered list of ``(dataset, split_name, npz_dir)`` tuples."""
    data_root = os.path.abspath(args.data_folder)
    datasets = (
        ["bh", "suzuki", "bh_ood"]
        if args.datasets == ["all"]
        else list(args.datasets)
    )
    targets: List[Tuple[str, str, str]] = []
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
    if "bh_ood" in datasets:
        for tid in args.bh_test_ids:
            sname = "test%d" % int(tid)
            targets.append(("bh_ood", sname, os.path.join(data_root, "npz", "bh", sname)))
    return targets


def _check_no_mixed_eval_stages(out_dir: str, final_test: bool) -> None:
    """Prevent mixing inner-validation and outer-test results in the same output folder."""
    per_split_path = os.path.join(out_dir, "chemical_fusion_per_split.csv")
    if not os.path.isfile(per_split_path):
        return
    try:
        existing = pd.read_csv(per_split_path)
    except pd.errors.EmptyDataError:
        return
    if existing.empty or "evaluation_stage" not in existing.columns:
        return
    stages = set(existing["evaluation_stage"].dropna().astype(str).tolist())
    if final_test and any(s.startswith("inner_val") for s in stages):
        raise RuntimeError(
            "Refusing to mix outer_test with existing inner_val results in %s" % out_dir
        )
    if (not final_test) and ("outer_test" in stages):
        raise RuntimeError(
            "Refusing to mix inner_val with existing outer_test results in %s" % out_dir
        )


def _build_single_args(
    grid_args,
    exp_id: str,
    dataset: str,
    split_name: str,
    npz_dir: str,
    fold: Optional[int],
    seed: int,
    run_dir: str,
) -> argparse.Namespace:
    single = build_single_parser().parse_args(
        ["--experiment-id", exp_id, "--dataset", dataset, "--input", npz_dir, "--out", run_dir]
    )
    single.split_name = split_name
    single.preset = getattr(grid_args, "preset", "custom")
    single.encoder = grid_args.encoder
    single.hidden = int(grid_args.hidden)
    single.depth = int(grid_args.depth)
    single.dropout = float(grid_args.dropout)
    single.morgan_dim = int(grid_args.morgan_dim)
    single.morgan_hidden = int(grid_args.morgan_hidden)
    single.morgan_radius = int(grid_args.morgan_radius)
    single.no_morgan_chirality = bool(grid_args.no_morgan_chirality)
    single.physchem_hidden = int(grid_args.physchem_hidden)
    single.electronic_hidden = int(grid_args.electronic_hidden)
    single.no_descriptor_mask = bool(grid_args.no_descriptor_mask)
    single.fusion_init_alpha = float(grid_args.fusion_init_alpha)
    single.fusion_dropout = float(grid_args.fusion_dropout)
    single.feature_cache_dir = grid_args.feature_cache_dir
    single.epochs = int(grid_args.epochs)
    single.batch_size = int(grid_args.batch_size)
    single.lr = float(grid_args.lr)
    single.weight_decay = float(grid_args.weight_decay)
    single.lr_milestones = list(grid_args.lr_milestones)
    single.lr_gamma = float(grid_args.lr_gamma)
    single.seed = int(seed)
    single.device = grid_args.device
    single.fold = 0 if fold is None else int(fold)
    single.n_folds = int(grid_args.n_folds)
    single.cv_seed = int(grid_args.cv_seed)
    single.final_test = bool(grid_args.final_test)
    single.mc_passes = int(grid_args.mc_passes)
    single.clip_predictions = bool(grid_args.clip_predictions)
    single.resume = bool(grid_args.resume)
    single.checkpoint_every = int(grid_args.checkpoint_every)
    single.log_every = 1 if grid_args.smoke else int(grid_args.log_every)
    single.audit_coverage = bool(grid_args.audit_coverage)
    single.smoke = bool(grid_args.smoke)
    single.smoke_train_rows = int(grid_args.smoke_train_rows)
    single.smoke_test_rows = int(grid_args.smoke_test_rows)
    if grid_args.smoke:
        single.epochs = min(single.epochs, 2)
        single.batch_size = min(single.batch_size, 16)
        single.mc_passes = min(single.mc_passes, 2)
        single.checkpoint_every = 1
    return single


def compute_paired_differences(
    per_split_df: pd.DataFrame, baseline_id: str = "M0"
) -> pd.DataFrame:
    """Compute paired candidate-minus-M0 deltas by (dataset, split, evaluation_stage, fold, seed)."""
    cols = [
        "dataset", "split", "evaluation_stage", "experiment_id", "baseline_id",
        "n_paired_seeds", "delta_r2_mean", "delta_r2_std", "delta_r2_det_mean",
        "delta_mae_mean", "delta_rmse_mean",
    ]
    if per_split_df.empty or "status" not in per_split_df.columns:
        return pd.DataFrame(columns=cols)
    ok = per_split_df[per_split_df["status"] == "success"].copy()
    if ok.empty or baseline_id not in set(ok["experiment_id"]):
        return pd.DataFrame(columns=cols)

    join_keys = ["dataset", "split", "evaluation_stage", "fold", "seed"]
    base = ok[ok["experiment_id"] == baseline_id][
        join_keys + ["r2", "r2_det", "mae", "rmse"]
    ].rename(
        columns={
            "r2": "base_r2",
            "r2_det": "base_r2_det",
            "mae": "base_mae",
            "rmse": "base_rmse",
        }
    )
    merged = ok.merge(base, on=join_keys, how="inner")
    if merged.empty:
        return pd.DataFrame(columns=cols)
    merged["delta_r2"] = merged["r2"] - merged["base_r2"]
    merged["delta_r2_det"] = merged["r2_det"] - merged["base_r2_det"]
    merged["delta_mae"] = merged["mae"] - merged["base_mae"]
    merged["delta_rmse"] = merged["rmse"] - merged["base_rmse"]

    # Average paired deltas over inner folds per seed first, then mean/SD across seeds.
    per_seed = merged.groupby(
        ["dataset", "split", "evaluation_stage", "experiment_id", "seed"], as_index=False
    )[["delta_r2", "delta_r2_det", "delta_mae", "delta_rmse"]].mean()

    rows = []
    for (ds, sp, stage, eid), grp in per_seed.groupby(
        ["dataset", "split", "evaluation_stage", "experiment_id"]
    ):
        rows.append(
            {
                "dataset": ds,
                "split": sp,
                "evaluation_stage": stage,
                "experiment_id": eid,
                "baseline_id": baseline_id,
                "n_paired_seeds": int(len(grp)),
                "delta_r2_mean": float(grp["delta_r2"].mean()),
                "delta_r2_std": (
                    float(grp["delta_r2"].std(ddof=1)) if len(grp) > 1 else np.nan
                ),
                "delta_r2_det_mean": float(grp["delta_r2_det"].mean()),
                "delta_mae_mean": float(grp["delta_mae"].mean()),
                "delta_rmse_mean": float(grp["delta_rmse"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _build_summary_df(per_split_df: pd.DataFrame) -> pd.DataFrame:
    if per_split_df.empty or "status" not in per_split_df.columns:
        return pd.DataFrame()
    ok = per_split_df[per_split_df["status"] == "success"].copy()
    if ok.empty:
        return pd.DataFrame()
    rows = []
    for (ds, sp, stage, eid), grp in ok.groupby(
        ["dataset", "split", "evaluation_stage", "experiment_id"]
    ):
        by_seed = grp.groupby("seed", as_index=False)[
            ["r2", "r2_det", "mae", "mae_det", "rmse", "rmse_det", "pearson", "pearson_det"]
        ].mean()
        rows.append(
            {
                "dataset": ds,
                "split": sp,
                "evaluation_stage": stage,
                "experiment_id": eid,
                "n_runs": int(len(grp)),
                "n_seeds": int(len(by_seed)),
                "r2_mean": float(by_seed["r2"].mean()),
                "r2_seed_std": (
                    float(by_seed["r2"].std(ddof=1)) if len(by_seed) > 1 else np.nan
                ),
                "r2_det_mean": float(by_seed["r2_det"].mean()),
                "r2_det_seed_std": (
                    float(by_seed["r2_det"].std(ddof=1)) if len(by_seed) > 1 else np.nan
                ),
                "mae_mean": float(by_seed["mae"].mean()),
                "mae_det_mean": float(by_seed["mae_det"].mean()),
                "rmse_mean": float(by_seed["rmse"].mean()),
                "rmse_det_mean": float(by_seed["rmse_det"].mean()),
                "pearson_mean": float(by_seed["pearson"].mean()),
                "pearson_det_mean": float(by_seed["pearson_det"].mean()),
                "trainable_parameters": int(grp["trainable_parameters"].iloc[0]),
                "feature_extraction_sec_mean": float(grp["feature_extraction_sec"].mean()),
                "train_runtime_sec_mean": float(grp["train_runtime_sec"].mean()),
                "inference_runtime_sec_mean": float(grp["inference_runtime_sec"].mean()),
                "peak_gpu_memory_mb_max": (
                    float(grp["peak_gpu_memory_mb"].dropna().max())
                    if grp["peak_gpu_memory_mb"].notna().any()
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def _build_efficiency_df(per_split_df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "dataset", "split", "evaluation_stage", "fold", "seed", "experiment_id",
        "trainable_parameters", "feature_extraction_sec", "train_runtime_sec",
        "inference_runtime_sec", "sec_per_epoch", "peak_gpu_memory_mb", "r2", "r2_det",
    ]
    if per_split_df.empty or "status" not in per_split_df.columns:
        return pd.DataFrame(columns=cols)
    ok = per_split_df[per_split_df["status"] == "success"].copy()
    present = [c for c in cols if c in ok.columns]
    return ok[present].reset_index(drop=True)


def _aggregate_per_additive(run_dirs: Sequence[str]) -> pd.DataFrame:
    cols = [
        "dataset", "split", "evaluation_stage", "experiment_id", "additive_smiles",
        "n_rows", "mae", "rmse", "mean_signed_error", "mae_det", "rmse_det",
    ]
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
        df["signed_error_det"] = df["predicted_yield_det"] - df["true_yield"]
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=cols)
    all_df = pd.concat(frames, ignore_index=True)
    rows = []
    for (ds, sp, stage, eid, add), grp in all_df.groupby(
        ["dataset", "split", "evaluation_stage", "experiment_id", "additive_smiles"]
    ):
        err = grp["signed_error"].to_numpy(dtype=float)
        err_det = grp["signed_error_det"].to_numpy(dtype=float)
        rows.append(
            {
                "dataset": ds,
                "split": sp,
                "evaluation_stage": stage,
                "experiment_id": eid,
                "additive_smiles": add,
                "n_rows": int(len(grp)),
                "mae": float(np.mean(np.abs(err))),
                "rmse": float(np.sqrt(np.mean(err ** 2))),
                "mean_signed_error": float(np.mean(err)),
                "mae_det": float(np.mean(np.abs(err_det))),
                "rmse_det": float(np.sqrt(np.mean(err_det ** 2))),
            }
        )
    return pd.DataFrame(rows)


def _aggregate_coverage(run_dirs: Sequence[str]) -> pd.DataFrame:
    cols = [
        "dataset", "split", "evaluation_stage", "fold", "seed", "experiment_id",
        "partition", "feature_group", "n_unique_molecules", "n_supported_molecules",
        "n_unsupported_molecules", "molecule_coverage_ratio", "n_total_slots",
        "n_supported_slots", "slot_coverage_ratio", "zero_variance_descriptors",
    ]
    rows = []
    for rdir in run_dirs:
        cfile = os.path.join(rdir, "chemical_feature_coverage.json")
        sfile = os.path.join(rdir, "summary.json")
        if not (os.path.isfile(cfile) and os.path.isfile(sfile)):
            continue
        with open(cfile, "r", encoding="utf-8") as handle:
            cov = json.load(handle)
        if not cov.get("audited"):
            continue
        with open(sfile, "r", encoding="utf-8") as handle:
            smeta = json.load(handle)
        for part in ("train", "eval"):
            p_cov = cov.get(part) or {}
            for grp in ("morgan", "physchem", "electronic"):
                g_cov = p_cov.get(grp)
                if not g_cov:
                    continue
                rows.append(
                    {
                        "dataset": smeta.get("dataset"),
                        "split": smeta.get("split"),
                        "evaluation_stage": smeta.get("evaluation_stage"),
                        "fold": smeta.get("fold"),
                        "seed": smeta.get("seed"),
                        "experiment_id": smeta.get("experiment_id"),
                        "partition": part,
                        "feature_group": grp,
                        "n_unique_molecules": g_cov.get("n_unique_molecules"),
                        "n_supported_molecules": g_cov.get("n_supported_molecules"),
                        "n_unsupported_molecules": g_cov.get("n_unsupported_molecules"),
                        "molecule_coverage_ratio": g_cov.get("molecule_coverage_ratio"),
                        "n_total_slots": g_cov.get("n_total_slots"),
                        "n_supported_slots": g_cov.get("n_supported_slots"),
                        "slot_coverage_ratio": g_cov.get("slot_coverage_ratio"),
                        "zero_variance_descriptors": ",".join(
                            g_cov.get("zero_variance_descriptors") or []
                        ),
                    }
                )
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def _aggregate_coefficients(run_dirs: Sequence[str]) -> pd.DataFrame:
    cols = [
        "dataset", "split", "evaluation_stage", "fold", "seed", "experiment_id",
        "epoch", "phase", "branch", "alpha", "reactant_mean_rel_norm",
        "reactant_agg_norm_ratio", "product_mean_rel_norm", "product_agg_norm_ratio",
    ]
    frames = []
    for rdir in run_dirs:
        cfile = os.path.join(rdir, "chemical_fusion_coefficients.csv")
        if not os.path.isfile(cfile):
            continue
        try:
            df = pd.read_csv(cfile)
        except pd.errors.EmptyDataError:
            continue
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)


def aggregate_grid_outputs(
    out_dir: str,
    run_rows: List[Dict[str, Any]],
    run_dirs: List[str],
    baseline_id: str = "M0",
) -> Dict[str, pd.DataFrame]:
    """Write all required grid-level CSV artifacts atomically."""
    per_split_df = pd.DataFrame(run_rows)
    if per_split_df.empty:
        per_split_df = pd.DataFrame(columns=PER_SPLIT_COLUMNS)
    _atomic_csv_dump(os.path.join(out_dir, "chemical_fusion_per_split.csv"), per_split_df)

    summary_df = _build_summary_df(per_split_df)
    _atomic_csv_dump(os.path.join(out_dir, "chemical_fusion_summary.csv"), summary_df)

    paired_df = compute_paired_differences(per_split_df, baseline_id=baseline_id)
    _atomic_csv_dump(
        os.path.join(out_dir, "chemical_fusion_paired_differences.csv"), paired_df
    )

    per_add_df = _aggregate_per_additive(run_dirs)
    _atomic_csv_dump(os.path.join(out_dir, "chemical_fusion_per_additive.csv"), per_add_df)

    cov_df = _aggregate_coverage(run_dirs)
    _atomic_csv_dump(os.path.join(out_dir, "chemical_feature_coverage.csv"), cov_df)

    coeff_df = _aggregate_coefficients(run_dirs)
    _atomic_csv_dump(os.path.join(out_dir, "chemical_fusion_coefficients.csv"), coeff_df)

    eff_df = _build_efficiency_df(per_split_df)
    _atomic_csv_dump(os.path.join(out_dir, "chemical_fusion_efficiency.csv"), eff_df)

    return {
        "per_split": per_split_df,
        "summary": summary_df,
        "paired": paired_df,
        "per_additive": per_add_df,
        "coverage": cov_df,
        "coefficients": coeff_df,
        "efficiency": eff_df,
    }


def _record_failed_run(
    run_dir: str,
    args,
    exp_id: str,
    dataset: str,
    split_name: str,
    fold_tag: str,
    seed: int,
    exc: Exception,
) -> Dict[str, Any]:
    os.makedirs(run_dir, exist_ok=True)
    tb = traceback.format_exc()
    with open(os.path.join(run_dir, "error.log"), "w", encoding="utf-8") as handle:
        handle.write(tb)
    is_ood = dataset == "bh_ood" or str(split_name).lower().startswith("test")
    eval_stage = (
        "outer_test"
        if args.final_test
        else ("inner_val_grouped" if is_ood else "inner_val_random")
    )
    return {
        "status": "failed",
        "error": "%s: %s" % (type(exc).__name__, exc),
        "preset": getattr(args, "preset", "custom"),
        "experiment_id": exp_id,
        "dataset": dataset,
        "split": split_name,
        "evaluation_stage": eval_stage,
        "fold": fold_tag if fold_tag == "final" else int(fold_tag.replace("fold", "")),
        "seed": int(seed),
        "smoke": bool(args.smoke),
    }


def run_grid(args) -> Dict[str, pd.DataFrame]:
    """Execute every requested ``(experiment, dataset/split, fold, seed)`` cell."""
    apply_preset(args)
    if args.final_test and args.smoke:
        raise ValueError("--final-test cannot be combined with --smoke")

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    _check_no_mixed_eval_stages(out_dir, bool(args.final_test))

    exp_ids = resolve_experiment_ids(args.experiments)
    targets = resolve_split_targets(args)
    folds: List[Optional[int]] = [None] if args.final_test else [int(f) for f in args.folds]
    seeds = [int(s) for s in args.seeds]

    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    provenance = get_git_provenance(repo_dir)
    device = _resolve_device(args.device)
    env_info = _collect_environment_info(device, provenance)
    _atomic_json_dump(os.path.join(out_dir, "environment.json"), env_info)
    _atomic_json_dump(
        os.path.join(out_dir, "config.json"),
        {
            "preset": args.preset,
            "experiments": exp_ids,
            "datasets": args.datasets,
            "targets": [{"dataset": d, "split": s, "input": p} for d, s, p in targets],
            "folds": folds,
            "seeds": seeds,
            "final_test": bool(args.final_test),
            "smoke": bool(args.smoke),
            "baseline_id": args.baseline_id,
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "hidden": int(args.hidden),
            "depth": int(args.depth),
            "dropout": float(args.dropout),
            "mc_passes": int(args.mc_passes),
            "provenance": provenance,
        },
    )

    run_rows: List[Dict[str, Any]] = []
    run_dirs: List[str] = []

    for exp_id in exp_ids:
        for dataset, split_name, npz_dir in targets:
            for fold in folds:
                fold_tag = "final" if fold is None else "fold%d" % fold
                for seed in seeds:
                    run_dir = os.path.join(
                        out_dir, "runs", exp_id, dataset, split_name, fold_tag, "seed%d" % seed
                    )
                    single_args = _build_single_args(
                        args, exp_id, dataset, split_name, npz_dir, fold, seed, run_dir
                    )
                    try:
                        summary = run_experiment(single_args)
                    except Exception as exc:
                        summary = _record_failed_run(
                            run_dir, args, exp_id, dataset, split_name, fold_tag, seed, exc
                        )
                    run_rows.append(summary)
                    if summary.get("status") == "success":
                        run_dirs.append(run_dir)
                    aggregate_grid_outputs(
                        out_dir, run_rows, run_dirs, baseline_id=args.baseline_id
                    )

    return aggregate_grid_outputs(out_dir, run_rows, run_dirs, baseline_id=args.baseline_id)


def build_grid_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run controlled multi-seed G16 Chemical Feature Fusion grids."
    )
    parser.add_argument(
        "--preset", type=str, default="custom", choices=list(PRESET_NAMES)
    )
    parser.add_argument(
        "--experiments",
        type=str,
        nargs="+",
        default=None,
        help="Experiment IDs (M0-M7) or stage alias (stage_a, stage_b, all_stages).",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=["bh", "suzuki", "bh_ood"],
        choices=["bh", "suzuki", "bh_ood", "all"],
    )
    parser.add_argument("--data-folder", type=str, default="./Data")
    parser.add_argument("--out", type=str, default="./logs/chemical_fusion/stage_a")
    parser.add_argument("--feature-cache-dir", type=str, default=None)
    parser.add_argument("--bh-cv-ids", type=int, nargs="+", default=[1])
    parser.add_argument("--suzuki-split-ids", type=int, nargs="+", default=[1])
    parser.add_argument("--bh-test-ids", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--n-folds", type=int, default=3)
    parser.add_argument("--cv-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--baseline-id", type=str, default="M0")
    parser.add_argument("--encoder", type=str, default="dmpnn", choices=["dmpnn", "gine"])
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--morgan-dim", type=int, default=2048)
    parser.add_argument("--morgan-hidden", type=int, default=128)
    parser.add_argument("--morgan-radius", type=int, default=2)
    parser.add_argument("--no-morgan-chirality", action="store_true")
    parser.add_argument("--physchem-hidden", type=int, default=64)
    parser.add_argument("--electronic-hidden", type=int, default=64)
    parser.add_argument("--no-descriptor-mask", action="store_true")
    parser.add_argument("--fusion-init-alpha", type=float, default=0.01)
    parser.add_argument("--fusion-dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--lr-milestones", type=int, nargs="+", default=[400, 450])
    parser.add_argument("--lr-gamma", type=float, default=0.1)
    parser.add_argument("--mc-passes", type=int, default=30)
    parser.add_argument("--no-clip-predictions", dest="clip_predictions", action="store_false")
    parser.set_defaults(clip_predictions=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--audit-coverage", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-train-rows", type=int, default=64)
    parser.add_argument("--smoke-test-rows", type=int, default=32)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_grid_parser().parse_args(argv)
    if args.experiments is None and args.preset == "custom":
        args.experiments = list(STAGE_CONFIGS["stage_a"])
    run_grid(args)


if __name__ == "__main__":
    main()
