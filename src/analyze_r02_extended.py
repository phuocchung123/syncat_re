"""Complete 15-part scientific analysis for R02-Extended (18-run cross-fold BH OOD).

Reuses verified helpers from ``analyze_additive_errors`` and
``matched_difference_loss`` while adding:
- 3-way exact bias decomposition (global + additive deviation + remaining)
- Strictly leakage-free additive-blind train-only baselines (global & context mean/median)
- Training-distribution extrapolation diagnostics & compression ratios
- Local structure-only isoxazole descriptors (no AAM, no external deps)
- Halide-reactivity bias amplification check (multiplicative inhibition probe)
- Cross-pool shared-additive bias consistency (Test 3 vs Test 4)
- Cross-fold hypothesis verdicts and R09-R13 direction ranking matrix
"""

import argparse
import glob
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from scipy.stats import pearsonr, spearmanr

from analyze_additive_errors import (
    PRED_MODES,
    _atomic_csv_dump,
    _atomic_json_dump,
    _count_tanimoto,
    _safe_corr,
    _sample_std,
    _sign_consistency,
    compute_unbalanced_two_way_decomposition,
    parse_bh_roles_for_reactions,
)
from chemical_features import (
    DEFAULT_MORGAN_CHIRALITY,
    DEFAULT_MORGAN_DIM,
    DEFAULT_MORGAN_RADIUS,
    ELECTRONIC_DESCRIPTOR_NAMES,
    PHYSCHEM_DESCRIPTOR_NAMES,
    _compute_electronic_raw,
    _compute_physchem_raw,
)
from matched_difference_loss import compute_matched_pair_metrics, parse_bh_context_and_additive
from r02_extended_plots_and_reports import generate_all_r02_ext_figures, write_r02_ext_reports
from role_assignment import canonicalize_smiles
from validation import compute_regression_metrics

_DECOMP_TOL = 1e-6


def _load_fold_references(ref_dir: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
    refs: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for path in sorted(glob.glob(os.path.join(ref_dir, "ref_*_fold*.json"))):
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        key = (str(payload["split_name"]), int(payload["fold"]))
        refs[key] = payload
    if not refs:
        raise FileNotFoundError("No ref_*_fold*.json files found under %s" % ref_dir)
    return refs


def load_all_extended_predictions(
    runs_root: str,
) -> Tuple[pd.DataFrame, Dict[Tuple[str, int, int], Dict[str, Any]]]:
    """Load all per-seed predictions.csv across (split, fold, seed) with BH roles."""
    paths = sorted(glob.glob(os.path.join(runs_root, "**", "predictions.csv"), recursive=True))
    if not paths:
        raise FileNotFoundError("No predictions.csv files found under %s" % runs_root)
    frames: List[pd.DataFrame] = []
    summaries: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    for p in paths:
        rdir = os.path.dirname(p)
        df = pd.read_csv(p)
        req = {"reaction_id", "reaction_smiles", "true_yield", "predicted_yield", "split", "fold", "seed"}
        missing = sorted(req - set(df.columns))
        if missing:
            raise ValueError("Missing columns %s in %s" % (missing, p))
        if "predicted_yield_det" not in df.columns:
            df["predicted_yield_det"] = df["predicted_yield"]
        sp = str(df["split"].iloc[0])
        fld = int(df["fold"].iloc[0])
        sd = int(df["seed"].iloc[0])
        key = (sp, fld, sd)
        if key in summaries:
            raise ValueError("Duplicate run discovered for %s" % (key,))
        sum_path = os.path.join(rdir, "summary.json")
        if os.path.isfile(sum_path):
            with open(sum_path, "r", encoding="utf-8") as handle:
                summaries[key] = json.load(handle)
        else:
            summaries[key] = {}
        frames.append(df)

    all_df = pd.concat(frames, ignore_index=True)
    role_df = parse_bh_roles_for_reactions(all_df["reaction_smiles"].tolist())
    for col in role_df.columns:
        all_df[col] = role_df[col].to_numpy()
    ctx_keys = []
    for rsmi in all_df["reaction_smiles"].tolist():
        ck, _ = parse_bh_context_and_additive(rsmi)
        ctx_keys.append("||".join(ck))
    all_df["context_key"] = ctx_keys

    yt = all_df["true_yield"].to_numpy(dtype=np.float64)
    ym = all_df["predicted_yield"].to_numpy(dtype=np.float64)
    yd = all_df["predicted_yield_det"].to_numpy(dtype=np.float64)
    all_df["signed_error"] = ym - yt
    all_df["absolute_error"] = np.abs(all_df["signed_error"])
    all_df["squared_error"] = all_df["signed_error"] ** 2
    all_df["signed_error_det"] = yd - yt
    all_df["absolute_error_det"] = np.abs(all_df["signed_error_det"])
    all_df["squared_error_det"] = all_df["signed_error_det"] ** 2
    all_df = all_df.sort_values(["split", "fold", "seed", "reaction_id"]).reset_index(drop=True)
    return all_df, summaries


def compute_three_way_bias_decomposition(
    y_true: np.ndarray, y_pred: np.ndarray, additives: Sequence[str]
) -> Dict[str, Any]:
    """Exact diagnostic identity: SSE_total = SSE_global_bias + SSE_add_dev + SSE_remaining."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yp - yt
    n_tot = int(err.size)
    b_global = float(np.mean(err)) if n_tot > 0 else 0.0
    sse_total = float(np.sum(err ** 2))
    sse_global = float(n_tot) * (b_global ** 2)
    sse_add_dev = 0.0
    sse_rem = 0.0
    df = pd.DataFrame({"add": list(additives), "err": err})
    for _, grp in df.groupby("add", sort=True):
        ea = grp["err"].to_numpy(dtype=np.float64)
        ba = float(np.mean(ea))
        sse_add_dev += float(ea.size) * ((ba - b_global) ** 2)
        sse_rem += float(np.sum((ea - ba) ** 2))
    sse_bias = sse_global + sse_add_dev
    diff = abs(sse_total - (sse_bias + sse_rem))
    if diff > _DECOMP_TOL * max(1.0, sse_total):
        raise ValueError(
            "3-way decomposition mismatch: total=%.10f vs recon=%.10f"
            % (sse_total, sse_bias + sse_rem)
        )
    denom = sse_total if sse_total > 0.0 else float("nan")
    return {
        "global_mean_bias": b_global,
        "sse_total": sse_total,
        "sse_global_bias": sse_global,
        "sse_additive_deviation": sse_add_dev,
        "sse_bias": sse_bias,
        "sse_remaining": sse_rem,
        "global_bias_fraction": sse_global / denom if math.isfinite(denom) else float("nan"),
        "additive_dev_fraction": sse_add_dev / denom if math.isfinite(denom) else float("nan"),
        "total_bias_fraction": sse_bias / denom if math.isfinite(denom) else float("nan"),
        "remaining_fraction": sse_rem / denom if math.isfinite(denom) else float("nan"),
        "decomposition_diff": sse_total - (sse_bias + sse_rem),
        "diagnostic_only": True,
    }


def _aggregate_decomp_and_folds(
    run_df: pd.DataFrame, base_decomp: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    agg_decomp = []
    for (sp, fld, pm), g in base_decomp.groupby(["split", "fold", "pred_mode"], sort=True):
        for rtype, fn in (("fold_mean", lambda s: float(np.nanmean(s))), ("fold_std", _sample_std)):
            rec: Dict[str, Any] = {
                "row_type": rtype, "split": str(sp), "fold": int(fld),
                "seed": rtype, "pred_mode": pm, "diagnostic_only": True,
                "decomposition_diff": float("nan"),
            }
            for col in (
                "global_mean_bias", "sse_total", "sse_global_bias",
                "sse_additive_deviation", "sse_bias", "sse_remaining",
                "global_bias_fraction", "additive_dev_fraction",
                "total_bias_fraction", "remaining_fraction",
            ):
                rec[col] = fn(g[col].to_numpy(dtype=np.float64))
            agg_decomp.append(rec)
    decomp_df = pd.concat([base_decomp, pd.DataFrame(agg_decomp)], ignore_index=True)

    fold_rows = []
    for (sp, fld, pm), g in run_df.groupby(["split", "fold", "pred_mode"], sort=True):
        fold_rows.append(
            {
                "split": str(sp), "fold": int(fld), "pred_mode": pm,
                "n_seeds": int(len(g)), "n_eval": int(g["n_eval"].iloc[0]),
                "r2_mean": float(np.nanmean(g["r2"])), "r2_std": _sample_std(g["r2"]),
                "mae_mean": float(np.nanmean(g["mae"])), "mae_std": _sample_std(g["mae"]),
                "rmse_mean": float(np.nanmean(g["rmse"])), "rmse_std": _sample_std(g["rmse"]),
                "pearson_mean": float(np.nanmean(g["pearson"])),
                "bias_fraction_mean": float(np.nanmean(g["total_bias_fraction"])),
                "bias_fraction_std": _sample_std(g["total_bias_fraction"]),
                "train_r2_last_mean": float(np.nanmean(g["train_r2_last"].dropna()))
                if g["train_r2_last"].notna().any() else float("nan"),
                "runtime_sec_mean": float(np.nanmean(g["train_runtime_sec"].dropna()))
                if g["train_runtime_sec"].notna().any() else float("nan"),
            }
        )
    fold_df = pd.DataFrame(fold_rows)
    pool_rows = []
    for (sp, pm), g in fold_df.groupby(["split", "pred_mode"], sort=True):
        pool_rows.append(
            {
                "split": str(sp), "pred_mode": pm, "n_folds": int(len(g)),
                "r2_fold_mean": float(np.nanmean(g["r2_mean"])),
                "r2_fold_std": _sample_std(g["r2_mean"]),
                "mae_fold_mean": float(np.nanmean(g["mae_mean"])),
                "rmse_fold_mean": float(np.nanmean(g["rmse_mean"])),
                "bias_fraction_fold_mean": float(np.nanmean(g["bias_fraction_mean"])),
                "bias_fraction_fold_std": _sample_std(g["bias_fraction_mean"]),
            }
        )
    return fold_df, pd.DataFrame(pool_rows), decomp_df


def _compute_run_fold_pool_tables(
    pred_df: pd.DataFrame, summaries: Dict[Tuple[str, int, int], Dict[str, Any]]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    run_rows, add_rows, decomp_rows = [], [], []
    for (sp, fld, sd), grp in pred_df.groupby(["split", "fold", "seed"], sort=True):
        smeta = summaries.get((str(sp), int(fld), int(sd))) or {}
        adds = grp["additive_smiles"].tolist()
        yt = grp["true_yield"].to_numpy(dtype=np.float64)
        for pred_mode, pred_col in PRED_MODES:
            yp = grp[pred_col].to_numpy(dtype=np.float64)
            m = compute_regression_metrics(yt.tolist(), yp.tolist())
            d = compute_three_way_bias_decomposition(yt, yp, adds)
            run_rows.append(
                {
                    "split": str(sp), "fold": int(fld), "seed": int(sd),
                    "pred_mode": pred_mode, "n_eval": int(yt.size),
                    "n_additives": int(grp["additive_smiles"].nunique()),
                    "r2": m["r2"], "mae": m["mae"], "rmse": m["rmse"], "pearson": m["pearson"],
                    "mean_signed_error": d["global_mean_bias"],
                    "sse_total": d["sse_total"],
                    "total_bias_fraction": d["total_bias_fraction"],
                    "train_r2_last": smeta.get("train_r2_last"),
                    "train_runtime_sec": smeta.get("train_runtime_sec"),
                    "peak_gpu_memory_mb": smeta.get("peak_gpu_memory_mb"),
                }
            )
            decomp_rows.append(
                {
                    "row_type": "per_seed", "split": str(sp), "fold": int(fld),
                    "seed": str(sd), "pred_mode": pred_mode, **d,
                }
            )
            for add, agrp in grp.groupby("additive_smiles", sort=True):
                gt = agrp["true_yield"].to_numpy(dtype=np.float64)
                gp = agrp[pred_col].to_numpy(dtype=np.float64)
                ge = gp - gt
                gm = compute_regression_metrics(gt.tolist(), gp.tolist())
                sse_a = float(np.sum(ge ** 2))
                add_rows.append(
                    {
                        "split": str(sp), "fold": int(fld), "seed": int(sd),
                        "pred_mode": pred_mode, "additive_smiles": str(add),
                        "n_rows": int(gt.size),
                        "mean_true_yield": float(np.mean(gt)),
                        "mean_pred_yield": float(np.mean(gp)),
                        "mean_signed_error": float(np.mean(ge)),
                        "mae": gm["mae"], "rmse": gm["rmse"],
                        "r2": gm["r2"], "pearson": gm["pearson"],
                        "error_std": _sample_std(ge),
                        "sse_additive": sse_a,
                        "sse_share": sse_a / d["sse_total"] if d["sse_total"] > 0 else float("nan"),
                    }
                )

    run_df = pd.DataFrame(run_rows)
    add_df = pd.DataFrame(add_rows)
    fold_df, pool_df, decomp_df = _aggregate_decomp_and_folds(run_df, pd.DataFrame(decomp_rows))
    return run_df, fold_df, pool_df, add_df, decomp_df


def _build_train_context_lookup(ref: Dict[str, Any]) -> Dict[str, Any]:
    tr_rsmis = ref["train_reaction_smiles"]
    tr_ys = np.asarray(ref["train_yields"], dtype=np.float64)
    ctx_map: Dict[str, List[float]] = {}
    hal_map: Dict[str, List[float]] = {}
    for rsmi, yv in zip(tr_rsmis, tr_ys):
        ck, _ = parse_bh_context_and_additive(rsmi)
        ck_s = "||".join(ck)
        ctx_map.setdefault(ck_s, []).append(float(yv))
        hal_map.setdefault(ck[0], []).append(float(yv))
    return {
        "global_mean": float(np.mean(tr_ys)),
        "ctx_mean": {k: float(np.mean(v)) for k, v in ctx_map.items()},
        "ctx_median": {k: float(np.median(v)) for k, v in ctx_map.items()},
        "hal_mean": {k: float(np.mean(v)) for k, v in hal_map.items()},
    }


def _compute_additive_blind_baselines(
    pred_df: pd.DataFrame, lookups: Dict[Tuple[str, int], Dict[str, Any]]
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for (sp, fld, sd), grp in pred_df.groupby(["split", "fold", "seed"], sort=True):
        lk = lookups[(str(sp), int(fld))]
        yt = grp["true_yield"].to_numpy(dtype=np.float64)
        ctxs = grp["context_key"].tolist()
        gm = lk["global_mean"]
        bl_preds = {
            "global_train_mean": np.full(yt.size, gm, dtype=np.float64),
            "context_mean": np.asarray([lk["ctx_mean"].get(c, gm) for c in ctxs], dtype=np.float64),
            "context_median": np.asarray([lk["ctx_median"].get(c, gm) for c in ctxs], dtype=np.float64),
        }
        ctx_hits = sum(1 for c in ctxs if c in lk["ctx_mean"])
        for pm, pcol in PRED_MODES:
            yp_m0 = grp[pcol].to_numpy(dtype=np.float64)
            mm = compute_regression_metrics(yt.tolist(), yp_m0.tolist())
            for bname, bp in bl_preds.items():
                bm = compute_regression_metrics(yt.tolist(), bp.tolist())
                rows.append(
                    {
                        "row_type": "per_seed", "split": str(sp), "fold": int(fld),
                        "seed": str(sd), "pred_mode": pm, "baseline_name": bname,
                        "context_hit_rate": float(ctx_hits / max(1, yt.size)),
                        "m0_r2": mm["r2"], "baseline_r2": bm["r2"],
                        "delta_r2_m0_minus_baseline": (
                            mm["r2"] - bm["r2"]
                            if mm["r2"] is not None and bm["r2"] is not None else float("nan")
                        ),
                        "m0_mae": mm["mae"], "baseline_mae": bm["mae"],
                        "m0_rmse": mm["rmse"], "baseline_rmse": bm["rmse"],
                        "delta_rmse_m0_minus_baseline": mm["rmse"] - bm["rmse"],
                    }
                )
    base_df = pd.DataFrame(rows)
    agg = []
    for (sp, fld, pm, bname), g in base_df.groupby(
        ["split", "fold", "pred_mode", "baseline_name"], sort=True
    ):
        agg.append(
            {
                "row_type": "fold_mean", "split": str(sp), "fold": int(fld),
                "seed": "mean", "pred_mode": pm, "baseline_name": bname,
                "context_hit_rate": float(g["context_hit_rate"].mean()),
                "m0_r2": float(np.nanmean(g["m0_r2"])),
                "baseline_r2": float(np.nanmean(g["baseline_r2"])),
                "delta_r2_m0_minus_baseline": float(np.nanmean(g["delta_r2_m0_minus_baseline"])),
                "m0_mae": float(np.nanmean(g["m0_mae"])),
                "baseline_mae": float(np.nanmean(g["baseline_mae"])),
                "m0_rmse": float(np.nanmean(g["m0_rmse"])),
                "baseline_rmse": float(np.nanmean(g["baseline_rmse"])),
                "delta_rmse_m0_minus_baseline": float(np.nanmean(g["delta_rmse_m0_minus_baseline"])),
            }
        )
    return pd.concat([base_df, pd.DataFrame(agg)], ignore_index=True)


def _compute_additive_summary_and_extrapolation(
    add_df: pd.DataFrame, refs: Dict[Tuple[str, int], Dict[str, Any]]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sum_rows, extrap_rows = [], []
    for (sp, fld, pm, add), g in add_df.groupby(
        ["split", "fold", "pred_mode", "additive_smiles"], sort=True
    ):
        biases = g["mean_signed_error"].to_numpy(dtype=np.float64)
        b_frac, b_same = _sign_consistency(biases)
        t_true = float(g["mean_true_yield"].mean())
        t_pred = float(g["mean_pred_yield"].mean())
        b_mean = float(np.mean(biases))
        sum_rows.append(
            {
                "split": str(sp), "fold": int(fld), "pred_mode": pm,
                "additive_smiles": str(add), "n_rows": int(g["n_rows"].iloc[0]),
                "n_seeds": int(len(g)), "mean_true_yield": t_true,
                "mean_pred_yield": t_pred, "mean_signed_error": b_mean,
                "abs_mean_signed_error": abs(b_mean),
                "bias_std_across_seeds": _sample_std(biases),
                "sign_consistency_fraction": b_frac, "all_same_sign": bool(b_same),
                "mean_mae": float(g["mae"].mean()), "mean_rmse": float(g["rmse"].mean()),
                "mean_sse_share": float(g["sse_share"].mean()),
            }
        )
        tstats = refs[(str(sp), int(fld))]["train_yield_stats"]
        tmin = float(tstats["add_mean_min"])
        tmax = float(tstats["add_mean_max"])
        dist_below = max(0.0, tmin - t_true)
        dist_above = max(0.0, t_true - tmax)
        extrap_rows.append(
            {
                "split": str(sp), "fold": int(fld), "pred_mode": pm,
                "additive_smiles": str(add), "n_rows": int(g["n_rows"].iloc[0]),
                "mean_true_yield": t_true, "mean_pred_yield": t_pred,
                "mean_signed_error": b_mean, "abs_mean_signed_error": abs(b_mean),
                "mean_rmse": float(g["rmse"].mean()),
                "train_add_mean_min": tmin, "train_add_mean_max": tmax,
                "train_add_mean_median": float(tstats["add_mean_median"]),
                "train_overall_mean": float(tstats["overall_mean"]),
                "dist_below_train_range": dist_below,
                "dist_above_train_range": dist_above,
                "distance_outside_train_range": max(dist_below, dist_above),
                "is_below_train_range": bool(t_true < tmin),
                "is_above_train_range": bool(t_true > tmax),
                "is_out_of_support": bool(t_true < tmin or t_true > tmax),
            }
        )
    extrap_df = pd.DataFrame(extrap_rows)
    # Add per-fold compression ratio (pred additive range / true additive range)
    ratios: Dict[Tuple[str, int, str], float] = {}
    for (sp, fld, pm), g in extrap_df.groupby(["split", "fold", "pred_mode"], sort=True):
        tr = float(g["mean_true_yield"].max() - g["mean_true_yield"].min())
        pr = float(g["mean_pred_yield"].max() - g["mean_pred_yield"].min())
        ratios[(str(sp), int(fld), str(pm))] = (pr / tr) if tr > 0.0 else float("nan")
    extrap_df["fold_pred_compression_ratio"] = [
        ratios[(str(r.split), int(r.fold), str(r.pred_mode))] for r in extrap_df.itertuples()
    ]
    return pd.DataFrame(sum_rows), extrap_df


def _build_ensemble_predictions_by_fold(pred_df: pd.DataFrame) -> pd.DataFrame:
    return (
        pred_df.groupby(["split", "fold", "reaction_id"], as_index=False)
        .agg(
            reaction_smiles=("reaction_smiles", "first"),
            additive_smiles=("additive_smiles", "first"),
            aryl_halide_smiles=("aryl_halide_smiles", "first"),
            halide_family=("halide_family", "first"),
            ligand_smiles=("ligand_smiles", "first"),
            base_smiles=("base_smiles", "first"),
            context_key=("context_key", "first"),
            true_yield=("true_yield", "first"),
            predicted_yield=("predicted_yield", "mean"),
            predicted_yield_det=("predicted_yield_det", "mean"),
        )
        .sort_values(["split", "fold", "reaction_id"])
        .reset_index(drop=True)
    )


def _compute_ensemble_and_matched_pairs(
    pred_df: pd.DataFrame, ens_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ens_rows, pair_rows = [], []
    for (sp, fld), fgrp in pred_df.groupby(["split", "fold"], sort=True):
        esub = ens_df[(ens_df["split"] == sp) & (ens_df["fold"] == fld)]
        for pm, pcol in PRED_MODES:
            seed_r2s = []
            for sd, sgrp in fgrp.groupby("seed", sort=True):
                yt = sgrp["true_yield"].to_numpy(dtype=np.float64)
                yp = sgrp[pcol].to_numpy(dtype=np.float64)
                m = compute_regression_metrics(yt.tolist(), yp.tolist())
                d = compute_three_way_bias_decomposition(yt, yp, sgrp["additive_smiles"].tolist())
                seed_r2s.append(m["r2"])
                ens_rows.append(
                    {
                        "split": str(sp), "fold": int(fld), "pred_mode": pm,
                        "row_type": "individual_seed", "seed": str(sd),
                        "r2": m["r2"], "mae": m["mae"], "rmse": m["rmse"],
                        "pearson": m["pearson"], "sse_total": d["sse_total"],
                        "sse_bias": d["sse_bias"], "sse_remaining": d["sse_remaining"],
                        "bias_fraction": d["total_bias_fraction"],
                        "delta_r2_vs_mean_seed": float("nan"),
                    }
                )
                pm_m = compute_matched_pair_metrics(
                    sgrp["reaction_id"].tolist(), sgrp["reaction_smiles"].tolist(),
                    yt.tolist(), yp.tolist(),
                )
                amp = (
                    pm_m["pred_mean_abs_diff"] / pm_m["actual_mean_abs_diff"]
                    if pm_m["actual_mean_abs_diff"] and pm_m["actual_mean_abs_diff"] > 0
                    else float("nan")
                )
                pair_rows.append(
                    {
                        "split": str(sp), "fold": int(fld), "pred_mode": pm,
                        "row_type": "individual_seed", "seed": str(sd),
                        "amplitude_ratio": amp, **pm_m,
                    }
                )

            yt_e = esub["true_yield"].to_numpy(dtype=np.float64)
            yp_e = esub[pcol].to_numpy(dtype=np.float64)
            em = compute_regression_metrics(yt_e.tolist(), yp_e.tolist())
            ed = compute_three_way_bias_decomposition(yt_e, yp_e, esub["additive_smiles"].tolist())
            mean_sr2 = float(np.nanmean([np.nan if v is None else v for v in seed_r2s]))
            ens_rows.append(
                {
                    "split": str(sp), "fold": int(fld), "pred_mode": pm,
                    "row_type": "ensemble_equal_weight",
                    "seed": "ensemble_%d" % len(seed_r2s),
                    "r2": em["r2"], "mae": em["mae"], "rmse": em["rmse"],
                    "pearson": em["pearson"], "sse_total": ed["sse_total"],
                    "sse_bias": ed["sse_bias"], "sse_remaining": ed["sse_remaining"],
                    "bias_fraction": ed["total_bias_fraction"],
                    "delta_r2_vs_mean_seed": (
                        float(em["r2"] - mean_sr2)
                        if em["r2"] is not None and math.isfinite(mean_sr2) else float("nan")
                    ),
                }
            )
            pm_e = compute_matched_pair_metrics(
                esub["reaction_id"].tolist(), esub["reaction_smiles"].tolist(),
                yt_e.tolist(), yp_e.tolist(),
            )
            amp_e = (
                pm_e["pred_mean_abs_diff"] / pm_e["actual_mean_abs_diff"]
                if pm_e["actual_mean_abs_diff"] and pm_e["actual_mean_abs_diff"] > 0
                else float("nan")
            )
            pair_rows.append(
                {
                    "split": str(sp), "fold": int(fld), "pred_mode": pm,
                    "row_type": "ensemble_equal_weight",
                    "seed": "ensemble_%d" % len(seed_r2s),
                    "amplitude_ratio": amp_e, **pm_e,
                }
            )
    return pd.DataFrame(ens_rows), pd.DataFrame(pair_rows)


def _build_interaction_frame(
    ens_df: pd.DataFrame, specs: Sequence[Tuple[str, str]]
) -> pd.DataFrame:
    out: List[Dict[str, Any]] = []
    for (sp, fld), fgrp in ens_df.groupby(["split", "fold"], sort=True):
        for pcol, itype in specs:
            for pm, pred_col in PRED_MODES:
                yt = fgrp["true_yield"].to_numpy(dtype=np.float64)
                yp = fgrp[pred_col].to_numpy(dtype=np.float64)
                err = yp - yt
                anova = compute_unbalanced_two_way_decomposition(
                    err, fgrp["additive_smiles"].tolist(), fgrp[pcol].tolist()
                )
                yhat = anova.pop("yhat_additive")
                out.append(
                    {
                        "row_type": "decomposition", "split": str(sp), "fold": int(fld),
                        "interaction_type": itype, "pred_mode": pm, "seed": "ensemble_mean",
                        "additive_smiles": "__ALL__", "partner_value": "__ALL__",
                        "n_rows": int(err.size), "mean_signed_error": anova["grand_mean"],
                        **{k: v for k, v in anova.items() if k != "grand_mean"},
                    }
                )
                work = pd.DataFrame(
                    {"add": fgrp["additive_smiles"].tolist(), "pv": fgrp[pcol].tolist(), "err": err, "yhat": yhat}
                )
                for (add, pv), cgrp in work.groupby(["add", "pv"], sort=True):
                    ge = cgrp["err"].to_numpy(dtype=np.float64)
                    out.append(
                        {
                            "row_type": "cell", "split": str(sp), "fold": int(fld),
                            "interaction_type": itype, "pred_mode": pm, "seed": "ensemble_mean",
                            "additive_smiles": str(add), "partner_value": str(pv),
                            "n_rows": int(ge.size), "mean_signed_error": float(np.mean(ge)),
                            "mae": float(np.mean(np.abs(ge))),
                            "rmse": float(np.sqrt(np.mean(ge ** 2))),
                            "interaction_residual_mean": float(np.mean(ge - cgrp["yhat"])),
                        }
                    )
    return pd.DataFrame(out)


def _compute_interactions_and_amplification(
    ens_df: pd.DataFrame, lookups: Dict[Tuple[str, int], Dict[str, Any]]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    hal_df = _build_interaction_frame(ens_df, [
        ("aryl_halide_smiles", "additive_x_aryl_halide"),
        ("halide_family", "additive_x_halide_family"),
    ])
    lig_df = _build_interaction_frame(ens_df, [("ligand_smiles", "additive_x_ligand")])
    base_df = _build_interaction_frame(ens_df, [("base_smiles", "additive_x_base")])

    amp_rows = []
    cells = hal_df[
        (hal_df["interaction_type"] == "additive_x_aryl_halide") & (hal_df["row_type"] == "cell")
    ]
    for r in cells.itertuples():
        hm = lookups[(str(r.split), int(r.fold))]["hal_mean"]
        amp_rows.append(
            {
                "split": str(r.split), "fold": int(r.fold), "pred_mode": str(r.pred_mode),
                "additive_smiles": str(r.additive_smiles), "aryl_halide_smiles": str(r.partner_value),
                "train_halide_mean_yield": hm.get(str(r.partner_value), float("nan")),
                "cell_mean_signed_error": float(r.mean_signed_error),
                "n_rows": int(r.n_rows),
            }
        )
    return hal_df, lig_df, base_df, pd.DataFrame(amp_rows)


def extract_local_isoxazole_features(smiles: str) -> Dict[str, Any]:
    """Extract label-free, AAM-free local steric/electronic proxies for an additive."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return {"parse_ok": False}
    ri = mol.GetRingInfo()
    isox_n_deg = float("nan")
    isox_o_deg = float("nan")
    adj_subst = 0
    for ring in ri.AtomRings():
        if len(ring) != 5:
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        syms = [a.GetSymbol() for a in atoms]
        if syms.count("N") == 1 and syms.count("O") == 1:
            n_atom = next(a for a in atoms if a.GetSymbol() == "N")
            o_atom = next(a for a in atoms if a.GetSymbol() == "O")
            isox_n_deg = float(n_atom.GetDegree())
            isox_o_deg = float(o_atom.GetDegree())
            ring_set = set(ring)
            for a in atoms:
                if a.GetSymbol() == "C":
                    if any(nb.GetIdx() not in ring_set for nb in a.GetNeighbors()):
                        adj_subst += 1
            break

    ester_pat = Chem.MolFromSmarts("[#6]C(=O)O[#6]")
    fused_pat = Chem.MolFromSmarts("c1ccc2nocc2c1")
    fused_alt = Chem.MolFromSmarts("c1ccc2oncc2c1")
    phenyl_pat = Chem.MolFromSmarts("c1ccccc1")
    return {
        "has_ester_group": int(ester_pat is not None and mol.HasSubstructMatch(ester_pat)),
        "is_fused_benzisoxazole": int(
            (fused_pat is not None and mol.HasSubstructMatch(fused_pat))
            or (fused_alt is not None and mol.HasSubstructMatch(fused_alt))
        ),
        "has_phenyl_ring": int(phenyl_pat is not None and mol.HasSubstructMatch(phenyl_pat)),
        "has_fluorine": int(any(a.GetSymbol() == "F" for a in mol.GetAtoms())),
        "isox_n_degree": isox_n_deg,
        "isox_o_degree": isox_o_deg,
        "isox_n_substituted_carbons": int(adj_subst),
        "num_rings_rdkit": int(rdMolDescriptors.CalcNumRings(mol)),
    }


def _build_similarity_row(
    sp: str,
    fld: int,
    r,
    gen,
    tr_names: Sequence[str],
    tr_bit: Sequence[Any],
    tr_cnt: Sequence[np.ndarray],
    tr_means: Dict[str, Any],
) -> Dict[str, Any]:
    smi = str(r.additive_smiles)
    mol = Chem.MolFromSmiles(smi)
    rec: Dict[str, Any] = {
        "split": str(sp), "fold": int(fld), "additive_smiles": smi,
        "mean_true_yield": float(r.mean_true_yield),
        "mean_signed_error": float(r.mean_signed_error),
        "abs_mean_signed_error": float(r.abs_mean_signed_error),
        "mean_rmse": float(r.mean_rmse),
    }
    if mol is None or not tr_bit:
        rec["parse_ok"] = False
        return rec
    bf = gen.GetFingerprint(mol)
    cf = np.asarray(gen.GetCountFingerprintAsNumPy(mol), dtype=np.float64)
    bsims = [float(DataStructs.TanimotoSimilarity(bf, tf)) for tf in tr_bit]
    csims = [_count_tanimoto(cf, tf) for tf in tr_cnt]
    best_i = int(np.argmax(bsims))
    nn_smi = tr_names[best_i]
    nn_y = float(tr_means.get(nn_smi, {}).get("mean", float("nan")))
    pvals, pvalid, _ = _compute_physchem_raw(mol)
    evals, evalid, _, _, _, _ = _compute_electronic_raw(mol)
    rec.update(
        {
            "parse_ok": True,
            "nearest_train_additive": nn_smi,
            "nearest_train_add_mean_yield": nn_y,
            "true_minus_nn_yield": float(r.mean_true_yield) - nn_y,
            "max_tanimoto_bit": float(bsims[best_i]),
            "mean_top3_tanimoto_bit": float(np.mean(sorted(bsims, reverse=True)[:3])),
            "max_tanimoto_count": float(np.max(csims)),
        }
    )
    for name, val, ok in zip(PHYSCHEM_DESCRIPTOR_NAMES, pvals, pvalid):
        rec[name] = float(val) if bool(ok) else float("nan")
    for name, val, ok in zip(ELECTRONIC_DESCRIPTOR_NAMES, evals, evalid):
        rec[name] = float(val) if bool(ok) else float("nan")
    o_m = rec.get("gasteiger_o_mean", float("nan"))
    n_m = rec.get("gasteiger_n_mean", float("nan"))
    rec["ring_heteroatom_charge_diff"] = (
        abs(o_m - n_m) if math.isfinite(o_m) and math.isfinite(n_m) else float("nan")
    )
    rec.update(extract_local_isoxazole_features(smi))
    return rec


def _compute_similarity_and_local_table(
    add_sum_df: pd.DataFrame, refs: Dict[Tuple[str, int], Dict[str, Any]]
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=DEFAULT_MORGAN_RADIUS,
        fpSize=DEFAULT_MORGAN_DIM,
        includeChirality=DEFAULT_MORGAN_CHIRALITY,
    )
    sub = add_sum_df[add_sum_df["pred_mode"] == "mc_clipped"]
    rows: List[Dict[str, Any]] = []
    for (sp, fld), fgrp in sub.groupby(["split", "fold"], sort=True):
        ref = refs[(str(sp), int(fld))]
        tr_adds = sorted({canonicalize_smiles(s) or s for s in ref["train_unique_additives"]})
        tr_means = ref["train_yield_stats"]["per_additive"]
        tr_bit, tr_cnt, tr_names = [], [], []
        for ts in tr_adds:
            tm = Chem.MolFromSmiles(ts)
            if tm is None:
                continue
            tr_names.append(ts)
            tr_bit.append(gen.GetFingerprint(tm))
            tr_cnt.append(np.asarray(gen.GetCountFingerprintAsNumPy(tm), dtype=np.float64))
        for r in fgrp.itertuples():
            rows.append(
                _build_similarity_row(str(sp), int(fld), r, gen, tr_names, tr_bit, tr_cnt, tr_means)
            )

    sim_df = pd.DataFrame(rows)
    corrs: Dict[str, Any] = {
        "n_pool_additive_rows": int(len(sim_df)),
        "caveat": "12 additives are shared across test3 and test4; rows are NOT independent.",
        "associations": {},
    }
    for feat in (
        "max_tanimoto_bit", "mean_top3_tanimoto_bit", "max_tanimoto_count",
        "mol_wt", "tpsa", "logp", "gasteiger_max_abs", "ring_heteroatom_charge_diff",
        "isox_n_substituted_carbons", "true_minus_nn_yield",
    ):
        if feat in sim_df.columns and "mean_rmse" in sim_df.columns:
            corrs["associations"][feat] = {
                "vs_rmse": _safe_corr(sim_df[feat], sim_df["mean_rmse"]),
                "vs_abs_bias": _safe_corr(sim_df[feat], sim_df["abs_mean_signed_error"]),
            }
    return sim_df, corrs


def _compute_cross_pool_overlap(
    add_sum_df: pd.DataFrame, ens_df: pd.DataFrame
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    t3 = add_sum_df[add_sum_df["split"] == "test3"]
    t4 = add_sum_df[add_sum_df["split"] == "test4"]
    rows: List[Dict[str, Any]] = []
    for pm, pcol in PRED_MODES:
        a3 = t3[t3["pred_mode"] == pm].set_index("additive_smiles")
        a4 = t4[t4["pred_mode"] == pm].set_index("additive_smiles")
        shared = sorted(set(a3.index) & set(a4.index))
        for smi in shared:
            e3 = ens_df[(ens_df["split"] == "test3") & (ens_df["additive_smiles"] == smi)]
            e4 = ens_df[(ens_df["split"] == "test4") & (ens_df["additive_smiles"] == smi)]
            m = e3[["reaction_smiles", "true_yield", pcol]].merge(
                e4[["reaction_smiles", pcol]], on="reaction_smiles", suffixes=("_t3", "_t4")
            )
            rxn_r = float("nan")
            if len(m) >= 3:
                err3 = m[pcol + "_t3"] - m["true_yield"]
                err4 = m[pcol + "_t4"] - m["true_yield"]
                if not np.isclose(np.std(err3), 0.0) and not np.isclose(np.std(err4), 0.0):
                    rxn_r = float(pearsonr(err3, err4)[0])
            b3 = float(a3.loc[smi, "mean_signed_error"])
            b4 = float(a4.loc[smi, "mean_signed_error"])
            rows.append(
                {
                    "pred_mode": pm, "additive_smiles": str(smi),
                    "test3_fold": int(a3.loc[smi, "fold"]), "test4_fold": int(a4.loc[smi, "fold"]),
                    "mean_true_yield": float(a3.loc[smi, "mean_true_yield"]),
                    "test3_bias": b3, "test4_bias": b4,
                    "bias_diff_t3_minus_t4": b3 - b4,
                    "same_bias_sign": bool((b3 > 0 and b4 > 0) or (b3 < 0 and b4 < 0)),
                    "test3_rmse": float(a3.loc[smi, "mean_rmse"]),
                    "test4_rmse": float(a4.loc[smi, "mean_rmse"]),
                    "n_shared_reactions": int(len(m)),
                    "shared_rxn_error_pearson": rxn_r,
                }
            )
    cdf = pd.DataFrame(rows)
    sub_mc = cdf[cdf["pred_mode"] == "mc_clipped"] if not cdf.empty else cdf
    stats: Dict[str, Any] = {"n_shared_additives": int(len(sub_mc))}
    if len(sub_mc) >= 3:
        stats["same_bias_sign_frac"] = float(sub_mc["same_bias_sign"].mean())
        stats["bias_pearson_r"] = float(pearsonr(sub_mc["test3_bias"], sub_mc["test4_bias"])[0])
        stats["bias_spearman_r"] = float(spearmanr(sub_mc["test3_bias"], sub_mc["test4_bias"])[0])
        stats["mean_shared_rxn_error_pearson"] = float(np.nanmean(sub_mc["shared_rxn_error_pearson"]))
    return cdf, stats


def _compute_seed_stability(pred_df: pd.DataFrame, add_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for (sp, fld, pm, add), g in add_df.groupby(
        ["split", "fold", "pred_mode", "additive_smiles"], sort=True
    ):
        err_col = "signed_error" if pm == "mc_clipped" else "signed_error_det"
        pcol = "predicted_yield" if pm == "mc_clipped" else "predicted_yield_det"
        p_sub = pred_df[
            (pred_df["split"] == sp) & (pred_df["fold"] == fld) & (pred_df["additive_smiles"] == add)
        ]
        rxn_sds = p_sub.groupby("reaction_id")[pcol].std(ddof=1).dropna()
        biases = g["mean_signed_error"].to_numpy(dtype=np.float64)
        b_frac, b_same = _sign_consistency(biases)
        rows.append(
            {
                "split": str(sp), "fold": int(fld), "pred_mode": pm,
                "additive_smiles": str(add), "n_seeds": int(len(g)),
                "mean_signed_error": float(np.mean(biases)),
                "bias_std_across_seeds": _sample_std(biases),
                "bias_sign_consistency": b_frac, "all_same_sign": bool(b_same),
                "mean_rxn_pred_std": float(rxn_sds.mean()) if not rxn_sds.empty else float("nan"),
                "mean_err_sample_std": float(p_sub[err_col].std(ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def _evaluate_hypotheses(
    fold_df: pd.DataFrame,
    decomp_df: pd.DataFrame,
    blind_df: pd.DataFrame,
    extrap_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    hal_df: pd.DataFrame,
    lig_df: pd.DataFrame,
    base_df: pd.DataFrame,
    sim_corrs: Dict[str, Any],
    cross_stats: Dict[str, Any],
    ens_df: pd.DataFrame,
) -> pd.DataFrame:
    def _mean_col(df: pd.DataFrame, col: str, cond) -> float:
        s = df[cond][col]
        return float(s.mean()) if not s.empty else float("nan")

    d_mc = decomp_df[(decomp_df["pred_mode"] == "mc_clipped") & (decomp_df["row_type"] == "fold_mean")]
    bf_mean = _mean_col(d_mc, "total_bias_fraction", d_mc.index == d_mc.index)
    gb_mean = _mean_col(d_mc, "global_bias_fraction", d_mc.index == d_mc.index)
    ad_mean = _mean_col(d_mc, "additive_dev_fraction", d_mc.index == d_mc.index)

    def _mean_eta(df: pd.DataFrame, itype: str) -> float:
        cond = (
            (df["row_type"] == "decomposition")
            & (df["pred_mode"] == "mc_clipped")
            & (df["interaction_type"] == itype)
        )
        return _mean_col(df, "eta2_interaction", cond)

    eta_h = _mean_eta(hal_df, "additive_x_aryl_halide")
    eta_l = _mean_eta(lig_df, "additive_x_ligand")
    eta_b = _mean_eta(base_df, "additive_x_base")

    ex_mc = extrap_df[extrap_df["pred_mode"] == "mc_clipped"]
    ex_corr = _safe_corr(ex_mc["distance_outside_train_range"], ex_mc["abs_mean_signed_error"])
    comp_mean = _mean_col(ex_mc, "fold_pred_compression_ratio", ex_mc.index == ex_mc.index)

    bl_mc = blind_df[
        (blind_df["pred_mode"] == "mc_clipped")
        & (blind_df["baseline_name"] == "context_mean")
        & (blind_df["row_type"] == "fold_mean")
    ]
    n_beat_ctx = int((bl_mc["delta_r2_m0_minus_baseline"] > 0.0).sum()) if not bl_mc.empty else 0

    en_mc = ens_df[(ens_df["pred_mode"] == "mc_clipped") & (ens_df["row_type"] == "ensemble_equal_weight")]
    ens_gain = _mean_col(en_mc, "delta_r2_vs_mean_seed", en_mc.index == en_mc.index)
    sd_mean = float(fold_df[fold_df["pred_mode"] == "mc_clipped"]["r2_std"].mean())

    pm_mc = pair_df[(pair_df["pred_mode"] == "mc_clipped") & (pair_df["row_type"] == "ensemble_equal_weight")]
    amp_mean = _mean_col(pm_mc, "amplitude_ratio", pm_mc.index == pm_mc.index)
    tan_rho = sim_corrs.get("associations", {}).get("max_tanimoto_bit", {}).get("vs_rmse", {}).get("spearman_r")
    cp_r = cross_stats.get("bias_pearson_r")
    cp_txt = "n/a" if cp_r is None else "%.3f" % cp_r
    tan_txt = "n/a" if tan_rho is None else "%.3f" % tan_rho
    ex_txt = "n/a" if ex_corr["spearman_r"] is None else "%.3f" % ex_corr["spearman_r"]
    h3_verdict = "SUPPORTED" if (tan_rho is not None and tan_rho <= -0.5) else "WEAK_OR_INCONCLUSIVE"
    h5_verdict = "SUPPORTED" if (math.isfinite(comp_mean) and comp_mean < 0.65) else "PARTIAL"

    rows = [
        {
            "hypothesis_id": "H1_systematic_additive_bias",
            "verdict": "SUPPORTED" if bf_mean >= 0.35 else "PARTIAL",
            "key_metric": "total_bias_frac=%.3f (global=%.3f, add_dev=%.3f)" % (bf_mean, gb_mean, ad_mean),
            "supporting_evidence": "Cross-fold bias share accounts for %.1f%% of SSE; cross-pool bias r=%s"
            % (bf_mean * 100.0, cp_txt),
            "conflicting_evidence": "Remaining within-additive SSE is %.1f%%" % ((1.0 - bf_mean) * 100.0),
        },
        {
            "hypothesis_id": "H2_additive_halide_interaction",
            "verdict": "SUPPORTED" if eta_h > 2.0 * max(eta_l, eta_b, 1e-6) else "PARTIAL",
            "key_metric": "eta2_halide=%.3f vs lig=%.3f, base=%.3f" % (eta_h, eta_l, eta_b),
            "supporting_evidence": "Aryl-halide interaction dominates ligand/base interaction variance",
            "conflicting_evidence": "Within-cell residual still substantial",
        },
        {
            "hypothesis_id": "H3_structural_dissimilarity",
            "verdict": h3_verdict,
            "key_metric": "max_tan_bit_spearman=%s" % tan_txt,
            "supporting_evidence": "Exploratory association across %d pool-additive rows" % len(ex_mc),
            "conflicting_evidence": "12 shared additives limit independent degrees of freedom",
        },
        {
            "hypothesis_id": "H4_training_instability",
            "verdict": "MINOR_SECONDARY" if ens_gain < 0.03 else "MAJOR",
            "key_metric": "mean_seed_sd=%.4f, ens_gain=%.4f" % (sd_mean, ens_gain),
            "supporting_evidence": "Repeated seeds vary across CUDA atomic nondeterminism",
            "conflicting_evidence": "Equal-weight 3-seed ensemble improves R² by only %.4f" % ens_gain,
        },
        {
            "hypothesis_id": "H5_extrapolation_compression",
            "verdict": h5_verdict,
            "key_metric": "compression=%.3f, dist_vs_|bias|_rho=%s" % (comp_mean, ex_txt),
            "supporting_evidence": "Pred additive means compress to %.1f%% of true spread; |Δy| ratio=%.3f"
            % (comp_mean * 100.0, amp_mean),
            "conflicting_evidence": "M0 beats context-mean baseline on %d/%d folds" % (n_beat_ctx, len(bl_mc)),
        },
    ]
    return pd.DataFrame(rows)


def _rank_directions(
    decomp_df: pd.DataFrame,
    hal_df: pd.DataFrame,
    lig_df: pd.DataFrame,
    base_df: pd.DataFrame,
    extrap_df: pd.DataFrame,
    cross_stats: Dict[str, Any],
    fold_df: pd.DataFrame,
) -> pd.DataFrame:
    d_mc = decomp_df[(decomp_df["pred_mode"] == "mc_clipped") & (decomp_df["row_type"] == "fold_mean")]
    bf = float(d_mc["total_bias_fraction"].mean()) if not d_mc.empty else 0.0
    h_eta = float(
        hal_df[
            (hal_df["row_type"] == "decomposition")
            & (hal_df["pred_mode"] == "mc_clipped")
            & (hal_df["interaction_type"] == "additive_x_aryl_halide")
        ]["eta2_interaction"].mean()
    ) if not hal_df.empty else 0.0
    lig_s = (
        lig_df[(lig_df["row_type"] == "decomposition") & (lig_df["pred_mode"] == "mc_clipped")]["eta2_interaction"]
        if not lig_df.empty else pd.Series(dtype=float)
    )
    bas_s = (
        base_df[(base_df["row_type"] == "decomposition") & (base_df["pred_mode"] == "mc_clipped")]["eta2_interaction"]
        if not base_df.empty else pd.Series(dtype=float)
    )
    lb_eta = max(
        float(lig_s.mean()) if not lig_s.empty else 0.0,
        float(bas_s.mean()) if not bas_s.empty else 0.0,
    )
    cp_r = float(cross_stats.get("bias_pearson_r") or 0.0)
    sd_mean = float(fold_df[fold_df["pred_mode"] == "mc_clipped"]["r2_std"].mean()) if not fold_df.empty else 0.0
    ex_s = extrap_df[extrap_df["pred_mode"] == "mc_clipped"]["fold_pred_compression_ratio"]
    comp = float(ex_s.mean()) if not ex_s.empty else 1.0

    # Transparent rule-based diagnostic scoring (1-5 scale per axis)
    r09_fit = 5 if (bf >= 0.4 and h_eta >= 0.12 and comp < 0.7) else (4 if h_eta >= 0.08 else 3)
    r10_fit = 5 if (cp_r >= 0.75 and bf >= 0.4) else (4 if cp_r >= 0.5 else 3)
    r11_fit = 4 if lb_eta >= 0.06 else 2
    r12_fit = 4 if (cp_r >= 0.7 and comp < 0.65) else 3
    r13_fit = 3 if sd_mean >= 0.05 else 2

    specs = [
        (
            "R09", "Decomposed reactivity × additive modulation", r09_fit, 4, 4, 4, 5,
            "Medium", "Medium", "y = base(non-add) * tol(add, halide)",
        ),
        (
            "R10", "Local electronic/steric representation", r10_fit, 5, 4, 3, 4,
            "Medium", "Low-Med", "Substituent/ring-N steric & local electronic proxies",
        ),
        (
            "R11", "Condition-aware interaction architecture", r11_fit, 3, 3, 2, 3,
            "High", "High", "Already partially tested in role_aware1; weak lig/base eta2",
        ),
        (
            "R12", "External chemical representation pretraining", r12_fit, 4, 4, 3, 4,
            "High", "Medium", "USPTO/self-supervised pretraining; audit additive overlap",
        ),
        (
            "R13", "Training-distribution robustness & uncertainty", r13_fit, 2, 2, 4, 5,
            "Low", "Low", "Helpful for calibration/variance; does not fix bias alone",
        ),
    ]
    rows = []
    for did, name, fit, sci, gen, comp_s, sync, cplx, risk, note in specs:
        total = fit + sci + gen + comp_s + sync
        rows.append(
            {
                "direction_id": did, "name": name, "total_score": total,
                "evidence_fit": fit, "scientific_value": sci, "generalization_potential": gen,
                "feasibility": comp_s, "syncat_compatibility": sync,
                "complexity": cplx, "risk": risk, "rationale": note,
            }
        )
    rdf = pd.DataFrame(rows).sort_values(["total_score", "evidence_fit"], ascending=False).reset_index(drop=True)
    rdf.insert(0, "rank", np.arange(1, len(rdf) + 1))
    return rdf


def analyze_r02_extended(
    runs_root: str,
    ref_dir: str,
    out_dir: str,
    manifest_path: Optional[str] = None,
    strict_expected: int = 0,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Run all 15 R02-Extended analyses, export CSV/JSON/PNG/PDF/MD/AI-handoff."""
    os.makedirs(out_dir, exist_ok=True)
    refs = _load_fold_references(ref_dir)
    pred_df, summaries = load_all_extended_predictions(runs_root)
    if strict_expected > 0 and len(summaries) != int(strict_expected):
        raise RuntimeError(
            "Expected %d runs for strict analysis, found %d" % (strict_expected, len(summaries))
        )

    lookups = {k: _build_train_context_lookup(v) for k, v in refs.items()}
    run_df, fold_df, pool_df, add_df, decomp_df = _compute_run_fold_pool_tables(pred_df, summaries)
    blind_df = _compute_additive_blind_baselines(pred_df, lookups)
    add_sum_df, extrap_df = _compute_additive_summary_and_extrapolation(add_df, refs)
    ens_preds_df = _build_ensemble_predictions_by_fold(pred_df)
    ens_df, pair_df = _compute_ensemble_and_matched_pairs(pred_df, ens_preds_df)
    hal_df, lig_df, base_df, amp_df = _compute_interactions_and_amplification(ens_preds_df, lookups)
    sim_df, sim_corrs = _compute_similarity_and_local_table(add_sum_df, refs)
    cross_df, cross_stats = _compute_cross_pool_overlap(add_sum_df, ens_preds_df)
    stab_df = _compute_seed_stability(pred_df, add_df)
    hyp_df = _evaluate_hypotheses(
        fold_df, decomp_df, blind_df, extrap_df, pair_df, hal_df, lig_df, base_df,
        sim_corrs, cross_stats, ens_df,
    )
    rank_df = _rank_directions(decomp_df, hal_df, lig_df, base_df, extrap_df, cross_stats, fold_df)

    tables: Dict[str, pd.DataFrame] = {
        "predictions_per_reaction": pred_df,
        "ensemble_predictions": ens_preds_df,
        "metrics_per_run": run_df,
        "metrics_per_fold": fold_df,
        "metrics_per_pool": pool_df,
        "metrics_per_additive": add_df,
        "metrics_per_additive_summary": add_sum_df,
        "bias_decomposition": decomp_df,
        "additive_blind_comparison": blind_df,
        "extrapolation_analysis": extrap_df,
        "matched_pair_metrics": pair_df,
        "additive_halide_interactions": hal_df,
        "additive_ligand_interactions": lig_df,
        "additive_base_interactions": base_df,
        "halide_amplification": amp_df,
        "molecular_similarity": sim_df,
        "cross_pool_overlap": cross_df,
        "seed_stability": stab_df,
        "ensemble_comparison": ens_df,
        "hypothesis_evaluation": hyp_df,
        "direction_ranking": rank_df,
    }
    for name, df in tables.items():
        if name == "ensemble_predictions":
            continue
        _atomic_csv_dump(os.path.join(out_dir, name + ".csv"), df)

    figures = generate_all_r02_ext_figures(out_dir, tables)
    macro_summary: Dict[str, Any] = {}
    for pm, g in fold_df.groupby("pred_mode", sort=True):
        d_sub = decomp_df[(decomp_df["pred_mode"] == pm) & (decomp_df["row_type"] == "fold_mean")]
        macro_summary[str(pm)] = {
            "r2_fold_mean": float(np.nanmean(g["r2_mean"])),
            "r2_fold_std": _sample_std(g["r2_mean"]),
            "mae_fold_mean": float(np.nanmean(g["mae_mean"])),
            "rmse_fold_mean": float(np.nanmean(g["rmse_mean"])),
            "total_bias_fraction_mean": (
                float(np.nanmean(d_sub["total_bias_fraction"])) if not d_sub.empty else float("nan")
            ),
        }
    summary_payload: Dict[str, Any] = {
        "n_runs": len(summaries),
        "n_folds_covered": int(len(fold_df[fold_df["pred_mode"] == "mc_clipped"])),
        "final_test": False,
        "smoke": bool(smoke),
        "signed_error_convention": "predicted_yield - true_yield",
        "macro_summary": macro_summary,
        "similarity_correlations": sim_corrs,
        "cross_pool_stats": cross_stats,
        "primary_recommendation": str(rank_df.iloc[0]["direction_id"]) if not rank_df.empty else "PENDING",
        "csv_files": sorted(k + ".csv" for k in tables.keys() if k != "ensemble_predictions"),
        "figures": figures,
    }
    manifest_df = pd.read_csv(manifest_path) if manifest_path and os.path.isfile(manifest_path) else None
    reports = write_r02_ext_reports(out_dir, tables, figures, summary_payload, manifest_df=manifest_df)
    summary_payload["reports"] = reports
    _atomic_json_dump(os.path.join(out_dir, "r02_extended_summary.json"), summary_payload)
    return summary_payload


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Analyze R02-Extended 18-run BH OOD diagnostics.")
    parser.add_argument("--runs-root", type=str, required=True)
    parser.add_argument("--ref-dir", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--strict-expected", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    res = analyze_r02_extended(
        args.runs_root, args.ref_dir, args.out,
        manifest_path=args.manifest, strict_expected=args.strict_expected, smoke=args.smoke,
    )
    print(
        "R02-Extended analysis complete: %d runs, %d folds, %d CSVs, %d figure pairs -> %s"
        % (res["n_runs"], res["n_folds_covered"], len(res["csv_files"]), len(res["figures"]), args.out)
    )


if __name__ == "__main__":
    main()
