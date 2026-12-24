"""Stage 2 analysis, integrity checks, and figures for paired M0 vs J1 pilot.

Recomputes every metric directly from saved ``predictions.csv`` files (never
trusts summary.json alone). Enforces exactly 6 distinct (arm, seed) fits
(M0 and J1 x seeds 42, 43, 44), identical 1,078 inner-validation IDs, finite
predictions in both modes, 500 epochs per fit, paired init/row-order parity,
and nonzero J1 epoch-0 auxiliary gradients reaching the shared D-MPNN encoder.
"""

import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_additive_errors import (  # noqa: E402
    PRED_MODES,
    _atomic_csv_dump,
    _atomic_json_dump,
    _df_to_markdown,
    _sample_std,
    _save_fig,
    _short_label,
    compute_exact_bias_decomposition,
    parse_bh_roles_for_reactions,
)
from matched_difference_loss import (  # noqa: E402
    compute_matched_pair_metrics,
    extract_oriented_matched_deltas,
)
from validation import compute_regression_metrics  # noqa: E402

ARM_ORDER = ("M0", "J1")
ARM_COLORS = {"M0": "#4c72b0", "J1": "#dd8452"}
EXPECTED_SEEDS = (42, 43, 44)
EXPECTED_EPOCHS = 500
EXPECTED_VAL_ROWS = 1078


def _discover_runs(runs_root: str, expected_seeds: Sequence[int]) -> List[Tuple[str, int, str]]:
    found: List[Tuple[str, int, str]] = []
    seen = set()
    for arm in ARM_ORDER:
        arm_dir = os.path.join(runs_root, arm)
        if not os.path.isdir(arm_dir):
            continue
        for root, _, files in os.walk(arm_dir):
            if "predictions.csv" not in files:
                continue
            pred_path = os.path.join(root, "predictions.csv")
            df = pd.read_csv(pred_path, usecols=["seed"])
            seed = int(df["seed"].iloc[0])
            key = (arm, seed)
            if key in seen:
                raise ValueError("Duplicate completed run detected for %s seed %d: %s" % (arm, seed, root))
            seen.add(key)
            found.append((arm, seed, root))
    expected_keys = {(a, int(s)) for a in ARM_ORDER for s in expected_seeds}
    missing = sorted(expected_keys - seen)
    extra = sorted(seen - expected_keys)
    if missing:
        raise ValueError("Missing required pilot runs: %s" % (missing,))
    if extra:
        raise ValueError("Unexpected extra pilot runs detected: %s" % (extra,))
    return sorted(found, key=lambda t: (t[1], ARM_ORDER.index(t[0])))


def _check_run_metadata(
    arm: str,
    seed: int,
    summary: Dict[str, Any],
    smeta: Dict[str, Any],
    n_hist_rows: int,
    expected_epochs: int,
) -> None:
    if summary.get("status") != "success" or bool(summary.get("smoke", False)):
        raise ValueError("Run %s seed %d is not a valid full success run" % (arm, seed))
    if bool(smeta.get("final_test", True)):
        raise ValueError("Run %s seed %d violated final_test=False" % (arm, seed))
    if float(summary.get("difference_loss_weight") or 0.0) != 0.0:
        raise ValueError("Run %s seed %d has nonzero R05 difference_loss_weight" % (arm, seed))
    if any(bool(summary.get(k, False)) for k in ("use_morgan", "use_physchem", "use_electronic")):
        raise ValueError("Run %s seed %d has chemical fusion enabled" % (arm, seed))
    if n_hist_rows != int(expected_epochs):
        raise ValueError(
            "Run %s seed %d has %d epochs (expected %d)" % (arm, seed, n_hist_rows, expected_epochs)
        )
    if arm == "J1":
        grad_norm = summary.get("jepa_aux_encoder_grad_norm_ep0")
        if grad_norm is None or not math.isfinite(float(grad_norm)) or float(grad_norm) <= 0.0:
            raise ValueError("J1 seed %d missing positive epoch-0 encoder grad norm: %r" % (seed, grad_norm))


def _check_prediction_integrity(
    arm: str,
    seed: int,
    rdir: str,
    pred_df: pd.DataFrame,
    expected_val_ids: Optional[List[int]],
) -> None:
    for col in ("true_yield", "predicted_yield", "predicted_yield_det"):
        if col not in pred_df.columns:
            raise ValueError("Missing %s in %s" % (col, rdir))
        vals = pred_df[col].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError("Non-finite values in %s for %s seed %d" % (col, arm, seed))
    rids = sorted(int(r) for r in pred_df["reaction_id"].tolist())
    if expected_val_ids is not None and rids != expected_val_ids:
        raise ValueError("Validation reaction_id mismatch in %s seed %d" % (arm, seed))


def _validate_single_run(
    arm: str,
    seed: int,
    rdir: str,
    expected_val_ids: Optional[List[int]],
    expected_epochs: int,
    opt_additives: Optional[set],
) -> Tuple[pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    for fn in ("predictions.csv", "summary.json", "training_history.csv", "split_metadata.json"):
        if not os.path.isfile(os.path.join(rdir, fn)):
            raise FileNotFoundError("Missing %s in %s" % (fn, rdir))

    with open(os.path.join(rdir, "summary.json"), "r", encoding="utf-8") as fh:
        summary = json.load(fh)
    with open(os.path.join(rdir, "split_metadata.json"), "r", encoding="utf-8") as fh:
        smeta = json.load(fh)
    pred_df = pd.read_csv(os.path.join(rdir, "predictions.csv"))
    hist_df = pd.read_csv(os.path.join(rdir, "training_history.csv"))

    _check_run_metadata(arm, seed, summary, smeta, len(hist_df), expected_epochs)
    _check_prediction_integrity(arm, seed, rdir, pred_df, expected_val_ids)

    role_df = parse_bh_roles_for_reactions(pred_df["reaction_smiles"].tolist())
    for col in role_df.columns:
        pred_df[col] = role_df[col].to_numpy()
    if opt_additives is not None:
        overlap = sorted(set(pred_df["additive_smiles"].tolist()) & opt_additives)
        if overlap:
            raise ValueError("Opt/val additive leakage in %s seed %d: %s" % (arm, seed, overlap))
    pred_df["arm"] = arm
    pred_df["seed"] = int(seed)
    return pred_df, summary, hist_df


def _verify_pair_parity(
    summaries: Dict[Tuple[str, int], Dict[str, Any]], seeds: Sequence[int]
) -> List[Dict[str, Any]]:
    rows = []
    for seed in seeds:
        s_m0 = summaries[("M0", int(seed))]
        s_j1 = summaries[("J1", int(seed))]
        init_match = (
            bool(s_m0.get("shared_init_hash"))
            and s_m0.get("shared_init_hash") == s_j1.get("shared_init_hash")
        )
        order_match = (
            bool(s_m0.get("first_epoch_row_order_hash"))
            and s_m0.get("first_epoch_row_order_hash") == s_j1.get("first_epoch_row_order_hash")
        )
        if not init_match or not order_match:
            raise ValueError(
                "Pair parity failed for seed %d (init_match=%s, order_match=%s)"
                % (seed, init_match, order_match)
            )
        rows.append(
            {
                "seed": int(seed),
                "shared_init_hash": s_m0.get("shared_init_hash"),
                "first_epoch_row_order_hash": s_m0.get("first_epoch_row_order_hash"),
                "j1_encoder_grad_norm_ep0": s_j1.get("jepa_aux_encoder_grad_norm_ep0"),
                "m0_trainable_params": s_m0.get("trainable_parameters"),
                "j1_shared_trainable_params": s_j1.get("trainable_parameters"),
                "j1_aux_trainable_params": s_j1.get("jepa_aux_parameters"),
                "j1_total_trainable_params": s_j1.get("total_trainable_parameters"),
                "parity_verified": True,
            }
        )
    return rows


def _compute_tables(
    pred_df: pd.DataFrame,
    summaries: Dict[Tuple[str, int], Dict[str, Any]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seed_rows, add_rows, halide_rows, decomp_rows, pair_rows = [], [], [], [], []
    for arm in ARM_ORDER:
        arm_df = pred_df[pred_df["arm"] == arm]
        seeds = sorted(int(s) for s in arm_df["seed"].unique())
        ens_df = (
            arm_df.groupby("reaction_id", as_index=False)
            .agg(
                reaction_smiles=("reaction_smiles", "first"),
                additive_smiles=("additive_smiles", "first"),
                aryl_halide_smiles=("aryl_halide_smiles", "first"),
                true_yield=("true_yield", "first"),
                predicted_yield=("predicted_yield", "mean"),
                predicted_yield_det=("predicted_yield_det", "mean"),
            )
            .sort_values("reaction_id")
            .reset_index(drop=True)
        )
        for pred_mode, pred_col in PRED_MODES:
            for seed in seeds:
                sub = arm_df[arm_df["seed"] == seed]
                _append_slice(
                    arm, str(seed), pred_mode, sub, pred_col, summaries[(arm, seed)],
                    True, seed_rows, add_rows, halide_rows, decomp_rows, pair_rows,
                )
            _append_slice(
                arm, "ensemble_%d" % len(seeds), pred_mode, ens_df, pred_col, {},
                False, seed_rows, add_rows, halide_rows, decomp_rows, pair_rows,
            )
    return (
        pd.DataFrame(seed_rows),
        pd.DataFrame(add_rows),
        pd.DataFrame(halide_rows),
        pd.DataFrame(decomp_rows),
        pd.DataFrame(pair_rows),
    )


def _append_slice(
    arm: str,
    seed_label: str,
    pred_mode: str,
    sub: pd.DataFrame,
    pred_col: str,
    smeta: Dict[str, Any],
    is_seed: bool,
    seed_rows: List[Dict[str, Any]],
    add_rows: List[Dict[str, Any]],
    halide_rows: List[Dict[str, Any]],
    decomp_rows: List[Dict[str, Any]],
    pair_rows: List[Dict[str, Any]],
) -> None:
    yt = sub["true_yield"].to_numpy(dtype=np.float64)
    yp = sub[pred_col].to_numpy(dtype=np.float64)
    err = yp - yt
    adds = sub["additive_smiles"].tolist()
    m = compute_regression_metrics(yt.tolist(), yp.tolist())
    d = compute_exact_bias_decomposition(yt, yp, adds)
    pm = compute_matched_pair_metrics(
        sub["reaction_id"].tolist(), sub["reaction_smiles"].tolist(), yt.tolist(), yp.tolist()
    )
    row_type = "individual_seed" if is_seed else "ensemble_equal_weight"
    seed_rows.append(
        {
            "arm": arm,
            "row_type": row_type,
            "seed": seed_label,
            "pred_mode": pred_mode,
            "n_rows": int(yt.size),
            "r2": m["r2"],
            "mae": m["mae"],
            "rmse": m["rmse"],
            "pearson": m["pearson"],
            "mean_signed_error": float(np.mean(err)),
            "train_r2_last": smeta.get("train_r2_last"),
            "train_runtime_sec": smeta.get("train_runtime_sec"),
            "peak_gpu_memory_mb": smeta.get("peak_gpu_memory_mb"),
            "shared_parameters": smeta.get("trainable_parameters"),
            "aux_parameters": smeta.get("jepa_aux_parameters", 0),
            "total_parameters": smeta.get("total_trainable_parameters", smeta.get("trainable_parameters")),
        }
    )
    decomp_rows.append(
        {
            "arm": arm,
            "row_type": row_type,
            "seed": seed_label,
            "pred_mode": pred_mode,
            "sse_total": d["sse_total"],
            "sse_bias": d["sse_bias"],
            "sse_remaining": d["sse_remaining"],
            "bias_fraction": d["bias_fraction"],
            "decomposition_diff": d["decomposition_diff"],
            "diagnostic_only": True,
        }
    )
    pm_row = {"arm": arm, "row_type": row_type, "seed": seed_label, "pred_mode": pred_mode}
    pm_row.update(pm)
    pair_rows.append(pm_row)

    if is_seed:
        sse_tot = d["sse_total"]
        for add, grp in sub.groupby("additive_smiles", sort=True):
            gt = grp["true_yield"].to_numpy(dtype=np.float64)
            gp = grp[pred_col].to_numpy(dtype=np.float64)
            ge = gp - gt
            sse_a = float(np.sum(ge ** 2))
            add_rows.append(
                {
                    "arm": arm,
                    "seed": int(seed_label),
                    "pred_mode": pred_mode,
                    "additive_smiles": str(add),
                    "n_rows": int(gt.size),
                    "mean_true_yield": float(np.mean(gt)),
                    "mean_pred_yield": float(np.mean(gp)),
                    "mean_signed_error": float(np.mean(ge)),
                    "abs_bias_sse": float(gt.size * (np.mean(ge) ** 2)),
                    "mae": float(np.mean(np.abs(ge))),
                    "rmse": float(np.sqrt(np.mean(ge ** 2))),
                    "sse_additive": sse_a,
                    "sse_share": (sse_a / sse_tot) if sse_tot > 0.0 else float("nan"),
                }
            )
        for (add, hal), grp in sub.groupby(["additive_smiles", "aryl_halide_smiles"], sort=True):
            gt = grp["true_yield"].to_numpy(dtype=np.float64)
            gp = grp[pred_col].to_numpy(dtype=np.float64)
            ge = gp - gt
            halide_rows.append(
                {
                    "arm": arm,
                    "seed": int(seed_label),
                    "pred_mode": pred_mode,
                    "additive_smiles": str(add),
                    "aryl_halide_smiles": str(hal),
                    "n_rows": int(gt.size),
                    "mean_true_yield": float(np.mean(gt)),
                    "mean_pred_yield": float(np.mean(gp)),
                    "mean_signed_error": float(np.mean(ge)),
                    "mae": float(np.mean(np.abs(ge))),
                    "rmse": float(np.sqrt(np.mean(ge ** 2))),
                }
            )


def _compute_paired_deltas(
    seed_df: pd.DataFrame, decomp_df: pd.DataFrame, pair_df: pd.DataFrame
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    rows = []
    screen_info: Dict[str, Any] = {}
    for pred_mode, _ in PRED_MODES:
        s0 = seed_df[(seed_df["arm"] == "M0") & (seed_df["row_type"] == "individual_seed")
                     & (seed_df["pred_mode"] == pred_mode)].set_index("seed")
        s1 = seed_df[(seed_df["arm"] == "J1") & (seed_df["row_type"] == "individual_seed")
                     & (seed_df["pred_mode"] == pred_mode)].set_index("seed")
        d0 = decomp_df[(decomp_df["arm"] == "M0") & (decomp_df["row_type"] == "individual_seed")
                       & (decomp_df["pred_mode"] == pred_mode)].set_index("seed")
        d1 = decomp_df[(decomp_df["arm"] == "J1") & (decomp_df["row_type"] == "individual_seed")
                       & (decomp_df["pred_mode"] == pred_mode)].set_index("seed")
        p0 = pair_df[(pair_df["arm"] == "M0") & (pair_df["row_type"] == "individual_seed")
                     & (pair_df["pred_mode"] == pred_mode)].set_index("seed")
        p1 = pair_df[(pair_df["arm"] == "J1") & (pair_df["row_type"] == "individual_seed")
                     & (pair_df["pred_mode"] == pred_mode)].set_index("seed")
        common = sorted(set(s0.index) & set(s1.index))
        per_seed = []
        for s in common:
            rec = {
                "pred_mode": pred_mode,
                "row_type": "paired_seed",
                "seed": str(s),
                "delta_r2": float(s1.loc[s, "r2"] - s0.loc[s, "r2"]),
                "delta_mae": float(s1.loc[s, "mae"] - s0.loc[s, "mae"]),
                "delta_rmse": float(s1.loc[s, "rmse"] - s0.loc[s, "rmse"]),
                "delta_sse_total": float(d1.loc[s, "sse_total"] - d0.loc[s, "sse_total"]),
                "delta_sse_bias": float(d1.loc[s, "sse_bias"] - d0.loc[s, "sse_bias"]),
                "delta_bias_fraction": float(d1.loc[s, "bias_fraction"] - d0.loc[s, "bias_fraction"]),
                "delta_diff_rmse": float(p1.loc[s, "diff_rmse"] - p0.loc[s, "diff_rmse"]),
                "delta_pred_mean_abs_diff": float(
                    p1.loc[s, "pred_mean_abs_diff"] - p0.loc[s, "pred_mean_abs_diff"]
                ),
                "passes_practical_screen_gt_1sd": False,
            }
            rows.append(rec)
            per_seed.append(rec)

        r2_vals = [r["delta_r2"] for r in per_seed]
        r2_mean = float(np.mean(r2_vals))
        r2_sd = _sample_std(r2_vals)
        passes = bool(math.isfinite(r2_sd) and r2_mean > 0.0 and r2_mean > r2_sd)
        for label, fn in (("mean", lambda vs: float(np.mean(vs))), ("std_ddof1", _sample_std)):
            rows.append(
                {
                    "pred_mode": pred_mode,
                    "row_type": "summary_" + label,
                    "seed": label,
                    "delta_r2": fn(r2_vals),
                    "delta_mae": fn([r["delta_mae"] for r in per_seed]),
                    "delta_rmse": fn([r["delta_rmse"] for r in per_seed]),
                    "delta_sse_total": fn([r["delta_sse_total"] for r in per_seed]),
                    "delta_sse_bias": fn([r["delta_sse_bias"] for r in per_seed]),
                    "delta_bias_fraction": fn([r["delta_bias_fraction"] for r in per_seed]),
                    "delta_diff_rmse": fn([r["delta_diff_rmse"] for r in per_seed]),
                    "delta_pred_mean_abs_diff": fn([r["delta_pred_mean_abs_diff"] for r in per_seed]),
                    "passes_practical_screen_gt_1sd": passes if label == "mean" else False,
                }
            )
        if pred_mode == "mc_clipped":
            screen_info = {
                "headline_mode": "mc_clipped",
                "rule": "mean(J1 - M0 R2) > sample_std(J1 - M0 R2, ddof=1) and > 0",
                "delta_r2_per_seed": {r["seed"]: r["delta_r2"] for r in per_seed},
                "delta_r2_mean": r2_mean,
                "delta_r2_std_ddof1": r2_sd,
                "passes_practical_screen_gt_1sd": passes,
                "caveat": "Exploratory single-fold practical screen only; no claim of statistical significance.",
            }
    return pd.DataFrame(rows), screen_info


def _plot_pilot_figures(
    pred_df: pd.DataFrame,
    seed_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    add_df: pd.DataFrame,
    decomp_df: pd.DataFrame,
    histories: Dict[Tuple[str, int], pd.DataFrame],
    fig_dir: str,
) -> Dict[str, str]:
    os.makedirs(fig_dir, exist_ok=True)
    # 1. Paired R2 across seeds + delta panel
    fig1, axes1 = plt.subplots(1, 2, figsize=(10.6, 4.4))
    mc_ind = seed_df[(seed_df["pred_mode"] == "mc_clipped") & (seed_df["row_type"] == "individual_seed")]
    seeds = sorted(mc_ind["seed"].unique().tolist())
    x = np.arange(len(seeds))
    w = 0.36
    for offset, arm in ((-w / 2, "M0"), (w / 2, "J1")):
        vals = mc_ind[mc_ind["arm"] == arm].set_index("seed").reindex(seeds)["r2"]
        axes1[0].bar(x + offset, vals, w, label=arm, color=ARM_COLORS[arm])
    axes1[0].set_xticks(x)
    axes1[0].set_xticklabels(["seed " + s for s in seeds])
    axes1[0].set_ylabel("Inner-val MC-30 clipped R²")
    axes1[0].set_title("Paired R² per Seed (M0 vs J1)")
    axes1[0].legend()
    axes1[0].grid(axis="y", linestyle="--", alpha=0.35)

    p_mc = paired_df[(paired_df["pred_mode"] == "mc_clipped") & (paired_df["row_type"] == "paired_seed")]
    p_mean = float(p_mc["delta_r2"].mean())
    p_sd = _sample_std(p_mc["delta_r2"])
    axes1[1].bar(np.arange(len(p_mc)), p_mc["delta_r2"], color="#2ca02c", alpha=0.85, label="Seed ΔR²")
    axes1[1].axhline(0.0, color="black", linewidth=1.0)
    axes1[1].axhline(p_mean, color="#d62728", linestyle="--", label="Mean = %.4f" % p_mean)
    if math.isfinite(p_sd):
        axes1[1].axhspan(p_mean - p_sd, p_mean + p_sd, color="#d62728", alpha=0.12, label="±1 SD = %.4f" % p_sd)
    axes1[1].set_xticks(np.arange(len(p_mc)))
    axes1[1].set_xticklabels(["seed " + s for s in p_mc["seed"].tolist()])
    axes1[1].set_ylabel("J1 − M0 ΔR²")
    axes1[1].set_title("Paired ΔR² (Practical Screen > 1 SD)")
    axes1[1].legend(fontsize=8)
    axes1[1].grid(axis="y", linestyle="--", alpha=0.35)
    p1 = _save_fig(fig1, os.path.join(fig_dir, "fig_p1_paired_r2.png"))

    # 2. Additive signed bias + SSE bias decomposition
    fig2, axes2 = plt.subplots(1, 2, figsize=(12.2, 4.8))
    mc_add = add_df[add_df["pred_mode"] == "mc_clipped"]
    adds = sorted(mc_add["additive_smiles"].unique().tolist())
    y = np.arange(len(adds))
    h = 0.36
    for offset, arm in ((-h / 2, "M0"), (h / 2, "J1")):
        sub = mc_add[mc_add["arm"] == arm]
        grp = sub.groupby("additive_smiles")["mean_signed_error"].agg(["mean", _sample_std]).reindex(adds)
        axes2[0].barh(
            y + offset, grp["mean"], h, xerr=grp["_sample_std"].fillna(0.0),
            capsize=3, label=arm, color=ARM_COLORS[arm], alpha=0.9,
        )
    axes2[0].axvline(0.0, color="black", linewidth=1.0)
    axes2[0].set_yticks(y)
    axes2[0].set_yticklabels([_short_label(a, 24) for a in adds], fontsize=8)
    axes2[0].set_xlabel("Mean signed error (pred − true, pts) ± seed SD")
    axes2[0].set_title("Per-Additive Signed Bias")
    axes2[0].legend()
    axes2[0].grid(axis="x", linestyle="--", alpha=0.35)

    d_mc = decomp_df[(decomp_df["pred_mode"] == "mc_clipped") & (decomp_df["row_type"] == "individual_seed")].copy()
    d_mc["label"] = d_mc["arm"] + "\n" + d_mc["seed"]
    xd = np.arange(len(d_mc))
    b = d_mc["sse_bias"].to_numpy(dtype=float)
    r = d_mc["sse_remaining"].to_numpy(dtype=float)
    axes2[1].bar(xd, b, color="#c44e52", label="Bias SSE")
    axes2[1].bar(xd, r, bottom=b, color="#4c72b0", label="Remaining SSE")
    for i in range(len(d_mc)):
        bf = float(d_mc["bias_fraction"].iloc[i]) * 100.0
        axes2[1].text(i, b[i] + r[i], "%.1f%%" % bf, ha="center", va="bottom", fontsize=7)
    axes2[1].set_xticks(xd)
    axes2[1].set_xticklabels(d_mc["label"].tolist(), fontsize=7)
    axes2[1].set_ylabel("SSE (yield pts²)")
    axes2[1].set_title("Bias Fraction of Total SSE")
    axes2[1].legend(fontsize=8)
    axes2[1].grid(axis="y", linestyle="--", alpha=0.35)
    p2 = _save_fig(fig2, os.path.join(fig_dir, "fig_p2_additive_bias.png"))

    # 3. Training loss + JEPA auxiliary terms & code variation
    fig3, axes3 = plt.subplots(1, 3, figsize=(13.2, 4.0))
    for arm in ARM_ORDER:
        dfs = [df for (a, _), df in sorted(histories.items()) if a == arm]
        merged = pd.concat(dfs, ignore_index=True).groupby("epoch", as_index=False).mean(numeric_only=True)
        axes3[0].plot(merged["epoch"], merged["train_mse_loss"], label="%s MSE_yield" % arm, color=ARM_COLORS[arm])
        if arm == "J1" and "train_jepa_mse_emb" in merged.columns:
            axes3[1].plot(merged["epoch"], merged["train_jepa_mse_emb"], label="MSE_emb", color="#dd8452")
            axes3[1].plot(merged["epoch"], merged["train_jepa_var_loss"], label="V (var hinge)", color="#2ca02c")
            if "train_jepa_code_std_mean" in merged.columns:
                axes3[2].plot(
                    merged["epoch"], merged["train_jepa_code_std_mean"],
                    label="Mean code SD", color="#9467bd",
                )
                axes3[2].axhline(0.5, color="black", linestyle="--", linewidth=1.0, label="Floor 0.5")
    axes3[0].set_title("Yield MSE (z-scored)")
    axes3[1].set_title("J1 Auxiliary Terms")
    axes3[2].set_title("J1 Grouped Code SD")
    for ax in axes3:
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    p3 = _save_fig(fig3, os.path.join(fig_dir, "fig_p3_training_aux_curves.png"))

    # 4. Matched-pair delta scatter (ensemble per arm)
    fig4, axes4 = plt.subplots(1, 2, figsize=(10.2, 4.4), sharey=True)
    deltas = {}
    all_v = []
    for arm in ARM_ORDER:
        ens = (
            pred_df[pred_df["arm"] == arm]
            .groupby("reaction_id", as_index=False)
            .agg(reaction_smiles=("reaction_smiles", "first"), true_yield=("true_yield", "first"),
                 predicted_yield=("predicted_yield", "mean"))
        )
        d = extract_oriented_matched_deltas(
            ens["reaction_id"].tolist(), ens["reaction_smiles"].tolist(),
            ens["true_yield"].tolist(), ens["predicted_yield"].tolist(),
        )
        deltas[arm] = d
        if d["true_delta"].size:
            all_v.extend([d["true_delta"], d["pred_delta"]])
    lo, hi = (float(np.min(np.concatenate(all_v))), float(np.max(np.concatenate(all_v)))) if all_v else (-1.0, 1.0)
    for ax, arm in zip(axes4, ARM_ORDER):
        d = deltas[arm]
        ax.scatter(d["true_delta"], d["pred_delta"], s=8, alpha=0.28, color=ARM_COLORS[arm])
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title("%s (3-seed ens, n=%d pairs)" % (arm, int(d["true_delta"].size)))
        ax.set_xlabel("Actual matched Δy (pts)")
        ax.grid(alpha=0.3)
    axes4[0].set_ylabel("Predicted matched Δy (pts)")
    p4 = _save_fig(fig4, os.path.join(fig_dir, "fig_p4_matched_pair_deltas.png"))
    return {"paired_r2": p1, "additive_bias": p2, "training_aux_curves": p3, "matched_pair_deltas": p4}


def analyze_jepa_pilot(
    runs_root: str,
    out_dir: str,
    split_audit_path: Optional[str] = None,
    expected_seeds: Sequence[int] = EXPECTED_SEEDS,
    expected_epochs: int = EXPECTED_EPOCHS,
    expected_val_rows: Optional[int] = EXPECTED_VAL_ROWS,
) -> Dict[str, Any]:
    """Verify 6 paired fits, recompute metrics from saved predictions, and plot figures."""
    os.makedirs(out_dir, exist_ok=True)
    expected_val_ids: Optional[List[int]] = None
    opt_adds: Optional[set] = None
    if split_audit_path and os.path.isfile(split_audit_path):
        with open(split_audit_path, "r", encoding="utf-8") as fh:
            sa = json.load(fh)
        opt_adds = set(sa.get("opt_additives") or [])
        ids_csv = os.path.join(os.path.dirname(split_audit_path), "split_ids.csv")
        if os.path.isfile(ids_csv):
            ids_df = pd.read_csv(ids_csv)
            expected_val_ids = sorted(
                ids_df.loc[ids_df["partition"] == "inner_val", "pool_index"].astype(int).tolist()
            )

    discovered = _discover_runs(runs_root, expected_seeds)
    frames: List[pd.DataFrame] = []
    summaries: Dict[Tuple[str, int], Dict[str, Any]] = {}
    histories: Dict[Tuple[str, int], pd.DataFrame] = {}
    ref_val_ids: Optional[List[int]] = expected_val_ids
    for arm, seed, rdir in discovered:
        pdf, smeta, hdf = _validate_single_run(
            arm, seed, rdir, ref_val_ids, expected_epochs, opt_adds
        )
        if expected_val_rows is not None and len(pdf) != int(expected_val_rows):
            raise ValueError(
                "Run %s seed %d has %d val rows (expected %d)"
                % (arm, seed, len(pdf), int(expected_val_rows))
            )
        if ref_val_ids is None:
            ref_val_ids = sorted(int(r) for r in pdf["reaction_id"].tolist())
        frames.append(pdf)
        summaries[(arm, seed)] = smeta
        histories[(arm, seed)] = hdf

    parity_rows = _verify_pair_parity(summaries, expected_seeds)
    pred_df = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["arm", "seed", "reaction_id"])
        .reset_index(drop=True)
    )
    seed_df, add_df, halide_df, decomp_df, pair_df = _compute_tables(pred_df, summaries)
    paired_df, screen_info = _compute_paired_deltas(seed_df, decomp_df, pair_df)
    parity_df = pd.DataFrame(parity_rows)

    csvs = {
        "metrics_per_seed.csv": seed_df,
        "paired_deltas.csv": paired_df,
        "metrics_per_additive.csv": add_df,
        "additive_x_halide_breakdown.csv": halide_df,
        "error_decomposition.csv": decomp_df,
        "matched_pair_metrics.csv": pair_df,
        "pair_parity_audit.csv": parity_df,
    }
    for fname, df in csvs.items():
        _atomic_csv_dump(os.path.join(out_dir, fname), df)

    figs = _plot_pilot_figures(
        pred_df, seed_df, paired_df, add_df, decomp_df, histories, os.path.join(out_dir, "figures")
    )

    report_path = os.path.join(out_dir, "report_tables.md")
    lines = [
        "# Stage 2 — Paired M0 vs J1 JEPA-Inspired Auxiliary Pilot",
        "",
        "J1 is a **supervised, JEPA-inspired auxiliary task** (targets defined strictly from optimization yields).",
        "Single-fold practical screen (`mean ΔR² > 1 paired SD`, no statistical-significance claim): "
        "`%s`" % screen_info.get("passes_practical_screen_gt_1sd"),
        "",
        "## Paired Differences (`J1 - M0`)",
        _df_to_markdown(paired_df),
        "",
        "## Per-Seed and Ensemble Metrics",
        _df_to_markdown(seed_df),
        "",
        "## Exact Bias Decomposition (Diagnostic Only)",
        _df_to_markdown(decomp_df),
        "",
        "## Matched-Pair Yield Differences (Original Yield Units)",
        _df_to_markdown(pair_df),
        "",
        "## Seed-Pair Parity & Gradient Verification",
        _df_to_markdown(parity_df),
        "",
    ]
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    summary_payload = {
        "n_runs_verified": len(discovered),
        "n_val_rows_per_run": len(ref_val_ids or []),
        "expected_epochs": int(expected_epochs),
        "screen": screen_info,
        "csv_files": sorted(csvs.keys()),
        "figures": figs,
        "report_tables": report_path,
        "parity_verified": True,
    }
    _atomic_json_dump(os.path.join(out_dir, "pilot_summary.json"), summary_payload)
    return summary_payload


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Analyze completed paired M0 vs J1 pilot runs.")
    parser.add_argument("--runs-root", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--split-audit", type=str, default=None)
    args = parser.parse_args(argv)
    res = analyze_jepa_pilot(args.runs_root, args.out, split_audit_path=args.split_audit)
    print(
        "JEPA pilot analysis complete: %d runs, screen=%s -> %s"
        % (res["n_runs_verified"], res["screen"]["passes_practical_screen_gt_1sd"], args.out)
    )


if __name__ == "__main__":
    main()
