"""Analysis and publication figures for R05 (matched M0 vs R05 pilot).

Generates all required CSV summaries, report_tables.md, r05_summary.json, and
9 comparison figures with consistent colors (M0 blue, R05 orange) and shared
axis ranges across compared models. Reuses R02 exact bias decomposition and BH
role extraction directly.
"""

import argparse
import glob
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

ARM_COLORS = {"M0": "#4c72b0", "R05": "#dd8452"}
ARM_ORDER = ("M0", "R05")


def _discover_arm_runs(runs_root: str) -> List[Tuple[str, int, str]]:
    found: List[Tuple[str, int, str]] = []
    for arm in ARM_ORDER:
        pattern = os.path.join(runs_root, arm, "**", "predictions.csv")
        for pred_path in sorted(glob.glob(pattern, recursive=True)):
            rdir = os.path.dirname(pred_path)
            df = pd.read_csv(pred_path, usecols=["seed"])
            seed = int(df["seed"].iloc[0])
            found.append((arm, seed, rdir))
    if not found:
        raise FileNotFoundError("No M0/R05 predictions.csv runs found under %s" % runs_root)
    return sorted(found, key=lambda t: (t[0], t[1]))


def _load_all_arms(
    runs_root: str,
) -> Tuple[pd.DataFrame, Dict[Tuple[str, int], Dict[str, Any]], Dict[Tuple[str, int], pd.DataFrame]]:
    frames: List[pd.DataFrame] = []
    summaries: Dict[Tuple[str, int], Dict[str, Any]] = {}
    histories: Dict[Tuple[str, int], pd.DataFrame] = {}
    for arm, seed, rdir in _discover_arm_runs(runs_root):
        df = pd.read_csv(os.path.join(rdir, "predictions.csv"))
        if "predicted_yield_det" not in df.columns:
            df["predicted_yield_det"] = df["predicted_yield"]
        df["arm"] = arm
        role_df = parse_bh_roles_for_reactions(df["reaction_smiles"].tolist())
        for col in role_df.columns:
            df[col] = role_df[col].to_numpy()
        frames.append(df)
        sum_path = os.path.join(rdir, "summary.json")
        if os.path.isfile(sum_path):
            with open(sum_path, "r", encoding="utf-8") as handle:
                summaries[(arm, seed)] = json.load(handle)
        else:
            summaries[(arm, seed)] = {}
        hist_path = os.path.join(rdir, "training_history.csv")
        histories[(arm, seed)] = pd.read_csv(hist_path) if os.path.isfile(hist_path) else pd.DataFrame()
    all_df = pd.concat(frames, ignore_index=True).sort_values(["arm", "seed", "reaction_id"])
    return all_df.reset_index(drop=True), summaries, histories


def _build_arm_ensemble(pred_df: pd.DataFrame, arm: str) -> pd.DataFrame:
    sub = pred_df[pred_df["arm"] == arm]
    return (
        sub.groupby("reaction_id", as_index=False)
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


def _compute_seed_and_decomp_tables(
    pred_df: pd.DataFrame,
    summaries: Dict[Tuple[str, int], Dict[str, Any]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seed_rows: List[Dict[str, Any]] = []
    add_rows: List[Dict[str, Any]] = []
    decomp_rows: List[Dict[str, Any]] = []
    pair_rows: List[Dict[str, Any]] = []

    arms = [a for a in ARM_ORDER if a in set(pred_df["arm"].unique())]
    for arm in arms:
        arm_df = pred_df[pred_df["arm"] == arm]
        ens_df = _build_arm_ensemble(pred_df, arm)
        seeds = sorted(int(s) for s in arm_df["seed"].unique())
        for pred_mode, pred_col in PRED_MODES:
            for seed in seeds:
                sub = arm_df[arm_df["seed"] == seed]
                _append_slice_stats(
                    arm, str(seed), pred_mode, sub, pred_col, summaries.get((arm, seed)) or {},
                    seed_rows, add_rows, decomp_rows, pair_rows, is_seed=True,
                )
            _append_slice_stats(
                arm, "ensemble_%d" % len(seeds), pred_mode, ens_df, pred_col, {},
                seed_rows, add_rows, decomp_rows, pair_rows, is_seed=False,
            )
    return (
        pd.DataFrame(seed_rows),
        pd.DataFrame(add_rows),
        pd.DataFrame(decomp_rows),
        pd.DataFrame(pair_rows),
    )


def _append_slice_stats(
    arm: str,
    seed_label: str,
    pred_mode: str,
    sub: pd.DataFrame,
    pred_col: str,
    smeta: Dict[str, Any],
    seed_rows: List[Dict[str, Any]],
    add_rows: List[Dict[str, Any]],
    decomp_rows: List[Dict[str, Any]],
    pair_rows: List[Dict[str, Any]],
    is_seed: bool,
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
            "trainable_parameters": smeta.get("trainable_parameters"),
            "difference_loss_weight": smeta.get("difference_loss_weight"),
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
            gm = compute_regression_metrics(gt.tolist(), gp.tolist())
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
                    "mae": gm["mae"],
                    "rmse": gm["rmse"],
                    "sse_additive": sse_a,
                    "sse_share": (sse_a / sse_tot) if sse_tot > 0.0 else float("nan"),
                }
            )


def _compute_paired_differences(
    seed_df: pd.DataFrame, decomp_df: pd.DataFrame, pair_df: pd.DataFrame
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for pred_mode, _ in PRED_MODES:
        s_m0 = seed_df[
            (seed_df["arm"] == "M0") & (seed_df["row_type"] == "individual_seed")
            & (seed_df["pred_mode"] == pred_mode)
        ].set_index("seed")
        s_r5 = seed_df[
            (seed_df["arm"] == "R05") & (seed_df["row_type"] == "individual_seed")
            & (seed_df["pred_mode"] == pred_mode)
        ].set_index("seed")
        common = sorted(set(s_m0.index) & set(s_r5.index))
        if not common:
            continue

        d_m0 = decomp_df[
            (decomp_df["arm"] == "M0") & (decomp_df["row_type"] == "individual_seed")
            & (decomp_df["pred_mode"] == pred_mode)
        ].set_index("seed")
        d_r5 = decomp_df[
            (decomp_df["arm"] == "R05") & (decomp_df["row_type"] == "individual_seed")
            & (decomp_df["pred_mode"] == pred_mode)
        ].set_index("seed")
        p_m0 = pair_df[
            (pair_df["arm"] == "M0") & (pair_df["row_type"] == "individual_seed")
            & (pair_df["pred_mode"] == pred_mode)
        ].set_index("seed")
        p_r5 = pair_df[
            (pair_df["arm"] == "R05") & (pair_df["row_type"] == "individual_seed")
            & (pair_df["pred_mode"] == pred_mode)
        ].set_index("seed")

        per_seed = []
        for s in common:
            rec = {
                "pred_mode": pred_mode,
                "row_type": "paired_seed",
                "seed": str(s),
                "delta_r2": float(s_r5.loc[s, "r2"] - s_m0.loc[s, "r2"]),
                "delta_mae": float(s_r5.loc[s, "mae"] - s_m0.loc[s, "mae"]),
                "delta_rmse": float(s_r5.loc[s, "rmse"] - s_m0.loc[s, "rmse"]),
                "delta_sse_total": float(d_r5.loc[s, "sse_total"] - d_m0.loc[s, "sse_total"]),
                "delta_sse_bias": float(d_r5.loc[s, "sse_bias"] - d_m0.loc[s, "sse_bias"]),
                "delta_bias_fraction": float(d_r5.loc[s, "bias_fraction"] - d_m0.loc[s, "bias_fraction"]),
                "delta_diff_rmse": float(p_r5.loc[s, "diff_rmse"] - p_m0.loc[s, "diff_rmse"]),
                "delta_ordering_acc": float(
                    p_r5.loc[s, "correct_ordering_acc"] - p_m0.loc[s, "correct_ordering_acc"]
                ),
                "passes_screen_gt_1sd": False,
            }
            rows.append(rec)
            per_seed.append(rec)

        r2_deltas = [r["delta_r2"] for r in per_seed]
        r2_mean = float(np.mean(r2_deltas))
        r2_sd = _sample_std(r2_deltas)
        passes = bool(math.isfinite(r2_sd) and r2_mean > 0.0 and r2_mean > r2_sd)
        for label, fn in (("mean", lambda vs: float(np.mean(vs))), ("std_ddof1", _sample_std)):
            rows.append(
                {
                    "pred_mode": pred_mode,
                    "row_type": "summary_" + label,
                    "seed": label,
                    "delta_r2": fn(r2_deltas),
                    "delta_mae": fn([r["delta_mae"] for r in per_seed]),
                    "delta_rmse": fn([r["delta_rmse"] for r in per_seed]),
                    "delta_sse_total": fn([r["delta_sse_total"] for r in per_seed]),
                    "delta_sse_bias": fn([r["delta_sse_bias"] for r in per_seed]),
                    "delta_bias_fraction": fn([r["delta_bias_fraction"] for r in per_seed]),
                    "delta_diff_rmse": fn([r["delta_diff_rmse"] for r in per_seed]),
                    "delta_ordering_acc": fn([r["delta_ordering_acc"] for r in per_seed]),
                    "passes_screen_gt_1sd": passes if label == "mean" else False,
                }
            )
    return pd.DataFrame(rows)


def _compute_coverage_table(
    histories: Dict[Tuple[str, int], pd.DataFrame]
) -> pd.DataFrame:
    cols = [
        "arm", "seed", "epoch", "train_mse_loss", "train_diff_loss",
        "train_weighted_diff_loss", "train_loss", "train_diff_to_mse_ratio",
        "mean_pairs_per_batch", "total_pairs_in_epoch", "pct_zero_pair_batches",
        "n_unique_matched_pairs_epoch",
    ]
    frames = []
    for (arm, seed), hdf in sorted(histories.items()):
        if hdf.empty:
            continue
        sub = hdf.copy()
        sub["arm"] = arm
        sub["seed"] = seed
        keep = [c for c in cols if c in sub.columns]
        frames.append(sub[keep])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)


def _compute_experiment_summary(seed_df: pd.DataFrame, decomp_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm in ARM_ORDER:
        for pred_mode, _ in PRED_MODES:
            s = seed_df[
                (seed_df["arm"] == arm) & (seed_df["row_type"] == "individual_seed")
                & (seed_df["pred_mode"] == pred_mode)
            ]
            d = decomp_df[
                (decomp_df["arm"] == arm) & (decomp_df["row_type"] == "individual_seed")
                & (decomp_df["pred_mode"] == pred_mode)
            ]
            if s.empty:
                continue
            rows.append(
                {
                    "arm": arm,
                    "pred_mode": pred_mode,
                    "n_seeds": int(len(s)),
                    "r2_mean": float(s["r2"].mean()),
                    "r2_std": _sample_std(s["r2"]),
                    "mae_mean": float(s["mae"].mean()),
                    "mae_std": _sample_std(s["mae"]),
                    "rmse_mean": float(s["rmse"].mean()),
                    "rmse_std": _sample_std(s["rmse"]),
                    "pearson_mean": float(s["pearson"].mean()),
                    "bias_fraction_mean": float(d["bias_fraction"].mean()),
                    "bias_fraction_std": _sample_std(d["bias_fraction"]),
                    "sse_total_mean": float(d["sse_total"].mean()),
                    "train_r2_last_mean": float(s["train_r2_last"].mean()),
                    "train_runtime_sec_mean": float(s["train_runtime_sec"].mean()),
                    "peak_gpu_memory_mb_max": float(s["peak_gpu_memory_mb"].max()),
                }
            )
    return pd.DataFrame(rows)


def _fig01_obs_vs_pred(ens_map: Dict[str, pd.DataFrame], out_path: str) -> str:
    arms = [a for a in ARM_ORDER if a in ens_map]
    all_v = np.concatenate(
        [np.concatenate([ens_map[a]["true_yield"], ens_map[a]["predicted_yield"]]) for a in arms]
    )
    lo, hi = float(np.min(all_v)), float(np.max(all_v))
    fig, axes = plt.subplots(1, len(arms), figsize=(5.2 * len(arms), 4.6), sharey=True, squeeze=False)
    for ax, arm in zip(axes[0], arms):
        df = ens_map[arm]
        ax.scatter(df["true_yield"], df["predicted_yield"], s=12, alpha=0.5, color=ARM_COLORS[arm])
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title("%s (MC-30 ensemble)" % arm)
        ax.set_xlabel("Observed yield")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Predicted yield")
    fig.suptitle("1. Observed vs Predicted Yield: M0 vs R05")
    return _save_fig(fig, out_path)


def _fig02_additive_means(add_df: pd.DataFrame, out_path: str) -> str:
    mc = add_df[add_df["pred_mode"] == "mc_clipped"]
    actual = mc.groupby("additive_smiles")["mean_true_yield"].mean().sort_values()
    adds = list(actual.index)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    x = np.arange(len(adds))
    w = 0.26
    ax.bar(x - w, actual.to_numpy(), w, label="Actual", color="#2ca02c", alpha=0.85)
    for offset, arm in ((0.0, "M0"), (w, "R05")):
        sub = mc[mc["arm"] == arm]
        if not sub.empty:
            vals = sub.groupby("additive_smiles")["mean_pred_yield"].mean().reindex(adds)
            ax.bar(x + offset, vals.to_numpy(), w, label=arm, color=ARM_COLORS[arm], alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels([_short_label(str(s), 22) for s in adds], rotation=26, ha="right", fontsize=8)
    ax.set_ylabel("Mean yield (pts)")
    ax.set_title("2. Actual vs Predicted Mean Yield per Validation Additive")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    return _save_fig(fig, out_path)


def _fig03_additive_bias(add_df: pd.DataFrame, out_path: str) -> str:
    mc = add_df[add_df["pred_mode"] == "mc_clipped"]
    adds = sorted(mc["additive_smiles"].unique().tolist())
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    y = np.arange(len(adds))
    h = 0.36
    for offset, arm in ((-h / 2, "M0"), (h / 2, "R05")):
        sub = mc[mc["arm"] == arm]
        if not sub.empty:
            grp = sub.groupby("additive_smiles")["mean_signed_error"].agg(["mean", _sample_std]).reindex(adds)
            ax.barh(
                y + offset, grp["mean"], h, xerr=grp["_sample_std"].fillna(0.0),
                capsize=3, label=arm, color=ARM_COLORS[arm], alpha=0.88,
            )
    ax.axvline(0.0, color="black", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([_short_label(str(s), 28) for s in adds], fontsize=8)
    ax.set_xlabel("Mean signed error (pred - true, pts) ± seed SD")
    ax.set_title("3. Signed Prediction Bias per Validation Additive")
    ax.legend()
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    return _save_fig(fig, out_path)


def _fig04_05_matched_deltas(ens_map: Dict[str, pd.DataFrame], out_dir: str) -> Tuple[str, str]:
    arms = [a for a in ARM_ORDER if a in ens_map]
    deltas = {}
    all_vals = []
    for arm in arms:
        df = ens_map[arm]
        d = extract_oriented_matched_deltas(
            df["reaction_id"].tolist(), df["reaction_smiles"].tolist(),
            df["true_yield"].tolist(), df["predicted_yield"].tolist(),
        )
        deltas[arm] = d
        if d["true_delta"].size:
            all_vals.extend([d["true_delta"], d["pred_delta"]])
    lo, hi = (float(np.min(np.concatenate(all_vals))), float(np.max(np.concatenate(all_vals)))) if all_vals else (-1, 1)

    fig4, axes4 = plt.subplots(1, len(arms), figsize=(5.2 * len(arms), 4.6), sharey=True, squeeze=False)
    for ax, arm in zip(axes4[0], arms):
        d = deltas[arm]
        ax.scatter(d["true_delta"], d["pred_delta"], s=8, alpha=0.28, color=ARM_COLORS[arm])
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title("%s (n=%d pairs)" % (arm, int(d["true_delta"].size)))
        ax.set_xlabel("Actual matched Δy (yield pts)")
        ax.grid(alpha=0.3)
    axes4[0][0].set_ylabel("Predicted matched Δy (yield pts)")
    fig4.suptitle("4. Actual vs Predicted Matched Additive Yield Differences")
    p4 = _save_fig(fig4, os.path.join(out_dir, "fig_04_matched_yield_differences_actual_vs_pred.png"))

    fig5, ax5 = plt.subplots(figsize=(7.6, 4.4))
    bins = np.linspace(0.0, max(1.0, hi), 35)
    if arms:
        ax5.hist(
            np.abs(deltas[arms[0]]["true_delta"]), bins=bins,
            alpha=0.4, label="Actual", color="#2ca02c", density=True,
        )
    for arm in arms:
        ax5.hist(
            np.abs(deltas[arm]["pred_delta"]), bins=bins, alpha=0.45,
            label=arm, color=ARM_COLORS[arm], density=True,
        )
    ax5.set_xlabel("|Matched yield difference| (yield pts)")
    ax5.set_ylabel("Density")
    ax5.set_title("5. Distribution of Absolute Matched Yield Differences")
    ax5.legend()
    ax5.grid(alpha=0.3)
    p5 = _save_fig(fig5, os.path.join(out_dir, "fig_05_abs_matched_difference_distribution.png"))
    return p4, p5


def _fig06_sse_decomp(decomp_df: pd.DataFrame, out_path: str) -> str:
    sub = decomp_df[decomp_df["pred_mode"] == "mc_clipped"].copy()
    sub["label"] = sub["arm"] + "\n" + sub["seed"]
    fig, ax = plt.subplots(figsize=(max(8.0, 0.9 * len(sub)), 4.6))
    x = np.arange(len(sub))
    b = sub["sse_bias"].to_numpy(dtype=float)
    r = sub["sse_remaining"].to_numpy(dtype=float)
    bf = sub["bias_fraction"].to_numpy(dtype=float) * 100.0
    ax.bar(x, b, color="#c44e52", label="Systematic additive bias (SSE_bias)")
    ax.bar(x, r, bottom=b, color="#4c72b0", label="Remaining error (SSE_remaining)")
    scale = float(np.max(b + r)) if len(sub) else 1.0
    for i in range(len(sub)):
        ax.text(i, b[i] + r[i] + 0.015 * scale, "%.1f%%" % bf[i], ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(sub["label"].tolist(), fontsize=7)
    ax.set_ylabel("Squared Error Sum (yield pts²)")
    ax.set_title("6. Systematic Bias vs Remaining Squared Error Decomposition")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    return _save_fig(fig, out_path)


def _fig07_paired_metrics(seed_df: pd.DataFrame, out_path: str) -> str:
    sub = seed_df[(seed_df["pred_mode"] == "mc_clipped") & (seed_df["row_type"] == "individual_seed")]
    seeds = sorted(sub["seed"].unique().tolist())
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
    for ax, (col, title) in zip(axes, (("r2", "R²"), ("mae", "MAE"), ("rmse", "RMSE"))):
        x = np.arange(len(seeds))
        w = 0.36
        for offset, arm in ((-w / 2, "M0"), (w / 2, "R05")):
            arm_s = sub[sub["arm"] == arm].set_index("seed").reindex(seeds)
            ax.bar(x + offset, arm_s[col].fillna(0.0), w, label=arm, color=ARM_COLORS[arm])
        ax.set_xticks(x)
        ax.set_xticklabels(["seed " + s for s in seeds], fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
    axes[0].legend()
    fig.suptitle("7. Paired Validation Metrics Across Seeds (MC-30 Clipped)")
    return _save_fig(fig, out_path)


def _fig08_training_curves(cov_df: pd.DataFrame, out_path: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))
    if cov_df.empty:
        return _save_fig(fig, out_path)
    for arm in ARM_ORDER:
        sub = cov_df[cov_df["arm"] == arm]
        if sub.empty:
            continue
        grp = sub.groupby("epoch", as_index=False).mean(numeric_only=True)
        axes[0].plot(grp["epoch"], grp["train_mse_loss"], label="%s MSE" % arm, color=ARM_COLORS[arm])
        if arm == "R05" and "train_diff_loss" in grp.columns:
            axes[1].plot(grp["epoch"], grp["train_diff_loss"], label="R05 L_diff", color="#dd8452")
            axes[1].plot(
                grp["epoch"], grp["train_weighted_diff_loss"],
                linestyle="--", label="R05 λ·L_diff", color="#8c564b",
            )
    axes[0].set_title("Training MSE (z-scored)")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].set_title("R05 Auxiliary Difference Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.suptitle("8. Training MSE and Auxiliary Difference Loss Curves")
    return _save_fig(fig, out_path)


def _fig09_halide_heatmaps(ens_map: Dict[str, pd.DataFrame], out_path: str) -> str:
    arms = [a for a in ARM_ORDER if a in ens_map]
    pivs = {}
    vmax = 1.0
    for arm in arms:
        df = ens_map[arm].copy()
        df["signed_error"] = df["predicted_yield"] - df["true_yield"]
        piv = df.pivot_table(
            index="additive_smiles", columns="aryl_halide_smiles", values="signed_error", aggfunc="mean"
        )
        pivs[arm] = piv
        vmax = max(vmax, float(np.nanmax(np.abs(piv.to_numpy(dtype=float)))))
    fig, axes = plt.subplots(
        1, len(arms), figsize=(max(8.0, 7.2 * len(arms)), 4.8), squeeze=False
    )
    for ax, arm in zip(axes[0], arms):
        piv = pivs[arm]
        im = ax.imshow(piv.to_numpy(dtype=float), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_yticks(np.arange(len(piv.index)))
        ax.set_yticklabels([_short_label(str(s), 22) for s in piv.index], fontsize=7)
        ax.set_xticks(np.arange(len(piv.columns)))
        ax.set_xticklabels([_short_label(str(s), 14) for s in piv.columns], rotation=35, ha="right", fontsize=6)
        ax.set_title("%s mean signed error (pred - true)" % arm)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    fig.suptitle("9. Additive × Aryl-Halide Error Heatmaps (Shared Scale, MC-30 Ensemble)")
    return _save_fig(fig, out_path)


def analyze_r05_experiment(exp_dir: str, out_dir: str) -> Dict[str, Any]:
    """Aggregate paired M0 vs R05 runs into required CSVs, Markdown tables, and 9 figures."""
    os.makedirs(out_dir, exist_ok=True)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    runs_root = os.path.join(exp_dir, "runs")
    pred_df, summaries, histories = _load_all_arms(runs_root)
    ens_map = {a: _build_arm_ensemble(pred_df, a) for a in ARM_ORDER if a in set(pred_df["arm"].unique())}

    seed_df, add_df, decomp_df, pair_df = _compute_seed_and_decomp_tables(pred_df, summaries)
    paired_df = _compute_paired_differences(seed_df, decomp_df, pair_df)
    cov_df = _compute_coverage_table(histories)
    exp_sum_df = _compute_experiment_summary(seed_df, decomp_df)

    csvs = {
        "metrics_per_seed.csv": seed_df,
        "metrics_per_additive.csv": add_df,
        "matched_pair_metrics.csv": pair_df,
        "matched_pair_coverage.csv": cov_df,
        "error_decomposition.csv": decomp_df,
        "paired_differences.csv": paired_df,
        "experiment_summary.csv": exp_sum_df,
    }
    for fname, df in csvs.items():
        _atomic_csv_dump(os.path.join(out_dir, fname), df)

    p4, p5 = _fig04_05_matched_deltas(ens_map, fig_dir)
    figures = {
        "fig_01": _fig01_obs_vs_pred(ens_map, os.path.join(fig_dir, "fig_01_observed_vs_predicted_yield.png")),
        "fig_02": _fig02_additive_means(add_df, os.path.join(fig_dir, "fig_02_additive_mean_yield_actual_vs_pred.png")),
        "fig_03": _fig03_additive_bias(add_df, os.path.join(fig_dir, "fig_03_additive_signed_bias.png")),
        "fig_04": p4,
        "fig_05": p5,
        "fig_06": _fig06_sse_decomp(decomp_df, os.path.join(fig_dir, "fig_06_bias_vs_remaining_sse_decomposition.png")),
        "fig_07": _fig07_paired_metrics(seed_df, os.path.join(fig_dir, "fig_07_paired_metrics_across_seeds.png")),
        "fig_08": _fig08_training_curves(cov_df, os.path.join(fig_dir, "fig_08_training_mse_and_diff_loss_curves.png")),
        "fig_09": _fig09_halide_heatmaps(ens_map, os.path.join(fig_dir, "fig_09_additive_halide_error_heatmaps.png")),
    }

    report_path = os.path.join(out_dir, "report_tables.md")
    lines = [
        "# R05 — Matched Additive Difference Supervision Pilot Tables",
        "",
        "## Experiment Summary (Mean ± Sample SD)",
        _df_to_markdown(exp_sum_df),
        "",
        "## Paired Differences (`R05 - M0`)",
        _df_to_markdown(paired_df),
        "",
        "## Metrics per Seed & Ensemble",
        _df_to_markdown(seed_df),
        "",
        "## Exact Bias Decomposition (`SSE_total = SSE_bias + SSE_remaining`)",
        _df_to_markdown(decomp_df),
        "",
        "## Matched-Pair Yield Difference Accuracy (Original Yield Units)",
        _df_to_markdown(pair_df),
        "",
    ]
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    summary_payload = {
        "arms": sorted(ens_map.keys()),
        "csv_files": sorted(csvs.keys()),
        "figures": figures,
        "report_tables": report_path,
        "diagnostic_bias_note": "Bias decomposition is strictly diagnostic.",
    }
    _atomic_json_dump(os.path.join(out_dir, "r05_summary.json"), summary_payload)
    return summary_payload


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Analyze paired M0 vs R05 experiment outputs.")
    parser.add_argument("--exp-dir", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args(argv)
    res = analyze_r05_experiment(args.exp_dir, args.out)
    print("R05 analysis complete: %d CSVs, %d figures -> %s" % (len(res["csv_files"]), len(res["figures"]), args.out))


if __name__ == "__main__":
    main()
