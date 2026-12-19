"""Reproducible analysis and visualization for G16 Chemical Feature Fusion grids.

Reads outputs produced by ``src/run_chemical_fusion_grid.py`` and generates
summary tables plus publication-quality figures while keeping inner validation
and outer test evaluation stages strictly separated:

- M0-M7 R2, MAE, and RMSE comparisons (mean +/- sample seed SD)
- Paired R2 differences relative to matched M0
- Per-additive BH / BH OOD validation errors
- Fusion coefficient (alpha_*) and relative branch norm evolution
- Training and inner-validation loss curves
- Accuracy vs computational cost (params, runtime, peak GPU memory)
- Predicted-vs-observed parity plots
"""

import argparse
import glob
import os
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _safe_read_csv(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format DataFrame as GitHub-flavored Markdown without optional tabulate dep."""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        cols = [str(c) for c in df.columns]
        lines = [
            "| " + " | ".join(cols) + " |",
            "| " + " | ".join(["---"] * len(cols)) + " |",
        ]
        for row in df.itertuples(index=False, name=None):
            lines.append("| " + " | ".join(str(v) for v in row) + " |")
        return "\n".join(lines)


def _save_fig(fig: plt.Figure, out_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _panel_key(df: pd.DataFrame) -> pd.Series:
    return (
        df["dataset"].astype(str)
        + " | "
        + df["split"].astype(str)
        + " ("
        + df["evaluation_stage"].astype(str)
        + ")"
    )


def plot_metric_bars(
    summary_df: pd.DataFrame,
    metric_col: str,
    err_col: Optional[str],
    ylabel: str,
    title: str,
    out_path: str,
) -> Optional[str]:
    """Bar chart comparing M0-M7 across each (dataset, split, evaluation_stage)."""
    if summary_df.empty or metric_col not in summary_df.columns:
        return None
    df = summary_df.copy()
    df["panel"] = _panel_key(df)
    panels = list(dict.fromkeys(df["panel"].tolist()))
    exps = sorted(df["experiment_id"].unique().tolist())
    fig, axes = plt.subplots(
        1, len(panels), figsize=(max(4.8, 3.8 * len(panels)), 4.0), squeeze=False
    )
    for idx, panel in enumerate(panels):
        ax = axes[0, idx]
        sub = df[df["panel"] == panel].set_index("experiment_id")
        vals = [sub.loc[e, metric_col] if e in sub.index else np.nan for e in exps]
        errs = None
        if err_col and err_col in sub.columns:
            errs = [
                0.0
                if (e not in sub.index or pd.isna(sub.loc[e, err_col]))
                else float(sub.loc[e, err_col])
                for e in exps
            ]
        x = np.arange(len(exps))
        ax.bar(x, vals, yerr=errs, capsize=3, alpha=0.85, color="#3b6ea5")
        ax.set_xticks(x)
        ax.set_xticklabels(exps, rotation=30, ha="right", fontsize=8)
        ax.set_title("%s\n%s" % (title, panel), fontsize=9)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    return _save_fig(fig, out_path)


def plot_paired_differences(paired_df: pd.DataFrame, out_path: str) -> Optional[str]:
    """Horizontal bar plot of paired candidate-minus-M0 R2 differences."""
    if paired_df.empty:
        return None
    sub = paired_df[paired_df["experiment_id"] != paired_df["baseline_id"]].copy()
    if sub.empty:
        return None
    labels = [
        "%s | %s (%s) | %s" % (r["dataset"], r["split"], r["evaluation_stage"], r["experiment_id"])
        for _, r in sub.iterrows()
    ]
    vals = sub["delta_r2_mean"].to_numpy(dtype=float)
    errs = sub["delta_r2_std"].fillna(0.0).to_numpy(dtype=float)
    colors = ["#2b7bba" if v >= 0.0 else "#c44e52" for v in vals]
    fig, ax = plt.subplots(figsize=(max(6.5, 0.55 * len(labels) + 2.5), max(3.5, 0.38 * len(labels))))
    y = np.arange(len(labels))
    ax.barh(y, vals, xerr=errs, color=colors, capsize=3, alpha=0.88)
    ax.axvline(0.0, color="black", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Paired ΔR² vs M0 (mean ± sample seed SD)")
    ax.set_title("Paired R² Change Relative to Matched M0 Baseline")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    return _save_fig(fig, out_path)


def plot_per_additive_errors(per_add_df: pd.DataFrame, out_path: str) -> Optional[str]:
    """Heatmap of MAE by BH/BH OOD additive across experiment IDs."""
    if per_add_df.empty:
        return None
    piv = per_add_df.pivot_table(
        index="additive_smiles", columns="experiment_id", values="mae", aggfunc="mean"
    )
    if piv.empty:
        return None
    fig, ax = plt.subplots(
        figsize=(max(6.0, 0.8 * len(piv.columns) + 4.0), max(4.0, 0.35 * len(piv)))
    )
    im = ax.imshow(piv.fillna(0.0).to_numpy(), aspect="auto", cmap="YlOrRd")
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels(piv.index, fontsize=7)
    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_xticklabels(piv.columns, rotation=30, ha="right", fontsize=8)
    stages = (
        ",".join(sorted(per_add_df["evaluation_stage"].dropna().astype(str).unique()))
        if "evaluation_stage" in per_add_df.columns
        else "unspecified"
    )
    ax.set_title("Mean Absolute Error per BH Additive (%s)" % stages)
    fig.colorbar(im, ax=ax, label="MAE (pp)")
    return _save_fig(fig, out_path)


def plot_fusion_evolution(
    coeff_df: pd.DataFrame, value_col: str, ylabel: str, title: str, out_path: str
) -> Optional[str]:
    """Plot fusion coefficient (alpha_*) or relative norm evolution over training epochs."""
    if coeff_df.empty or value_col not in coeff_df.columns:
        return None
    sub = coeff_df[coeff_df["phase"] == "train_monitor"].dropna(subset=[value_col]).copy()
    if sub.empty:
        return None
    grouped = (
        sub.groupby(["experiment_id", "branch", "epoch"], as_index=False)[value_col].mean()
    )
    exps = sorted(grouped["experiment_id"].unique().tolist())
    fig, axes = plt.subplots(
        1, len(exps), figsize=(max(4.5, 3.8 * len(exps)), 3.6), squeeze=False
    )
    for idx, eid in enumerate(exps):
        ax = axes[0, idx]
        e_sub = grouped[grouped["experiment_id"] == eid]
        for branch, bgrp in e_sub.groupby("branch"):
            ax.plot(bgrp["epoch"], bgrp[value_col], label=branch, linewidth=1.6)
        ax.set_title("%s: %s" % (title, eid), fontsize=9)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.35)
    return _save_fig(fig, out_path)


def plot_training_curves(run_dirs: Sequence[str], out_path: str) -> Optional[str]:
    """Overlay train and inner-validation MSE loss curves averaged across seeds/folds."""
    curves: Dict[str, List[pd.DataFrame]] = {}
    for rdir in run_dirs:
        hfile = os.path.join(rdir, "training_history.csv")
        sfile = os.path.join(rdir, "summary.json")
        if not (os.path.isfile(hfile) and os.path.isfile(sfile)):
            continue
        hdf = _safe_read_csv(hfile)
        if hdf.empty or "train_loss" not in hdf.columns:
            continue
        smeta = pd.read_json(sfile, typ="series")
        eid = str(smeta.get("experiment_id", "run"))
        curves.setdefault(eid, []).append(hdf)
    if not curves:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for eid, dfs in sorted(curves.items()):
        num_cols = [c for c in ("epoch", "train_loss", "val_loss") if c in dfs[0].columns]
        merged = (
            pd.concat([d[num_cols] for d in dfs], ignore_index=True)
            .groupby("epoch", as_index=False)
            .mean()
        )
        ax.plot(merged["epoch"], merged["train_loss"], label="%s (train)" % eid)
        if "val_loss" in merged.columns and merged["val_loss"].notna().any():
            v = merged.dropna(subset=["val_loss"])
            ax.plot(v["epoch"], v["val_loss"], linestyle="--", label="%s (val)" % eid)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Z-scored MSE Loss")
    ax.set_title("Training and Inner-Validation Loss Curves")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.35)
    return _save_fig(fig, out_path)


def plot_accuracy_vs_cost(summary_df: pd.DataFrame, out_path: str) -> Optional[str]:
    """Scatter panels of mean R2 vs trainable params, runtime, and peak GPU memory."""
    if summary_df.empty:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    specs = [
        ("trainable_parameters", "Trainable Parameters (M)", 1e-6),
        ("train_runtime_sec_mean", "Mean Train Runtime (s)", 1.0),
        ("peak_gpu_memory_mb_max", "Max Peak GPU Memory (MiB)", 1.0),
    ]
    for ax, (col, xlabel, scale) in zip(axes, specs):
        if col not in summary_df.columns or not summary_df[col].notna().any():
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.set_xlabel(xlabel)
            continue
        for (ds, stage), grp in summary_df.groupby(["dataset", "evaluation_stage"]):
            sub = grp.dropna(subset=[col, "r2_mean"])
            if sub.empty:
                continue
            ax.scatter(
                sub[col] * scale,
                sub["r2_mean"],
                label="%s (%s)" % (ds, stage),
                s=55,
                alpha=0.85,
            )
            for _, row in sub.iterrows():
                ax.annotate(
                    str(row["experiment_id"]),
                    (row[col] * scale, row["r2_mean"]),
                    fontsize=7,
                    xytext=(3, 3),
                    textcoords="offset points",
                )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean R²")
        ax.grid(alpha=0.35)
    axes[0].legend(fontsize=7)
    fig.suptitle("Accuracy vs Computational Cost")
    return _save_fig(fig, out_path)


def plot_parity(run_dirs: Sequence[str], out_path: str) -> Optional[str]:
    """Predicted-vs-observed parity scatter panels across experiments."""
    frames = []
    for rdir in run_dirs:
        df = _safe_read_csv(os.path.join(rdir, "predictions.csv"))
        if not df.empty:
            frames.append(df)
    if not frames:
        return None
    all_df = pd.concat(frames, ignore_index=True)
    exps = sorted(all_df["experiment_id"].unique().tolist())[:8]
    ncols = min(4, len(exps))
    nrows = int(np.ceil(len(exps) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.4 * ncols, 3.2 * nrows), squeeze=False
    )
    for idx, eid in enumerate(exps):
        ax = axes[idx // ncols][idx % ncols]
        sub = all_df[all_df["experiment_id"] == eid]
        ax.scatter(sub["true_yield"], sub["predicted_yield"], s=8, alpha=0.45)
        lo = min(float(sub["true_yield"].min()), float(sub["predicted_yield"].min()))
        hi = max(float(sub["true_yield"].max()), float(sub["predicted_yield"].max()))
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.0)
        ax.set_title(eid, fontsize=9)
        ax.set_xlabel("Observed yield")
        if idx % ncols == 0:
            ax.set_ylabel("Predicted yield")
        ax.grid(alpha=0.3)
    for idx in range(len(exps), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    fig.suptitle("Predicted vs Observed Yield (Headline MC-Dropout + Clipped)")
    return _save_fig(fig, out_path)


def _write_summary_report(
    out_dir: str,
    per_split_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    cov_df: pd.DataFrame,
) -> str:
    md_path = os.path.join(out_dir, "summary_report.md")
    lines = ["# G16 Chemical Feature Fusion Analysis Summary\n"]
    if not per_split_df.empty and "smoke" in per_split_df.columns:
        if bool(per_split_df["smoke"].fillna(False).astype(bool).any()):
            lines.append(
                "> **WARNING:** Contains `smoke=True` correctness-check rows. "
                "Do NOT use these numbers for scientific comparison.\n"
            )
    if not summary_df.empty:
        lines.append("## Aggregate Metrics (by dataset, split, evaluation stage)\n")
        lines.append(_df_to_markdown(summary_df))
        lines.append("\n")
    if not paired_df.empty:
        lines.append("## Paired Differences Relative to M0\n")
        lines.append(_df_to_markdown(paired_df))
        lines.append("\n")
    if not cov_df.empty:
        lines.append("## Chemical Feature Coverage\n")
        lines.append(_df_to_markdown(cov_df))
        lines.append("\n")
    if not per_split_df.empty:
        failed = per_split_df[per_split_df["status"] != "success"]
        lines.append(
            "Completed runs: %d / %d (failed: %d)\n"
            % (len(per_split_df) - len(failed), len(per_split_df), len(failed))
        )
        if not failed.empty:
            lines.append("### Failed Runs\n")
            show_cols = [
                c
                for c in ("experiment_id", "dataset", "split", "fold", "seed", "error")
                if c in failed.columns
            ]
            lines.append(_df_to_markdown(failed[show_cols]))
            lines.append("\n")
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return md_path


def analyze_grid_directory(grid_dir: str, out_dir: str) -> Dict[str, str]:
    """Generate all summary tables and figures from a completed chemical-fusion grid."""
    os.makedirs(out_dir, exist_ok=True)
    per_split_df = _safe_read_csv(os.path.join(grid_dir, "chemical_fusion_per_split.csv"))
    summary_df = _safe_read_csv(os.path.join(grid_dir, "chemical_fusion_summary.csv"))
    paired_df = _safe_read_csv(os.path.join(grid_dir, "chemical_fusion_paired_differences.csv"))
    per_add_df = _safe_read_csv(os.path.join(grid_dir, "chemical_fusion_per_additive.csv"))
    cov_df = _safe_read_csv(os.path.join(grid_dir, "chemical_feature_coverage.csv"))
    coeff_df = _safe_read_csv(os.path.join(grid_dir, "chemical_fusion_coefficients.csv"))

    run_dirs = sorted(
        {
            os.path.dirname(p)
            for p in glob.glob(
                os.path.join(grid_dir, "runs", "**", "summary.json"), recursive=True
            )
        }
    )

    candidates = [
        (
            "r2_comparison",
            plot_metric_bars(
                summary_df, "r2_mean", "r2_seed_std", "R² (mean ± seed SD)", "R²",
                os.path.join(out_dir, "fig_r2_comparison.png"),
            ),
        ),
        (
            "mae_comparison",
            plot_metric_bars(
                summary_df, "mae_mean", None, "MAE (original yield units)", "MAE",
                os.path.join(out_dir, "fig_mae_comparison.png"),
            ),
        ),
        (
            "rmse_comparison",
            plot_metric_bars(
                summary_df, "rmse_mean", None, "RMSE (original yield units)", "RMSE",
                os.path.join(out_dir, "fig_rmse_comparison.png"),
            ),
        ),
        (
            "paired_diff",
            plot_paired_differences(
                paired_df, os.path.join(out_dir, "fig_paired_differences.png")
            ),
        ),
        (
            "per_additive",
            plot_per_additive_errors(
                per_add_df, os.path.join(out_dir, "fig_per_additive_error.png")
            ),
        ),
        (
            "fusion_coeffs",
            plot_fusion_evolution(
                coeff_df, "alpha", "Scalar α", "Fusion Coefficient",
                os.path.join(out_dir, "fig_fusion_coefficients.png"),
            ),
        ),
        (
            "branch_rel_norms",
            plot_fusion_evolution(
                coeff_df, "reactant_mean_rel_norm", "||α·h_b|| / ||h_g||",
                "Reactant Rel Norm", os.path.join(out_dir, "fig_branch_rel_norms.png"),
            ),
        ),
        (
            "training_curves",
            plot_training_curves(run_dirs, os.path.join(out_dir, "fig_training_curves.png")),
        ),
        (
            "accuracy_vs_cost",
            plot_accuracy_vs_cost(summary_df, os.path.join(out_dir, "fig_accuracy_vs_cost.png")),
        ),
        (
            "parity",
            plot_parity(run_dirs, os.path.join(out_dir, "fig_parity.png")),
        ),
    ]
    artifacts = {k: v for k, v in candidates if v is not None}
    artifacts["summary_report"] = _write_summary_report(
        out_dir, per_split_df, summary_df, paired_df, cov_df
    )
    return artifacts


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Analyze G16 Chemical Feature Fusion grid outputs."
    )
    parser.add_argument("--grid-dir", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args(argv)
    artifacts = analyze_grid_directory(args.grid_dir, args.out)
    print("Generated %d analysis artifacts in %s" % (len(artifacts), args.out))


if __name__ == "__main__":
    main()
