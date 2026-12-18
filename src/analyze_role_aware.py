"""Reproducible result analysis, summary tables, and publication-quality figures.

Reads completed ``run_role_aware_grid.py`` outputs and produces comparison
tables, paired seed-difference summaries, per-additive/per-substrate error
breakdowns, and clearly labeled role-pair diagnostic heatmaps (explicitly
distinguishing learned representation norms, learned gates, scalar head
contributions, and controlled ablation deltas).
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

from role_assignment import ChemicalRole, BHRoleAssigner  # noqa: E402


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table without extra deps."""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        cols = [str(c) for c in df.columns]
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        rows = [
            "| " + " | ".join(str(v) for v in row) + " |"
            for row in df.itertuples(index=False, name=None)
        ]
        return "\n".join([header, sep] + rows)


def _safe_read_csv(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _save_fig(fig: plt.Figure, out_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_metric_bars(
    summary_df: pd.DataFrame,
    metric_col: str,
    err_col: Optional[str],
    ylabel: str,
    title: str,
    out_path: str,
) -> Optional[str]:
    """Bar chart comparing architectures across datasets with optional seed SD bars."""
    if summary_df.empty or metric_col not in summary_df.columns:
        return None
    datasets = sorted(summary_df["dataset"].unique())
    exps = list(dict.fromkeys(summary_df["experiment_id"].tolist()))
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(max(5, 4.2 * len(datasets)), 4.0), squeeze=False
    )
    for idx, ds in enumerate(datasets):
        ax = axes[0, idx]
        sub = summary_df[summary_df["dataset"] == ds].set_index("experiment_id")
        vals = [sub.loc[e, metric_col] if e in sub.index else np.nan for e in exps]
        errs = None
        if err_col and err_col in sub.columns:
            errs = [
                0.0 if (e not in sub.index or pd.isna(sub.loc[e, err_col]))
                else float(sub.loc[e, err_col])
                for e in exps
            ]
        x = np.arange(len(exps))
        ax.bar(x, vals, yerr=errs, capsize=3, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(exps, rotation=35, ha="right", fontsize=8)
        ax.set_title("%s (%s)" % (title, ds))
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    return _save_fig(fig, out_path)


def plot_paired_differences(paired_df: pd.DataFrame, out_path: str) -> Optional[str]:
    """Plot paired candidate-minus-BASE R2 deltas with sample SD across seeds."""
    if paired_df.empty:
        return None
    sub = paired_df[paired_df["experiment_id"] != paired_df["baseline_id"]].copy()
    if sub.empty:
        return None
    labels = [
        "%s | %s | %s" % (r["dataset"], r["split"], r["experiment_id"])
        for _, r in sub.iterrows()
    ]
    vals = sub["delta_r2_mean"].to_numpy(dtype=float)
    errs = sub["delta_r2_std"].fillna(0.0).to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(labels) + 2), 4.2))
    y = np.arange(len(labels))
    colors = ["#2b7bba" if v >= 0 else "#c44e52" for v in vals]
    ax.barh(y, vals, xerr=errs, color=colors, capsize=3, alpha=0.85)
    ax.axvline(0.0, color="black", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Paired ΔR² vs BASE (mean ± seed SD)")
    ax.set_title("Paired Improvement Relative to BASE")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    return _save_fig(fig, out_path)


def plot_parity_and_residuals(
    run_dirs: Sequence[str], out_dir: str
) -> Dict[str, Optional[str]]:
    """Generate predicted-vs-observed parity and per-substrate/per-additive error plots."""
    pred_frames = []
    for rdir in run_dirs:
        pfile = os.path.join(rdir, "predictions.csv")
        if os.path.isfile(pfile):
            pred_frames.append(pd.read_csv(pfile))
    if not pred_frames:
        return {}
    df = pd.concat(pred_frames, ignore_index=True)
    generated: Dict[str, Optional[str]] = {}

    # 1. Parity plot (first 6 experiments)
    exps = list(dict.fromkeys(df["experiment_id"].tolist()))[:6]
    fig, axes = plt.subplots(
        1, len(exps), figsize=(3.6 * len(exps), 3.6), squeeze=False
    )
    for idx, eid in enumerate(exps):
        ax = axes[0, idx]
        sub = df[df["experiment_id"] == eid]
        ax.scatter(sub["true_yield"], sub["predicted_yield"], s=10, alpha=0.55)
        lo = min(sub["true_yield"].min(), sub["predicted_yield"].min())
        hi = max(sub["true_yield"].max(), sub["predicted_yield"].max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.0)
        ax.set_title(eid)
        ax.set_xlabel("Observed yield")
        if idx == 0:
            ax.set_ylabel("Predicted yield")
    generated["parity"] = _save_fig(fig, os.path.join(out_dir, "fig_parity.png"))

    # 2. BH per-substrate (aryl halide) error breakdown
    bh = df[df["dataset"].isin(["bh", "bh_ood"])].copy()
    if not bh.empty:
        assigner = BHRoleAssigner(validate_structure=True, allow_reordered=True)

        def _halide(rsmi: str) -> str:
            res = assigner.assign(rsmi)
            for smi, role in zip(res.reactant_smiles, res.reactant_roles):
                if role == ChemicalRole.ELECTROPHILE:
                    return smi
            return "unknown"

        bh["substrate"] = bh["reaction_smiles"].apply(_halide)
        sub_err = (
            bh.groupby(["substrate", "experiment_id"], as_index=False)["absolute_error"]
            .mean()
            .pivot(index="substrate", columns="experiment_id", values="absolute_error")
        )
        sub_err.to_csv(os.path.join(out_dir, "per_substrate_mae.csv"))
        fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(sub_err.columns) + 4), max(4, 0.35 * len(sub_err))))
        im = ax.imshow(sub_err.fillna(0.0).to_numpy(), aspect="auto", cmap="YlOrRd")
        ax.set_yticks(np.arange(len(sub_err.index)))
        ax.set_yticklabels(sub_err.index, fontsize=7)
        ax.set_xticks(np.arange(len(sub_err.columns)))
        ax.set_xticklabels(sub_err.columns, rotation=35, ha="right", fontsize=8)
        ax.set_title("Mean Absolute Error by BH Substrate (Aryl Halide)")
        fig.colorbar(im, ax=ax, label="MAE (pp)")
        generated["per_substrate"] = _save_fig(
            fig, os.path.join(out_dir, "fig_per_substrate_error.png")
        )
    return generated


def plot_per_additive_errors(per_add_df: pd.DataFrame, out_path: str) -> Optional[str]:
    """Heatmap of MAE by BH additive across experiments."""
    if per_add_df.empty:
        return None
    piv = per_add_df.pivot_table(
        index="additive_smiles", columns="experiment_id", values="mae", aggfunc="mean"
    )
    if piv.empty:
        return None
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(piv.columns) + 4), max(4, 0.35 * len(piv))))
    im = ax.imshow(piv.fillna(0.0).to_numpy(), aspect="auto", cmap="YlOrRd")
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels(piv.index, fontsize=7)
    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_xticklabels(piv.columns, rotation=35, ha="right", fontsize=8)
    ax.set_title("Mean Absolute Error per BH Additive")
    fig.colorbar(im, ax=ax, label="MAE (pp)")
    return _save_fig(fig, out_path)


def plot_role_pair_heatmap(
    inter_df: pd.DataFrame,
    value_col: str,
    label: str,
    out_path: str,
) -> Optional[str]:
    """Role-pair matrix heatmap explicitly labeled by diagnostic quantity type."""
    if inter_df.empty or value_col not in inter_df.columns:
        return None
    sub = inter_df.dropna(subset=[value_col])
    if sub.empty:
        return None
    piv = sub.pivot_table(
        index="role_pair_name", columns="experiment_id", values=value_col, aggfunc="mean"
    )
    if piv.empty:
        return None
    fig, ax = plt.subplots(figsize=(max(6, 0.8 * len(piv.columns) + 4), max(4, 0.32 * len(piv))))
    im = ax.imshow(piv.fillna(0.0).to_numpy(), aspect="auto", cmap="viridis")
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels(piv.index, fontsize=7)
    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_xticklabels(piv.columns, rotation=35, ha="right", fontsize=8)
    ax.set_title("%s (Learned Representation Diagnostic — Not Causal)" % label)
    fig.colorbar(im, ax=ax, label=label)
    return _save_fig(fig, out_path)


def plot_loss_curves(run_dirs: Sequence[str], out_path: str) -> Optional[str]:
    """Overlay training and inner-validation loss curves by experiment."""
    curves: Dict[str, List[pd.DataFrame]] = {}
    for rdir in run_dirs:
        lfile = os.path.join(rdir, "loss.csv")
        sfile = os.path.join(rdir, "summary.json")
        if not (os.path.isfile(lfile) and os.path.isfile(sfile)):
            continue
        ldf = pd.read_csv(lfile)
        if ldf.empty:
            continue
        eid = str(pd.read_json(sfile, typ="series").get("experiment_id", "run"))
        curves.setdefault(eid, []).append(ldf)
    if not curves:
        return None
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for eid, dfs in sorted(curves.items()):
        merged = pd.concat(dfs, ignore_index=True).groupby("epoch", as_index=False).mean()
        ax.plot(merged["epoch"], merged["train_loss"], label="%s (train)" % eid)
        if "val_loss" in merged.columns and merged["val_loss"].notna().any():
            v = merged.dropna(subset=["val_loss"])
            ax.plot(
                v["epoch"],
                v["val_loss"],
                linestyle="--",
                label="%s (val)" % eid,
            )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Scaled MSE Loss")
    ax.set_title("Training and Validation Loss Curves")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.35)
    return _save_fig(fig, out_path)


def plot_params_and_efficiency(summary_df: pd.DataFrame, out_dir: str) -> Dict[str, Optional[str]]:
    """Plot trainable parameter count vs R2 and runtime comparison."""
    out: Dict[str, Optional[str]] = {}
    if summary_df.empty:
        return out
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for ds, grp in summary_df.groupby("dataset"):
        ax.scatter(
            grp["trainable_parameters"] / 1e6,
            grp["r2_mean"],
            label=ds,
            s=55,
            alpha=0.85,
        )
        for _, row in grp.iterrows():
            ax.annotate(
                str(row["experiment_id"]),
                (row["trainable_parameters"] / 1e6, row["r2_mean"]),
                fontsize=7,
                xytext=(3, 3),
                textcoords="offset points",
            )
    ax.set_xlabel("Trainable Parameters (Millions)")
    ax.set_ylabel("Mean R²")
    ax.set_title("Parameter Count vs Predictive Performance")
    ax.legend()
    ax.grid(alpha=0.35)
    out["params_vs_r2"] = _save_fig(fig, os.path.join(out_dir, "fig_params_vs_r2.png"))

    out["runtime"] = plot_metric_bars(
        summary_df,
        metric_col="train_runtime_sec_mean",
        err_col=None,
        ylabel="Mean Train Runtime (s)",
        title="Training Runtime",
        out_path=os.path.join(out_dir, "fig_runtime.png"),
    )
    return out


def analyze_grid_directory(grid_dir: str, out_dir: str) -> Dict[str, str]:
    """Generate all summary tables and figures from a completed grid output folder."""
    os.makedirs(out_dir, exist_ok=True)
    summary_df = _safe_read_csv(os.path.join(grid_dir, "role_aware_summary.csv"))
    per_split_df = _safe_read_csv(os.path.join(grid_dir, "role_aware_per_split.csv"))
    paired_df = _safe_read_csv(os.path.join(grid_dir, "role_aware_paired_differences.csv"))
    per_add_df = _safe_read_csv(os.path.join(grid_dir, "role_aware_per_additive.csv"))
    inter_df = _safe_read_csv(os.path.join(grid_dir, "role_aware_interaction_summary.csv"))

    run_dirs = sorted(
        {
            os.path.dirname(p)
            for p in glob.glob(
                os.path.join(grid_dir, "runs", "**", "summary.json"), recursive=True
            )
        }
    )

    artifacts: Dict[str, str] = {}
    for key, path in [
        (
            "r2_comparison",
            plot_metric_bars(
                summary_df,
                "r2_mean",
                "r2_seed_std",
                "R² (mean ± seed SD)",
                "R² Comparison",
                os.path.join(out_dir, "fig_r2_comparison.png"),
            ),
        ),
        (
            "mae_comparison",
            plot_metric_bars(
                summary_df,
                "mae_mean",
                None,
                "MAE (original yield units)",
                "MAE Comparison",
                os.path.join(out_dir, "fig_mae_comparison.png"),
            ),
        ),
        (
            "rmse_comparison",
            plot_metric_bars(
                summary_df,
                "rmse_mean",
                None,
                "RMSE (original yield units)",
                "RMSE Comparison",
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
            "pair_norm_heatmap",
            plot_role_pair_heatmap(
                inter_df,
                "mean_pair_norm",
                "Learned Pair Representation Norm",
                os.path.join(out_dir, "fig_role_pair_norms.png"),
            ),
        ),
        (
            "pair_gate_heatmap",
            plot_role_pair_heatmap(
                inter_df,
                "mean_gate",
                "Learned Role-Pair Gate",
                os.path.join(out_dir, "fig_role_pair_gates.png"),
            ),
        ),
        (
            "pair_scalar_heatmap",
            plot_role_pair_heatmap(
                inter_df,
                "mean_scalar_contrib",
                "Explicit Scalar Pair Contribution (H2)",
                os.path.join(out_dir, "fig_role_pair_scalars.png"),
            ),
        ),
        (
            "loss_curves",
            plot_loss_curves(run_dirs, os.path.join(out_dir, "fig_loss_curves.png")),
        ),
    ]:
        if path is not None:
            artifacts[key] = path

    for k, v in plot_parity_and_residuals(run_dirs, out_dir).items():
        if v is not None:
            artifacts[k] = v
    for k, v in plot_params_and_efficiency(summary_df, out_dir).items():
        if v is not None:
            artifacts[k] = v

    # Reproducible Markdown summary table
    md_path = os.path.join(out_dir, "summary_report.md")
    lines = ["# Role-Aware Experiment Analysis Summary\n"]
    if not summary_df.empty:
        lines.append("## Aggregate Metrics\n")
        lines.append(_df_to_markdown(summary_df))
        lines.append("\n")
    if not paired_df.empty:
        lines.append("## Paired Differences Relative to BASE\n")
        lines.append(_df_to_markdown(paired_df))
        lines.append("\n")
    if not per_split_df.empty:
        failed = per_split_df[per_split_df["status"] != "success"]
        lines.append(
            "Completed runs: %d / %d (failed: %d)\n"
            % (len(per_split_df) - len(failed), len(per_split_df), len(failed))
        )
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    artifacts["summary_report"] = md_path
    return artifacts


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Analyze Role-Aware grid results and generate figures."
    )
    parser.add_argument("--grid-dir", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args(argv)
    artifacts = analyze_grid_directory(args.grid_dir, args.out)
    print("Generated %d analysis artifacts in %s" % (len(artifacts), args.out))


if __name__ == "__main__":
    main()
