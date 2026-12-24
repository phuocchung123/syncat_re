"""Figures, Markdown report, vector PDF report, and AI handoff for R02-Extended.

Generates 12 publication-quality PNG+PDF figure pairs plus a multi-page PDF
research report using pure Matplotlib (zero new external dependencies).
"""

import json
import math
import os
import textwrap
from typing import Any, Dict, Sequence

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

POOL_COLORS = {"test3": "#c44e52", "test4": "#4c72b0"}


def _short_label(smi: str, max_len: int = 24) -> str:
    txt = str(smi)
    return txt if len(txt) <= max_len else txt[: max_len - 3] + "..."


def _fold_label(split_name: str, fold: int) -> str:
    return "%s-f%d" % (str(split_name).replace("test", "T"), int(fold))


def _save_pair(fig: plt.Figure, base_path_no_ext: str) -> Dict[str, str]:
    os.makedirs(os.path.dirname(os.path.abspath(base_path_no_ext)), exist_ok=True)
    png_path = base_path_no_ext + ".png"
    pdf_path = base_path_no_ext + ".pdf"
    fig.tight_layout()
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {"png": png_path, "pdf": pdf_path}


def _plot_fig01_fold_r2(
    fold_df: pd.DataFrame, blind_df: pd.DataFrame, ens_df: pd.DataFrame, base: str
) -> Dict[str, str]:
    sub_f = fold_df[fold_df["pred_mode"] == "mc_clipped"].sort_values(["split", "fold"])
    sub_b = blind_df[
        (blind_df["pred_mode"] == "mc_clipped")
        & (blind_df["baseline_name"] == "context_mean")
        & (blind_df["row_type"] == "fold_mean")
    ]
    sub_e = ens_df[
        (ens_df["pred_mode"] == "mc_clipped") & (ens_df["row_type"] == "ensemble_equal_weight")
    ]
    labels = [_fold_label(r.split, r.fold) for r in sub_f.itertuples()]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    w = 0.27
    m0_vals = sub_f["r2_mean"].fillna(0.0).to_numpy(dtype=float)
    m0_err = sub_f["r2_std"].fillna(0.0).to_numpy(dtype=float)
    ax.bar(x - w, m0_vals, w, yerr=m0_err, capsize=3, color="#4c72b0", label="M0 mean ± seed SD")
    e_map = {(str(r.split), int(r.fold)): float(r.r2) for r in sub_e.itertuples()}
    b_map = {(str(r.split), int(r.fold)): float(r.baseline_r2) for r in sub_b.itertuples()}
    e_vals = [e_map.get((str(r.split), int(r.fold)), np.nan) for r in sub_f.itertuples()]
    b_vals = [b_map.get((str(r.split), int(r.fold)), np.nan) for r in sub_f.itertuples()]
    ax.bar(x, np.nan_to_num(e_vals, nan=0.0), w, color="#2ca02c", label="M0 3-seed ensemble")
    ax.bar(x + w, np.nan_to_num(b_vals, nan=0.0), w, color="#999999", label="Additive-blind ctx mean")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Grouped Validation R² (MC-30 clipped)")
    ax.set_title("1. Cross-Fold R²: M0 vs 3-Seed Ensemble vs Additive-Blind Context Mean")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    return _save_pair(fig, base)


def _plot_fig02_three_way_bias(decomp_df: pd.DataFrame, base: str) -> Dict[str, str]:
    sub = decomp_df[
        (decomp_df["pred_mode"] == "mc_clipped") & (decomp_df["row_type"] == "fold_mean")
    ].sort_values(["split", "fold"])
    labels = [_fold_label(r.split, r.fold) for r in sub.itertuples()]
    x = np.arange(len(labels))
    g_b = sub["sse_global_bias"].to_numpy(dtype=float)
    a_d = sub["sse_additive_deviation"].to_numpy(dtype=float)
    rem = sub["sse_remaining"].to_numpy(dtype=float)
    tot_bf = sub["total_bias_fraction"].to_numpy(dtype=float) * 100.0
    fig, ax = plt.subplots(figsize=(8.6, 4.7))
    ax.bar(x, g_b, color="#8c2d04", label="Global bias (N·b_global²)")
    ax.bar(x, a_d, bottom=g_b, color="#e6550d", label="Additive-specific dev (Σ n_a(b_a−b_global)²)")
    ax.bar(x, rem, bottom=g_b + a_d, color="#4c72b0", label="Within-additive remaining")
    vmax = float(np.max(g_b + a_d + rem)) if len(sub) else 1.0
    for i in range(len(sub)):
        ax.text(
            i, g_b[i] + a_d[i] + rem[i] + 0.015 * vmax,
            "%.1f%%\nbias" % tot_bf[i], ha="center", va="bottom", fontsize=7.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Mean Squared Error Sum (yield pts²)")
    ax.set_title("2. Three-Way Bias Decomposition Across All Six Grouped Folds (MC-30)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    return _save_pair(fig, base)


def _plot_fig03_per_add_bias(add_sum_df: pd.DataFrame, base: str) -> Dict[str, str]:
    sub = add_sum_df[add_sum_df["pred_mode"] == "mc_clipped"].sort_values("mean_signed_error")
    fig, ax = plt.subplots(figsize=(8.8, max(6.0, 0.25 * len(sub) + 1.5)))
    y = np.arange(len(sub))
    colors = [POOL_COLORS.get(str(s), "#555555") for s in sub["split"]]
    errs = sub["bias_std_across_seeds"].fillna(0.0).to_numpy(dtype=float)
    ax.barh(y, sub["mean_signed_error"], xerr=errs, color=colors, capsize=2.5, alpha=0.88)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ylabs = [
        "%s | %s" % (_fold_label(r.split, r.fold), _short_label(r.additive_smiles, 26))
        for r in sub.itertuples()
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(ylabs, fontsize=6.5)
    ax.set_xlabel("Mean signed error (pred − true, yield pts) ± seed SD")
    ax.set_title("3. Per-Additive Systematic Bias Across All Pool-Additive Pairs (MC-30)")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=POOL_COLORS["test3"], label="Test 3 pool"),
        plt.Rectangle((0, 0), 1, 1, color=POOL_COLORS["test4"], label="Test 4 pool"),
    ]
    ax.legend(handles=handles, fontsize=8, loc="best")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    return _save_pair(fig, base)


def _plot_fig04_extrapolation(extrap_df: pd.DataFrame, base: str) -> Dict[str, str]:
    sub = extrap_df[extrap_df["pred_mode"] == "mc_clipped"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))
    ax0, ax1 = axes
    for sp, grp in sub.groupby("split", sort=True):
        ax0.scatter(
            grp["mean_true_yield"], grp["mean_pred_yield"],
            c=POOL_COLORS.get(str(sp), "#444"), s=42, alpha=0.85, label=str(sp),
        )
        ax1.scatter(
            grp["distance_outside_train_range"], grp["abs_mean_signed_error"],
            c=POOL_COLORS.get(str(sp), "#444"), s=42, alpha=0.85, label=str(sp),
        )
    if not sub.empty:
        lo = float(min(sub["mean_true_yield"].min(), sub["mean_pred_yield"].min())) - 2.0
        hi = float(max(sub["mean_true_yield"].max(), sub["mean_pred_yield"].max())) + 2.0
        ax0.plot([lo, hi], [lo, hi], "k--", linewidth=1.0, label="y = x")
        t_lo = float(sub["train_add_mean_min"].median())
        t_hi = float(sub["train_add_mean_max"].median())
        ax0.axvspan(t_lo, t_hi, color="#bbbbbb", alpha=0.22, label="Median train add. range")
    ax0.set_xlabel("Additive true mean yield (%)")
    ax0.set_ylabel("M0 predicted mean yield (%)")
    ax0.set_title("A. Additive Mean Yield Compression")
    ax0.legend(fontsize=7.5)
    ax0.grid(alpha=0.3)
    ax1.set_xlabel("Distance outside train additive mean range (pts)")
    ax1.set_ylabel("|Mean signed error| (yield pts)")
    ax1.set_title("B. Extrapolation Distance vs |Additive Bias|")
    ax1.legend(fontsize=7.5)
    ax1.grid(alpha=0.3)
    fig.suptitle("4. Training-Distribution Extrapolation Across All Validation Additives")
    return _save_pair(fig, base)


def _plot_fig05_matched_pairs(pair_df: pd.DataFrame, base: str) -> Dict[str, str]:
    sub = pair_df[
        (pair_df["pred_mode"] == "mc_clipped") & (pair_df["row_type"] == "ensemble_equal_weight")
    ].sort_values(["split", "fold"])
    labels = [_fold_label(r.split, r.fold) for r in sub.itertuples()]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1))
    w = 0.36
    axes[0].bar(x - w / 2, sub["actual_mean_abs_diff"], w, color="#333333", label="Actual |Δy|")
    axes[0].bar(x + w / 2, sub["pred_mean_abs_diff"], w, color="#4c72b0", label="Pred |Δy|")
    axes[0].set_title("Mean |Δy| (yield pts)")
    axes[0].legend(fontsize=7.5)
    axes[1].bar(x, sub["diff_rmse"], color="#dd8452")
    axes[1].set_title("Matched Difference RMSE")
    axes[2].bar(x, sub["correct_ordering_acc"], color="#55a868")
    axes[2].axhline(0.5, color="black", linestyle="--", linewidth=0.9, label="Chance")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].set_title("Ordering Accuracy (non-tied)")
    axes[2].legend(fontsize=7.5)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8, rotation=20)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.suptitle("5. Matched-Additive Sensitivity (3-Seed Ensemble, MC-30 Clipped)")
    return _save_pair(fig, base)


def _plot_fig06_eta2(
    hal_df: pd.DataFrame, lig_df: pd.DataFrame, base_df: pd.DataFrame, base: str
) -> Dict[str, str]:
    parts = []
    for df in (hal_df, lig_df, base_df):
        sub = df[
            (df["row_type"] == "decomposition")
            & (df["pred_mode"] == "mc_clipped")
            & (df["seed"] == "ensemble_mean")
        ]
        parts.append(sub)
    comb = pd.concat(parts, ignore_index=True)
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    if comb.empty:
        ax.text(0.5, 0.5, "No interaction decomposition rows", ha="center", va="center")
        ax.axis("off")
        return _save_pair(fig, base)
    order_t = [
        "additive_x_aryl_halide",
        "additive_x_halide_family",
        "additive_x_ligand",
        "additive_x_base",
    ]
    comb["fold_tag"] = [_fold_label(r.split, r.fold) for r in comb.itertuples()]
    piv = comb.pivot(index="fold_tag", columns="interaction_type", values="eta2_interaction")
    cols = [c for c in order_t if c in piv.columns]
    if piv.empty or not cols:
        ax.text(0.5, 0.5, "No interaction columns available", ha="center", va="center")
        ax.axis("off")
        return _save_pair(fig, base)
    piv = piv[cols].sort_index()
    x = np.arange(len(piv.index))
    w = 0.2
    pal = ["#c44e52", "#dd8452", "#4c72b0", "#55a868"]
    for idx, col in enumerate(cols):
        ax.bar(
            x + (idx - (len(cols) - 1) / 2.0) * w,
            piv[col].fillna(0.0).to_numpy(dtype=float),
            w, color=pal[idx % len(pal)], label=col.replace("additive_x_", "add × "),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(piv.index.tolist(), fontsize=9)
    ax.set_ylabel("Interaction η² (unbalanced two-way ANOVA)")
    ax.set_title("6. Error Interaction Variance Shares Across All Six Folds (MC-30 Ensemble)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    return _save_pair(fig, base)


def _plot_fig07_halide_amplification(
    hal_df: pd.DataFrame, amp_df: pd.DataFrame, base: str
) -> Dict[str, str]:
    fam = hal_df[
        (hal_df["interaction_type"] == "additive_x_halide_family")
        & (hal_df["row_type"] == "cell")
        & (hal_df["pred_mode"] == "mc_clipped")
        & (hal_df["seed"] == "ensemble_mean")
    ].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    if not fam.empty:
        grp = fam.groupby(["partner_value"])["mean_signed_error"].apply(lambda s: float(np.mean(np.abs(s))))
        fams = [f for f in ("Cl", "Br", "I") if f in grp.index]
        axes[0].bar(fams, [grp[f] for f in fams], color=["#4c72b0", "#dd8452", "#c44e52"])
        axes[0].set_ylabel("Mean |cell signed error| (yield pts)")
        axes[0].set_title("A. Mean |Bias| by Halide Family (all add-pool pairs)")
        axes[0].grid(axis="y", linestyle="--", alpha=0.3)
    if not amp_df.empty:
        sub_a = amp_df[amp_df["pred_mode"] == "mc_clipped"]
        for sp, g in sub_a.groupby("split", sort=True):
            axes[1].scatter(
                g["train_halide_mean_yield"], g["cell_mean_signed_error"],
                c=POOL_COLORS.get(str(sp), "#444"), s=14, alpha=0.35, label=str(sp),
            )
        axes[1].axhline(0.0, color="black", linewidth=0.8)
        axes[1].set_xlabel("Train-only aryl-halide mean yield (%)")
        axes[1].set_ylabel("Additive × halide cell bias (pred − true)")
        axes[1].set_title("B. Cell Bias vs Halide Reactivity Baseline")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.3)
    fig.suptitle("7. Halide-Family Error Amplification (Multiplicative Inhibition Check)")
    return _save_pair(fig, base)


def _plot_fig08_similarity_local(sim_df: pd.DataFrame, base: str) -> Dict[str, str]:
    sub = sim_df[sim_df["parse_ok"].astype(bool)].copy()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))
    specs = (
        ("max_tanimoto_bit", "Max Morgan Tanimoto to train"),
        ("mean_top3_tanimoto_bit", "Mean top-3 Morgan Tanimoto"),
        ("ring_heteroatom_charge_diff", "Isoxazole |q_O − q_N| (Gasteiger)"),
    )
    for ax, (col, xlab) in zip(axes, specs):
        if col in sub.columns and "mean_rmse" in sub.columns:
            for sp, g in sub.groupby("split", sort=True):
                ax.scatter(
                    g[col], g["mean_rmse"],
                    c=POOL_COLORS.get(str(sp), "#444"), s=38, alpha=0.82, label=str(sp),
                )
        ax.set_xlabel(xlab)
        ax.set_ylabel("Additive RMSE (yield pts)")
        ax.legend(fontsize=7.5)
        ax.grid(alpha=0.3)
    fig.suptitle("8. Similarity & Local Isoxazole Charge vs Error (Exploratory)")
    return _save_pair(fig, base)


def _plot_fig09_cross_pool(cross_df: pd.DataFrame, base: str) -> Dict[str, str]:
    sub = cross_df[cross_df["pred_mode"] == "mc_clipped"].copy()
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    if not sub.empty:
        ax.scatter(sub["test3_bias"], sub["test4_bias"], s=65, color="#8172b3", alpha=0.88)
        for _, r in sub.iterrows():
            ax.annotate(
                _short_label(str(r["additive_smiles"]), 18),
                (r["test3_bias"], r["test4_bias"]),
                fontsize=7, xytext=(4, 4), textcoords="offset points",
            )
        lo = float(min(sub["test3_bias"].min(), sub["test4_bias"].min())) - 2.0
        hi = float(max(sub["test3_bias"].max(), sub["test4_bias"].max())) + 2.0
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.0, label="y = x")
        ax.axhline(0.0, color="gray", linewidth=0.7)
        ax.axvline(0.0, color="gray", linewidth=0.7)
    ax.set_xlabel("Test 3 pool mean signed error (pred − true)")
    ax.set_ylabel("Test 4 pool mean signed error (pred − true)")
    ax.set_title("9. Cross-Pool Bias Consistency on Shared Additives (n=%d)" % len(sub))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.35)
    return _save_pair(fig, base)


def _plot_fig10_seed_ensemble(ens_df: pd.DataFrame, base: str) -> Dict[str, str]:
    sub = ens_df[ens_df["pred_mode"] == "mc_clipped"].copy()
    indiv = sub[sub["row_type"] == "individual_seed"].sort_values(["split", "fold", "seed"])
    ens = sub[sub["row_type"] == "ensemble_equal_weight"].sort_values(["split", "fold"])
    folds = [(str(r.split), int(r.fold)) for r in ens.itertuples()]
    labels = [_fold_label(s, f) for s, f in folds]
    x = np.arange(len(folds))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    for i, (s, f) in enumerate(folds):
        g = indiv[(indiv["split"] == s) & (indiv["fold"] == f)]
        axes[0].scatter([i] * len(g), g["r2"], color="#4c72b0", s=34, alpha=0.85, label="Seed" if i == 0 else "")
        axes[1].scatter(
            [i] * len(g), g["bias_fraction"] * 100.0,
            color="#dd8452", s=34, alpha=0.85, label="Seed" if i == 0 else "",
        )
    axes[0].plot(x, ens["r2"].to_numpy(dtype=float), "g-D", markersize=6, label="3-seed ensemble")
    axes[1].plot(
        x, ens["bias_fraction"].to_numpy(dtype=float) * 100.0,
        "k-D", markersize=6, label="3-seed ensemble",
    )
    axes[0].set_ylabel("R² (MC-30 clipped)")
    axes[0].set_title("A. Seed Spread vs Ensemble R²")
    axes[1].set_ylabel("Total Bias Fraction (%)")
    axes[1].set_title("B. Seed Spread vs Ensemble Bias Share")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.35)
    fig.suptitle("10. Training-Seed Variability vs Equal-Weight Ensemble")
    return _save_pair(fig, base)


def _plot_fig11_obs_pred_grid(ens_preds_df: pd.DataFrame, base: str) -> Dict[str, str]:
    folds = sorted({(str(r.split), int(r.fold)) for r in ens_preds_df.itertuples()})
    n_f = max(1, len(folds))
    ncols = min(3, n_f)
    nrows = int(math.ceil(n_f / float(ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.8 * nrows), squeeze=False)
    for idx, (sp, fld) in enumerate(folds):
        ax = axes[idx // ncols][idx % ncols]
        sub = ens_preds_df[(ens_preds_df["split"] == sp) & (ens_preds_df["fold"] == fld)]
        for add, grp in sub.groupby("additive_smiles", sort=True):
            ax.scatter(
                grp["true_yield"], grp["predicted_yield"],
                s=10, alpha=0.55, label=_short_label(str(add), 14),
            )
        ax.plot([0, 100], [0, 100], "k--", linewidth=0.9)
        ax.set_xlim(-2, 102)
        ax.set_ylim(-2, 102)
        ax.set_title(_fold_label(sp, fld), fontsize=9.5)
        ax.set_xlabel("Observed (%)")
        ax.set_ylabel("Predicted (%)")
        ax.grid(alpha=0.25)
    for idx in range(len(folds), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    fig.suptitle("11. Observed vs Predicted Yield Across All Six Grouped Folds (MC-30 Ensemble)")
    return _save_pair(fig, base)


def _plot_fig12_vs_blind(blind_df: pd.DataFrame, base: str) -> Dict[str, str]:
    sub = blind_df[
        (blind_df["pred_mode"] == "mc_clipped")
        & (blind_df["baseline_name"] == "context_mean")
        & (blind_df["row_type"] == "per_seed")
    ].sort_values(["split", "fold", "seed"])
    folds = sorted({(str(r.split), int(r.fold)) for r in sub.itertuples()})
    labels = [_fold_label(s, f) for s, f in folds]
    x = np.arange(len(folds))
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    for i, (s, f) in enumerate(folds):
        g = sub[(sub["split"] == s) & (sub["fold"] == f)]
        axes[0].scatter([i] * len(g), g["delta_r2_m0_minus_baseline"], color="#2ca02c", s=38, alpha=0.85)
        axes[1].scatter([i] * len(g), g["delta_rmse_m0_minus_baseline"], color="#c44e52", s=38, alpha=0.85)
    axes[0].axhline(0.0, color="black", linewidth=0.9)
    axes[1].axhline(0.0, color="black", linewidth=0.9)
    axes[0].set_ylabel("ΔR² (M0 − context mean; >0 helps)")
    axes[0].set_title("A. M0 Gain Over Additive-Blind Context Mean")
    axes[1].set_ylabel("ΔRMSE (M0 − context mean; <0 helps)")
    axes[1].set_title("B. RMSE Delta vs Context Mean")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.grid(alpha=0.35)
    fig.suptitle("12. Per-Seed Advantage of M0 Over Ignoring Unseen Additives")
    return _save_pair(fig, base)


def generate_all_r02_ext_figures(
    out_dir: str, tables: Dict[str, pd.DataFrame]
) -> Dict[str, Dict[str, str]]:
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    return {
        "fig_01": _plot_fig01_fold_r2(
            tables["metrics_per_fold"], tables["additive_blind_comparison"],
            tables["ensemble_comparison"], os.path.join(fig_dir, "fig_01_fold_and_pool_r2_summary"),
        ),
        "fig_02": _plot_fig02_three_way_bias(
            tables["bias_decomposition"], os.path.join(fig_dir, "fig_02_global_vs_additive_bias_decomp"),
        ),
        "fig_03": _plot_fig03_per_add_bias(
            tables["metrics_per_additive_summary"],
            os.path.join(fig_dir, "fig_03_per_additive_signed_bias_all_folds"),
        ),
        "fig_04": _plot_fig04_extrapolation(
            tables["extrapolation_analysis"], os.path.join(fig_dir, "fig_04_extrapolation_distance_vs_error"),
        ),
        "fig_05": _plot_fig05_matched_pairs(
            tables["matched_pair_metrics"], os.path.join(fig_dir, "fig_05_matched_pair_sensitivity_all_folds"),
        ),
        "fig_06": _plot_fig06_eta2(
            tables["additive_halide_interactions"], tables["additive_ligand_interactions"],
            tables["additive_base_interactions"], os.path.join(fig_dir, "fig_06_interaction_eta2_comparison"),
        ),
        "fig_07": _plot_fig07_halide_amplification(
            tables["additive_halide_interactions"], tables["halide_amplification"],
            os.path.join(fig_dir, "fig_07_halide_family_bias_and_amplification"),
        ),
        "fig_08": _plot_fig08_similarity_local(
            tables["molecular_similarity"], os.path.join(fig_dir, "fig_08_similarity_and_local_structure_vs_error"),
        ),
        "fig_09": _plot_fig09_cross_pool(
            tables["cross_pool_overlap"], os.path.join(fig_dir, "fig_09_cross_pool_shared_additive_comparison"),
        ),
        "fig_10": _plot_fig10_seed_ensemble(
            tables["ensemble_comparison"], os.path.join(fig_dir, "fig_10_seed_vs_ensemble_across_folds"),
        ),
        "fig_11": _plot_fig11_obs_pred_grid(
            tables["ensemble_predictions"], os.path.join(fig_dir, "fig_11_observed_vs_predicted_6fold_grid"),
        ),
        "fig_12": _plot_fig12_vs_blind(
            tables["additive_blind_comparison"], os.path.join(fig_dir, "fig_12_m0_vs_additive_blind_delta"),
        ),
    }


def _df_to_md(df: pd.DataFrame, max_rows: int = 80) -> str:
    if df.empty:
        return "_No rows._"
    sub = df.head(max_rows)
    cols = [str(c) for c in sub.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in sub.itertuples(index=False, name=None):
        vals = ["%.4f" % v if isinstance(v, float) and math.isfinite(v) else str(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _render_text_page(pdf: PdfPages, title: str, paragraphs: Sequence[str]) -> None:
    fig = plt.figure(figsize=(11.0, 8.5))
    fig.text(0.05, 0.93, title, fontsize=14, fontweight="bold", va="top")
    y = 0.87
    for para in paragraphs:
        wrapped = textwrap.wrap(para, width=116) or [""]
        block = "\n".join(wrapped)
        fig.text(0.05, y, block, fontsize=8.5, family="monospace", va="top")
        y -= 0.0175 * len(wrapped) + 0.016
        if y < 0.06:
            pdf.savefig(fig)
            plt.close(fig)
            fig = plt.figure(figsize=(11.0, 8.5))
            fig.text(0.05, 0.93, title + " (cont.)", fontsize=12, fontweight="bold", va="top")
            y = 0.87
    pdf.savefig(fig)
    plt.close(fig)


def _render_table_page(pdf: PdfPages, title: str, df: pd.DataFrame, cols: Sequence[str]) -> None:
    keep = [c for c in cols if c in df.columns]
    sub = df[keep].head(30).copy()
    if sub.empty:
        _render_text_page(pdf, title, ["No rows available."])
        return
    disp = []
    for row in sub.itertuples(index=False, name=None):
        disp.append(
            [
                "%.4f" % v if isinstance(v, float) and math.isfinite(v) else _short_label(str(v), 22)
                for v in row
            ]
        )
    fig, ax = plt.subplots(figsize=(11.0, 8.5))
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=16)
    tbl = ax.table(cellText=disp, colLabels=keep, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(6.8)
    tbl.scale(1.0, 1.32)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _render_image_page(pdf: PdfPages, title: str, png_path: str) -> None:
    if not os.path.isfile(png_path):
        return
    img = plt.imread(png_path)
    fig, ax = plt.subplots(figsize=(11.0, 8.5))
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def write_r02_ext_reports(
    out_dir: str,
    tables: Dict[str, pd.DataFrame],
    figures: Dict[str, Dict[str, str]],
    summary_payload: Dict[str, Any],
    manifest_df: pd.DataFrame = None,
) -> Dict[str, str]:
    """Write Markdown research report, vector PDF report, and AI handoff Markdown."""
    md_path = os.path.join(out_dir, "r02_extended_research_report.md")
    pdf_path = os.path.join(out_dir, "r02_extended_research_report.pdf")
    ai_path = os.path.join(out_dir, "r02_extended_ai_handoff.md")

    fold_mc = tables["metrics_per_fold"][tables["metrics_per_fold"]["pred_mode"] == "mc_clipped"]
    decomp_mc = tables["bias_decomposition"][
        (tables["bias_decomposition"]["pred_mode"] == "mc_clipped")
        & (tables["bias_decomposition"]["row_type"] == "fold_mean")
    ]
    blind_mc = tables["additive_blind_comparison"][
        (tables["additive_blind_comparison"]["pred_mode"] == "mc_clipped")
        & (tables["additive_blind_comparison"]["baseline_name"] == "context_mean")
        & (tables["additive_blind_comparison"]["row_type"] == "fold_mean")
    ]
    pair_mc = tables["matched_pair_metrics"][
        (tables["matched_pair_metrics"]["pred_mode"] == "mc_clipped")
        & (tables["matched_pair_metrics"]["row_type"] == "ensemble_equal_weight")
    ]
    hyp_df = tables["hypothesis_evaluation"]
    rank_df = tables["direction_ranking"]
    rec_top = rank_df.iloc[0]["direction_id"] if not rank_df.empty else "PENDING"

    md_lines = [
        "# R02-Extended — Cross-Fold BH OOD Additive Error Diagnosis Report",
        "",
        "> **Scope:** `M0` (`D-MPNN + G16`, Step 1 recipe, `1,453,057` params), BH OOD `test3` & `test4`,",
        "> 6 grouped inner folds (`0, 1, 2`), seeds `42, 43, 44`. `final_test=False` (outer test locked).",
        "> Signed error convention: `e_i = predicted_yield_i - true_yield_i` (`+` = overprediction).",
        "> Bias decomposition is strictly diagnostic; zero validation offsets are applied to predictions.",
        "> **Runs verified:** %d (unique folds: %d)." % (
            summary_payload["n_runs"], summary_payload["n_folds_covered"],
        ),
        "",
        "## 1. Per-Fold Regression Performance (`mc_clipped`)",
        _df_to_md(fold_mc[[
            "split", "fold", "n_seeds", "n_eval", "r2_mean", "r2_std",
            "mae_mean", "rmse_mean", "pearson_mean", "train_r2_last_mean",
        ]]),
        "",
        "## 2. Three-Way Bias Decomposition (`SSE_total = SSE_global_bias + SSE_add_dev + SSE_remaining`)",
        _df_to_md(decomp_mc[[
            "split", "fold", "sse_total", "sse_global_bias", "sse_additive_deviation",
            "sse_remaining", "global_bias_fraction", "additive_dev_fraction", "total_bias_fraction",
        ]]),
        "",
        "## 3. M0 vs Additive-Blind Context-Mean Baseline (`mc_clipped`, fold mean)",
        _df_to_md(blind_mc[[
            "split", "fold", "m0_r2", "baseline_r2", "delta_r2_m0_minus_baseline",
            "m0_rmse", "baseline_rmse", "delta_rmse_m0_minus_baseline",
        ]]),
        "",
        "## 4. Matched-Additive Sensitivity (`mc_clipped`, 3-seed ensemble)",
        _df_to_md(pair_mc[[
            "split", "fold", "n_matched_pairs", "actual_mean_abs_diff", "pred_mean_abs_diff",
            "amplitude_ratio", "diff_mae", "diff_rmse", "diff_pearson", "correct_ordering_acc",
        ]]),
        "",
        "## 5. Cross-Pool Shared Additives (`test3` vs `test4`)",
        _df_to_md(tables["cross_pool_overlap"][
            tables["cross_pool_overlap"]["pred_mode"] == "mc_clipped"
        ]),
        "",
        "## 6. Cross-Fold Hypothesis Evaluation",
        _df_to_md(hyp_df),
        "",
        "## 7. Next Research Direction Ranking (R09–R13)",
        _df_to_md(rank_df),
        "",
        "### Primary Recommendation: **%s**" % rec_top,
        "",
        "See `direction_ranking.csv` and `r02_extended_summary.json` for quantitative evidence links.",
        "Untested architectures remain `[hypothesis]` until validated on clean grouped CV with paired seeds.",
        "",
        "### Evidence Limits & Causation Caveat",
        "- The 12 shared additives between `test3` and `test4` clean pools mean the 34 pool-additive rows are",
        "  not 34 independent chemical samples; associations with similarity/descriptors are exploratory.",
        "- Cell-level bias vs halide baseline yield correlation is consistent with multiplicative/floor-constrained",
        "  inhibition but does not by itself prove catalytic mechanism.",
        "- `test3` fold 0 nominal `seed=42` shows CUDA nondeterminism across runs (`0.3029–0.3262`);",
        "  single-seed differences below `0.04` on hard folds should not be interpreted as signal.",
        "",
    ]
    if manifest_df is not None and not manifest_df.empty:
        md_lines.extend(["## 8. Progress Manifest Snapshot", _df_to_md(manifest_df, max_rows=30), ""])

    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(md_lines))

    # Build vector multi-page PDF report using Matplotlib PdfPages (zero extra dependencies)
    with PdfPages(pdf_path) as pdf:
        _render_text_page(
            pdf,
            "R02-Extended — Cross-Fold BH OOD Additive Error Diagnosis",
            [
                "Runs verified: %d across %d grouped inner folds | final_test=False | smoke=%s"
                % (summary_payload["n_runs"], summary_payload["n_folds_covered"], summary_payload["smoke"]),
                "Model: M0 (D-MPNN + G16, Step 1 recipe, 1,453,057 trainable parameters, unchanged).",
                "Primary direction recommendation: %s (see ranking matrix & rationale pages)." % rec_top,
                "All metrics computed from verified predictions.csv files; bias decomposition is diagnostic only.",
                "Cross-pool note: 12 additives shared between Test 3/4 clean pools; similarity stats exploratory.",
                "JSON summary keys: %s" % json.dumps({
                    "macro_r2_mc": summary_payload["macro_summary"].get("mc_clipped", {}).get("r2_fold_mean"),
                    "macro_bias_frac_mc": (
                        summary_payload["macro_summary"].get("mc_clipped", {}).get("total_bias_fraction_mean")
                    ),
                    "cross_pool_bias_pearson": summary_payload["cross_pool_stats"].get("bias_pearson_r"),
                    "primary_recommendation": rec_top,
                }),
            ],
        )
        _render_table_page(
            pdf, "Per-Fold Metrics (MC-30 Clipped)", fold_mc,
            ["split", "fold", "n_seeds", "n_eval", "r2_mean", "r2_std", "mae_mean", "rmse_mean", "pearson_mean"],
        )
        _render_table_page(
            pdf, "Three-Way Bias Decomposition (MC-30 Clipped)", decomp_mc,
            [
                "split", "fold", "sse_total", "sse_global_bias",
                "sse_additive_deviation", "sse_remaining", "total_bias_fraction",
            ],
        )
        _render_table_page(
            pdf, "M0 vs Additive-Blind Context Mean (MC-30)", blind_mc,
            ["split", "fold", "m0_r2", "baseline_r2", "delta_r2_m0_minus_baseline", "m0_rmse", "baseline_rmse"],
        )
        _render_table_page(
            pdf, "Hypothesis Evaluation Across Folds", hyp_df,
            ["hypothesis_id", "verdict", "key_metric", "supporting_evidence", "conflicting_evidence"],
        )
        _render_table_page(
            pdf, "Research Direction Ranking (R09-R13)", rank_df,
            ["rank", "direction_id", "name", "total_score", "evidence_fit", "complexity", "risk"],
        )
        for key in sorted(figures.keys()):
            _render_image_page(pdf, "Figure %s" % key, figures[key]["png"])

    # Build compact AI handoff report
    ai_lines = [
        "---",
        "schema: syncat-ai-handoff-v1",
        "experiment: r02_extended_crossfold",
        "n_runs: %d" % summary_payload["n_runs"],
        "n_folds_covered: %d" % summary_payload["n_folds_covered"],
        "final_test_locked: true",
        "smoke: %s" % str(summary_payload["smoke"]).lower(),
        "primary_recommendation: %s" % rec_top,
        "---",
        "",
        "# R02-Extended AI Handoff Summary",
        "",
        "## VERIFIED_SUMMARY_JSON",
        "```json",
        json.dumps(summary_payload, indent=2),
        "```",
        "",
        "## PER_FOLD_METRICS_MC_CLIPPED",
        _df_to_md(fold_mc[[
            "split", "fold", "n_seeds", "n_eval", "r2_mean", "r2_std", "mae_mean", "rmse_mean", "pearson_mean",
        ]]),
        "",
        "## BIAS_DECOMPOSITION_MC_CLIPPED",
        _df_to_md(decomp_mc[[
            "split", "fold", "global_bias_fraction", "additive_dev_fraction", "total_bias_fraction",
        ]]),
        "",
        "## HYPOTHESIS_VERDICTS",
        _df_to_md(hyp_df),
        "",
        "## DIRECTION_RANKING_R09_R13",
        _df_to_md(rank_df),
        "",
    ]
    with open(ai_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(ai_lines))

    return {"markdown": md_path, "pdf": pdf_path, "ai_handoff": ai_path}
