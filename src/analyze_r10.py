"""Analysis, PNG+PDF publication figures, reports, and archive builder for R10."""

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
from scipy.stats import pearsonr, spearmanr  # noqa: E402

from analyze_additive_errors import _atomic_csv_dump, _atomic_json_dump, _df_to_markdown, _short_label  # noqa: E402
from r10_experiment import ARMS, DIBENZYL_PAIR  # noqa: E402
from run_jepa_pilot import build_manifest_and_zip  # noqa: E402

ARM_LABELS = {
    "A_morgan": "A: Morgan (log1p, 2048d)",
    "B_ring_local": "B: Ring-local (120d)",
    "C_morgan_plus_ring_local": "C: Morgan + Ring-local (2168d)",
}
ARM_COLORS = {
    "A_morgan": "#4c72b0",
    "B_ring_local": "#dd8452",
    "C_morgan_plus_ring_local": "#55a868",
}
PRIOR_JEPA_SKILL = 0.1438164999224305
PRIOR_JEPA_WINS = 9
PRIOR_JEPA_P = 0.116


def _save_png_pdf(fig: plt.Figure, stem_path: str) -> Tuple[str, str]:
    os.makedirs(os.path.dirname(os.path.abspath(stem_path)), exist_ok=True)
    fig.tight_layout()
    png_p = stem_path + ".png"
    pdf_p = stem_path + ".pdf"
    fig.savefig(png_p, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    plt.close(fig)
    return png_p, pdf_p


def _safe_corrs(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
    if x.size < 3 or np.isclose(np.std(x), 0.0) or np.isclose(np.std(y), 0.0):
        return float("nan"), float("nan"), float("nan"), float("nan")
    pr, pp = pearsonr(x, y)
    sr, sp = spearmanr(x, y)
    return float(pr), float(pp), float(sr), float(sp)


def _compute_profile_correlations(oof_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for arm in ARMS:
        sub = oof_df[oof_df["arm"] == arm]
        pr, pp, sr, sp = _safe_corrs(
            sub["y_true_profile"].to_numpy(dtype=np.float64),
            sub["y_pred_probe"].to_numpy(dtype=np.float64),
        )
        per_add_r, per_add_rho = [], []
        for _, grp in sub.groupby("additive_smiles", sort=True):
            ar, _, asr, _ = _safe_corrs(
                grp["y_true_profile"].to_numpy(dtype=np.float64),
                grp["y_pred_probe"].to_numpy(dtype=np.float64),
            )
            if math.isfinite(ar):
                per_add_r.append(ar)
            if math.isfinite(asr):
                per_add_rho.append(asr)
        rows.append(
            {
                "arm": arm,
                "pooled_n_cells": int(len(sub)),
                "pooled_pearson_r": pr,
                "pooled_pearson_p": pp,
                "pooled_spearman_r": sr,
                "pooled_spearman_p": sp,
                "mean_per_additive_pearson_r": float(np.mean(per_add_r)) if per_add_r else float("nan"),
                "mean_per_additive_spearman_r": float(np.mean(per_add_rho)) if per_add_rho else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _compute_regio_and_remaining9(add_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    regio_rows, rem_rows = [], []
    for arm in ARMS:
        sub = add_df[add_df["arm"] == arm]
        tot_sse_p = float(sub["sse_probe"].sum())
        reg = sub[sub["additive_smiles"].isin(DIBENZYL_PAIR)]
        rem = sub[~sub["additive_smiles"].isin(DIBENZYL_PAIR)]
        for _, r in reg.iterrows():
            regio_rows.append(
                {
                    "arm": arm,
                    "additive_smiles": r["additive_smiles"],
                    "rmse_probe": float(r["rmse_probe"]),
                    "rmse_zero": float(r["rmse_zero"]),
                    "mae_probe": float(r["mae_probe"]),
                    "sse_probe": float(r["sse_probe"]),
                    "sse_zero": float(r["sse_zero"]),
                    "sse_share_of_arm_total": float(r["sse_probe"]) / tot_sse_p if tot_sse_p > 0 else float("nan"),
                    "skill_additive": float(r["skill_additive"]),
                    "win": bool(r["win"]),
                }
            )
        for label, grp in (("dibenzyl_2_pair", reg), ("remaining_9", rem)):
            sp = float(grp["sse_probe"].sum())
            sz = float(grp["sse_zero"].sum())
            n_cells = int(grp["n_halides"].sum())
            rem_rows.append(
                {
                    "arm": arm,
                    "subset": label,
                    "n_additives": int(len(grp)),
                    "n_cells": n_cells,
                    "sse_probe": sp,
                    "sse_zero": sz,
                    "sse_share_of_arm_total": sp / tot_sse_p if tot_sse_p > 0 else float("nan"),
                    "rmse_probe": math.sqrt(sp / n_cells) if n_cells > 0 else float("nan"),
                    "rmse_zero": math.sqrt(sz / n_cells) if n_cells > 0 else float("nan"),
                    "skill_subset": 1.0 - (sp / sz) if sz > 0 else float("nan"),
                    "n_wins": int(grp["win"].sum()),
                }
            )
    return pd.DataFrame(regio_rows), pd.DataFrame(rem_rows)


def _compute_comparisons(
    pooled_df: pd.DataFrame, add_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    base_p = pooled_df[pooled_df["arm"] == "A_morgan"].iloc[0]
    base_a = add_df[add_df["arm"] == "A_morgan"].set_index("additive_smiles")
    comp_rows, delta_rows = [], []
    for arm in ARMS:
        cur = pooled_df[pooled_df["arm"] == arm].iloc[0]
        comp_rows.append(
            {
                "arm": arm,
                "skill": float(cur["skill"]),
                "delta_skill_vs_A": float(cur["skill"] - base_p["skill"]),
                "pooled_rmse_probe": float(cur["pooled_rmse_probe"]),
                "delta_rmse_vs_A": float(cur["pooled_rmse_probe"] - base_p["pooled_rmse_probe"]),
                "pooled_mae_probe": float(cur["pooled_mae_probe"]),
                "delta_mae_vs_A": float(cur["pooled_mae_probe"] - base_p["pooled_mae_probe"]),
                "sse_probe": float(cur["sse_probe"]),
                "delta_sse_vs_A": float(cur["sse_probe"] - base_p["sse_probe"]),
                "n_wins": int(cur["n_wins"]),
                "delta_wins_vs_A": int(cur["n_wins"] - base_p["n_wins"]),
                "p_value": float(cur["p_value"]),
                "delta_p_vs_A": float(cur["p_value"] - base_p["p_value"]),
                "meets_all_ref_criteria": bool(cur["meets_all_ref_criteria"]),
            }
        )
        if arm == "A_morgan":
            continue
        cur_a = add_df[add_df["arm"] == arm].set_index("additive_smiles")
        for smi in sorted(base_a.index.tolist()):
            delta_rows.append(
                {
                    "comparison": "%s_minus_A" % arm,
                    "additive_smiles": smi,
                    "is_dibenzyl_regioisomer": smi in DIBENZYL_PAIR,
                    "rmse_A": float(base_a.loc[smi, "rmse_probe"]),
                    "rmse_cand": float(cur_a.loc[smi, "rmse_probe"]),
                    "delta_rmse": float(cur_a.loc[smi, "rmse_probe"] - base_a.loc[smi, "rmse_probe"]),
                    "delta_sse": float(cur_a.loc[smi, "sse_probe"] - base_a.loc[smi, "sse_probe"]),
                    "improved_vs_A": bool(cur_a.loc[smi, "sse_probe"] < base_a.loc[smi, "sse_probe"]),
                }
            )
    return pd.DataFrame(comp_rows), pd.DataFrame(delta_rows)


def _plot_r10_figures(
    pooled_df: pd.DataFrame,
    add_df: pd.DataFrame,
    perm_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    rem_df: pd.DataFrame,
    fig_dir: str,
) -> Dict[str, List[str]]:
    os.makedirs(fig_dir, exist_ok=True)
    saved: Dict[str, List[str]] = {}

    # Fig 1: Pooled Skill, RMSE, MAE & p-value comparison
    fig1, axes = plt.subplots(1, 3, figsize=(12.2, 4.2))
    xs = np.arange(len(ARMS))
    cols = [ARM_COLORS[a] for a in ARMS]
    short_arms = ["A: Morgan", "B: Ring-local", "C: Combined"]
    for ax, col, title, hline in (
        (axes[0], "skill", "Pooled LOAO Skill S (↑ better)", 0.0),
        (axes[1], "pooled_rmse_probe", "Pooled RMSE (pts, ↓ better)", float(pooled_df["pooled_rmse_zero"].iloc[0])),
        (axes[2], "p_value", "Permutation p-value (↓ better)", 0.10),
    ):
        vals = [float(pooled_df[pooled_df["arm"] == a][col].iloc[0]) for a in ARMS]
        ax.bar(xs, vals, color=cols, alpha=0.9)
        ax.axhline(hline, color="black", linestyle="--", linewidth=1.0)
        for i, v in enumerate(vals):
            ax.text(i, v, "%.4f" % v, ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels(short_arms, fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig1.suptitle("R10 Controlled Comparison: Morgan vs Ring-Local Isoxazole vs Combined (11 opt additives)")
    saved["fig_r10_01_pooled_comparison"] = list(
        _save_png_pdf(fig1, os.path.join(fig_dir, "fig_r10_01_pooled_comparison"))
    )

    # Fig 2: Per-additive RMSE (zero vs A vs B vs C)
    order = add_df[add_df["arm"] == "A_morgan"].sort_values("rmse_probe")["additive_smiles"].tolist()
    y = np.arange(len(order))
    h = 0.2
    fig2, ax2 = plt.subplots(figsize=(10.2, 6.2))
    base_zero = add_df[add_df["arm"] == "A_morgan"].set_index("additive_smiles").reindex(order)["rmse_zero"]
    ax2.barh(y - 1.5 * h, base_zero, h, label="Zero baseline", color="#7f7f7f", alpha=0.8)
    for idx, arm in enumerate(ARMS):
        vals = add_df[add_df["arm"] == arm].set_index("additive_smiles").reindex(order)["rmse_probe"]
        ax2.barh(y + (-0.5 + idx) * h, vals, h, label=ARM_LABELS[arm], color=ARM_COLORS[arm], alpha=0.9)
    ylabels = [("[R] " if s in DIBENZYL_PAIR else "") + _short_label(s, 26) for s in order]
    ax2.set_yticks(y)
    ax2.set_yticklabels(ylabels, fontsize=8)
    ax2.set_xlabel("LOAO RMSE (yield pts)")
    ax2.set_title("Per-Additive LOAO RMSE ([R] = dibenzylamino regioisomer pair)")
    ax2.legend(fontsize=8)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    saved["fig_r10_02_per_additive_rmse"] = list(
        _save_png_pdf(fig2, os.path.join(fig_dir, "fig_r10_02_per_additive_rmse"))
    )

    # Fig 3: Permutation null distributions (3 panels, shared x-limits)
    all_s = perm_df["skill_perm_cpu"].to_numpy(dtype=np.float64)
    lo, hi = float(np.min(all_s)), max(float(np.max(all_s)), float(pooled_df["skill"].max()) + 0.05)
    fig3, axes3 = plt.subplots(1, 3, figsize=(13.2, 4.0), sharey=True)
    for ax, arm in zip(axes3, ARMS):
        ps = perm_df[perm_df["arm"] == arm]["skill_perm_cpu"].to_numpy(dtype=np.float64)
        row = pooled_df[pooled_df["arm"] == arm].iloc[0]
        ax.hist(ps, bins=28, range=(lo, hi), color=ARM_COLORS[arm], alpha=0.6, edgecolor="white")
        ax.axvline(float(row["skill"]), color="#d62728", linewidth=2.0,
                   label="Obs S=%.3f (p=%.3f)" % (float(row["skill"]), float(row["p_value"])))
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_title(ARM_LABELS[arm], fontsize=9)
        ax.set_xlabel("Permuted skill S")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    axes3[0].set_ylabel("Count (999 perms)")
    fig3.suptitle("Whole-Additive Block Permutation Null Distributions (Shared Axis, seed=42)")
    saved["fig_r10_03_permutations"] = list(_save_png_pdf(fig3, os.path.join(fig_dir, "fig_r10_03_permutations")))

    # Fig 4: Dibenzyl regioisomer pair vs remaining 9 SSE breakdown
    fig4, axes4 = plt.subplots(1, 2, figsize=(10.6, 4.2))
    x4 = np.arange(len(ARMS))
    sse_reg = [float(rem_df[(rem_df["arm"] == a) & (rem_df["subset"] == "dibenzyl_2_pair")]["sse_probe"].iloc[0])
               for a in ARMS]
    sse_rem = [float(rem_df[(rem_df["arm"] == a) & (rem_df["subset"] == "remaining_9")]["sse_probe"].iloc[0])
               for a in ARMS]
    axes4[0].bar(x4, sse_reg, color="#c44e52", label="Dibenzylamino pair (2 add)")
    axes4[0].bar(x4, sse_rem, bottom=sse_reg, color="#4c72b0", label="Remaining 9 additives")
    for i in range(len(ARMS)):
        tot = sse_reg[i] + sse_rem[i]
        ax_txt = "%.0f (%.1f%% reg)" % (tot, 100.0 * sse_reg[i] / tot)
        axes4[0].text(i, tot, ax_txt, ha="center", va="bottom", fontsize=7)
    axes4[0].set_xticks(x4)
    axes4[0].set_xticklabels(short_arms, fontsize=8)
    axes4[0].set_ylabel("SSE_probe (pts²)")
    axes4[0].set_title("SSE Breakdown: Regioisomers vs Remaining 9")
    axes4[0].legend(fontsize=8)
    axes4[0].grid(axis="y", linestyle="--", alpha=0.3)

    sk_reg = [float(rem_df[(rem_df["arm"] == a) & (rem_df["subset"] == "dibenzyl_2_pair")]["skill_subset"].iloc[0])
              for a in ARMS]
    sk_rem = [float(rem_df[(rem_df["arm"] == a) & (rem_df["subset"] == "remaining_9")]["skill_subset"].iloc[0])
              for a in ARMS]
    w4 = 0.35
    axes4[1].bar(x4 - w4 / 2, sk_reg, w4, color="#c44e52", label="Dibenzyl pair (2)")
    axes4[1].bar(x4 + w4 / 2, sk_rem, w4, color="#55a868", label="Remaining 9")
    axes4[1].axhline(0.0, color="black", linewidth=1.0)
    axes4[1].set_xticks(x4)
    axes4[1].set_xticklabels(short_arms, fontsize=8)
    axes4[1].set_ylabel("Subset skill (descriptive)")
    axes4[1].set_title("Descriptive Skill by Subset")
    axes4[1].legend(fontsize=8)
    axes4[1].grid(axis="y", linestyle="--", alpha=0.3)
    saved["fig_r10_04_regioisomer_breakdown"] = list(
        _save_png_pdf(fig4, os.path.join(fig_dir, "fig_r10_04_regioisomer_breakdown"))
    )

    # Fig 5: True vs predicted response-profile scatter (165 OOF cells per arm)
    all_v = np.concatenate([oof_df["y_true_profile"].to_numpy(), oof_df["y_pred_probe"].to_numpy()])
    vlo, vhi = float(np.min(all_v)), float(np.max(all_v))
    fig5, axes5 = plt.subplots(1, 3, figsize=(12.8, 4.2), sharey=True)
    for ax, arm in zip(axes5, ARMS):
        sub = oof_df[oof_df["arm"] == arm]
        is_reg = sub["additive_smiles"].isin(DIBENZYL_PAIR)
        ax.scatter(sub.loc[~is_reg, "y_true_profile"], sub.loc[~is_reg, "y_pred_probe"],
                   s=16, alpha=0.65, color=ARM_COLORS[arm], label="Other 9")
        ax.scatter(sub.loc[is_reg, "y_true_profile"], sub.loc[is_reg, "y_pred_probe"],
                   s=22, alpha=0.85, color="#c44e52", marker="^", label="Dibenzyl pair (2)")
        ax.plot([vlo, vhi], [vlo, vhi], "k--", linewidth=1.0)
        ax.set_xlim(vlo, vhi)
        ax.set_ylim(vlo, vhi)
        r_v, _, _, _ = _safe_corrs(sub["y_true_profile"].to_numpy(), sub["y_pred_probe"].to_numpy())
        ax.set_title("%s (r=%.3f)" % (short_arms[ARMS.index(arm)], r_v), fontsize=9)
        ax.set_xlabel("Observed profile (pts)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    axes5[0].set_ylabel("Predicted OOF profile (pts)")
    fig5.suptitle("Predicted vs Observed 15-Dim Additive-Halide Response Profiles (165 cells/arm)")
    saved["fig_r10_05_oof_scatter"] = list(_save_png_pdf(fig5, os.path.join(fig_dir, "fig_r10_05_oof_scatter")))
    return saved


def _build_reports(
    exp_dir: str,
    comp_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    regio_df: pd.DataFrame,
    rem_df: pd.DataFrame,
    delta_df: pd.DataFrame,
    equiv: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    env: Dict[str, Any],
    regio_struct: List[Dict[str, Any]],
    ana_dir: str,
) -> Tuple[str, str]:
    arm_a = comp_df[comp_df["arm"] == "A_morgan"].iloc[0]
    jepa_repro_diff = abs(float(arm_a["skill"]) - PRIOR_JEPA_SKILL)
    rep_lines = [
        "# R10 — Position-Sensitive Ring-Local Isoxazole Descriptors Report",
        "",
        "> **Status:** Exploratory controlled LOAO study (`final_test=False`; inner-val and outer-test yields sealed). "
        "Prior JEPA Stage 1 FAIL decision (`S=0.1438, 9/11 wins, p=0.116`) is preserved unchanged.",
        "",
        "## 1. Environment & Provenance",
        "- Git commit: `%s` (dirty=`%s`, `protocol_hash=%s`)" % (
            cfg.get("git_commit"), cfg.get("git_dirty"), cfg.get("protocol_hash")
        ),
        "- Hardware: `%s` (`%s` GiB VRAM), host RAM `%s` GiB (`%s`)" % (
            env.get("gpu_name", "CPU"), env.get("gpu_vram_gib", "n/a"),
            env.get("host_ram", {}).get("total_ram_gib"), env.get("host_ram", {}).get("source"),
        ),
        "- Versions: Python `%s`, PyTorch `%s`, CUDA `%s`, RDKit `%s`, SciPy `%s`" % (
            str(env.get("python", "")).split()[0], env.get("torch"), env.get("cuda_version"),
            env.get("rdkit"), env.get("scipy"),
        ),
        "- Arm A exact reproduction vs JEPA Stage 1: `|S_A - 0.1438165| = %.3e` (`wins=%d/%d`, `p=%.4f` vs `%.3f`)" % (
            jepa_repro_diff, int(arm_a["n_wins"]), PRIOR_JEPA_WINS, float(arm_a["p_value"]), PRIOR_JEPA_P
        ),
        "",
        "## 2. Controlled Three-Arm Comparison (All 11 Optimization Additives, 165 OOF Cells)",
        _df_to_markdown(comp_df),
        "",
        "## 3. Response-Profile Correlations (Flattened 11x15 & Mean Per-Additive)",
        _df_to_markdown(corr_df),
        "",
        "## 4. Regioisomer-Specific Analysis (Dibenzylamino Pair)",
        _df_to_markdown(regio_df),
        "",
        "### Structural Discrimination Audit (SMILES only; no val/test yields)",
        _df_to_markdown(pd.DataFrame([
            {k: v for k, v in r.items() if k != "top_differing_descriptors"} for r in regio_struct
        ])),
        "",
        "## 5. Descriptive Subset Breakdown (Dibenzylamino 2 vs Remaining 9 Additives)",
        _df_to_markdown(rem_df),
        "",
        "## 6. Per-Additive Paired Deltas vs Arm A (Morgan)",
        _df_to_markdown(delta_df),
        "",
        "## 7. CPU vs Batched PyTorch Numerical Equivalence (`float64`)",
        _df_to_markdown(pd.DataFrame(equiv)),
        "",
    ]
    md_path = os.path.join(ana_dir, "r10_scientific_report.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep_lines))

    best_row = comp_df.sort_values("skill", ascending=False).iloc[0]
    handoff_lines = [
        "# R10 AI Handoff Summary",
        "",
        "- **Branch / Commit:** `r10-ring-local-features` @ `%s`" % cfg.get("git_commit"),
        "- **Best arm by skill (exploratory):** `%s` (`S=%.6f`, `ΔS=%.6f` vs Morgan, `wins=%d/11`, `p=%.4f`)" % (
            best_row["arm"], float(best_row["skill"]), float(best_row["delta_skill_vs_A"]),
            int(best_row["n_wins"]), float(best_row["p_value"]),
        ),
        "- **Prior JEPA Stage 1 gate:** preserved FAIL (`S=0.1438, 9/11 wins, p=0.116`).",
        "- **No neural training, no JEPA Stage 2, no outer-test evaluation run.**",
        "- **Key CSVs:** `analysis/comparison_vs_morgan.csv`, `analysis/profile_correlations.csv`, "
        "`analysis/regioisomer_analysis.csv`, `analysis/subset_breakdown_2_vs_9.csv`, "
        "`results/oof_predictions_all_arms.csv`, `audit/gpu_cpu_equivalence.json`.",
        "",
    ]
    ho_path = os.path.join(ana_dir, "r10_ai_handoff.md")
    with open(ho_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(handoff_lines))
    return md_path, ho_path


def analyze_r10(
    exp_dir: str,
    drive_sync_dir: Optional[str] = None,
    build_archive: bool = True,
) -> Dict[str, Any]:
    exp_abs = os.path.abspath(exp_dir)
    ana_dir = os.path.join(exp_abs, "analysis")
    fig_dir = os.path.join(ana_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    pooled_df = pd.read_csv(os.path.join(exp_abs, "results", "pooled_metrics_all_arms.csv"))
    add_df = pd.read_csv(os.path.join(exp_abs, "results", "per_additive_metrics_all_arms.csv"))
    oof_df = pd.read_csv(os.path.join(exp_abs, "results", "oof_predictions_all_arms.csv"))
    perm_df = pd.read_csv(os.path.join(exp_abs, "results", "permutation_scores_all_arms.csv"))
    with open(os.path.join(exp_abs, "config.json"), "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    with open(os.path.join(exp_abs, "environment.json"), "r", encoding="utf-8") as fh:
        env = json.load(fh)
    with open(os.path.join(exp_abs, "audit", "gpu_cpu_equivalence.json"), "r", encoding="utf-8") as fh:
        equiv = json.load(fh)
    with open(os.path.join(exp_abs, "descriptors", "regioisomer_structural_audit.json"), "r", encoding="utf-8") as fh:
        regio_struct = json.load(fh)

    corr_df = _compute_profile_correlations(oof_df)
    regio_df, rem_df = _compute_regio_and_remaining9(add_df)
    comp_df, delta_df = _compute_comparisons(pooled_df, add_df)

    for fname, df in (
        ("comparison_vs_morgan.csv", comp_df),
        ("per_additive_deltas_vs_morgan.csv", delta_df),
        ("profile_correlations.csv", corr_df),
        ("regioisomer_analysis.csv", regio_df),
        ("subset_breakdown_2_vs_9.csv", rem_df),
    ):
        _atomic_csv_dump(os.path.join(ana_dir, fname), df)

    figs = _plot_r10_figures(pooled_df, add_df, perm_df, oof_df, rem_df, fig_dir)
    md_path, ho_path = _build_reports(
        exp_abs, comp_df, corr_df, regio_df, rem_df, delta_df, equiv, cfg, env, regio_struct, ana_dir
    )
    summary = {
        "protocol_version": cfg.get("protocol_version"),
        "git_commit": cfg.get("git_commit"),
        "comparison": comp_df.to_dict(orient="records"),
        "profile_correlations": corr_df.to_dict(orient="records"),
        "figures": figs,
        "report_md": md_path,
        "handoff_md": ho_path,
    }
    _atomic_json_dump(os.path.join(ana_dir, "r10_summary.json"), summary)
    if build_archive:
        bundle = build_manifest_and_zip(
            exp_abs, drive_sync_dir=drive_sync_dir, zip_name="r10_ring_local_features_artifacts.zip"
        )
        summary["archive"] = bundle
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Analyze R10 experiment outputs and build verified archive.")
    parser.add_argument("--exp-dir", type=str, required=True)
    parser.add_argument("--drive-sync-dir", type=str, default=None)
    parser.add_argument("--no-archive", action="store_true")
    args = parser.parse_args(argv)
    res = analyze_r10(args.exp_dir, drive_sync_dir=args.drive_sync_dir, build_archive=not args.no_archive)
    print("R10 analysis complete -> %s" % res["report_md"], flush=True)


if __name__ == "__main__":
    main()
