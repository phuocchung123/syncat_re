"""Recompute, verify, plot, and report results for the frozen 36-fit D1 benchmark.

Strictly reads saved final ``predictions.csv``, ``training_history.csv``, and
``summary.json`` files under ``<exp_dir>/outer_test/``. Never selects models,
applies validation screening rules to test scores, or triggers follow-up runs.
"""

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from d1_isoxazole_hydrogens import D1IsoxazoleHExtractor  # noqa: E402
from run_d1_experiment import DEFAULT_ARMS, DEFAULT_SEEDS, REQUIRED_SPLITS  # noqa: E402
from run_role_aware import _atomic_csv_dump, _atomic_json_dump  # noqa: E402
from validation import compute_regression_metrics  # noqa: E402

RANDOM_TOLERANCES = {"fullcv01_split70": -0.002, "split_1": -0.009}
OOD_SPLITS = ("test1", "test2", "test3", "test4")
ARM_COLORS = {"M0": "#4c72b0", "D1": "#dd8452"}


def _sample_std(values: Sequence[float]) -> Optional[float]:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size < 2:
        return None
    return float(np.std(arr, ddof=1))


def _mean_finite(values: Sequence[float]) -> Optional[float]:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    return float(np.mean(arr)) if arr.size > 0 else None


def _df_to_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(empty)_"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append("n/a" if not np.isfinite(v) else "%.4f" % v)
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def load_and_validate_fits(exp_dir: str, expected_epochs: int = 500) -> Dict[str, Any]:
    """Load all expected 36 fits and flag any missing, incomplete, or mismatched run."""
    outer_root = os.path.join(exp_dir, "outer_test")
    fits: Dict[Tuple[str, str, str, int], Dict[str, Any]] = {}
    issues: List[str] = []

    for spec in REQUIRED_SPLITS:
        ds, sp, exp_n = spec["dataset"], spec["split"], int(spec["test"])
        for seed in DEFAULT_SEEDS:
            pair_preds: Dict[str, pd.DataFrame] = {}
            for req_arm in DEFAULT_ARMS:
                rdir = os.path.join(outer_root, ds, sp, req_arm, "seed%d" % seed)
                key = (ds, sp, req_arm, int(seed))
                s_p = os.path.join(rdir, "summary.json")
                p_p = os.path.join(rdir, "predictions.csv")
                h_p = os.path.join(rdir, "training_history.csv")
                if not (os.path.isfile(s_p) and os.path.isfile(p_p) and os.path.isfile(h_p)):
                    issues.append("MISSING:%s/%s/%s/seed%d" % key)
                    continue
                with open(s_p, "r", encoding="utf-8") as handle:
                    summ = json.load(handle)
                hist = pd.read_csv(h_p)
                preds = pd.read_csv(p_p)
                if len(hist) != int(expected_epochs):
                    issues.append("INCOMPLETE_EPOCHS:%s/%s/%s/seed%d:%d" % (key + (len(hist),)))
                if len(preds) != exp_n:
                    issues.append("BAD_ROW_COUNT:%s/%s/%s/seed%d:%d!=%d" % (key + (len(preds), exp_n)))
                for col in ("true_yield", "predicted_yield", "predicted_yield_det"):
                    if col not in preds.columns or not np.all(np.isfinite(preds[col].to_numpy(dtype=np.float64))):
                        issues.append("NONFINITE_OR_MISSING_COL:%s/%s/%s/seed%d:%s" % (key + (col,)))
                preds = preds.sort_values("reaction_id").reset_index(drop=True)
                pair_preds[req_arm] = preds
                fits[key] = {"summary": summ, "history": hist, "predictions": preds, "run_dir": rdir}

            if "M0" in pair_preds and "D1" in pair_preds:
                a, b = pair_preds["M0"], pair_preds["D1"]
                if not np.array_equal(a["reaction_id"].to_numpy(), b["reaction_id"].to_numpy()):
                    issues.append("ID_MISMATCH:%s/%s/seed%d" % (ds, sp, seed))
                if not np.allclose(a["true_yield"].to_numpy(), b["true_yield"].to_numpy(), atol=1e-9, rtol=0.0):
                    issues.append("TARGET_MISMATCH:%s/%s/seed%d" % (ds, sp, seed))

    return {"fits": fits, "n_loaded": len(fits), "complete": (len(fits) == 36 and not issues), "issues": issues}


def compute_per_seed_and_paired(loaded: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fits = loaded["fits"]
    seed_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []

    for spec in REQUIRED_SPLITS:
        ds, sp = spec["dataset"], spec["split"]
        for seed in DEFAULT_SEEDS:
            arm_m: Dict[str, Dict[str, Any]] = {}
            for req_arm in DEFAULT_ARMS:
                entry = fits.get((ds, sp, req_arm, int(seed)))
                if entry is None:
                    continue
                preds = entry["predictions"]
                summ = entry["summary"]
                yt = preds["true_yield"].to_numpy(dtype=np.float64).tolist()
                mc_m = compute_regression_metrics(yt, preds["predicted_yield"].to_numpy(dtype=np.float64).tolist())
                dt_m = compute_regression_metrics(yt, preds["predicted_yield_det"].to_numpy(dtype=np.float64).tolist())
                row = {
                    "dataset": ds, "split": sp, "requested_arm": req_arm,
                    "effective_arm": summ.get("effective_arm", req_arm),
                    "d1_active": bool(summ.get("d1_active", False)),
                    "seed": int(seed), "n_test": int(len(preds)),
                    "r2": mc_m["r2"], "mae": mc_m["mae"], "rmse": mc_m["rmse"], "pearson": mc_m["pearson"],
                    "r2_det": dt_m["r2"], "mae_det": dt_m["mae"], "rmse_det": dt_m["rmse"],
                    "trainable_parameters": summ.get("trainable_parameters"),
                    "d1_param_count": summ.get("d1_param_count"),
                    "train_runtime_sec": summ.get("train_runtime_sec"),
                    "peak_gpu_memory_mb": summ.get("peak_gpu_memory_mb"),
                    "d1_proj_grad_norm_ep0": summ.get("d1_proj_grad_norm_ep0"),
                    "d1_proj_weight_norm_last": summ.get("d1_proj_weight_norm_last"),
                }
                seed_rows.append(row)
                arm_m[req_arm] = row
            if "M0" in arm_m and "D1" in arm_m:
                m0, d1 = arm_m["M0"], arm_m["D1"]
                paired_rows.append({
                    "dataset": ds, "split": sp, "seed": int(seed),
                    "m0_r2": m0["r2"], "d1_r2": d1["r2"], "delta_r2": d1["r2"] - m0["r2"],
                    "m0_r2_det": m0["r2_det"], "d1_r2_det": d1["r2_det"], "delta_r2_det": d1["r2_det"] - m0["r2_det"],
                    "m0_mae": m0["mae"], "d1_mae": d1["mae"], "delta_mae": d1["mae"] - m0["mae"],
                    "m0_rmse": m0["rmse"], "d1_rmse": d1["rmse"], "delta_rmse": d1["rmse"] - m0["rmse"],
                })

    seed_df = pd.DataFrame(seed_rows)
    paired_df = pd.DataFrame(paired_rows)
    ood_rows: List[Dict[str, Any]] = []
    if not paired_df.empty:
        for seed in DEFAULT_SEEDS:
            sub = paired_df[(paired_df["split"].isin(OOD_SPLITS)) & (paired_df["seed"] == int(seed))]
            if len(sub) == 4:
                ood_rows.append({
                    "split": "bh_ood_mean_4tests", "seed": int(seed),
                    "m0_r2": float(sub["m0_r2"].mean()), "d1_r2": float(sub["d1_r2"].mean()),
                    "delta_r2": float(sub["delta_r2"].mean()),
                    "m0_mae": float(sub["m0_mae"].mean()), "d1_mae": float(sub["d1_mae"].mean()),
                    "delta_mae": float(sub["delta_mae"].mean()),
                    "m0_rmse": float(sub["m0_rmse"].mean()), "d1_rmse": float(sub["d1_rmse"].mean()),
                    "delta_rmse": float(sub["delta_rmse"].mean()),
                })
    return seed_df, paired_df, pd.DataFrame(ood_rows)


def compute_split_summary(paired_df: pd.DataFrame, ood_mean_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for spec in REQUIRED_SPLITS:
        sp = spec["split"]
        sub = paired_df[paired_df["split"] == sp] if not paired_df.empty else pd.DataFrame()
        if sub.empty:
            continue
        tol = RANDOM_TOLERANCES.get(sp)
        label = (
            "single_split_check" if sp == "fullcv01_split70"
            else ("suzuki_bypass_check" if sp == "split_1" else "bh_ood")
        )
        rows.append({
            "split": sp, "role_label": label, "n_seeds": int(len(sub)),
            "m0_r2_mean": _mean_finite(sub["m0_r2"]), "m0_r2_std": _sample_std(sub["m0_r2"]),
            "d1_r2_mean": _mean_finite(sub["d1_r2"]), "d1_r2_std": _sample_std(sub["d1_r2"]),
            "delta_r2_mean": _mean_finite(sub["delta_r2"]), "delta_r2_std": _sample_std(sub["delta_r2"]),
            "delta_mae_mean": _mean_finite(sub["delta_mae"]), "delta_rmse_mean": _mean_finite(sub["delta_rmse"]),
            "ref_tolerance_r2": tol,
            "meets_ref_tolerance": (
                None if tol is None else bool(_mean_finite(sub["delta_r2"]) >= tol)
            ),
        })
    if not ood_mean_df.empty:
        rows.append({
            "split": "bh_ood_mean_4tests", "role_label": "unweighted_4test_mean", "n_seeds": int(len(ood_mean_df)),
            "m0_r2_mean": _mean_finite(ood_mean_df["m0_r2"]), "m0_r2_std": _sample_std(ood_mean_df["m0_r2"]),
            "d1_r2_mean": _mean_finite(ood_mean_df["d1_r2"]), "d1_r2_std": _sample_std(ood_mean_df["d1_r2"]),
            "delta_r2_mean": _mean_finite(ood_mean_df["delta_r2"]),
            "delta_r2_std": _sample_std(ood_mean_df["delta_r2"]),
            "delta_mae_mean": _mean_finite(ood_mean_df["delta_mae"]),
            "delta_rmse_mean": _mean_finite(ood_mean_df["delta_rmse"]),
            "ref_tolerance_r2": None, "meets_ref_tolerance": None,
        })
    return pd.DataFrame(rows)


def compute_ood_per_additive(loaded: Dict[str, Any], exp_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    desc_path = os.path.join(exp_dir, "audit", "d1_descriptor_table.csv")
    desc_df = pd.read_csv(desc_path) if os.path.isfile(desc_path) else pd.DataFrame()
    ext = D1IsoxazoleHExtractor()
    rows: List[Dict[str, Any]] = []
    for sp in OOD_SPLITS:
        seen_map: Dict[str, bool] = {}
        if not desc_df.empty:
            sub_d = desc_df[(desc_df["split"] == sp) & (desc_df["partition"] == "outer_test_structure_only")]
            for _, dr in sub_d.iterrows():
                seen_map[str(dr["canonical_additive_smiles"])] = bool(dr["pattern_seen_in_train"])
        for req_arm in DEFAULT_ARMS:
            for seed in DEFAULT_SEEDS:
                entry = loaded["fits"].get(("bh_ood", sp, req_arm, int(seed)))
                if entry is None:
                    continue
                df = entry["predictions"].copy()
                adds = [ext.extract_from_bh_reaction(r)[1].canonical_smiles for r in df["reaction_smiles"]]
                pats = ["%d%d%d" % tuple(int(x) for x in ext.extract_from_smiles(a).flags) for a in adds]
                df["canonical_additive_smiles"] = adds
                df["pattern_str"] = pats
                for add, grp in df.groupby("canonical_additive_smiles", sort=True):
                    yt = grp["true_yield"].to_numpy(dtype=np.float64)
                    yp = grp["predicted_yield"].to_numpy(dtype=np.float64)
                    err = yp - yt
                    rows.append({
                        "split": sp, "requested_arm": req_arm, "seed": int(seed),
                        "canonical_additive_smiles": str(add),
                        "pattern_str": str(grp["pattern_str"].iloc[0]),
                        "pattern_seen_in_train": seen_map.get(str(add), None),
                        "n_rows": int(yt.size),
                        "mean_true": float(np.mean(yt)),
                        "mean_pred": float(np.mean(yp)),
                        "signed_bias": float(np.mean(err)),
                        "rmse": float(np.sqrt(np.mean(err ** 2))),
                        "sse": float(np.sum(err ** 2)),
                    })
    add_df = pd.DataFrame(rows)
    seen_rows: List[Dict[str, Any]] = []
    if not add_df.empty and add_df["pattern_seen_in_train"].notna().any():
        for (req_arm, seen_flag), grp in add_df.groupby(["requested_arm", "pattern_seen_in_train"]):
            seen_rows.append({
                "requested_arm": req_arm,
                "pattern_seen_in_train": bool(seen_flag),
                "n_additive_seed_slices": int(len(grp)),
                "mean_abs_bias": float(grp["signed_bias"].abs().mean()),
                "mean_rmse": float(grp["rmse"].mean()),
                "total_sse": float(grp["sse"].sum()),
            })
    return add_df, pd.DataFrame(seen_rows)


def _save_plots(ana_dir: str, split_sum: pd.DataFrame, paired_df: pd.DataFrame, add_df: pd.DataFrame) -> List[str]:
    saved: List[str] = []
    if not split_sum.empty:
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        x = np.arange(len(split_sum))
        w = 0.36
        ax.bar(x - w / 2, split_sum["m0_r2_mean"], w, yerr=split_sum["m0_r2_std"].fillna(0),
               color=ARM_COLORS["M0"], label="M0", capsize=3)
        ax.bar(x + w / 2, split_sum["d1_r2_mean"], w, yerr=split_sum["d1_r2_std"].fillna(0),
               color=ARM_COLORS["D1"], label="D1 (Suzuki bypass->M0)", capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels(split_sum["split"], rotation=20, ha="right")
        ax.set_ylabel("MC-30 Clipped R²")
        ax.set_title("D1 vs Fresh Matched M0 Across Six Frozen Splits (mean ± SD, 3 seeds)")
        ax.legend()
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fp = os.path.join(ana_dir, "d1_six_split_r2.%s" % ext)
            fig.savefig(fp, dpi=180)
            saved.append(fp)
        plt.close(fig)

    if not paired_df.empty:
        fig, ax = plt.subplots(figsize=(8.0, 4.0))
        sp_order = [s["split"] for s in REQUIRED_SPLITS]
        for i, sp in enumerate(sp_order):
            sub = paired_df[paired_df["split"] == sp]
            if sub.empty:
                continue
            ax.scatter([i] * len(sub), sub["delta_r2"], color=ARM_COLORS["D1"], zorder=3, s=40)
            ax.plot([i - 0.18, i + 0.18], [sub["delta_r2"].mean()] * 2, color="black", lw=2)
        ax.axhline(0.0, color="gray", ls="--", lw=1)
        ax.set_xticks(range(len(sp_order)))
        ax.set_xticklabels(sp_order, rotation=20, ha="right")
        ax.set_ylabel("Paired ΔR² (D1 − M0)")
        ax.set_title("Paired Seed ΔR² by Split (individual seeds + mean)")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fp = os.path.join(ana_dir, "d1_paired_delta_r2.%s" % ext)
            fig.savefig(fp, dpi=180)
            saved.append(fp)
        plt.close(fig)

    if not add_df.empty:
        piv = add_df.groupby(["split", "canonical_additive_smiles", "requested_arm"], as_index=False)["rmse"].mean()
        m0_p = piv[piv["requested_arm"] == "M0"].rename(columns={"rmse": "m0_rmse"})
        d1_p = piv[piv["requested_arm"] == "D1"].rename(columns={"rmse": "d1_rmse"})
        mer = m0_p.merge(d1_p, on=["split", "canonical_additive_smiles"])
        if not mer.empty:
            mer["delta_rmse"] = mer["d1_rmse"] - mer["m0_rmse"]
            mer = mer.sort_values("delta_rmse")
            fig, ax = plt.subplots(figsize=(9.0, 5.2))
            labels = ["%s:%s" % (r["split"], r["canonical_additive_smiles"][:16]) for _, r in mer.iterrows()]
            colors = ["#2ca02c" if v < 0 else "#d62728" for v in mer["delta_rmse"]]
            ax.barh(range(len(mer)), mer["delta_rmse"], color=colors)
            ax.axvline(0.0, color="black", lw=1)
            ax.set_yticks(range(len(mer)))
            ax.set_yticklabels(labels, fontsize=7)
            ax.set_xlabel("ΔRMSE (D1 − M0, negative = better)")
            ax.set_title("BH OOD Per-Additive RMSE Tradeoffs (3-seed mean)")
            fig.tight_layout()
            for ext in ("png", "pdf"):
                fp = os.path.join(ana_dir, "d1_ood_per_additive_delta_rmse.%s" % ext)
                fig.savefig(fp, dpi=180)
                saved.append(fp)
            plt.close(fig)
    return saved


def analyze_d1_experiment(exp_dir: str, expected_epochs: int = 500) -> Dict[str, Any]:
    ana_dir = os.path.join(exp_dir, "analysis")
    os.makedirs(ana_dir, exist_ok=True)
    loaded = load_and_validate_fits(exp_dir, expected_epochs=expected_epochs)
    seed_df, paired_df, ood_mean_df = compute_per_seed_and_paired(loaded)
    split_sum = compute_split_summary(paired_df, ood_mean_df)
    add_df, seen_df = compute_ood_per_additive(loaded, exp_dir)
    suzuki_df = paired_df[paired_df["split"] == "split_1"].copy() if not paired_df.empty else pd.DataFrame()

    _atomic_csv_dump(os.path.join(ana_dir, "d1_per_seed_metrics.csv"), seed_df)
    _atomic_csv_dump(os.path.join(ana_dir, "d1_paired_deltas.csv"), paired_df)
    _atomic_csv_dump(os.path.join(ana_dir, "d1_ood_4test_mean_per_seed.csv"), ood_mean_df)
    _atomic_csv_dump(os.path.join(ana_dir, "d1_split_summary.csv"), split_sum)
    _atomic_csv_dump(os.path.join(ana_dir, "d1_ood_per_additive.csv"), add_df)
    _atomic_csv_dump(os.path.join(ana_dir, "d1_ood_seen_vs_unseen_patterns.csv"), seen_df)
    _atomic_csv_dump(os.path.join(ana_dir, "d1_suzuki_bypass_parity.csv"), suzuki_df)
    figs = _save_plots(ana_dir, split_sum, paired_df, add_df)

    summary_json = {
        "complete": bool(loaded["complete"]),
        "n_fits_loaded": int(loaded["n_loaded"]),
        "n_fits_expected": 36,
        "issues": loaded["issues"],
        "descriptive_only": True,
        "figures": figs,
    }
    _atomic_json_dump(os.path.join(ana_dir, "d1_analysis_summary.json"), summary_json)

    report_md = "\n\n".join([
        "# D1 Isoxazole Hydrogen Position Benchmark Report (Descriptive)",
        "- **Completeness:** %d / 36 fits loaded | complete=%s | issues=%s"
        % (loaded["n_loaded"], loaded["complete"], loaded["issues"] or "none"),
        "- **Disclosure:** These are descriptive benchmark results (no model selection, tuning, "
        "or follow-up triggered on test scores). Historical G16 architecture choice was test-informed "
        "(`2026-11-24-ood-improvement-index.md`), and cleaned OOD training pools exclude the 1 overlapping "
        "additive row per Test 1–4. Random BH (`fullcv01_split70`) is a single-split check, not a 10-split "
        "average. Suzuki `split_1` is a pure bypass check (`requested_arm=D1`, `effective_arm=M0`, `d1_active=false`).",
        "## Six-Split Summary (MC-30 Clipped R²)\n\n" + _df_to_md(split_sum),
        "## Unweighted 4-Test OOD Mean Per Seed\n\n" + _df_to_md(ood_mean_df),
        "## Suzuki Bypass Parity (Separate GPU Fits)\n\n" + _df_to_md(suzuki_df),
        "## BH OOD Seen vs Unseen Hydrogen Patterns\n\n" + _df_to_md(seen_df),
    ])
    with open(os.path.join(ana_dir, "d1_report.md"), "w", encoding="utf-8") as handle:
        handle.write(report_md + "\n")

    handoff_md = (
        "# D1 AI Handoff\n\n"
        "- Fits loaded: %d / 36 (complete=%s)\n"
        "- Issues: %s\n"
        "- Primary CSVs: `analysis/d1_split_summary.csv`, `analysis/d1_paired_deltas.csv`, "
        "`analysis/d1_ood_per_additive.csv`, `analysis/d1_suzuki_bypass_parity.csv`.\n"
        "- Prior JEPA Stage 1 FAIL gate (`p=0.116`) remains unchanged.\n"
        % (loaded["n_loaded"], loaded["complete"], loaded["issues"] or "none")
    )
    with open(os.path.join(ana_dir, "d1_ai_handoff.md"), "w", encoding="utf-8") as handle:
        handle.write(handoff_md)
    return summary_json


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Analyze frozen 36-fit D1 benchmark outputs.")
    parser.add_argument("--exp-dir", type=str, required=True)
    parser.add_argument("--expected-epochs", type=int, default=500)
    args = parser.parse_args(argv)
    res = analyze_d1_experiment(os.path.abspath(args.exp_dir), expected_epochs=int(args.expected_epochs))
    print("D1 analysis complete: %d/36 fits | complete=%s" % (res["n_fits_loaded"], res["complete"]))


if __name__ == "__main__":
    main()
