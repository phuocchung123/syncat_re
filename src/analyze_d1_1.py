"""Recompute, verify, plot, and report results for the frozen 30-fit D1_1 benchmark.

Strictly reads saved final ``predictions.csv``, ``training_history.csv``, and
``summary.json`` files under ``<exp_dir>/outer_test/``. Group-level OOD error
changes use anonymous ``test_group_ids`` from the verified frozen split manifest
(zero role detection, zero SMARTS, zero additive SMILES extraction).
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

from d1_1_all_compounds import (  # noqa: E402
    DEFAULT_D1_1_ARMS,
    DEFAULT_D1_1_SEEDS,
    EXPECTED_SPLITS_MANIFEST_SHA256,
    FROZEN_D1_1_SPLITS,
    load_and_verify_splits_manifest,
)
from run_role_aware import _atomic_csv_dump, _atomic_json_dump  # noqa: E402
from validation import compute_regression_metrics  # noqa: E402

BH_RANDOM_TOLERANCE_R2 = -0.002
OOD_SPLITS = ("test1", "test2", "test3", "test4")
ARM_COLORS = {"M0": "#4c72b0", "D1_1": "#55a868"}
DEFAULT_REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sample_std(values: Sequence[float]) -> Optional[float]:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    return float(np.std(arr, ddof=1)) if arr.size >= 2 else None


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
    """Load all expected 30 fits (15 pairs) and flag missing, incomplete, or mismatched runs."""
    outer_root = os.path.join(exp_dir, "outer_test")
    fits: Dict[Tuple[str, str, str, int], Dict[str, Any]] = {}
    issues: List[str] = []

    for spec in FROZEN_D1_1_SPLITS:
        ds, sp, exp_n = spec["dataset"], spec["split"], int(spec["test"])
        for seed in DEFAULT_D1_1_SEEDS:
            pair_preds: Dict[str, pd.DataFrame] = {}
            for arm in DEFAULT_D1_1_ARMS:
                rdir = os.path.join(outer_root, ds, sp, arm, "seed%d" % seed)
                key = (ds, sp, arm, int(seed))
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
                pair_preds[arm] = preds
                fits[key] = {"summary": summ, "history": hist, "predictions": preds, "run_dir": rdir}

            if "M0" in pair_preds and "D1_1" in pair_preds:
                a, b = pair_preds["M0"], pair_preds["D1_1"]
                if not np.array_equal(a["reaction_id"].to_numpy(), b["reaction_id"].to_numpy()):
                    issues.append("ID_MISMATCH:%s/%s/seed%d" % (ds, sp, seed))
                if not np.allclose(a["true_yield"].to_numpy(), b["true_yield"].to_numpy(), atol=1e-9, rtol=0.0):
                    issues.append("TARGET_MISMATCH:%s/%s/seed%d" % (ds, sp, seed))

    return {"fits": fits, "n_loaded": len(fits), "complete": (len(fits) == 30 and not issues), "issues": issues}


def compute_per_seed_and_paired(loaded: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fits = loaded["fits"]
    seed_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []

    for spec in FROZEN_D1_1_SPLITS:
        ds, sp = spec["dataset"], spec["split"]
        for seed in DEFAULT_D1_1_SEEDS:
            arm_m: Dict[str, Dict[str, Any]] = {}
            for arm in DEFAULT_D1_1_ARMS:
                entry = fits.get((ds, sp, arm, int(seed)))
                if entry is None:
                    continue
                preds = entry["predictions"]
                summ = entry["summary"]
                yt = preds["true_yield"].to_numpy(dtype=np.float64).tolist()
                mc_m = compute_regression_metrics(yt, preds["predicted_yield"].to_numpy(dtype=np.float64).tolist())
                dt_m = compute_regression_metrics(yt, preds["predicted_yield_det"].to_numpy(dtype=np.float64).tolist())
                row = {
                    "dataset": ds, "split": sp, "arm": arm,
                    "d1_1_active": bool(summ.get("d1_1_active", False)),
                    "seed": int(seed), "n_test": int(len(preds)),
                    "r2": mc_m["r2"], "mae": mc_m["mae"], "rmse": mc_m["rmse"], "pearson": mc_m["pearson"],
                    "r2_det": dt_m["r2"], "mae_det": dt_m["mae"], "rmse_det": dt_m["rmse"],
                    "trainable_parameters": summ.get("trainable_parameters"),
                    "d1_1_param_count": summ.get("d1_1_param_count"),
                    "train_runtime_sec": summ.get("train_runtime_sec"),
                    "peak_gpu_memory_mb": summ.get("peak_gpu_memory_mb"),
                    "d1_1_proj_grad_norm_ep0": summ.get("d1_1_proj_grad_norm_ep0"),
                    "d1_1_proj_weight_norm_last": summ.get("d1_1_proj_weight_norm_last"),
                }
                seed_rows.append(row)
                arm_m[arm] = row
            if "M0" in arm_m and "D1_1" in arm_m:
                m0, d11 = arm_m["M0"], arm_m["D1_1"]
                paired_rows.append({
                    "dataset": ds, "split": sp, "seed": int(seed),
                    "m0_r2": m0["r2"], "d1_1_r2": d11["r2"], "delta_r2": d11["r2"] - m0["r2"],
                    "m0_r2_det": m0["r2_det"], "d1_1_r2_det": d11["r2_det"],
                    "delta_r2_det": d11["r2_det"] - m0["r2_det"],
                    "m0_mae": m0["mae"], "d1_1_mae": d11["mae"], "delta_mae": d11["mae"] - m0["mae"],
                    "m0_rmse": m0["rmse"], "d1_1_rmse": d11["rmse"], "delta_rmse": d11["rmse"] - m0["rmse"],
                })

    seed_df = pd.DataFrame(seed_rows)
    paired_df = pd.DataFrame(paired_rows)
    ood_rows: List[Dict[str, Any]] = []
    if not paired_df.empty:
        for seed in DEFAULT_D1_1_SEEDS:
            sub = paired_df[(paired_df["split"].isin(OOD_SPLITS)) & (paired_df["seed"] == int(seed))]
            if len(sub) == 4:
                ood_rows.append({
                    "split": "bh_ood_mean_4tests", "seed": int(seed),
                    "m0_r2": float(sub["m0_r2"].mean()), "d1_1_r2": float(sub["d1_1_r2"].mean()),
                    "delta_r2": float(sub["delta_r2"].mean()),
                    "m0_mae": float(sub["m0_mae"].mean()), "d1_1_mae": float(sub["d1_1_mae"].mean()),
                    "delta_mae": float(sub["delta_mae"].mean()),
                    "m0_rmse": float(sub["m0_rmse"].mean()), "d1_1_rmse": float(sub["d1_1_rmse"].mean()),
                    "delta_rmse": float(sub["delta_rmse"].mean()),
                })
    return seed_df, paired_df, pd.DataFrame(ood_rows)


def compute_split_summary(paired_df: pd.DataFrame, ood_mean_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for spec in FROZEN_D1_1_SPLITS:
        sp = spec["split"]
        sub = paired_df[paired_df["split"] == sp] if not paired_df.empty else pd.DataFrame()
        if sub.empty:
            continue
        tol = BH_RANDOM_TOLERANCE_R2 if sp == "fullcv01_split70" else None
        label = "single_random_check" if sp == "fullcv01_split70" else "bh_ood"
        rows.append({
            "split": sp, "role_label": label, "n_seeds": int(len(sub)),
            "m0_r2_mean": _mean_finite(sub["m0_r2"]), "m0_r2_std": _sample_std(sub["m0_r2"]),
            "d1_1_r2_mean": _mean_finite(sub["d1_1_r2"]), "d1_1_r2_std": _sample_std(sub["d1_1_r2"]),
            "delta_r2_mean": _mean_finite(sub["delta_r2"]), "delta_r2_std": _sample_std(sub["delta_r2"]),
            "delta_mae_mean": _mean_finite(sub["delta_mae"]), "delta_rmse_mean": _mean_finite(sub["delta_rmse"]),
            "ref_tolerance_r2": tol,
            "meets_ref_tolerance": None if tol is None else bool(_mean_finite(sub["delta_r2"]) >= tol),
        })
    if not ood_mean_df.empty:
        rows.append({
            "split": "bh_ood_mean_4tests", "role_label": "unweighted_4test_mean",
            "n_seeds": int(len(ood_mean_df)),
            "m0_r2_mean": _mean_finite(ood_mean_df["m0_r2"]), "m0_r2_std": _sample_std(ood_mean_df["m0_r2"]),
            "d1_1_r2_mean": _mean_finite(ood_mean_df["d1_1_r2"]), "d1_1_r2_std": _sample_std(ood_mean_df["d1_1_r2"]),
            "delta_r2_mean": _mean_finite(ood_mean_df["delta_r2"]),
            "delta_r2_std": _sample_std(ood_mean_df["delta_r2"]),
            "delta_mae_mean": _mean_finite(ood_mean_df["delta_mae"]),
            "delta_rmse_mean": _mean_finite(ood_mean_df["delta_rmse"]),
            "ref_tolerance_r2": None, "meets_ref_tolerance": None,
        })
    return pd.DataFrame(rows)


def compute_ood_per_group(loaded: Dict[str, Any], manifest: Optional[Dict[str, Any]]) -> pd.DataFrame:
    """Compute anonymous group-level bias/RMSE/SSE using manifest test_group_ids only."""
    if manifest is None:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    for sp in OOD_SPLITS:
        t_gids = manifest["splits"][sp]["test_group_ids"]
        for arm in DEFAULT_D1_1_ARMS:
            for seed in DEFAULT_D1_1_SEEDS:
                entry = loaded["fits"].get(("bh_ood", sp, arm, int(seed)))
                if entry is None:
                    continue
                df = entry["predictions"].copy()
                rids = df["reaction_id"].to_numpy(dtype=np.int64)
                df["group_id"] = [int(t_gids[int(r)]) for r in rids]
                for gid, grp in df.groupby("group_id", sort=True):
                    yt = grp["true_yield"].to_numpy(dtype=np.float64)
                    yp = grp["predicted_yield"].to_numpy(dtype=np.float64)
                    err = yp - yt
                    rows.append({
                        "split": sp, "arm": arm, "seed": int(seed), "group_id": int(gid),
                        "n_rows": int(yt.size),
                        "mean_true": float(np.mean(yt)),
                        "mean_pred": float(np.mean(yp)),
                        "signed_bias": float(np.mean(err)),
                        "rmse": float(np.sqrt(np.mean(err ** 2))),
                        "sse": float(np.sum(err ** 2)),
                    })
    return pd.DataFrame(rows)


def _save_plots(ana_dir: str, split_sum: pd.DataFrame, paired_df: pd.DataFrame, grp_df: pd.DataFrame) -> List[str]:
    saved: List[str] = []
    if not split_sum.empty:
        fig, ax = plt.subplots(figsize=(8.2, 4.2))
        x = np.arange(len(split_sum))
        w = 0.36
        ax.bar(x - w / 2, split_sum["m0_r2_mean"], w, yerr=split_sum["m0_r2_std"].fillna(0),
               color=ARM_COLORS["M0"], label="M0", capsize=3)
        ax.bar(x + w / 2, split_sum["d1_1_r2_mean"], w, yerr=split_sum["d1_1_r2_std"].fillna(0),
               color=ARM_COLORS["D1_1"], label="D1_1 (all compounds H counts)", capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels(split_sum["split"], rotation=20, ha="right")
        ax.set_ylabel("MC-30 Clipped R²")
        ax.set_title("D1_1 vs Fresh Matched M0 Across Five Frozen BH Splits (mean ± SD, 3 seeds)")
        ax.legend()
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fp = os.path.join(ana_dir, "d1_1_five_split_r2.%s" % ext)
            fig.savefig(fp, dpi=180)
            saved.append(fp)
        plt.close(fig)

    if not paired_df.empty:
        fig, ax = plt.subplots(figsize=(7.6, 4.0))
        sp_order = [s["split"] for s in FROZEN_D1_1_SPLITS]
        for i, sp in enumerate(sp_order):
            sub = paired_df[paired_df["split"] == sp]
            if sub.empty:
                continue
            ax.scatter([i] * len(sub), sub["delta_r2"], color=ARM_COLORS["D1_1"], zorder=3, s=42)
            ax.plot([i - 0.18, i + 0.18], [sub["delta_r2"].mean()] * 2, color="black", lw=2)
        ax.axhline(0.0, color="gray", ls="--", lw=1)
        ax.set_xticks(range(len(sp_order)))
        ax.set_xticklabels(sp_order, rotation=20, ha="right")
        ax.set_ylabel("Paired ΔR² (D1_1 − M0)")
        ax.set_title("D1_1 Paired Seed ΔR² by Split (individual seeds + mean)")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fp = os.path.join(ana_dir, "d1_1_paired_delta_r2.%s" % ext)
            fig.savefig(fp, dpi=180)
            saved.append(fp)
        plt.close(fig)

    if not grp_df.empty:
        piv = grp_df.groupby(["split", "group_id", "arm"], as_index=False)["rmse"].mean()
        m0_p = piv[piv["arm"] == "M0"].rename(columns={"rmse": "m0_rmse"})
        d11_p = piv[piv["arm"] == "D1_1"].rename(columns={"rmse": "d1_1_rmse"})
        mer = m0_p.merge(d11_p, on=["split", "group_id"])
        if not mer.empty:
            mer["delta_rmse"] = mer["d1_1_rmse"] - mer["m0_rmse"]
            mer = mer.sort_values("delta_rmse")
            fig, ax = plt.subplots(figsize=(8.6, 5.2))
            labels = ["%s:group_%d" % (r["split"], int(r["group_id"])) for _, r in mer.iterrows()]
            colors = ["#2ca02c" if v < 0 else "#d62728" for v in mer["delta_rmse"]]
            ax.barh(range(len(mer)), mer["delta_rmse"], color=colors)
            ax.axvline(0.0, color="black", lw=1)
            ax.set_yticks(range(len(mer)))
            ax.set_yticklabels(labels, fontsize=8)
            ax.set_xlabel("ΔRMSE (D1_1 − M0, negative = better)")
            ax.set_title("BH OOD Anonymous Group RMSE Changes (3-seed mean)")
            fig.tight_layout()
            for ext in ("png", "pdf"):
                fp = os.path.join(ana_dir, "d1_1_ood_per_group_delta_rmse.%s" % ext)
                fig.savefig(fp, dpi=180)
                saved.append(fp)
            plt.close(fig)
    return saved


def analyze_d1_1_experiment(
    exp_dir: str,
    splits_manifest_path: Optional[str] = None,
    data_folder: Optional[str] = None,
    expected_epochs: int = 500,
) -> Dict[str, Any]:
    ana_dir = os.path.join(exp_dir, "analysis")
    os.makedirs(ana_dir, exist_ok=True)
    loaded = load_and_validate_fits(exp_dir, expected_epochs=expected_epochs)
    seed_df, paired_df, ood_mean_df = compute_per_seed_and_paired(loaded)
    split_sum = compute_split_summary(paired_df, ood_mean_df)

    manifest = None
    if splits_manifest_path and data_folder and os.path.isfile(splits_manifest_path):
        manifest = load_and_verify_splits_manifest(
            splits_manifest_path, data_folder, expected_sha256=EXPECTED_SPLITS_MANIFEST_SHA256
        )
    grp_df = compute_ood_per_group(loaded, manifest)

    audit_path = os.path.join(exp_dir, "audit", "d1_1_audit.json")
    collision_note = "see audit/d1_1_audit.json"
    if os.path.isfile(audit_path):
        with open(audit_path, "r", encoding="utf-8") as handle:
            ap = json.load(handle)
        ra = ap.get("reference_csv_audit") or {}
        collision_note = (
            "%d distinct vectors across %d reference structures (%d collision groups; "
            "dibenzylamino pair match=%s, vector=%s)"
            % (
                ra.get("n_distinct_vectors", -1),
                ra.get("n_reference_rows", -1),
                ra.get("n_collision_groups", -1),
                ra.get("dibenzylamino_pair_matches"),
                ra.get("dibenzylamino_vector"),
            )
        )

    _atomic_csv_dump(os.path.join(ana_dir, "d1_1_per_seed_metrics.csv"), seed_df)
    _atomic_csv_dump(os.path.join(ana_dir, "d1_1_paired_deltas.csv"), paired_df)
    _atomic_csv_dump(os.path.join(ana_dir, "d1_1_ood_4test_mean_per_seed.csv"), ood_mean_df)
    _atomic_csv_dump(os.path.join(ana_dir, "d1_1_split_summary.csv"), split_sum)
    _atomic_csv_dump(os.path.join(ana_dir, "d1_1_ood_per_group.csv"), grp_df)
    figs = _save_plots(ana_dir, split_sum, paired_df, grp_df)

    summary_json = {
        "complete": bool(loaded["complete"]),
        "n_fits_loaded": int(loaded["n_loaded"]),
        "n_fits_expected": 30,
        "issues": loaded["issues"],
        "descriptive_only": True,
        "collision_summary": collision_note,
        "figures": figs,
    }
    _atomic_json_dump(os.path.join(ana_dir, "d1_1_analysis_summary.json"), summary_json)

    report_md = "\n\n".join(
        [
            "# D1_1 All-Compounds Hydrogen-Count Benchmark Report (Descriptive)",
            "- **Completeness:** %d / 30 fits loaded (15 pairs) | complete=%s | issues=%s"
            % (loaded["n_loaded"], loaded["complete"], loaded["issues"] or "none"),
            "- **Descriptor collisions:** %s. The original D-MPNN still sees full molecular connectivity."
            % collision_note,
            "- **Disclosure:** Results are strictly descriptive (no model selection, tuning, or "
            "follow-up triggered on test scores). Historical G16 choice was test-informed "
            "(`2026-11-24-ood-improvement-index.md`), and cleaned OOD training pools exclude "
            "the 1 overlapping-group row per Test 1–4. `fullcv01_split70` is a single random check "
            "(not a 10-split average) compared against the `-0.002` BH reference tolerance. "
            "D1_1 changes both descriptor definition and molecule scope versus D1, so D1_1 vs D1 "
            "cannot isolate scope alone.",
            "## Five-Split Summary (MC-30 Clipped R²)\n\n" + _df_to_md(split_sum),
            "## Unweighted 4-Test OOD Mean Per Seed\n\n" + _df_to_md(ood_mean_df),
            "## Per-Seed Metrics (MC-30 + Deterministic)\n\n" + _df_to_md(seed_df),
            "## BH OOD Anonymous Group Errors\n\n" + _df_to_md(grp_df),
        ]
    )
    with open(os.path.join(ana_dir, "d1_1_report.md"), "w", encoding="utf-8") as handle:
        handle.write(report_md + "\n")

    handoff_md = (
        "# D1_1 AI Handoff\n\n"
        "- Fits loaded: %d / 30 (complete=%s)\n"
        "- Issues: %s\n"
        "- Descriptor collisions: %s\n"
        "- Primary CSVs: `analysis/d1_1_split_summary.csv`, `analysis/d1_1_paired_deltas.csv`, "
        "`analysis/d1_1_ood_4test_mean_per_seed.csv`, `analysis/d1_1_ood_per_group.csv`.\n"
        "- Prior D1 and JEPA Stage 1 (`p=0.116`) records remain unchanged.\n"
        % (loaded["n_loaded"], loaded["complete"], loaded["issues"] or "none", collision_note)
    )
    with open(os.path.join(ana_dir, "d1_1_ai_handoff.md"), "w", encoding="utf-8") as handle:
        handle.write(handoff_md)
    return summary_json


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Analyze frozen 30-fit D1_1 benchmark outputs.")
    parser.add_argument("--exp-dir", type=str, required=True)
    parser.add_argument(
        "--splits-manifest",
        type=str,
        default=os.path.join(DEFAULT_REPO_DIR, "output", "d1-1-bh-splits.json"),
    )
    parser.add_argument("--data-folder", type=str, default=os.path.join(DEFAULT_REPO_DIR, "Data"))
    parser.add_argument("--expected-epochs", type=int, default=500)
    args = parser.parse_args(argv)
    res = analyze_d1_1_experiment(
        os.path.abspath(args.exp_dir),
        splits_manifest_path=args.splits_manifest,
        data_folder=args.data_folder,
        expected_epochs=int(args.expected_epochs),
    )
    print("D1_1 analysis complete: %d/30 fits | complete=%s" % (res["n_fits_loaded"], res["complete"]))


if __name__ == "__main__":
    main()
