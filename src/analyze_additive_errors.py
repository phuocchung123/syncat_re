"""Multi-seed additive error decomposition and visualization (R02 Stages C-F).

Pure diagnostic analysis for Buchwald-Hartwig grouped-by-additive validation
runs (e.g., M0 = D-MPNN + G16 on BH Test 3 fold 0, seeds 42/43/44). Uses
existing RDKit, NumPy, Pandas, SciPy, and Matplotlib dependencies only.

Signed-error convention:
    e_i = predicted_yield_i - true_yield_i  (positive = overprediction)

The additive-specific bias decomposition (SSE_total = SSE_bias + SSE_remaining)
is strictly diagnostic; validation-derived offsets are never subtracted from
predictions or reported as predictive improvements.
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
from rdkit import Chem, DataStructs  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

from artifact_io import atomic_output_path  # noqa: E402
from chemical_features import (  # noqa: E402
    DEFAULT_MORGAN_CHIRALITY,
    DEFAULT_MORGAN_DIM,
    DEFAULT_MORGAN_RADIUS,
    ELECTRONIC_DESCRIPTOR_NAMES,
    PHYSCHEM_DESCRIPTOR_NAMES,
    _compute_electronic_raw,
    _compute_physchem_raw,
)
from role_assignment import BHRoleAssigner, ChemicalRole, canonicalize_smiles  # noqa: E402
from validation import compute_regression_metrics  # noqa: E402

PRED_MODES: Tuple[Tuple[str, str], ...] = (
    ("mc_clipped", "predicted_yield"),
    ("det_unclipped", "predicted_yield_det"),
)

_HALIDE_SMARTS: Tuple[Tuple[str, Any], ...] = (
    ("I", Chem.MolFromSmarts("[#53]c")),
    ("Br", Chem.MolFromSmarts("[#35]c")),
    ("Cl", Chem.MolFromSmarts("[#17]c")),
    ("F", Chem.MolFromSmarts("[#9]c")),
)

_DECOMP_TOL = 1e-6


def _atomic_csv_dump(path: str, df: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with atomic_output_path(path) as tmp:
        df.to_csv(tmp, index=False)


def _atomic_json_dump(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with atomic_output_path(path) as tmp:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str)


def _save_fig(fig: plt.Figure, out_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _short_label(smi: str, max_len: int = 24) -> str:
    if len(smi) <= max_len:
        return smi
    return smi[: max_len - 3] + "..."


def classify_halide_family(aryl_halide_smiles: str) -> str:
    """Classify an aryl halide SMILES by aryl-bonded halogen (I > Br > Cl > F)."""
    mol = Chem.MolFromSmiles(str(aryl_halide_smiles).replace("~", "-"))
    if mol is None:
        return "invalid"
    for symbol, pattern in _HALIDE_SMARTS:
        if pattern is not None and mol.HasSubstructMatch(pattern):
            return symbol
    return "other"


def _extract_unique_role(assignment, role: ChemicalRole, label: str, rsmi: str) -> str:
    matches = [
        assignment.reactant_smiles[i]
        for i, r in enumerate(assignment.reactant_roles)
        if r == role
    ]
    if len(matches) != 1:
        raise ValueError(
            "Expected exactly 1 %s in BH reaction, found %d: %r"
            % (label, len(matches), rsmi)
        )
    can = canonicalize_smiles(matches[0])
    if can is None:
        raise ValueError("Could not canonicalize %s %r in reaction %r" % (label, matches[0], rsmi))
    return can


def parse_bh_roles_for_reactions(rsmis: Sequence[str]) -> pd.DataFrame:
    """Parse canonical additive, aryl halide, halide family, ligand, and base per reaction."""
    assigner = BHRoleAssigner(validate_structure=True, allow_reordered=True)
    hal_cache: Dict[str, str] = {}
    cache: Dict[str, Dict[str, str]] = {}
    records: List[Dict[str, str]] = []
    for rsmi in rsmis:
        if rsmi not in cache:
            res = assigner.assign(rsmi)
            add_smi = _extract_unique_role(res, ChemicalRole.ADDITIVE, "additive", rsmi)
            hal_smi = _extract_unique_role(res, ChemicalRole.ELECTROPHILE, "aryl_halide", rsmi)
            lig_smi = _extract_unique_role(res, ChemicalRole.LIGAND, "ligand", rsmi)
            base_smi = _extract_unique_role(res, ChemicalRole.BASE, "base", rsmi)
            if hal_smi not in hal_cache:
                hal_cache[hal_smi] = classify_halide_family(hal_smi)
            cache[rsmi] = {
                "additive_smiles": add_smi,
                "aryl_halide_smiles": hal_smi,
                "halide_family": hal_cache[hal_smi],
                "ligand_smiles": lig_smi,
                "base_smiles": base_smi,
            }
        records.append(dict(cache[rsmi]))
    return pd.DataFrame(records)


def _discover_run_dirs(runs_dir: str) -> List[str]:
    direct = os.path.join(runs_dir, "predictions.csv")
    if os.path.isfile(direct):
        return [runs_dir]
    pattern = os.path.join(runs_dir, "**", "predictions.csv")
    found = sorted({os.path.dirname(p) for p in glob.glob(pattern, recursive=True)})
    if not found:
        raise FileNotFoundError("No predictions.csv files found under %s" % runs_dir)
    return found


def load_run_predictions(
    runs_dir: str,
) -> Tuple[pd.DataFrame, Dict[int, Dict[str, Any]], List[str]]:
    """Load per-reaction predictions, summaries, and parsed BH role columns."""
    run_dirs = _discover_run_dirs(runs_dir)
    frames: List[pd.DataFrame] = []
    summaries: Dict[int, Dict[str, Any]] = {}
    for rdir in run_dirs:
        df = pd.read_csv(os.path.join(rdir, "predictions.csv"))
        required = {"reaction_id", "reaction_smiles", "true_yield", "predicted_yield", "seed"}
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError("Missing required columns %s in %s" % (missing, rdir))
        if "predicted_yield_det" not in df.columns:
            df["predicted_yield_det"] = df["predicted_yield"]
        seed_vals = sorted({int(s) for s in df["seed"].unique()})
        if len(seed_vals) != 1:
            raise ValueError("Expected single seed per run dir %s, got %s" % (rdir, seed_vals))
        seed = seed_vals[0]
        if seed in summaries:
            raise ValueError("Duplicate seed %d discovered across run dirs" % seed)
        sum_path = os.path.join(rdir, "summary.json")
        if os.path.isfile(sum_path):
            with open(sum_path, "r", encoding="utf-8") as handle:
                summaries[seed] = json.load(handle)
        else:
            summaries[seed] = {}
        frames.append(df)

    all_df = pd.concat(frames, ignore_index=True)
    role_df = parse_bh_roles_for_reactions(all_df["reaction_smiles"].tolist())
    for col in role_df.columns:
        all_df[col] = role_df[col].to_numpy()

    y_true = all_df["true_yield"].to_numpy(dtype=np.float64)
    y_mc = all_df["predicted_yield"].to_numpy(dtype=np.float64)
    y_det = all_df["predicted_yield_det"].to_numpy(dtype=np.float64)

    # Exact R02 sign convention: e_i = predicted_yield_i - true_yield_i
    all_df["signed_error"] = y_mc - y_true
    all_df["absolute_error"] = np.abs(all_df["signed_error"])
    all_df["squared_error"] = all_df["signed_error"] ** 2
    all_df["signed_error_det"] = y_det - y_true
    all_df["absolute_error_det"] = np.abs(all_df["signed_error_det"])
    all_df["squared_error_det"] = all_df["signed_error_det"] ** 2
    all_df = all_df.sort_values(["seed", "reaction_id"]).reset_index(drop=True)

    ordered_cols = [
        "dataset", "split", "evaluation_stage", "fold", "seed", "experiment_id",
        "reaction_id", "reaction_smiles", "additive_smiles", "aryl_halide_smiles",
        "halide_family", "ligand_smiles", "base_smiles", "true_yield",
        "predicted_yield", "predicted_yield_det", "signed_error", "absolute_error",
        "squared_error", "signed_error_det", "absolute_error_det", "squared_error_det",
        "n_real_reactants", "n_real_products",
    ]
    present = [c for c in ordered_cols if c in all_df.columns]
    extra = [c for c in all_df.columns if c not in present]
    return all_df[present + extra], summaries, run_dirs


def _check_zero_additive_overlap(
    train_additives: Sequence[str], val_additives: Sequence[str]
) -> None:
    shared = sorted(set(train_additives) & set(val_additives))
    if shared:
        raise ValueError(
            "Leakage error: validation additives overlap with training reference: %s"
            % (shared,)
        )


def _sample_std(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return float("nan")
    return float(np.std(arr, ddof=1))


def compute_exact_bias_decomposition(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    additives: Sequence[str],
) -> Dict[str, Any]:
    """Compute and verify exact SSE_total = SSE_bias + SSE_remaining (diagnostic only)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or len(additives) != yt.size:
        raise ValueError("Shape mismatch in bias decomposition inputs")
    errors = yp - yt
    df = pd.DataFrame({"additive": list(additives), "err": errors})
    sse_total = float(np.sum(errors ** 2))
    sse_bias = 0.0
    sse_remaining = 0.0
    per_add_bias: Dict[str, float] = {}
    for add, grp in df.groupby("additive", sort=True):
        e_a = grp["err"].to_numpy(dtype=np.float64)
        b_a = float(np.mean(e_a))
        per_add_bias[str(add)] = b_a
        sse_bias += float(e_a.size) * (b_a ** 2)
        sse_remaining += float(np.sum((e_a - b_a) ** 2))

    diff = abs(sse_total - (sse_bias + sse_remaining))
    tol = _DECOMP_TOL * max(1.0, sse_total)
    if diff > tol:
        raise ValueError(
            "Exact decomposition failed: SSE_total=%.12f vs sum=%.12f (diff=%.3e > tol=%.3e)"
            % (sse_total, sse_bias + sse_remaining, diff, tol)
        )
    bias_fraction = (sse_bias / sse_total) if sse_total > 0.0 else float("nan")
    return {
        "sse_total": sse_total,
        "sse_bias": sse_bias,
        "sse_remaining": sse_remaining,
        "decomposition_diff": sse_total - (sse_bias + sse_remaining),
        "bias_fraction": bias_fraction,
        "per_additive_bias": per_add_bias,
    }


def _compute_seed_and_additive_tables(
    pred_df: pd.DataFrame, summaries: Dict[int, Dict[str, Any]]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seed_rows: List[Dict[str, Any]] = []
    add_rows: List[Dict[str, Any]] = []
    decomp_rows: List[Dict[str, Any]] = []

    seeds = sorted(int(s) for s in pred_df["seed"].unique())
    for pred_mode, pred_col in PRED_MODES:
        per_mode_decomp: List[Dict[str, Any]] = []
        for seed in seeds:
            sub = pred_df[pred_df["seed"] == seed]
            yt = sub["true_yield"].to_numpy(dtype=np.float64)
            yp = sub[pred_col].to_numpy(dtype=np.float64)
            adds = sub["additive_smiles"].tolist()
            err = yp - yt
            metrics = compute_regression_metrics(yt.tolist(), yp.tolist())
            decomp = compute_exact_bias_decomposition(yt, yp, adds)
            smeta = summaries.get(seed) or {}

            seed_rows.append(
                {
                    "seed": seed,
                    "pred_mode": pred_mode,
                    "n_rows": int(yt.size),
                    "n_additives": int(sub["additive_smiles"].nunique()),
                    "r2": metrics["r2"],
                    "mae": metrics["mae"],
                    "rmse": metrics["rmse"],
                    "pearson": metrics["pearson"],
                    "mean_signed_error": float(np.mean(err)),
                    "error_std": _sample_std(err),
                    "sse_total": decomp["sse_total"],
                    "train_r2_last": smeta.get("train_r2_last"),
                    "train_runtime_sec": smeta.get("train_runtime_sec"),
                    "peak_gpu_memory_mb": smeta.get("peak_gpu_memory_mb"),
                }
            )

            d_row = {
                "row_type": "per_seed",
                "seed": str(seed),
                "pred_mode": pred_mode,
                "n_rows": int(yt.size),
                "n_additives": int(sub["additive_smiles"].nunique()),
                "sse_total": decomp["sse_total"],
                "sse_bias": decomp["sse_bias"],
                "sse_remaining": decomp["sse_remaining"],
                "bias_fraction": decomp["bias_fraction"],
                "remaining_fraction": (
                    1.0 - decomp["bias_fraction"]
                    if math.isfinite(decomp["bias_fraction"])
                    else float("nan")
                ),
                "decomposition_diff": decomp["decomposition_diff"],
                "diagnostic_only": True,
            }
            decomp_rows.append(d_row)
            per_mode_decomp.append(d_row)

            sse_tot = decomp["sse_total"]
            for add, grp in sub.groupby("additive_smiles", sort=True):
                gt = grp["true_yield"].to_numpy(dtype=np.float64)
                gp = grp[pred_col].to_numpy(dtype=np.float64)
                ge = gp - gt
                gm = compute_regression_metrics(gt.tolist(), gp.tolist())
                sse_a = float(np.sum(ge ** 2))
                add_rows.append(
                    {
                        "seed": seed,
                        "pred_mode": pred_mode,
                        "additive_smiles": str(add),
                        "n_rows": int(gt.size),
                        "mean_true_yield": float(np.mean(gt)),
                        "mean_pred_yield": float(np.mean(gp)),
                        "mean_signed_error": float(np.mean(ge)),
                        "mae": gm["mae"],
                        "rmse": gm["rmse"],
                        "r2": gm["r2"],
                        "pearson": gm["pearson"],
                        "error_std": _sample_std(ge),
                        "sse_additive": sse_a,
                        "sse_share": (sse_a / sse_tot) if sse_tot > 0.0 else float("nan"),
                    }
                )

        # Across-seed summaries for decomposition computed strictly AFTER per-seed decomposition
        for stat_name, fn in (
            ("across_seed_mean", lambda vs: float(np.nanmean(vs))),
            ("across_seed_std", _sample_std),
        ):
            decomp_rows.append(
                {
                    "row_type": stat_name,
                    "seed": "mean" if stat_name.endswith("mean") else "std_ddof1",
                    "pred_mode": pred_mode,
                    "n_rows": int(per_mode_decomp[0]["n_rows"]),
                    "n_additives": int(per_mode_decomp[0]["n_additives"]),
                    "sse_total": fn([r["sse_total"] for r in per_mode_decomp]),
                    "sse_bias": fn([r["sse_bias"] for r in per_mode_decomp]),
                    "sse_remaining": fn([r["sse_remaining"] for r in per_mode_decomp]),
                    "bias_fraction": fn([r["bias_fraction"] for r in per_mode_decomp]),
                    "remaining_fraction": fn([r["remaining_fraction"] for r in per_mode_decomp]),
                    "decomposition_diff": float("nan"),
                    "diagnostic_only": True,
                }
            )

    return pd.DataFrame(seed_rows), pd.DataFrame(add_rows), pd.DataFrame(decomp_rows)


def _ols_rss(design: np.ndarray, target: np.ndarray) -> Tuple[float, np.ndarray]:
    coef, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - (design @ coef)
    return float(np.sum(resid ** 2)), design @ coef


def _build_main_design(
    a_idx: np.ndarray, b_idx: np.ndarray, n_a: int, n_b: int, include_a: bool, include_b: bool
) -> np.ndarray:
    cols = [np.ones((a_idx.size, 1), dtype=np.float64)]
    if include_a and n_a > 1:
        mat_a = np.zeros((a_idx.size, n_a - 1), dtype=np.float64)
        mask = a_idx > 0
        mat_a[mask, a_idx[mask] - 1] = 1.0
        cols.append(mat_a)
    if include_b and n_b > 1:
        mat_b = np.zeros((b_idx.size, n_b - 1), dtype=np.float64)
        mask = b_idx > 0
        mat_b[mask, b_idx[mask] - 1] = 1.0
        cols.append(mat_b)
    return np.hstack(cols)


def compute_unbalanced_two_way_decomposition(
    errors: np.ndarray, factor_a: Sequence[str], factor_b: Sequence[str]
) -> Dict[str, Any]:
    """Exact unbalanced two-way least-squares decomposition of errors ~ 1 + A + B + A:B."""
    e = np.asarray(errors, dtype=np.float64)
    a_vals = sorted(set(str(x) for x in factor_a))
    b_vals = sorted(set(str(x) for x in factor_b))
    a_map = {v: i for i, v in enumerate(a_vals)}
    b_map = {v: i for i, v in enumerate(b_vals)}
    a_idx = np.asarray([a_map[str(x)] for x in factor_a], dtype=np.int64)
    b_idx = np.asarray([b_map[str(x)] for x in factor_b], dtype=np.int64)

    grand_mean = float(np.mean(e))
    ss_total_centered = float(np.sum((e - grand_mean) ** 2))
    x_a = _build_main_design(a_idx, b_idx, len(a_vals), len(b_vals), True, False)
    x_b = _build_main_design(a_idx, b_idx, len(a_vals), len(b_vals), False, True)
    x_ab = _build_main_design(a_idx, b_idx, len(a_vals), len(b_vals), True, True)

    rss_a, _ = _ols_rss(x_a, e)
    rss_b, _ = _ols_rss(x_b, e)
    rss_ab, yhat_ab = _ols_rss(x_ab, e)

    cell_keys = list(zip(a_idx.tolist(), b_idx.tolist()))
    cell_df = pd.DataFrame({"cell": cell_keys, "err": e})
    cell_means = cell_df.groupby("cell")["err"].transform("mean").to_numpy(dtype=np.float64)
    rss_cell = float(np.sum((e - cell_means) ** 2))

    ss_add_only = max(0.0, ss_total_centered - rss_a)
    ss_partner_only = max(0.0, ss_total_centered - rss_b)
    ss_partner_given_add = max(0.0, rss_a - rss_ab)
    ss_add_given_partner = max(0.0, rss_b - rss_ab)
    ss_interaction = max(0.0, rss_ab - rss_cell)
    ss_within = max(0.0, rss_cell)

    recon = ss_add_only + ss_partner_given_add + ss_interaction + ss_within
    if abs(ss_total_centered - recon) > _DECOMP_TOL * max(1.0, ss_total_centered):
        raise ValueError(
            "Two-way ANOVA decomposition mismatch: total=%.10f vs recon=%.10f"
            % (ss_total_centered, recon)
        )

    n_obs_cells = int(cell_df["cell"].nunique())
    n_pos_cells = int(len(a_vals) * len(b_vals))
    denom = ss_total_centered if ss_total_centered > 0.0 else float("nan")
    return {
        "grand_mean": grand_mean,
        "ss_total_centered": ss_total_centered,
        "ss_add_only": ss_add_only,
        "ss_partner_only": ss_partner_only,
        "ss_partner_given_add": ss_partner_given_add,
        "ss_add_given_partner": ss_add_given_partner,
        "ss_interaction_given_ab": ss_interaction,
        "ss_within_cell": ss_within,
        "eta2_add_only": ss_add_only / denom if math.isfinite(denom) else float("nan"),
        "eta2_partner_given_add": (
            ss_partner_given_add / denom if math.isfinite(denom) else float("nan")
        ),
        "eta2_interaction": ss_interaction / denom if math.isfinite(denom) else float("nan"),
        "eta2_within_cell": ss_within / denom if math.isfinite(denom) else float("nan"),
        "n_observed_cells": n_obs_cells,
        "n_possible_cells": n_pos_cells,
        "n_missing_cells": n_pos_cells - n_obs_cells,
        "yhat_additive": yhat_ab,
    }


def _interaction_rows_for_slice(
    sub_df: pd.DataFrame,
    pred_col: str,
    partner_col: str,
    interaction_type: str,
    pred_mode: str,
    seed_label: str,
) -> List[Dict[str, Any]]:
    yt = sub_df["true_yield"].to_numpy(dtype=np.float64)
    yp = sub_df[pred_col].to_numpy(dtype=np.float64)
    err = yp - yt
    adds = sub_df["additive_smiles"].tolist()
    partners = sub_df[partner_col].tolist()

    anova = compute_unbalanced_two_way_decomposition(err, adds, partners)
    yhat_add = anova.pop("yhat_additive")

    work = pd.DataFrame(
        {
            "additive_smiles": adds,
            "partner_value": partners,
            "err": err,
            "yhat_add": yhat_add,
        }
    )
    rows: List[Dict[str, Any]] = [
        {
            "row_type": "decomposition",
            "interaction_type": interaction_type,
            "pred_mode": pred_mode,
            "seed": seed_label,
            "additive_smiles": "__ALL__",
            "partner_value": "__ALL__",
            "n_rows": int(err.size),
            "mean_signed_error": anova["grand_mean"],
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "error_std": _sample_std(err),
            "additive_main_pred_mean": float("nan"),
            "interaction_residual_mean": float("nan"),
            "ss_total_centered": anova["ss_total_centered"],
            "ss_add_only": anova["ss_add_only"],
            "ss_partner_only": anova["ss_partner_only"],
            "ss_partner_given_add": anova["ss_partner_given_add"],
            "ss_add_given_partner": anova["ss_add_given_partner"],
            "ss_interaction_given_ab": anova["ss_interaction_given_ab"],
            "ss_within_cell": anova["ss_within_cell"],
            "eta2_add_only": anova["eta2_add_only"],
            "eta2_partner_given_add": anova["eta2_partner_given_add"],
            "eta2_interaction": anova["eta2_interaction"],
            "eta2_within_cell": anova["eta2_within_cell"],
            "n_observed_cells": anova["n_observed_cells"],
            "n_possible_cells": anova["n_possible_cells"],
            "n_missing_cells": anova["n_missing_cells"],
        }
    ]
    for (add, partner), grp in work.groupby(["additive_smiles", "partner_value"], sort=True):
        ge = grp["err"].to_numpy(dtype=np.float64)
        g_add = grp["yhat_add"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "row_type": "cell",
                "interaction_type": interaction_type,
                "pred_mode": pred_mode,
                "seed": seed_label,
                "additive_smiles": str(add),
                "partner_value": str(partner),
                "n_rows": int(ge.size),
                "mean_signed_error": float(np.mean(ge)),
                "mae": float(np.mean(np.abs(ge))),
                "rmse": float(np.sqrt(np.mean(ge ** 2))),
                "error_std": _sample_std(ge),
                "additive_main_pred_mean": float(np.mean(g_add)),
                "interaction_residual_mean": float(np.mean(ge - g_add)),
                "ss_total_centered": float("nan"),
                "ss_add_only": float("nan"),
                "ss_partner_only": float("nan"),
                "ss_partner_given_add": float("nan"),
                "ss_add_given_partner": float("nan"),
                "ss_interaction_given_ab": float("nan"),
                "ss_within_cell": float("nan"),
                "eta2_add_only": float("nan"),
                "eta2_partner_given_add": float("nan"),
                "eta2_interaction": float("nan"),
                "eta2_within_cell": float("nan"),
                "n_observed_cells": anova["n_observed_cells"],
                "n_possible_cells": anova["n_possible_cells"],
                "n_missing_cells": anova["n_missing_cells"],
            }
        )
    return rows


def _build_ensemble_predictions(pred_df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["reaction_id"]
    agg = (
        pred_df.groupby(group_cols, as_index=False)
        .agg(
            additive_smiles=("additive_smiles", "first"),
            aryl_halide_smiles=("aryl_halide_smiles", "first"),
            halide_family=("halide_family", "first"),
            ligand_smiles=("ligand_smiles", "first"),
            base_smiles=("base_smiles", "first"),
            true_yield=("true_yield", "first"),
            predicted_yield=("predicted_yield", "mean"),
            predicted_yield_det=("predicted_yield_det", "mean"),
        )
        .sort_values("reaction_id")
        .reset_index(drop=True)
    )
    return agg


def _compute_interaction_table(
    pred_df: pd.DataFrame,
    ens_df: pd.DataFrame,
    partner_specs: Sequence[Tuple[str, str]],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    seeds = sorted(int(s) for s in pred_df["seed"].unique())
    for partner_col, inter_type in partner_specs:
        for pred_mode, pred_col in PRED_MODES:
            for seed in seeds:
                sub = pred_df[pred_df["seed"] == seed]
                rows.extend(
                    _interaction_rows_for_slice(
                        sub, pred_col, partner_col, inter_type, pred_mode, str(seed)
                    )
                )
            rows.extend(
                _interaction_rows_for_slice(
                    ens_df, pred_col, partner_col, inter_type, pred_mode, "ensemble_mean"
                )
            )
    return pd.DataFrame(rows)


def _count_tanimoto(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    denom = float(np.sum(np.maximum(vec_a, vec_b)))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(np.minimum(vec_a, vec_b)) / denom)


def _safe_corr(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, Optional[float]]:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 3:
        return {"spearman_r": None, "spearman_p": None, "pearson_r": None, "pearson_p": None, "n": int(np.sum(mask))}
    xm, ym = x[mask], y[mask]
    if np.isclose(np.std(xm), 0.0) or np.isclose(np.std(ym), 0.0):
        return {"spearman_r": None, "spearman_p": None, "pearson_r": None, "pearson_p": None, "n": int(xm.size)}
    sp_r, sp_p = spearmanr(xm, ym)
    pe_r, pe_p = pearsonr(xm, ym)
    return {
        "spearman_r": float(sp_r),
        "spearman_p": float(sp_p),
        "pearson_r": float(pe_r),
        "pearson_p": float(pe_p),
        "n": int(xm.size),
    }


def _add_rdkit_descriptors(rec: Dict[str, Any], mol: Chem.Mol) -> None:
    p_vals, p_valid, _ = _compute_physchem_raw(mol)
    for name, val, ok in zip(PHYSCHEM_DESCRIPTOR_NAMES, p_vals, p_valid):
        rec[name] = float(val) if bool(ok) else float("nan")
    e_vals, e_valid, e_reason, _, _, _ = _compute_electronic_raw(mol)
    rec["electronic_status"] = "ok" if not e_reason else e_reason
    for name, val, ok in zip(ELECTRONIC_DESCRIPTOR_NAMES, e_vals, e_valid):
        rec[name] = float(val) if bool(ok) else float("nan")


def _add_additive_error_summaries(
    rec: Dict[str, Any], smi: str, add_metrics_df: pd.DataFrame
) -> None:
    for pred_mode, _ in PRED_MODES:
        sub = add_metrics_df[
            (add_metrics_df["additive_smiles"] == smi)
            & (add_metrics_df["pred_mode"] == pred_mode)
        ]
        suffix = "" if pred_mode == "mc_clipped" else "_det"
        if not sub.empty:
            mean_err = float(sub["mean_signed_error"].mean())
            rec["mean_signed_error" + suffix] = mean_err
            rec["abs_mean_signed_error" + suffix] = abs(mean_err)
            rec["mean_mae" + suffix] = float(sub["mae"].mean())
            rec["mean_rmse" + suffix] = float(sub["rmse"].mean())
            rec["mean_sse_share" + suffix] = float(sub["sse_share"].mean())


def _summarize_similarity_corrs(
    sim_df: pd.DataFrame, n_val: int, n_train: int
) -> Dict[str, Any]:
    corr_summary: Dict[str, Any] = {
        "n_unique_val_additives": n_val,
        "n_unique_train_additives": n_train,
        "caveat": "Exploratory association only; small number of independent additive identities.",
        "associations_mc_clipped": {},
    }
    if sim_df.empty or "mean_rmse" not in sim_df.columns:
        return corr_summary
    feats = (
        "max_tanimoto_bit",
        "mean_top3_tanimoto_bit",
        "max_tanimoto_count",
        "mol_wt",
        "tpsa",
        "logp",
        "gasteiger_max_abs",
    )
    for feat in feats:
        if feat in sim_df.columns:
            corr_summary["associations_mc_clipped"][feat] = {
                "vs_rmse": _safe_corr(sim_df[feat], sim_df["mean_rmse"]),
                "vs_abs_bias": _safe_corr(sim_df[feat], sim_df["abs_mean_signed_error"]),
            }
    return corr_summary


def compute_molecular_similarity_table(
    val_additives: Sequence[str],
    train_additives: Sequence[str],
    add_metrics_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute Morgan similarity (train-only refs) and RDKit descriptors per val additive."""
    uniq_train = sorted({canonicalize_smiles(s) or str(s) for s in train_additives})
    uniq_val = sorted({canonicalize_smiles(s) or str(s) for s in val_additives})
    _check_zero_additive_overlap(uniq_train, uniq_val)

    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=DEFAULT_MORGAN_RADIUS,
        fpSize=DEFAULT_MORGAN_DIM,
        includeChirality=DEFAULT_MORGAN_CHIRALITY,
    )
    train_bit_fps, train_cnt_fps, valid_train_names = [], [], []
    for smi in uniq_train:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        valid_train_names.append(smi)
        train_bit_fps.append(gen.GetFingerprint(mol))
        train_cnt_fps.append(np.asarray(gen.GetCountFingerprintAsNumPy(mol), dtype=np.float64))

    rows: List[Dict[str, Any]] = []
    for smi in uniq_val:
        mol = Chem.MolFromSmiles(smi)
        rec: Dict[str, Any] = {
            "additive_smiles": smi,
            "n_train_reference_additives": len(valid_train_names),
        }
        if mol is None or not train_bit_fps:
            rec.update({"max_tanimoto_bit": float("nan"), "parse_ok": False})
            rows.append(rec)
            continue

        bit_fp = gen.GetFingerprint(mol)
        cnt_fp = np.asarray(gen.GetCountFingerprintAsNumPy(mol), dtype=np.float64)
        bit_sims = [float(DataStructs.TanimotoSimilarity(bit_fp, tfp)) for tfp in train_bit_fps]
        cnt_sims = [_count_tanimoto(cnt_fp, tfp) for tfp in train_cnt_fps]
        best_idx = int(np.argmax(bit_sims))
        rec.update(
            {
                "parse_ok": True,
                "nearest_train_additive_bit": valid_train_names[best_idx],
                "max_tanimoto_bit": float(bit_sims[best_idx]),
                "mean_top3_tanimoto_bit": float(np.mean(sorted(bit_sims, reverse=True)[:3])),
                "mean_all_train_tanimoto_bit": float(np.mean(bit_sims)),
                "max_tanimoto_count": float(np.max(cnt_sims)),
                "mean_top3_tanimoto_count": float(np.mean(sorted(cnt_sims, reverse=True)[:3])),
                "mean_all_train_tanimoto_count": float(np.mean(cnt_sims)),
            }
        )
        _add_rdkit_descriptors(rec, mol)
        _add_additive_error_summaries(rec, smi, add_metrics_df)
        rows.append(rec)

    sim_df = pd.DataFrame(rows)
    return sim_df, _summarize_similarity_corrs(sim_df, len(uniq_val), len(valid_train_names))


def _sign_consistency(errs: np.ndarray) -> Tuple[float, bool]:
    if errs.size == 0:
        return float("nan"), False
    n_pos = int(np.sum(errs > 0.0))
    n_neg = int(np.sum(errs < 0.0))
    n_nz = n_pos + n_neg
    if n_nz == 0:
        return 1.0, True
    frac = float(max(n_pos, n_neg) / errs.size)
    return frac, (n_pos == errs.size or n_neg == errs.size)


def _compute_stability_for_mode(
    pred_df: pd.DataFrame,
    add_metrics_df: pd.DataFrame,
    pred_mode: str,
    pred_col: str,
    seeds: Sequence[int],
) -> List[Dict[str, Any]]:
    err_col = "signed_error" if pred_mode == "mc_clipped" else "signed_error_det"
    rxn_rows: List[Dict[str, Any]] = []
    for rid, grp in pred_df.groupby("reaction_id", sort=True):
        preds = grp[pred_col].to_numpy(dtype=np.float64)
        errs = grp[err_col].to_numpy(dtype=np.float64)
        frac, same = _sign_consistency(errs)
        first = grp.iloc[0]
        rxn_rows.append(
            {
                "level": "reaction",
                "pred_mode": pred_mode,
                "reaction_id": int(rid),
                "additive_smiles": str(first["additive_smiles"]),
                "aryl_halide_smiles": str(first["aryl_halide_smiles"]),
                "ligand_smiles": str(first["ligand_smiles"]),
                "base_smiles": str(first["base_smiles"]),
                "n_rows": 1,
                "n_seeds": int(preds.size),
                "mean_true_yield": float(first["true_yield"]),
                "pred_mean": float(np.mean(preds)),
                "pred_std_across_seeds": _sample_std(preds),
                "pred_range_across_seeds": float(np.max(preds) - np.min(preds)),
                "mean_signed_error": float(np.mean(errs)),
                "error_std_across_seeds": _sample_std(errs),
                "sign_consistency_fraction": frac,
                "all_same_sign": bool(same),
                "mae_mean_across_seeds": float(np.mean(np.abs(errs))),
                "rmse_mean_across_seeds": float(np.sqrt(np.mean(errs ** 2))),
                "bias_std_across_seeds": float("nan"),
            }
        )
    out = list(rxn_rows)
    rxn_df = pd.DataFrame(rxn_rows)
    for add, agrp in rxn_df.groupby("additive_smiles", sort=True):
        am = add_metrics_df[
            (add_metrics_df["additive_smiles"] == add)
            & (add_metrics_df["pred_mode"] == pred_mode)
        ]
        biases = am["mean_signed_error"].to_numpy(dtype=np.float64)
        b_frac, b_same = _sign_consistency(biases)
        sd_vals = agrp["pred_std_across_seeds"].to_numpy(dtype=np.float64)
        rms_sd = (
            float(np.sqrt(np.nanmean(sd_vals ** 2)))
            if np.isfinite(sd_vals).any()
            else float("nan")
        )
        out.append(
            {
                "level": "additive",
                "pred_mode": pred_mode,
                "reaction_id": -1,
                "additive_smiles": str(add),
                "aryl_halide_smiles": "__ALL__",
                "ligand_smiles": "__ALL__",
                "base_smiles": "__ALL__",
                "n_rows": int(len(agrp)),
                "n_seeds": int(len(seeds)),
                "mean_true_yield": float(agrp["mean_true_yield"].mean()),
                "pred_mean": float(agrp["pred_mean"].mean()),
                "pred_std_across_seeds": float(np.nanmean(sd_vals)),
                "pred_range_across_seeds": rms_sd,
                "mean_signed_error": float(np.mean(biases)),
                "error_std_across_seeds": float(agrp["error_std_across_seeds"].mean()),
                "sign_consistency_fraction": b_frac,
                "all_same_sign": bool(b_same),
                "mae_mean_across_seeds": float(am["mae"].mean()),
                "rmse_mean_across_seeds": float(am["rmse"].mean()),
                "bias_std_across_seeds": _sample_std(biases),
            }
        )
    return out


def _compute_ensemble_for_mode(
    pred_df: pd.DataFrame,
    ens_df: pd.DataFrame,
    pred_mode: str,
    pred_col: str,
    seeds: Sequence[int],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    indiv: List[Dict[str, Any]] = []
    for seed in seeds:
        sub = pred_df[pred_df["seed"] == seed]
        yt = sub["true_yield"].to_numpy(dtype=np.float64)
        yp = sub[pred_col].to_numpy(dtype=np.float64)
        m = compute_regression_metrics(yt.tolist(), yp.tolist())
        d = compute_exact_bias_decomposition(yt, yp, sub["additive_smiles"].tolist())
        row = {
            "pred_mode": pred_mode,
            "row_type": "individual_seed",
            "seed": str(seed),
            "n_rows": int(yt.size),
            "r2": m["r2"],
            "mae": m["mae"],
            "rmse": m["rmse"],
            "pearson": m["pearson"],
            "mean_signed_error": float(np.mean(yp - yt)),
            "sse_total": d["sse_total"],
            "sse_bias": d["sse_bias"],
            "sse_remaining": d["sse_remaining"],
            "bias_fraction": d["bias_fraction"],
            "delta_r2_vs_mean_seed": float("nan"),
        }
        rows.append(row)
        indiv.append(row)

    r2_vals = [r["r2"] for r in indiv if r["r2"] is not None]
    mean_r2 = float(np.nanmean(r2_vals)) if r2_vals else float("nan")
    for stat_name, fn in (
        ("seed_summary_mean", lambda vs: float(np.nanmean(vs))),
        ("seed_summary_std", _sample_std),
    ):
        rows.append(
            {
                "pred_mode": pred_mode,
                "row_type": stat_name,
                "seed": "mean" if stat_name.endswith("mean") else "std_ddof1",
                "n_rows": int(indiv[0]["n_rows"]),
                "r2": fn([np.nan if r["r2"] is None else r["r2"] for r in indiv]),
                "mae": fn([r["mae"] for r in indiv]),
                "rmse": fn([r["rmse"] for r in indiv]),
                "pearson": fn([np.nan if r["pearson"] is None else r["pearson"] for r in indiv]),
                "mean_signed_error": fn([r["mean_signed_error"] for r in indiv]),
                "sse_total": fn([r["sse_total"] for r in indiv]),
                "sse_bias": fn([r["sse_bias"] for r in indiv]),
                "sse_remaining": fn([r["sse_remaining"] for r in indiv]),
                "bias_fraction": fn([r["bias_fraction"] for r in indiv]),
                "delta_r2_vs_mean_seed": float("nan"),
            }
        )

    yt_e = ens_df["true_yield"].to_numpy(dtype=np.float64)
    yp_e = ens_df[pred_col].to_numpy(dtype=np.float64)
    em = compute_regression_metrics(yt_e.tolist(), yp_e.tolist())
    ed = compute_exact_bias_decomposition(yt_e, yp_e, ens_df["additive_smiles"].tolist())
    delta = (
        float(em["r2"] - mean_r2)
        if em["r2"] is not None and math.isfinite(mean_r2)
        else float("nan")
    )
    rows.append(
        {
            "pred_mode": pred_mode,
            "row_type": "ensemble_equal_weight",
            "seed": "ensemble_%d" % len(seeds),
            "n_rows": int(yt_e.size),
            "r2": em["r2"],
            "mae": em["mae"],
            "rmse": em["rmse"],
            "pearson": em["pearson"],
            "mean_signed_error": float(np.mean(yp_e - yt_e)),
            "sse_total": ed["sse_total"],
            "sse_bias": ed["sse_bias"],
            "sse_remaining": ed["sse_remaining"],
            "bias_fraction": ed["bias_fraction"],
            "delta_r2_vs_mean_seed": delta,
        }
    )
    return rows


def compute_seed_stability_and_ensemble(
    pred_df: pd.DataFrame, ens_df: pd.DataFrame, add_metrics_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Stage F per-reaction/per-additive seed stability and ensemble table."""
    stab_rows: List[Dict[str, Any]] = []
    ens_rows: List[Dict[str, Any]] = []
    seeds = sorted(int(s) for s in pred_df["seed"].unique())
    for pred_mode, pred_col in PRED_MODES:
        stab_rows.extend(
            _compute_stability_for_mode(pred_df, add_metrics_df, pred_mode, pred_col, seeds)
        )
        ens_rows.extend(
            _compute_ensemble_for_mode(pred_df, ens_df, pred_mode, pred_col, seeds)
        )
    return pd.DataFrame(stab_rows), pd.DataFrame(ens_rows)


def _plot_fig01_obs_vs_pred(ens_df: pd.DataFrame, out_path: str) -> str:
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    for add, grp in ens_df.groupby("additive_smiles", sort=True):
        ax.scatter(
            grp["true_yield"],
            grp["predicted_yield"],
            s=14,
            alpha=0.58,
            label=_short_label(str(add), 26),
        )
    lo = min(float(ens_df["true_yield"].min()), float(ens_df["predicted_yield"].min()))
    hi = max(float(ens_df["true_yield"].max()), float(ens_df["predicted_yield"].max()))
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.0)
    ax.set_xlabel("Observed yield")
    ax.set_ylabel("Predicted yield (3-seed ensemble, MC-30 clipped)")
    ax.set_title("1. Observed vs Predicted Yield by Validation Additive")
    ax.legend(fontsize=7, loc="best", frameon=True)
    ax.grid(alpha=0.3)
    return _save_fig(fig, out_path)


def _plot_fig02_mean_signed_error(add_metrics_df: pd.DataFrame, out_path: str) -> str:
    sub = add_metrics_df[add_metrics_df["pred_mode"] == "mc_clipped"]
    grp = sub.groupby("additive_smiles")["mean_signed_error"].agg(["mean", _sample_std])
    grp = grp.sort_values("mean")
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    y = np.arange(len(grp))
    colors = ["#c44e52" if v >= 0.0 else "#3b6ea5" for v in grp["mean"]]
    errs = grp["_sample_std"].fillna(0.0).to_numpy(dtype=float)
    ax.barh(y, grp["mean"], xerr=errs, color=colors, capsize=3, alpha=0.88)
    ax.axvline(0.0, color="black", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([_short_label(str(s), 32) for s in grp.index], fontsize=8)
    ax.set_xlabel("Mean signed error (pred - true, yield pts) ± seed SD")
    ax.set_title("2. Mean Signed Error per Additive (Positive = Overprediction)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    return _save_fig(fig, out_path)


def _plot_fig03_mae_rmse(add_metrics_df: pd.DataFrame, out_path: str) -> str:
    sub = add_metrics_df[add_metrics_df["pred_mode"] == "mc_clipped"]
    mae_g = sub.groupby("additive_smiles")["mae"].agg(["mean", _sample_std])
    rmse_g = sub.groupby("additive_smiles")["rmse"].agg(["mean", _sample_std]).loc[mae_g.index]
    order = rmse_g["mean"].sort_values(ascending=False).index
    mae_g = mae_g.loc[order]
    rmse_g = rmse_g.loc[order]

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    x = np.arange(len(order))
    w = 0.38
    ax.bar(
        x - w / 2, mae_g["mean"], w,
        yerr=mae_g["_sample_std"].fillna(0.0), capsize=3, label="MAE", color="#4c72b0",
    )
    ax.bar(
        x + w / 2, rmse_g["mean"], w,
        yerr=rmse_g["_sample_std"].fillna(0.0), capsize=3, label="RMSE", color="#dd8452",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([_short_label(str(s), 22) for s in order], rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Error (yield pts, mean ± seed SD)")
    ax.set_title("3. MAE and RMSE per Validation Additive (MC-30 Clipped)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    return _save_fig(fig, out_path)


def _plot_fig04_sse_contribution(add_metrics_df: pd.DataFrame, out_path: str) -> str:
    sub = add_metrics_df[add_metrics_df["pred_mode"] == "mc_clipped"]
    grp = sub.groupby("additive_smiles")["sse_share"].agg(["mean", _sample_std])
    grp = grp.sort_values("mean", ascending=False)
    pct = grp["mean"].to_numpy(dtype=float) * 100.0
    err = grp["_sample_std"].fillna(0.0).to_numpy(dtype=float) * 100.0
    cum = np.cumsum(pct)

    fig, ax1 = plt.subplots(figsize=(8.0, 4.5))
    x = np.arange(len(grp))
    ax1.bar(x, pct, yerr=err, capsize=3, color="#c44e52", alpha=0.85, label="Share of SSE (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([_short_label(str(s), 22) for s in grp.index], rotation=28, ha="right", fontsize=8)
    ax1.set_ylabel("Share of Total Squared Error (%)")
    ax2 = ax1.twinx()
    ax2.plot(x, cum, color="#1f2937", marker="o", linewidth=1.6, label="Cumulative (%)")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Cumulative SSE (%)")
    ax1.set_title("4. Additive Contribution to Total Squared Error (MC-30 Clipped)")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    return _save_fig(fig, out_path)


def _plot_fig05_decomposition(ens_df_tbl: pd.DataFrame, out_path: str) -> str:
    sub = ens_df_tbl[
        (ens_df_tbl["pred_mode"] == "mc_clipped")
        & (ens_df_tbl["row_type"].isin(["individual_seed", "ensemble_equal_weight"]))
    ].copy()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x = np.arange(len(sub))
    b = sub["sse_bias"].to_numpy(dtype=float)
    r = sub["sse_remaining"].to_numpy(dtype=float)
    bf = sub["bias_fraction"].to_numpy(dtype=float) * 100.0
    ax.bar(x, b, color="#c44e52", label="Systematic additive bias (SSE_bias)")
    ax.bar(x, r, bottom=b, color="#4c72b0", label="Remaining within-additive (SSE_remaining)")
    scale = float(np.max(b + r)) if len(sub) else 1.0
    for i in range(len(sub)):
        ax.text(
            i, b[i] + r[i] + 0.015 * scale,
            "%.1f%%\nbias" % bf[i],
            ha="center", va="bottom", fontsize=8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(sub["seed"].tolist(), fontsize=9)
    ax.set_ylabel("Squared Error Sum (yield pts²)")
    ax.set_title("5. Exact Decomposition: Systematic Additive Bias vs Remaining Error")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    return _save_fig(fig, out_path)


def _plot_interaction_heatmap(
    inter_df: pd.DataFrame, title: str, xlabel: str, out_path: str
) -> str:
    sub = inter_df[
        (inter_df["row_type"] == "cell")
        & (inter_df["pred_mode"] == "mc_clipped")
        & (inter_df["seed"] == "ensemble_mean")
    ]
    piv = sub.pivot(index="additive_smiles", columns="partner_value", values="mean_signed_error")
    cnt = sub.pivot(index="additive_smiles", columns="partner_value", values="n_rows")
    vmax = max(1.0, float(np.nanmax(np.abs(piv.to_numpy(dtype=float)))))
    fig, ax = plt.subplots(
        figsize=(max(6.8, 0.9 * len(piv.columns) + 2.8), max(4.2, 0.55 * len(piv.index) + 1.8))
    )
    im = ax.imshow(piv.to_numpy(dtype=float), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels([_short_label(str(s), 26) for s in piv.index], fontsize=8)
    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_xticklabels([_short_label(str(s), 18) for s in piv.columns], rotation=32, ha="right", fontsize=7)
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            val = piv.iloc[i, j]
            if pd.notna(val):
                n_val = int(cnt.iloc[i, j])
                ax.text(j, i, "%.1f\n(n=%d)" % (val, n_val), ha="center", va="center", fontsize=6)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Mean signed error (pred - true)")
    return _save_fig(fig, out_path)


def _plot_fig09_similarity(sim_df: pd.DataFrame, out_path: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
    specs = [
        ("max_tanimoto_bit", "Max Morgan Tanimoto to Train Additives"),
        ("mean_top3_tanimoto_bit", "Mean Top-3 Morgan Tanimoto to Train Additives"),
    ]
    for ax, (col, xlabel) in zip(axes, specs):
        if col not in sim_df.columns or "mean_rmse" not in sim_df.columns:
            ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center")
            continue
        ax.scatter(sim_df[col], sim_df["mean_rmse"], s=65, color="#3b6ea5", alpha=0.88)
        for _, row in sim_df.iterrows():
            ax.annotate(
                _short_label(str(row["additive_smiles"]), 18),
                (row[col], row["mean_rmse"]),
                fontsize=7, xytext=(4, 4), textcoords="offset points",
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean RMSE across seeds (yield pts)")
        ax.grid(alpha=0.35)
    fig.suptitle(
        "9. Structural Similarity vs Error (Exploratory, n=%d unique additives)" % len(sim_df)
    )
    return _save_fig(fig, out_path)


def _plot_fig10_seed_vs_ensemble(ens_tbl: pd.DataFrame, out_path: str) -> str:
    sub = ens_tbl[ens_tbl["row_type"].isin(["individual_seed", "ensemble_equal_weight"])].copy()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for ax, (metric, ylabel) in zip(axes, (("r2", "R²"), ("rmse", "RMSE (yield pts)"))):
        mc = sub[sub["pred_mode"] == "mc_clipped"]
        dt = sub[sub["pred_mode"] == "det_unclipped"]
        labels = mc["seed"].tolist()
        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, mc[metric].fillna(0.0), w, label="MC-30 clipped", color="#4c72b0")
        ax.bar(x + w / 2, dt[metric].fillna(0.0), w, label="Deterministic unclipped", color="#8172b3")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title("%s: Individual Seeds vs Ensemble" % ylabel)
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.suptitle("10. Individual-Seed vs Equal-Weight Ensemble Performance")
    return _save_fig(fig, out_path)


def _generate_all_figures(
    out_dir: str,
    ens_df: pd.DataFrame,
    add_metrics_df: pd.DataFrame,
    ens_tbl: pd.DataFrame,
    hal_inter_df: pd.DataFrame,
    lig_inter_df: pd.DataFrame,
    base_inter_df: pd.DataFrame,
    sim_df: pd.DataFrame,
) -> Dict[str, str]:
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    hal_only = hal_inter_df[hal_inter_df["interaction_type"] == "additive_x_aryl_halide"]
    return {
        "fig_01": _plot_fig01_obs_vs_pred(
            ens_df, os.path.join(fig_dir, "fig_01_observed_vs_predicted_by_additive.png")
        ),
        "fig_02": _plot_fig02_mean_signed_error(
            add_metrics_df, os.path.join(fig_dir, "fig_02_mean_signed_error_per_additive.png")
        ),
        "fig_03": _plot_fig03_mae_rmse(
            add_metrics_df, os.path.join(fig_dir, "fig_03_mae_rmse_per_additive.png")
        ),
        "fig_04": _plot_fig04_sse_contribution(
            add_metrics_df, os.path.join(fig_dir, "fig_04_sse_contribution_per_additive.png")
        ),
        "fig_05": _plot_fig05_decomposition(
            ens_tbl, os.path.join(fig_dir, "fig_05_bias_vs_remaining_decomposition.png")
        ),
        "fig_06": _plot_interaction_heatmap(
            hal_only,
            "6. Additive × Aryl Halide Mean Signed Error (3-Seed Ensemble, MC-30)",
            "Aryl halide (canonical SMILES)",
            os.path.join(fig_dir, "fig_06_additive_halide_error_heatmap.png"),
        ),
        "fig_07": _plot_interaction_heatmap(
            lig_inter_df,
            "7. Additive × Ligand Mean Signed Error (3-Seed Ensemble, MC-30)",
            "Ligand (canonical SMILES)",
            os.path.join(fig_dir, "fig_07_additive_ligand_error_heatmap.png"),
        ),
        "fig_08": _plot_interaction_heatmap(
            base_inter_df,
            "8. Additive × Base Mean Signed Error (3-Seed Ensemble, MC-30)",
            "Base (canonical SMILES)",
            os.path.join(fig_dir, "fig_08_additive_base_error_heatmap.png"),
        ),
        "fig_09": _plot_fig09_similarity(
            sim_df, os.path.join(fig_dir, "fig_09_molecular_similarity_vs_error.png")
        ),
        "fig_10": _plot_fig10_seed_vs_ensemble(
            ens_tbl, os.path.join(fig_dir, "fig_10_seed_vs_ensemble_performance.png")
        ),
    }


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def _write_report_tables(
    out_dir: str,
    seed_df: pd.DataFrame,
    decomp_df: pd.DataFrame,
    ens_tbl: pd.DataFrame,
    hal_df: pd.DataFrame,
    lig_df: pd.DataFrame,
    base_df: pd.DataFrame,
    corr_summary: Dict[str, Any],
) -> str:
    path = os.path.join(out_dir, "report_tables.md")
    inter_decomp = pd.concat(
        [
            d[(d["row_type"] == "decomposition") & (d["seed"] == "ensemble_mean")]
            for d in (hal_df, lig_df, base_df)
        ],
        ignore_index=True,
    )
    keep_inter = [
        "interaction_type", "pred_mode", "n_observed_cells", "n_missing_cells",
        "eta2_add_only", "eta2_partner_given_add", "eta2_interaction", "eta2_within_cell",
    ]
    lines = [
        "# R02 Multi-Seed Additive Error Decomposition — Generated Tables",
        "",
        "> Signed error convention: `e_i = predicted_yield_i - true_yield_i` (positive = overprediction).",
        "> `mc_clipped` uses MC-30 dropout + training-bound clipping; `det_unclipped` is deterministic unclipped.",
        "> Bias decomposition is strictly diagnostic; no validation offsets are applied to predictions.",
        "",
        "## Metrics per Seed",
        _df_to_markdown(seed_df),
        "",
        "## Exact Error Decomposition (`SSE_total = SSE_bias + SSE_remaining`)",
        _df_to_markdown(decomp_df),
        "",
        "## Individual Seed vs Equal-Weight Ensemble",
        _df_to_markdown(ens_tbl),
        "",
        "## Unbalanced Two-Way Interaction Decomposition (3-Seed Ensemble Mean)",
        _df_to_markdown(inter_decomp[keep_inter]),
        "",
        "## Exploratory Similarity Associations",
        "```json",
        json.dumps(corr_summary, indent=2),
        "```",
        "",
    ]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return path


def load_training_additives(training_ref_json: str) -> List[str]:
    """Load canonical unique training-pool additives written strictly from optimization train rows."""
    with open(training_ref_json, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    adds = payload.get("train_unique_additives")
    if not adds:
        raise ValueError("training_ref_json is missing non-empty 'train_unique_additives'")
    return sorted({canonicalize_smiles(s) or str(s) for s in adds})


def analyze_r02_runs(
    runs_dir: str,
    out_dir: str,
    train_additives: Sequence[str],
) -> Dict[str, Any]:
    """Execute complete R02 Stages C-F error decomposition and write 10 CSVs + 10 figures."""
    os.makedirs(out_dir, exist_ok=True)
    pred_df, summaries, run_dirs = load_run_predictions(runs_dir)
    val_additives = sorted(pred_df["additive_smiles"].unique().tolist())
    _check_zero_additive_overlap(train_additives, val_additives)

    seed_df, add_df, decomp_df = _compute_seed_and_additive_tables(pred_df, summaries)
    ens_df = _build_ensemble_predictions(pred_df)

    hal_df = _compute_interaction_table(
        pred_df,
        ens_df,
        [("aryl_halide_smiles", "additive_x_aryl_halide"), ("halide_family", "additive_x_halide_family")],
    )
    lig_df = _compute_interaction_table(pred_df, ens_df, [("ligand_smiles", "additive_x_ligand")])
    base_df = _compute_interaction_table(pred_df, ens_df, [("base_smiles", "additive_x_base")])

    sim_df, corr_summary = compute_molecular_similarity_table(val_additives, train_additives, add_df)
    stab_df, ens_tbl = compute_seed_stability_and_ensemble(pred_df, ens_df, add_df)

    csv_outputs = {
        "predictions_per_reaction.csv": pred_df,
        "metrics_per_seed.csv": seed_df,
        "metrics_per_additive.csv": add_df,
        "error_decomposition.csv": decomp_df,
        "additive_halide_interactions.csv": hal_df,
        "additive_ligand_interactions.csv": lig_df,
        "additive_base_interactions.csv": base_df,
        "molecular_similarity.csv": sim_df,
        "seed_stability.csv": stab_df,
        "ensemble_comparison.csv": ens_tbl,
    }
    for fname, df in csv_outputs.items():
        _atomic_csv_dump(os.path.join(out_dir, fname), df)

    figures = _generate_all_figures(
        out_dir, ens_df, add_df, ens_tbl, hal_df, lig_df, base_df, sim_df
    )
    report_path = _write_report_tables(
        out_dir, seed_df, decomp_df, ens_tbl, hal_df, lig_df, base_df, corr_summary
    )
    summary_payload = {
        "n_runs": len(run_dirs),
        "seeds": sorted(int(s) for s in pred_df["seed"].unique()),
        "n_val_reactions": int(len(ens_df)),
        "n_val_additives": len(val_additives),
        "n_train_reference_additives": len(set(train_additives)),
        "zero_additive_overlap_verified": True,
        "signed_error_convention": "predicted_yield - true_yield",
        "prediction_modes": {
            "mc_clipped": "MC-30 dropout + train-bound clipping",
            "det_unclipped": "deterministic unclipped",
        },
        "diagnostic_only": True,
        "similarity_correlations": corr_summary,
        "csv_files": sorted(csv_outputs.keys()),
        "figures": figures,
        "report_tables": report_path,
    }
    _atomic_json_dump(os.path.join(out_dir, "diagnosis_summary.json"), summary_payload)
    return summary_payload


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="R02 multi-seed BH additive error decomposition.")
    parser.add_argument("--runs-dir", type=str, required=True)
    parser.add_argument("--training-ref", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args(argv)
    train_adds = load_training_additives(args.training_ref)
    summary = analyze_r02_runs(args.runs_dir, args.out, train_adds)
    print(
        "R02 analysis complete: %d runs, %d CSVs, %d figures -> %s"
        % (summary["n_runs"], len(summary["csv_files"]), len(summary["figures"]), args.out)
    )


if __name__ == "__main__":
    main()
