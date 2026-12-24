"""Stage 1 — Locked BH Test 3 split and structure-to-profile feasibility probe.

Implements the frozen protocol ``jepa-additive-response-v1``:
- Locks ``Data/npz/bh/test3`` (3 grouped additive folds, fold 0, cv_seed 42,
  ``final_test=False``) without reading outer-test or inner-validation yields.
- Reproduces the descriptive 2-vs-2 ligand-partition profile correlation on
  the 1,980 optimization rows only.
- Runs 11 leave-one-additive-out (LOAO) folds using fixed multioutput ridge
  regression (intercept, alpha=1.0, float64) on repository Morgan log1p counts
  (radius 2, 2,048 dims, chirality enabled).
- Runs 999 whole-additive block permutations (default_rng(42)) and applies the
  unrounded exploratory gate: S > 0, wins >= 6/11, and p <= 0.10.

No atom mapping, no neural training, no tuning, and no force-pass flag.
"""

from dataclasses import dataclass
import hashlib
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

from analyze_additive_errors import _atomic_csv_dump, _atomic_json_dump, _save_fig, _short_label  # noqa: E402
from chemical_features import (  # noqa: E402
    ChemicalFeatureCache,
    ChemicalFeatureConfig,
    DEFAULT_MORGAN_CHIRALITY,
    DEFAULT_MORGAN_DIM,
    DEFAULT_MORGAN_RADIUS,
)
from matched_difference_loss import parse_bh_context_and_additive  # noqa: E402
from role_assignment import BHRoleAssigner, detect_ood_additive_overlap  # noqa: E402
from run_role_aware import (  # noqa: E402
    _load_outer_pool_and_test,
    get_git_provenance,
    make_grouped_additive_folds,
)

PROTOCOL_VERSION = "jepa-additive-response-v1"
EXPECTED_POOL_ROWS = 3059
EXPECTED_EXCLUDED_INDICES = (521,)
EXPECTED_CLEAN_ROWS = 3058
EXPECTED_OPT_ROWS = 1980
EXPECTED_OPT_ADDITIVES = 11
EXPECTED_VAL_ROWS = 1078
EXPECTED_VAL_ADDITIVES = 6
EXPECTED_CONTEXTS = 180
EXPECTED_HALIDES = 15
EXPECTED_LIGANDS = 4
EXPECTED_BASES = 3
EXPECTED_OOF_CELLS = EXPECTED_OPT_ADDITIVES * EXPECTED_HALIDES  # 165

RIDGE_ALPHA = 1.0
N_PERMUTATIONS = 999
PERM_SEED = 42
CV_N_FOLDS = 3
CV_FOLD = 0
CV_SEED = 42

PASS_MIN_SKILL = 0.0
PASS_MIN_WINS = 6
PASS_MAX_P = 0.10

# Canonical protocol spec for hashing — frozen before viewing Stage 1 results.
PROTOCOL_SPEC: Dict[str, Any] = {
    "protocol_version": PROTOCOL_VERSION,
    "dataset": "Data/npz/bh/test3",
    "final_test": False,
    "n_folds": CV_N_FOLDS,
    "fold": CV_FOLD,
    "cv_seed": CV_SEED,
    "morgan_radius": DEFAULT_MORGAN_RADIUS,
    "morgan_dim": DEFAULT_MORGAN_DIM,
    "morgan_include_chirality": DEFAULT_MORGAN_CHIRALITY,
    "morgan_transform": "log1p",
    "ridge_alpha": RIDGE_ALPHA,
    "ridge_fit_intercept": True,
    "ridge_dtype": "float64",
    "n_permutations": N_PERMUTATIONS,
    "permutation_seed": PERM_SEED,
    "pass_rule": {
        "skill_strictly_gt": PASS_MIN_SKILL,
        "wins_ge": PASS_MIN_WINS,
        "n_additives": EXPECTED_OPT_ADDITIVES,
        "p_le": PASS_MAX_P,
        "rounding": "none",
    },
    "jepa_stage2": {
        "pca_components": 3,
        "target_leave_one_ligand_out": True,
        "predictor": "LayerNorm+Linear(emb_dim,3)",
        "aux_weight": 0.10,
        "var_weight": 0.10,
        "var_floor": 0.5,
        "var_eps": 1e-6,
        "seeds": [42, 43, 44],
        "epochs": 500,
        "batch_size": 128,
        "hidden": 384,
        "depth": 2,
        "dropout": 0.1,
        "lr": 1e-3,
        "weight_decay": 1e-5,
        "lr_milestones": [400, 450],
        "lr_gamma": 0.1,
        "mc_passes": 30,
    },
}


def compute_protocol_hash(spec: Optional[Dict[str, Any]] = None) -> str:
    """Return full SHA-256 hex digest of the frozen protocol specification."""
    payload = PROTOCOL_SPEC if spec is None else spec
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_json(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_array(arr: np.ndarray) -> str:
    contig = np.ascontiguousarray(arr)
    digest = hashlib.sha256()
    digest.update(str(contig.dtype).encode("utf-8"))
    digest.update(str(contig.shape).encode("utf-8"))
    digest.update(contig.tobytes())
    return digest.hexdigest()


@dataclass
class OptimizationGrid:
    """Complete canonical additive x halide x ligand x base yield array."""

    yields: np.ndarray          # float64 [n_add, n_hal, n_lig, n_base]
    reaction_ids: np.ndarray    # int64   [n_add, n_hal, n_lig, n_base]
    additives: List[str]        # sorted canonical additive SMILES
    halides: List[str]          # sorted canonical aryl halide SMILES
    ligands: List[str]          # sorted canonical ligand SMILES
    bases: List[str]            # sorted canonical base SMILES
    context_products: Dict[Tuple[str, str, str], str]


@dataclass
class SplitLock:
    """Locked split with outer-test and inner-val yields strictly omitted."""

    opt_indices: List[int]
    opt_rsmis: List[str]
    opt_y: np.ndarray
    val_indices: List[int]
    val_rsmis: List[str]
    excluded_indices: List[int]
    split_audit: Dict[str, Any]
    role_rows: List[Dict[str, Any]]
    grid: OptimizationGrid


def _validate_test3_path_and_flags(
    input_dir: str, final_test: bool, allow_non_test3_for_test: bool
) -> None:
    if bool(final_test):
        raise ValueError("final_test=True is strictly forbidden in this study")
    norm = os.path.normpath(os.path.abspath(input_dir)).replace("\\", "/").lower()
    if not allow_non_test3_for_test and not norm.endswith("/bh/test3"):
        raise ValueError(
            "This study is locked to Data/npz/bh/test3; got %r" % (input_dir,)
        )


def build_optimization_grid(
    opt_rsmis: Sequence[str],
    opt_y: Sequence[float],
    opt_reaction_ids: Sequence[int],
    check_expected_counts: bool = True,
) -> OptimizationGrid:
    """Build complete canonical ``(additive, halide, ligand, base)`` yield tensor."""
    if not (len(opt_rsmis) == len(opt_y) == len(opt_reaction_ids)):
        raise ValueError("opt_rsmis, opt_y, and opt_reaction_ids lengths must match")
    ys = np.asarray(opt_y, dtype=np.float64)
    if ys.size == 0 or not np.all(np.isfinite(ys)):
        raise ValueError("Optimization yields must be non-empty and finite")
    if float(np.min(ys)) < 0.0 or float(np.max(ys)) > 100.0 or float(np.max(ys)) <= 1.5:
        raise ValueError(
            "Optimization yields must be percentage points in [0, 100] with max > 1.5; "
            "got [%.4f, %.4f]" % (float(np.min(ys)), float(np.max(ys)))
        )

    assigner = BHRoleAssigner(validate_structure=True, allow_reordered=True)
    parsed: List[Tuple[Tuple[str, str, str, str, str, str], str, float, int]] = []
    hlb_products: Dict[Tuple[str, str, str], set] = {}
    ctx_set: set = set()
    add_ctx_seen: set = set()

    for rsmi, y_val, rid in zip(opt_rsmis, ys.tolist(), opt_reaction_ids):
        ctx_key, add_smi = parse_bh_context_and_additive(rsmi, assigner=assigner)
        hal, _, _, lig, base, prod = ctx_key
        if not prod or "." in prod:
            raise ValueError("Expected single-fragment product per context, got %r" % (prod,))
        pair_key = (add_smi, ctx_key)
        if pair_key in add_ctx_seen:
            raise ValueError(
                "Duplicate optimization observation for additive=%s context=%s" % (add_smi, ctx_key)
            )
        add_ctx_seen.add(pair_key)
        ctx_set.add(ctx_key)
        hlb_products.setdefault((hal, lig, base), set()).add(prod)
        parsed.append((ctx_key, add_smi, y_val, int(rid)))

    bad_hlb = {k: sorted(v) for k, v in hlb_products.items() if len(v) != 1}
    if bad_hlb:
        raise ValueError("Multiple products found for same (halide, ligand, base): %s" % bad_hlb)

    additives = sorted({p[1] for p in parsed})
    halides = sorted({p[0][0] for p in parsed})
    ligands = sorted({p[0][3] for p in parsed})
    bases = sorted({p[0][4] for p in parsed})

    if check_expected_counts:
        _verify_grid_counts(len(parsed), len(ctx_set), len(additives), len(halides), len(ligands), len(bases))

    n_expected_cells = len(additives) * len(halides) * len(ligands) * len(bases)
    if len(parsed) != n_expected_cells:
        raise ValueError(
            "Incomplete optimization grid: %d rows != %d (%d x %d x %d x %d)"
            % (len(parsed), n_expected_cells, len(additives), len(halides), len(ligands), len(bases))
        )

    a_idx = {s: i for i, s in enumerate(additives)}
    h_idx = {s: i for i, s in enumerate(halides)}
    l_idx = {s: i for i, s in enumerate(ligands)}
    b_idx = {s: i for i, s in enumerate(bases)}

    y_grid = np.full((len(additives), len(halides), len(ligands), len(bases)), np.nan, dtype=np.float64)
    rid_grid = np.full(y_grid.shape, -1, dtype=np.int64)
    for ctx_key, add_smi, y_val, rid in parsed:
        hal, _, _, lig, base, _ = ctx_key
        ai, hi, li, bi = a_idx[add_smi], h_idx[hal], l_idx[lig], b_idx[base]
        if rid_grid[ai, hi, li, bi] != -1:
            raise ValueError("Grid collision at (%s, %s, %s, %s)" % (add_smi, hal, lig, base))
        y_grid[ai, hi, li, bi] = y_val
        rid_grid[ai, hi, li, bi] = rid

    if not np.all(np.isfinite(y_grid)) or np.any(rid_grid < 0):
        raise ValueError("Optimization grid contains unfilled or non-finite cells")
    ctx_products = {k: next(iter(v)) for k, v in sorted(hlb_products.items())}
    return OptimizationGrid(
        yields=y_grid,
        reaction_ids=rid_grid,
        additives=additives,
        halides=halides,
        ligands=ligands,
        bases=bases,
        context_products=ctx_products,
    )


def _verify_grid_counts(
    n_rows: int, n_ctx: int, n_add: int, n_hal: int, n_lig: int, n_base: int
) -> None:
    expected = (
        ("opt_rows", n_rows, EXPECTED_OPT_ROWS),
        ("contexts", n_ctx, EXPECTED_CONTEXTS),
        ("additives", n_add, EXPECTED_OPT_ADDITIVES),
        ("halides", n_hal, EXPECTED_HALIDES),
        ("ligands", n_lig, EXPECTED_LIGANDS),
        ("bases", n_base, EXPECTED_BASES),
    )
    bad = ["%s=%d (expected %d)" % (k, got, exp) for k, got, exp in expected if got != exp]
    if bad:
        raise ValueError("Optimization context grid mismatch: " + ", ".join(bad))


def _verify_split_counts(
    pool_len: int,
    excluded: List[int],
    clean_len: int,
    opt_len: int,
    val_len: int,
    n_opt_adds: int,
    n_val_adds: int,
) -> None:
    checks = [
        ("pool_rows", pool_len, EXPECTED_POOL_ROWS),
        ("excluded_indices", tuple(excluded), EXPECTED_EXCLUDED_INDICES),
        ("clean_rows", clean_len, EXPECTED_CLEAN_ROWS),
        ("opt_rows", opt_len, EXPECTED_OPT_ROWS),
        ("val_rows", val_len, EXPECTED_VAL_ROWS),
        ("opt_additives", n_opt_adds, EXPECTED_OPT_ADDITIVES),
        ("val_additives", n_val_adds, EXPECTED_VAL_ADDITIVES),
    ]
    bad = ["%s=%r (expected %r)" % (k, got, exp) for k, got, exp in checks if got != exp]
    if bad:
        raise ValueError("BH Test 3 split lock mismatch: " + ", ".join(bad))


def _build_role_rows(
    pool_rsmis: Sequence[str],
    train_len: int,
    excluded_set: set,
    opt_set: set,
    val_set: set,
    assigner: BHRoleAssigner,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for idx, rsmi in enumerate(pool_rsmis):
        if idx in excluded_set:
            part = "excluded_overlap"
        elif idx in opt_set:
            part = "optimization"
        elif idx in val_set:
            part = "inner_val"
        else:
            raise RuntimeError("Pool index %d unassigned" % idx)
        ctx_key, add_smi = parse_bh_context_and_additive(rsmi, assigner=assigner)
        hal, nuc, cat, lig, base, prod = ctx_key
        rows.append(
            {
                "pool_index": int(idx),
                "pool_source": "train.npz" if idx < train_len else "valid.npz",
                "partition": part,
                "additive_smiles": add_smi,
                "aryl_halide_smiles": hal,
                "nucleophile_smiles": nuc,
                "catalyst_smiles": cat,
                "ligand_smiles": lig,
                "base_smiles": base,
                "product_smiles": prod,
                "reaction_smiles": rsmi,
            }
        )
    return rows


def lock_and_audit_bh_test3_split(
    input_dir: str,
    n_folds: int = CV_N_FOLDS,
    fold: int = CV_FOLD,
    cv_seed: int = CV_SEED,
    final_test: bool = False,
    check_expected_counts: bool = True,
    allow_non_test3_for_test: bool = False,
) -> SplitLock:
    """Lock the clean BH Test 3 grouped fold-0 split before touching any yields.

    Never accesses ``test_ds.y`` or ``pool.y[val_indices]``.
    """
    _validate_test3_path_and_flags(input_dir, final_test, allow_non_test3_for_test)
    if int(n_folds) != CV_N_FOLDS or int(fold) != CV_FOLD or int(cv_seed) != CV_SEED:
        raise ValueError(
            "Locked study requires n_folds=%d, fold=%d, cv_seed=%d; got (%d, %d, %d)"
            % (CV_N_FOLDS, CV_FOLD, CV_SEED, int(n_folds), int(fold), int(cv_seed))
        )

    pool, test_ds = _load_outer_pool_and_test(input_dir)
    # Count train.npz length without reading valid/test yields.
    train_npz_path = os.path.join(input_dir, "train.npz")
    train_len = len(pool.datasets[0]) if hasattr(pool, "datasets") else len(pool)
    if not os.path.isfile(train_npz_path):
        raise FileNotFoundError("Missing %s" % train_npz_path)

    # Outer test structures ONLY — test_ds.y is never read.
    overlap = detect_ood_additive_overlap(pool.rsmi, test_ds.rsmi)
    excluded = sorted(int(i) for i in overlap["excluded_train_indices"])
    excluded_set = set(excluded)
    clean_indices = [i for i in range(len(pool)) if i not in excluded_set]
    clean_rsmis = [pool.rsmi[i] for i in clean_indices]

    folds, fold_additives = make_grouped_additive_folds(clean_rsmis, n_folds=int(n_folds))
    val_pos = set(folds[int(fold)])
    opt_indices = [clean_indices[p] for p in range(len(clean_indices)) if p not in val_pos]
    val_indices = [clean_indices[p] for p in folds[int(fold)]]
    opt_set = set(opt_indices)
    val_set = set(val_indices)

    if (opt_set & val_set) or (opt_set & excluded_set) or (val_set & excluded_set):
        raise RuntimeError("Row overlap detected among opt, inner_val, and excluded sets")

    assigner = BHRoleAssigner(validate_structure=True, allow_reordered=True)
    role_rows = _build_role_rows(pool.rsmi, train_len, excluded_set, opt_set, val_set, assigner)
    opt_adds = sorted({r["additive_smiles"] for r in role_rows if r["partition"] == "optimization"})
    val_adds = sorted({r["additive_smiles"] for r in role_rows if r["partition"] == "inner_val"})
    test_adds = sorted(set(overlap["overlapping_additives"]) | {
        parse_bh_context_and_additive(r, assigner=assigner)[1] for r in test_ds.rsmi
    })

    if set(opt_adds) & set(val_adds):
        raise RuntimeError("Additive overlap between optimization and inner validation")
    if (set(opt_adds) | set(val_adds)) & set(test_adds):
        raise RuntimeError("Additive overlap between clean pool and outer test")

    if check_expected_counts:
        _verify_split_counts(
            len(pool), excluded, len(clean_indices), len(opt_indices),
            len(val_indices), len(opt_adds), len(val_adds),
        )

    opt_rsmis = [pool.rsmi[i] for i in opt_indices]
    val_rsmis = [pool.rsmi[i] for i in val_indices]
    # Read yields STRICTLY for optimization indices only.
    opt_y = np.asarray([float(pool.y[i]) for i in opt_indices], dtype=np.float64)
    grid = build_optimization_grid(
        opt_rsmis, opt_y, opt_indices, check_expected_counts=check_expected_counts
    )

    # Split hash depends on structure/IDs ONLY — invariant to val and outer-test yields.
    split_hash_payload = {
        "dataset": "bh/test3",
        "n_folds": int(n_folds),
        "fold": int(fold),
        "cv_seed": int(cv_seed),
        "final_test": False,
        "excluded_indices": excluded,
        "opt_indices": sorted(opt_indices),
        "val_indices": sorted(val_indices),
        "opt_additives": opt_adds,
        "val_additives": val_adds,
        "test_additives": test_adds,
        "opt_rsmis_sorted": sorted(opt_rsmis),
    }
    split_hash = _sha256_json(split_hash_payload)
    # Data fingerprint covers optimization structures + optimization yields ONLY (never val/test yields).
    data_fp = _sha256_json(
        {
            "split_hash": split_hash,
            "opt_yield_sha256": _sha256_array(grid.yields),
            "opt_rid_sha256": _sha256_array(grid.reaction_ids),
        }
    )

    split_audit: Dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "dataset": "bh_ood",
        "split_name": "test3",
        "input_dir": os.path.abspath(input_dir),
        "final_test": False,
        "outer_test_yields_accessed": False,
        "inner_val_yields_accessed_in_stage1": False,
        "n_folds": int(n_folds),
        "fold": int(fold),
        "cv_seed": int(cv_seed),
        "n_pool_original": len(pool),
        "n_train_npz_rows": int(train_len),
        "n_valid_npz_rows": len(pool) - int(train_len),
        "excluded_indices": excluded,
        "overlapping_additives_excluded": sorted(overlap["overlapping_additives"]),
        "n_clean_rows": len(clean_indices),
        "n_opt_rows": len(opt_indices),
        "n_val_rows": len(val_indices),
        "n_outer_test_rows": len(test_ds),
        "n_opt_additives": len(opt_adds),
        "n_val_additives": len(val_adds),
        "n_outer_test_additives": len(test_adds),
        "opt_additives": opt_adds,
        "val_additives": val_adds,
        "fold_additives": {str(k): v for k, v in sorted(fold_additives.items())},
        "n_contexts": len(grid.halides) * len(grid.ligands) * len(grid.bases),
        "n_halides": len(grid.halides),
        "n_ligands": len(grid.ligands),
        "n_bases": len(grid.bases),
        "halides": grid.halides,
        "ligands": grid.ligands,
        "bases": grid.bases,
        "products_per_context": 1,
        "opt_yield_min": float(np.min(grid.yields)),
        "opt_yield_max": float(np.max(grid.yields)),
        "opt_yield_unit": "percentage_points",
        "zero_additive_overlap_outer_test": True,
        "zero_additive_overlap_opt_val": True,
        "split_hash": split_hash,
        "data_fingerprint": data_fp,
    }
    return SplitLock(
        opt_indices=opt_indices,
        opt_rsmis=opt_rsmis,
        opt_y=opt_y,
        val_indices=val_indices,
        val_rsmis=val_rsmis,
        excluded_indices=excluded,
        split_audit=split_audit,
        role_rows=role_rows,
        grid=grid,
    )


def compute_descriptive_ligand_split_check(grid: OptimizationGrid) -> pd.DataFrame:
    """Compute the 3 distinct 2-vs-2 ligand-partition correlations on optimization rows only."""
    if len(grid.ligands) != 4:
        raise ValueError("Expected exactly 4 ligands for 2-vs-2 partition check, got %d" % len(grid.ligands))
    # Subtract mean across additives within every context (h, l, b).
    centered = grid.yields - grid.yields.mean(axis=0, keepdims=True)
    partitions = (
        ((0, 1), (2, 3)),
        ((0, 2), (1, 3)),
        ((0, 3), (1, 2)),
    )
    rows: List[Dict[str, Any]] = []
    for pid, (g1, g2) in enumerate(partitions):
        m1 = centered[:, :, list(g1), :].mean(axis=(2, 3))  # [n_add, n_hal]
        m2 = centered[:, :, list(g2), :].mean(axis=(2, 3))  # [n_add, n_hal]
        v1 = m1.ravel()
        v2 = m2.ravel()
        pe_r, pe_p = pearsonr(v1, v2)
        sp_r, sp_p = spearmanr(v1, v2)
        rows.append(
            {
                "partition_id": pid,
                "group_a_ligands": "|".join(grid.ligands[i] for i in g1),
                "group_b_ligands": "|".join(grid.ligands[i] for i in g2),
                "matrix_shape": "%dx%d" % (m1.shape[0], m1.shape[1]),
                "n_cells": int(v1.size),
                "pearson_r": float(pe_r),
                "pearson_p": float(pe_p),
                "spearman_r": float(sp_r),
                "spearman_p": float(sp_p),
                "note": "Descriptive reproducibility only; does not establish predictability from structure.",
            }
        )
    return pd.DataFrame(rows)


def extract_additive_morgan_features(additives: Sequence[str]) -> Tuple[np.ndarray, str]:
    """Extract repository Morgan log1p counts (radius 2, 2048 dim, chiral) as float64."""
    cfg = ChemicalFeatureConfig(
        use_morgan=True,
        use_physchem=False,
        use_electronic=False,
        morgan_radius=DEFAULT_MORGAN_RADIUS,
        morgan_dim=DEFAULT_MORGAN_DIM,
        morgan_include_chirality=DEFAULT_MORGAN_CHIRALITY,
    )
    cache = ChemicalFeatureCache(config=cfg)
    feats: List[np.ndarray] = []
    for smi in additives:
        entry = cache.get(smi)
        if not entry.parse_ok or not entry.morgan_valid or entry.morgan is None:
            raise ValueError("Invalid Morgan fingerprint for additive %r: %s" % (smi, entry.morgan_reason))
        arr = np.asarray(entry.morgan, dtype=np.float64)
        if arr.shape != (DEFAULT_MORGAN_DIM,) or not np.all(np.isfinite(arr)):
            raise ValueError("Bad Morgan feature vector for additive %r" % (smi,))
        feats.append(arr)
    X = np.vstack(feats).astype(np.float64)
    return X, _sha256_array(X)


def fit_predict_ridge_dual(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    alpha: float = RIDGE_ALPHA,
) -> np.ndarray:
    """Exact float64 multioutput ridge regression with unpenalized intercept (dual solve).

    Algebraically identical to ``min_{W,b} ||Y - XW - b||_F^2 + alpha ||W||_F^2``.
    """
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f <= 0.0:
        raise ValueError("alpha must be finite and > 0, got %r" % (alpha,))
    Xtr = np.asarray(X_train, dtype=np.float64)
    Ytr = np.asarray(Y_train, dtype=np.float64)
    Xte = np.asarray(X_test, dtype=np.float64)
    if Xtr.ndim != 2 or Ytr.ndim != 2 or Xte.ndim != 2:
        raise ValueError("X_train, Y_train, X_test must be 2D arrays")
    if Xtr.shape[0] != Ytr.shape[0] or Xtr.shape[1] != Xte.shape[1]:
        raise ValueError("Shape mismatch in ridge inputs: %s, %s, %s" % (Xtr.shape, Ytr.shape, Xte.shape))
    if not (np.all(np.isfinite(Xtr)) and np.all(np.isfinite(Ytr)) and np.all(np.isfinite(Xte))):
        raise ValueError("Non-finite value in ridge inputs")

    x_bar = Xtr.mean(axis=0, keepdims=True)
    y_bar = Ytr.mean(axis=0, keepdims=True)
    Xc = Xtr - x_bar
    Yc = Ytr - y_bar
    gram = Xc @ Xc.T
    gram[np.diag_indices_from(gram)] += alpha_f
    dual_coef = np.linalg.solve(gram, Yc)
    pred = y_bar + ((Xte - x_bar) @ Xc.T) @ dual_coef
    if not np.all(np.isfinite(pred)):
        raise ValueError("Non-finite ridge prediction produced")
    return pred


def build_loao_response_folds(
    grid: OptimizationGrid,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """Build per-fold training and held-out profiles recomputing m_T(c) from T alone."""
    n_add, n_hal = grid.yields.shape[0], grid.yields.shape[1]
    p_train_folds: List[np.ndarray] = []
    p_true_oof = np.zeros((n_add, n_hal), dtype=np.float64)
    ref_means = np.zeros((n_add, n_hal, grid.yields.shape[2], grid.yields.shape[3]), dtype=np.float64)
    for k in range(n_add):
        t_idx = [j for j in range(n_add) if j != k]
        m_t = grid.yields[t_idx].mean(axis=0)  # [n_hal, n_lig, n_base] from T ONLY
        p_t = (grid.yields[t_idx] - m_t[None, ...]).mean(axis=(2, 3))  # [n_add-1, n_hal]
        p_k = (grid.yields[k] - m_t).mean(axis=(1, 2))  # [n_hal] scored vs same m_T
        p_train_folds.append(p_t)
        p_true_oof[k] = p_k
        ref_means[k] = m_t
    return p_train_folds, p_true_oof, ref_means


def score_loao_with_targets(
    X: np.ndarray,
    p_train_folds: Sequence[np.ndarray],
    p_true_oof: np.ndarray,
    alpha: float = RIDGE_ALPHA,
) -> Tuple[np.ndarray, float, float, float]:
    """Run all LOAO ridge fits and return ``(oof_preds, S, sse_probe, sse_zero)``."""
    n_add, n_hal = p_true_oof.shape
    preds = np.zeros((n_add, n_hal), dtype=np.float64)
    for k in range(n_add):
        t_idx = [j for j in range(n_add) if j != k]
        preds[k] = fit_predict_ridge_dual(X[t_idx], p_train_folds[k], X[k: k + 1], alpha=alpha)[0]
    sse_probe = float(np.sum((preds - p_true_oof) ** 2))
    sse_zero = float(np.sum(p_true_oof ** 2))
    if not (math.isfinite(sse_probe) and math.isfinite(sse_zero)) or sse_zero <= 0.0:
        raise ValueError("Invalid SSE in LOAO probe: sse_probe=%r sse_zero=%r" % (sse_probe, sse_zero))
    skill = float(1.0 - (sse_probe / sse_zero))
    return preds, skill, sse_probe, sse_zero


def run_block_permutation_test(
    X: np.ndarray,
    p_train_folds: Sequence[np.ndarray],
    p_true_oof: np.ndarray,
    observed_skill: float,
    n_permutations: int = N_PERMUTATIONS,
    perm_seed: int = PERM_SEED,
    alpha: float = RIDGE_ALPHA,
) -> Tuple[pd.DataFrame, int, float]:
    """Permute whole structure-to-additive rows keeping response blocks intact."""
    rng = np.random.default_rng(int(perm_seed))
    n_add = X.shape[0]
    perm_rows: List[Dict[str, Any]] = []
    n_ge = 0
    for pid in range(int(n_permutations)):
        perm = rng.permutation(n_add)
        _, s_perm, sse_p, sse_z = score_loao_with_targets(
            X[perm], p_train_folds, p_true_oof, alpha=alpha
        )
        ge = bool(s_perm >= observed_skill)
        if ge:
            n_ge += 1
        perm_rows.append(
            {
                "perm_id": pid,
                "skill_perm": s_perm,
                "sse_probe": sse_p,
                "sse_zero": sse_z,
                "ge_observed": ge,
                "perm_indices": "|".join(str(int(i)) for i in perm.tolist()),
            }
        )
    p_val = float((1 + n_ge) / (int(n_permutations) + 1))
    return pd.DataFrame(perm_rows), int(n_ge), p_val


def _build_stage1_tables(
    grid: OptimizationGrid,
    oof_true: np.ndarray,
    oof_pred: np.ndarray,
    feature_hash: str,
    alpha: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    oof_rows: List[Dict[str, Any]] = []
    add_rows: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []
    n_add, n_hal = oof_true.shape

    for k in range(n_add):
        t_idx = [j for j in range(n_add) if j != k]
        train_adds = [grid.additives[j] for j in t_idx]
        train_rids = sorted(int(r) for r in grid.reaction_ids[t_idx].ravel().tolist())
        hold_rids = sorted(int(r) for r in grid.reaction_ids[k].ravel().tolist())
        audit_rows.append(
            {
                "fold": k,
                "held_out_additive": grid.additives[k],
                "n_train_additives": len(train_adds),
                "train_additives": train_adds,
                "n_train_reactions": len(train_rids),
                "n_held_out_reactions": len(hold_rids),
                "train_reaction_ids": train_rids,
                "held_out_reaction_ids": hold_rids,
                "train_rids_sha256": _sha256_json(train_rids),
                "held_out_rids_sha256": _sha256_json(hold_rids),
                "morgan_features_sha256": feature_hash,
                "ridge_alpha": float(alpha),
            }
        )
        err_p = oof_pred[k] - oof_true[k]
        err_z = 0.0 - oof_true[k]
        sse_p = float(np.sum(err_p ** 2))
        sse_z = float(np.sum(err_z ** 2))
        add_rows.append(
            {
                "additive_smiles": grid.additives[k],
                "n_halides": n_hal,
                "rmse_probe": float(np.sqrt(np.mean(err_p ** 2))),
                "rmse_zero": float(np.sqrt(np.mean(err_z ** 2))),
                "mae_probe": float(np.mean(np.abs(err_p))),
                "mae_zero": float(np.mean(np.abs(err_z))),
                "sse_probe": sse_p,
                "sse_zero": sse_z,
                "skill_additive": float(1.0 - sse_p / sse_z) if sse_z > 0.0 else float("nan"),
                "win": bool(sse_p < sse_z),
            }
        )
        for h in range(n_hal):
            oof_rows.append(
                {
                    "fold": k,
                    "additive_smiles": grid.additives[k],
                    "aryl_halide_smiles": grid.halides[h],
                    "y_true_profile": float(oof_true[k, h]),
                    "y_pred_probe": float(oof_pred[k, h]),
                    "y_pred_zero": 0.0,
                    "err_probe": float(err_p[h]),
                    "err_zero": float(err_z[h]),
                    "sq_err_probe": float(err_p[h] ** 2),
                    "sq_err_zero": float(err_z[h] ** 2),
                }
            )

    centered = grid.yields - grid.yields.mean(axis=0, keepdims=True)
    full_prof = centered.mean(axis=(2, 3))
    prof_df = pd.DataFrame(full_prof, index=grid.additives, columns=grid.halides)
    prof_df.index.name = "additive_smiles"
    return pd.DataFrame(oof_rows), pd.DataFrame(add_rows), prof_df.reset_index(), audit_rows


def _plot_stage1_figures(
    prof_df: pd.DataFrame,
    add_df: pd.DataFrame,
    perm_df: pd.DataFrame,
    obs_skill: float,
    p_val: float,
    fig_dir: str,
) -> Dict[str, str]:
    os.makedirs(fig_dir, exist_ok=True)
    # 1. Profile heatmap (descriptive opt-only full 11x15 centered profile)
    mat = prof_df.drop(columns=["additive_smiles"]).to_numpy(dtype=np.float64)
    vmax = max(1.0, float(np.max(np.abs(mat))))
    fig1, ax1 = plt.subplots(figsize=(9.5, 5.2))
    im = ax1.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax1.set_yticks(np.arange(len(prof_df)))
    ax1.set_yticklabels([_short_label(s, 24) for s in prof_df["additive_smiles"]], fontsize=7)
    hal_cols = [c for c in prof_df.columns if c != "additive_smiles"]
    ax1.set_xticks(np.arange(len(hal_cols)))
    ax1.set_xticklabels([_short_label(s, 14) for s in hal_cols], rotation=35, ha="right", fontsize=6)
    ax1.set_title("Stage 1 (Descriptive, Opt-Only): 11x15 Centered Additive-Halide Response Profile (pts)")
    fig1.colorbar(im, ax=ax1, fraction=0.035, pad=0.02)
    p1 = _save_fig(fig1, os.path.join(fig_dir, "fig_s1_profile_heatmap.png"))

    # 2. Per-additive probe vs zero RMSE and MAE
    fig2, axes2 = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    order = add_df.sort_values("rmse_zero").reset_index(drop=True)
    y_pos = np.arange(len(order))
    h = 0.36
    labels = [
        ("%s %s" % ("*" if bool(w) else " ", _short_label(str(s), 22)))
        for s, w in zip(order["additive_smiles"], order["win"])
    ]
    for ax, col_p, col_z, title in (
        (axes2[0], "rmse_probe", "rmse_zero", "RMSE (yield pts)"),
        (axes2[1], "mae_probe", "mae_zero", "MAE (yield pts)"),
    ):
        ax.barh(y_pos - h / 2, order[col_z], h, label="Zero baseline", color="#7f7f7f", alpha=0.85)
        ax.barh(y_pos + h / 2, order[col_p], h, label="Morgan Ridge (α=1)", color="#1f77b4", alpha=0.9)
        ax.set_xlabel(title)
        ax.set_title(title)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
    axes2[0].set_yticks(y_pos)
    axes2[0].set_yticklabels(labels, fontsize=7)
    axes2[0].legend(fontsize=8)
    fig2.suptitle("Stage 1 LOAO: Structure Probe vs Zero Baseline (* = probe win)")
    p2 = _save_fig(fig2, os.path.join(fig_dir, "fig_s1_probe_vs_zero_error.png"))

    # 3. Permutation null histogram
    fig3, ax3 = plt.subplots(figsize=(7.6, 4.4))
    scores = perm_df["skill_perm"].to_numpy(dtype=np.float64)
    ax3.hist(scores, bins=30, color="#aec7e8", edgecolor="#4c72b0", alpha=0.85, label="999 additive-block permutations")
    ax3.axvline(obs_skill, color="#d62728", linewidth=2.0, label="Observed S = %.4f (p = %.4f)" % (obs_skill, p_val))
    ax3.axvline(0.0, color="black", linestyle="--", linewidth=1.0, label="Zero skill (S = 0)")
    ax3.set_xlabel("Pooled LOAO skill S = 1 - SSE_probe / SSE_zero")
    ax3.set_ylabel("Count")
    ax3.set_title("Stage 1 One-Sided Additive-Block Permutation Check")
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)
    p3 = _save_fig(fig3, os.path.join(fig_dir, "fig_s1_permutation_null.png"))
    return {"profile_heatmap": p1, "probe_vs_zero_error": p2, "permutation_null": p3}


def _check_saved_gate_hashes(
    gate: Dict[str, Any],
    expected_commit: Optional[str],
    expected_split_hash: Optional[str],
    expected_protocol_hash: Optional[str],
    expected_data_fingerprint: Optional[str],
    reasons: List[str],
) -> None:
    checks = (
        ("protocol_hash", expected_protocol_hash or compute_protocol_hash()),
        ("git_commit", expected_commit),
        ("split_hash", expected_split_hash),
        ("data_fingerprint", expected_data_fingerprint),
    )
    for key, exp in checks:
        if exp is None:
            continue
        got = gate.get(key)
        if str(got) != str(exp):
            reasons.append("stale_or_mismatched_%s: got=%r expected=%r" % (key, got, exp))


def _check_oof_and_perm_schema(
    oof_df: pd.DataFrame,
    perm_df: pd.DataFrame,
    expected_n_add: int,
    expected_n_hal: int,
    expected_n_perm: int,
) -> List[str]:
    reasons: List[str] = []
    expected_cells = int(expected_n_add * expected_n_hal)
    if len(oof_df) != expected_cells:
        reasons.append("incomplete_oof_coverage: %d != %d" % (len(oof_df), expected_cells))
    if oof_df["additive_smiles"].nunique() != expected_n_add:
        reasons.append("unexpected_oof_additive_count")
    if oof_df["aryl_halide_smiles"].nunique() != expected_n_hal:
        reasons.append("unexpected_oof_halide_count")
    if oof_df[["additive_smiles", "aryl_halide_smiles"]].duplicated().any():
        reasons.append("duplicate_oof_cells")
    if len(perm_df) != expected_n_perm:
        reasons.append("incomplete_permutations: %d != %d" % (len(perm_df), expected_n_perm))
    elif sorted(perm_df["perm_id"].astype(int).tolist()) != list(range(expected_n_perm)):
        reasons.append("permutation_ids_not_contiguous")
    return reasons


def _recompute_stage1_metrics_from_csvs(
    oof_df: pd.DataFrame,
    perm_df: pd.DataFrame,
    expected_n_add: int,
    expected_n_hal: int,
    expected_n_perm: int,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    req_oof = {"fold", "additive_smiles", "aryl_halide_smiles", "y_true_profile", "y_pred_probe", "y_pred_zero"}
    req_perm = {"perm_id", "skill_perm"}
    if not req_oof.issubset(oof_df.columns):
        return None, ["oof_predictions_missing_columns"]
    if not req_perm.issubset(perm_df.columns):
        return None, ["permutation_scores_missing_columns"]

    reasons = _check_oof_and_perm_schema(
        oof_df, perm_df, expected_n_add, expected_n_hal, expected_n_perm
    )
    yt = oof_df["y_true_profile"].to_numpy(dtype=np.float64)
    yp = oof_df["y_pred_probe"].to_numpy(dtype=np.float64)
    yz = oof_df["y_pred_zero"].to_numpy(dtype=np.float64)
    sp = perm_df["skill_perm"].to_numpy(dtype=np.float64)
    all_fin = (
        np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))
        and np.all(np.isfinite(yz)) and np.all(np.isfinite(sp))
    )
    if not all_fin:
        reasons.append("nonfinite_values_in_stage1_csvs")
        return None, reasons
    if not np.all(yz == 0.0):
        reasons.append("zero_baseline_predictions_not_exact_zero")

    sse_probe = float(np.sum((yp - yt) ** 2))
    sse_zero = float(np.sum((yz - yt) ** 2))
    if sse_zero <= 0.0 or not math.isfinite(sse_zero):
        reasons.append("zero_or_nonfinite_sse_zero")
        return None, reasons
    skill = float(1.0 - sse_probe / sse_zero)

    wins = 0
    for _, grp in oof_df.groupby("additive_smiles", sort=True):
        gt = grp["y_true_profile"].to_numpy(dtype=np.float64)
        gp = grp["y_pred_probe"].to_numpy(dtype=np.float64)
        if float(np.sum((gp - gt) ** 2)) < float(np.sum(gt ** 2)):
            wins += 1
    n_ge = int(np.sum(sp >= skill))
    p_val = float((1 + n_ge) / (len(sp) + 1))
    return {
        "skill": skill,
        "sse_probe": sse_probe,
        "sse_zero": sse_zero,
        "n_wins": wins,
        "n_perm_ge": n_ge,
        "p_value": p_val,
        "pooled_rmse_probe": float(np.sqrt(np.mean((yp - yt) ** 2))),
        "pooled_rmse_zero": float(np.sqrt(np.mean(yt ** 2))),
        "pooled_mae_probe": float(np.mean(np.abs(yp - yt))),
        "pooled_mae_zero": float(np.mean(np.abs(yt))),
    }, reasons


def _load_gate_artifacts(
    stage1_dir: str, split_audit_path: Optional[str]
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    req_files = ("gate.json", "oof_predictions.csv", "permutation_scores.csv", "loao_fit_audit.json")
    missing = ["missing_required_file:%s" % fn for fn in req_files if not os.path.isfile(os.path.join(stage1_dir, fn))]
    if split_audit_path is not None and not os.path.isfile(split_audit_path):
        missing.append("missing_required_file:split_audit.json")
    if missing:
        return None, missing
    try:
        with open(os.path.join(stage1_dir, "gate.json"), "r", encoding="utf-8") as handle:
            gate = json.load(handle)
        with open(os.path.join(stage1_dir, "loao_fit_audit.json"), "r", encoding="utf-8") as handle:
            fit_audit = json.load(handle)
        oof_df = pd.read_csv(os.path.join(stage1_dir, "oof_predictions.csv"))
        perm_df = pd.read_csv(os.path.join(stage1_dir, "permutation_scores.csv"))
        split_audit = None
        if split_audit_path is not None:
            with open(split_audit_path, "r", encoding="utf-8") as handle:
                split_audit = json.load(handle)
    except Exception as exc:
        return None, ["failed_to_read_stage1_artifacts:%s" % exc]
    return {
        "gate": gate,
        "fit_audit": fit_audit,
        "oof_df": oof_df,
        "perm_df": perm_df,
        "split_audit": split_audit,
    }, []


def _check_split_audit_vs_gate(
    split_audit: Optional[Dict[str, Any]], gate: Dict[str, Any], reasons: List[str]
) -> None:
    if split_audit is None:
        return
    checks = (
        (not bool(split_audit.get("final_test", True)), "split_audit_final_test_not_false"),
        (bool(split_audit.get("zero_additive_overlap_outer_test", False)), "split_audit_outer_overlap_not_verified"),
        (bool(split_audit.get("zero_additive_overlap_opt_val", False)), "split_audit_opt_val_overlap_not_verified"),
        (str(split_audit.get("split_hash")) == str(gate.get("split_hash")), "split_hash_mismatch_gate_vs_audit"),
        (
            str(split_audit.get("data_fingerprint")) == str(gate.get("data_fingerprint")),
            "data_fingerprint_mismatch_gate_vs_audit",
        ),
    )
    for ok, msg in checks:
        if not ok:
            reasons.append(msg)


def _check_gate_json_consistency(
    gate: Dict[str, Any], recomp: Dict[str, Any], reasons: List[str]
) -> None:
    for key in ("skill", "sse_probe", "sse_zero", "p_value"):
        g_val = gate.get(key)
        if g_val is None or not math.isfinite(float(g_val)) or not math.isclose(
            float(g_val), float(recomp[key]), rel_tol=1e-12, abs_tol=1e-12
        ):
            reasons.append("gate_json_mismatch_%s" % key)
    if int(gate.get("n_wins", -1)) != int(recomp["n_wins"]):
        reasons.append("gate_json_mismatch_n_wins")
    if int(gate.get("n_perm_ge", -1)) != int(recomp["n_perm_ge"]):
        reasons.append("gate_json_mismatch_n_perm_ge")


def _apply_pass_thresholds(
    recomp: Dict[str, Any], expected_min_wins: int, reasons: List[str]
) -> None:
    if not (recomp["skill"] > PASS_MIN_SKILL):
        reasons.append("failed_skill_gt_0: S=%.12g <= 0" % recomp["skill"])
    if not (recomp["n_wins"] >= int(expected_min_wins)):
        reasons.append("failed_wins_ge_%d: wins=%d" % (int(expected_min_wins), recomp["n_wins"]))
    if not (recomp["p_value"] <= PASS_MAX_P):
        reasons.append("failed_p_le_0.10: p=%.12g > 0.10" % recomp["p_value"])


def evaluate_stage1_gate_from_saved_files(
    stage1_dir: str,
    split_audit_path: Optional[str] = None,
    expected_commit: Optional[str] = None,
    expected_split_hash: Optional[str] = None,
    expected_protocol_hash: Optional[str] = None,
    expected_data_fingerprint: Optional[str] = None,
    expected_n_add: int = EXPECTED_OPT_ADDITIVES,
    expected_n_hal: int = EXPECTED_HALIDES,
    expected_n_perm: int = N_PERMUTATIONS,
    expected_min_wins: int = PASS_MIN_WINS,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Independently recompute and verify the Stage 1 gate strictly from saved files."""
    loaded, load_reasons = _load_gate_artifacts(stage1_dir, split_audit_path)
    if loaded is None:
        return False, load_reasons, {}
    reasons: List[str] = []
    gate = loaded["gate"]
    if not isinstance(loaded["fit_audit"], list) or len(loaded["fit_audit"]) != int(expected_n_add):
        reasons.append("invalid_loao_fit_audit_length")
    _check_split_audit_vs_gate(loaded["split_audit"], gate, reasons)
    _check_saved_gate_hashes(
        gate, expected_commit, expected_split_hash, expected_protocol_hash, expected_data_fingerprint, reasons
    )
    recomp, csv_reasons = _recompute_stage1_metrics_from_csvs(
        loaded["oof_df"], loaded["perm_df"], expected_n_add, expected_n_hal, expected_n_perm
    )
    reasons.extend(csv_reasons)
    if recomp is None:
        return False, reasons, {}
    _check_gate_json_consistency(gate, recomp, reasons)
    _apply_pass_thresholds(recomp, expected_min_wins, reasons)
    passed = len(reasons) == 0
    if bool(gate.get("passed", False)) != passed and not any(r.startswith("failed_") for r in reasons):
        reasons.append("gate_json_passed_flag_mismatch")
        passed = False
    return passed, reasons, recomp


def run_stage1_feasibility(
    input_dir: str,
    out_dir: str,
    n_permutations: int = N_PERMUTATIONS,
    perm_seed: int = PERM_SEED,
    alpha: float = RIDGE_ALPHA,
    check_expected_counts: bool = True,
    allow_non_test3_for_test: bool = False,
) -> Dict[str, Any]:
    """Execute split lock + deterministic Stage 1 feasibility probe and verify gate."""
    out_abs = os.path.abspath(out_dir)
    split_dir = os.path.join(out_abs, "split")
    s1_dir = os.path.join(out_abs, "stage1")
    fig_dir = os.path.join(s1_dir, "figures")
    os.makedirs(split_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    provenance = get_git_provenance(repo_dir)
    protocol_hash = compute_protocol_hash()

    lock = lock_and_audit_bh_test3_split(
        input_dir,
        check_expected_counts=check_expected_counts,
        allow_non_test3_for_test=allow_non_test3_for_test,
    )
    split_audit_path = os.path.join(split_dir, "split_audit.json")
    _atomic_json_dump(split_audit_path, lock.split_audit)
    _atomic_csv_dump(os.path.join(split_dir, "split_ids.csv"), pd.DataFrame(lock.role_rows))

    # 1. Descriptive 2-vs-2 ligand partition check (opt-only).
    desc_df = compute_descriptive_ligand_split_check(lock.grid)
    _atomic_csv_dump(os.path.join(s1_dir, "descriptive_ligand_split.csv"), desc_df)

    # 2. Structure features (Morgan log1p counts, radius 2, 2048 dim, chirality enabled).
    X, feat_hash = extract_additive_morgan_features(lock.grid.additives)

    # 3. 11 LOAO folds within optimization additives.
    p_train_folds, p_true_oof, _ = build_loao_response_folds(lock.grid)
    oof_pred, obs_skill, sse_probe, sse_zero = score_loao_with_targets(
        X, p_train_folds, p_true_oof, alpha=alpha
    )
    oof_df, add_df, prof_df, audit_rows = _build_stage1_tables(
        lock.grid, p_true_oof, oof_pred, feat_hash, alpha
    )
    _atomic_csv_dump(os.path.join(s1_dir, "oof_predictions.csv"), oof_df)
    _atomic_csv_dump(os.path.join(s1_dir, "per_additive_metrics.csv"), add_df)
    _atomic_csv_dump(os.path.join(s1_dir, "profile_matrix_full_opt.csv"), prof_df)
    _atomic_json_dump(os.path.join(s1_dir, "loao_fit_audit.json"), audit_rows)

    # 4. Additive-block permutation test.
    perm_df, n_perm_ge, p_val = run_block_permutation_test(
        X, p_train_folds, p_true_oof, obs_skill,
        n_permutations=n_permutations, perm_seed=perm_seed, alpha=alpha,
    )
    _atomic_csv_dump(os.path.join(s1_dir, "permutation_scores.csv"), perm_df)

    n_add = len(lock.grid.additives)
    min_wins = PASS_MIN_WINS if n_add == EXPECTED_OPT_ADDITIVES else (n_add // 2 + 1)
    n_wins = int(add_df["win"].sum())
    pooled_rmse_probe = float(np.sqrt(np.mean((oof_pred - p_true_oof) ** 2)))
    pooled_rmse_zero = float(np.sqrt(np.mean(p_true_oof ** 2)))
    pooled_mae_probe = float(np.mean(np.abs(oof_pred - p_true_oof)))
    pooled_mae_zero = float(np.mean(np.abs(p_true_oof)))

    pooled_metrics = {
        "n_additives": n_add,
        "n_halides": len(lock.grid.halides),
        "n_oof_cells": int(oof_df.shape[0]),
        "sse_probe": sse_probe,
        "sse_zero": sse_zero,
        "skill": obs_skill,
        "n_wins": n_wins,
        "min_wins_required": min_wins,
        "n_permutations": int(n_permutations),
        "n_perm_ge": n_perm_ge,
        "p_value": p_val,
        "pooled_rmse_probe": pooled_rmse_probe,
        "pooled_rmse_zero": pooled_rmse_zero,
        "pooled_mae_probe": pooled_mae_probe,
        "pooled_mae_zero": pooled_mae_zero,
        "morgan_features_sha256": feat_hash,
        "ridge_alpha": float(alpha),
    }
    _atomic_json_dump(os.path.join(s1_dir, "pooled_metrics.json"), pooled_metrics)

    # Evaluate exact unrounded gate rule.
    fail_reasons: List[str] = []
    if not (obs_skill > PASS_MIN_SKILL):
        fail_reasons.append("failed_skill_gt_0: S=%.12g <= 0" % obs_skill)
    if not (n_wins >= min_wins):
        fail_reasons.append("failed_wins_ge_%d: wins=%d" % (min_wins, n_wins))
    if not (p_val <= PASS_MAX_P):
        fail_reasons.append("failed_p_le_0.10: p=%.12g > 0.10" % p_val)
    passed = len(fail_reasons) == 0

    gate_payload: Dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_hash": protocol_hash,
        "git_commit": provenance["git_commit"],
        "git_dirty": provenance["git_dirty"],
        "code_sha256": provenance["code_sha256"],
        "split_hash": lock.split_audit["split_hash"],
        "data_fingerprint": lock.split_audit["data_fingerprint"],
        "inputs": {
            "input_dir": os.path.abspath(input_dir),
            "dataset": "bh/test3",
            "n_folds": CV_N_FOLDS,
            "fold": CV_FOLD,
            "cv_seed": CV_SEED,
            "final_test": False,
            "n_opt_rows": len(lock.opt_indices),
            "n_opt_additives": n_add,
            "n_val_rows_sealed": len(lock.val_indices),
            "n_val_additives_sealed": lock.split_audit["n_val_additives"],
            "morgan_features_sha256": feat_hash,
            "ridge_alpha": float(alpha),
            "n_permutations": int(n_permutations),
            "permutation_seed": int(perm_seed),
        },
        "rule": {
            "skill_strictly_gt": PASS_MIN_SKILL,
            "wins_ge": min_wins,
            "p_le": PASS_MAX_P,
            "rounding": "none",
            "all_required": True,
        },
        "skill": obs_skill,
        "sse_probe": sse_probe,
        "sse_zero": sse_zero,
        "n_wins": n_wins,
        "n_additives": n_add,
        "n_oof_cells": int(oof_df.shape[0]),
        "n_perm_ge": n_perm_ge,
        "n_permutations": int(n_permutations),
        "p_value": p_val,
        "passed": passed,
        "reasons": fail_reasons,
        "recomputed_verified": False,
    }
    gate_path = os.path.join(s1_dir, "gate.json")
    _atomic_json_dump(gate_path, gate_payload)

    # Independent recomputation directly from saved CSVs.
    re_passed, re_reasons, _ = evaluate_stage1_gate_from_saved_files(
        s1_dir,
        split_audit_path=split_audit_path,
        expected_commit=provenance["git_commit"],
        expected_split_hash=lock.split_audit["split_hash"],
        expected_protocol_hash=protocol_hash,
        expected_data_fingerprint=lock.split_audit["data_fingerprint"],
        expected_n_add=n_add,
        expected_n_hal=len(lock.grid.halides),
        expected_n_perm=int(n_permutations),
        expected_min_wins=min_wins,
    )
    if re_passed != passed:
        raise RuntimeError(
            "Independent gate recomputation disagrees with gate.json: %s vs %s (%s)"
            % (re_passed, passed, re_reasons)
        )
    gate_payload["recomputed_verified"] = True
    _atomic_json_dump(gate_path, gate_payload)

    figs = _plot_stage1_figures(prof_df, add_df, perm_df, obs_skill, p_val, fig_dir)
    return {
        "split_audit": lock.split_audit,
        "descriptive_ligand_split": desc_df.to_dict(orient="records"),
        "pooled_metrics": pooled_metrics,
        "gate": gate_payload,
        "figures": figs,
        "stage1_dir": s1_dir,
        "split_dir": split_dir,
    }
