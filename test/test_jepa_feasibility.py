"""Focused tests for Stage 1 split lock, LOAO isolation, permutation, and gate logic."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

SRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from jepa_feasibility import (  # noqa: E402
    build_loao_response_folds,
    build_optimization_grid,
    compute_descriptive_ligand_split_check,
    compute_protocol_hash,
    evaluate_stage1_gate_from_saved_files,
    extract_additive_morgan_features,
    fit_predict_ridge_dual,
    lock_and_audit_bh_test3_split,
    run_stage1_feasibility,
    score_loao_with_targets,
)
from reaction_data import get_graph_data  # noqa: E402

_ADDITIVES_6 = [
    "Cc1ccno1",
    "Cc1ccon1",
    "CCc1ccno1",
    "CCc1ccon1",
    "CCOC(=O)c1cc(C)no1",
    "CCOC(=O)c1cc(C)on1",
]
_HALIDES_3 = ["Clc1ccccc1", "Brc1ccccc1", "Ic1ccccc1"]
_LIGANDS_4 = ["CP(C)C", "CCP(CC)CC", "CCCP(CCC)CCC", "CP(C)CC"]
_BASES_2 = ["CN=C(N(C)C)N(C)C", "CCN=C(N(C)C)N(C)C"]
_AMINE = "Cc1ccc(N)cc1"
_CAT = "[Pd]"
_PROD = "Cc1ccc(Nc2ccccc2)cc1"
_VAL_ADDS = ["c1ccc(-c2ccno2)cc1", "c1ccc(-c2cnoc2)cc1", "COc1ccno1"]
_TEST_ADD = "Fc1cccc(F)c1-c1ccno1"


def _make_rsmi(hal: str, lig: str, base: str, add: str) -> str:
    return "%s.%s.%s.%s.%s.%s>>%s" % (hal, _AMINE, _CAT, lig, base, add, _PROD)


def _write_synthetic_grid_npz(folder: str, val_yield_shift: float = 0.0, test_yield_shift: float = 0.0) -> str:
    """Write a complete synthetic BH OOD NPZ directory matching fold-0 grouped split."""
    os.makedirs(folder, exist_ok=True)
    # Build 9 additives sorted canonically so fold 0 picks exactly 3 additives (indices 0,3,6)
    all_adds = sorted(_ADDITIVES_6 + _VAL_ADDS)
    train_rsmis, train_y = [], []
    valid_rsmis, valid_y = [], []
    for a_i, add in enumerate(all_adds):
        for h_i, hal in enumerate(_HALIDES_3):
            for l_i, lig in enumerate(_LIGANDS_4):
                for b_i, base in enumerate(_BASES_2):
                    rsmi = _make_rsmi(hal, lig, base, add)
                    y_val = float(15.0 + 6.0 * a_i + 8.0 * h_i + 2.0 * l_i + 1.0 * b_i)
                    if a_i % 3 == 0:
                        y_val += val_yield_shift
                    if l_i < 3:
                        train_rsmis.append(rsmi)
                        train_y.append(y_val)
                    else:
                        valid_rsmis.append(rsmi)
                        valid_y.append(y_val)

    test_rsmis = [
        _make_rsmi(hal, _LIGANDS_4[0], _BASES_2[0], _TEST_ADD)
        for hal in _HALIDES_3
    ]
    test_y = [10.0 + test_yield_shift, 40.0 + test_yield_shift, 70.0 + test_yield_shift]

    get_graph_data(train_rsmis, 6, 1, filename=os.path.join(folder, "train.npz"), y_list=train_y, verbose=False)
    get_graph_data(valid_rsmis, 6, 1, filename=os.path.join(folder, "valid.npz"), y_list=valid_y, verbose=False)
    get_graph_data(test_rsmis, 6, 1, filename=os.path.join(folder, "test.npz"), y_list=test_y, verbose=False)
    return folder


def test_ridge_dual_matches_primal_exact():
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(10, 40))
    Y_tr = rng.normal(size=(10, 15))
    X_te = rng.normal(size=(2, 40))
    alpha = 1.0

    pred_dual = fit_predict_ridge_dual(X_tr, Y_tr, X_te, alpha=alpha)
    x_bar = X_tr.mean(axis=0, keepdims=True)
    y_bar = Y_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - x_bar
    Yc = Y_tr - y_bar
    W_primal = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(40), Xc.T @ Yc)
    pred_primal = y_bar + (X_te - x_bar) @ W_primal
    np.testing.assert_allclose(pred_dual, pred_primal, rtol=1e-11, atol=1e-11)


def test_loao_held_out_additive_yield_isolation():
    rsmis, ys, rids = [], [], []
    rid = 0
    for a_i, add in enumerate(_ADDITIVES_6):
        for h_i, hal in enumerate(_HALIDES_3):
            for l_i, lig in enumerate(_LIGANDS_4):
                for b_i, base in enumerate(_BASES_2):
                    rsmis.append(_make_rsmi(hal, lig, base, add))
                    ys.append(float(20.0 + 4.0 * a_i + 5.0 * h_i + 1.5 * l_i + 0.5 * b_i))
                    rids.append(rid)
                    rid += 1

    grid_a = build_optimization_grid(rsmis, ys, rids, check_expected_counts=False)
    # Perturb EVERY yield of held-out additive k=2 by a huge sentinel (+60 pts).
    ys_mod = list(ys)
    target_add = grid_a.additives[2]
    for idx, rsmi in enumerate(rsmis):
        if rsmi.endswith("." + target_add + ">>" + _PROD):
            ys_mod[idx] = 99.0
    grid_b = build_optimization_grid(rsmis, ys_mod, rids, check_expected_counts=False)

    X, _ = extract_additive_morgan_features(grid_a.additives)
    pt_a, ptrue_a, m_a = build_loao_response_folds(grid_a)
    pt_b, ptrue_b, m_b = build_loao_response_folds(grid_b)
    pred_a, _, _, _ = score_loao_with_targets(X, pt_a, ptrue_a, alpha=1.0)
    pred_b, _, _, _ = score_loao_with_targets(X, pt_b, ptrue_b, alpha=1.0)

    # Changing held-out additive k=2 cannot change its reference m_T, training targets, or prediction.
    np.testing.assert_array_equal(m_a[2], m_b[2])
    np.testing.assert_array_equal(pt_a[2], pt_b[2])
    np.testing.assert_array_equal(pred_a[2], pred_b[2])
    # Sanity check: its OWN scoring truth did change.
    assert not np.allclose(ptrue_a[2], ptrue_b[2])


def test_val_and_outer_test_label_sentinels_leave_stage1_unchanged(tmp_path):
    d1 = _write_synthetic_grid_npz(str(tmp_path / "d1"), val_yield_shift=0.0, test_yield_shift=0.0)
    d2 = _write_synthetic_grid_npz(str(tmp_path / "d2"), val_yield_shift=25.0, test_yield_shift=-9.0)

    o1 = str(tmp_path / "out1")
    o2 = str(tmp_path / "out2")
    r1 = run_stage1_feasibility(
        d1, o1, n_permutations=19, perm_seed=42,
        check_expected_counts=False, allow_non_test3_for_test=True,
    )
    r2 = run_stage1_feasibility(
        d2, o2, n_permutations=19, perm_seed=42,
        check_expected_counts=False, allow_non_test3_for_test=True,
    )

    assert r1["split_audit"]["split_hash"] == r2["split_audit"]["split_hash"]
    assert r1["split_audit"]["data_fingerprint"] == r2["split_audit"]["data_fingerprint"]
    for rel in (
        "stage1/oof_predictions.csv",
        "stage1/per_additive_metrics.csv",
        "stage1/permutation_scores.csv",
        "stage1/descriptive_ligand_split.csv",
        "stage1/profile_matrix_full_opt.csv",
    ):
        with open(os.path.join(o1, rel), "rb") as f1, open(os.path.join(o2, rel), "rb") as f2:
            assert f1.read() == f2.read()


def test_final_test_rejected_and_non_test3_rejected(tmp_path):
    d1 = _write_synthetic_grid_npz(str(tmp_path / "not_test3"))
    with pytest.raises(ValueError, match="final_test"):
        lock_and_audit_bh_test3_split(d1, final_test=True, allow_non_test3_for_test=True)
    with pytest.raises(ValueError, match="bh/test3"):
        lock_and_audit_bh_test3_split(d1, final_test=False, allow_non_test3_for_test=False)


def test_descriptive_ligand_split_returns_three_partitions():
    rsmis, ys, rids = [], [], []
    rid = 0
    for a_i, add in enumerate(_ADDITIVES_6):
        for h_i, hal in enumerate(_HALIDES_3):
            for l_i, lig in enumerate(_LIGANDS_4):
                for b_i, base in enumerate(_BASES_2):
                    rsmis.append(_make_rsmi(hal, lig, base, add))
                    ys.append(float(10.0 + (a_i * h_i * 2.0) + l_i + 0.2 * b_i))
                    rids.append(rid)
                    rid += 1
    grid = build_optimization_grid(rsmis, ys, rids, check_expected_counts=False)
    desc = compute_descriptive_ligand_split_check(grid)
    assert len(desc) == 3
    assert set(desc["n_cells"].tolist()) == {len(_ADDITIVES_6) * len(_HALIDES_3)}
    np.testing.assert_allclose(desc["pearson_r"], np.ones(3), atol=1e-12)


def test_gate_failure_and_stale_gate_rejection(tmp_path):
    d1 = _write_synthetic_grid_npz(str(tmp_path / "gate_data"))
    out = str(tmp_path / "gate_out")
    res = run_stage1_feasibility(
        d1, out, n_permutations=19, perm_seed=42,
        check_expected_counts=False, allow_non_test3_for_test=True,
    )
    s1_dir = res["stage1_dir"]
    sp_audit = os.path.join(res["split_dir"], "split_audit.json")

    # Stale commit must be rejected.
    ok, reasons, _ = evaluate_stage1_gate_from_saved_files(
        s1_dir,
        split_audit_path=sp_audit,
        expected_commit="deadbeef",
        expected_split_hash=res["split_audit"]["split_hash"],
        expected_protocol_hash=compute_protocol_hash(),
        expected_data_fingerprint=res["split_audit"]["data_fingerprint"],
        expected_n_add=6,
        expected_n_hal=3,
        expected_n_perm=19,
        expected_min_wins=4,
    )
    assert not ok
    assert any("git_commit" in r for r in reasons)

    # Stale protocol hash must be rejected.
    ok, reasons, _ = evaluate_stage1_gate_from_saved_files(
        s1_dir, split_audit_path=sp_audit, expected_protocol_hash="0" * 64,
        expected_n_add=6, expected_n_hal=3, expected_n_perm=19, expected_min_wins=4,
    )
    assert not ok
    assert any("protocol_hash" in r for r in reasons)

    # Tampered oof_predictions.csv (nonfinite) must block Stage 2 even if gate.json says passed=True.
    gate_p = os.path.join(s1_dir, "gate.json")
    with open(gate_p, "r", encoding="utf-8") as fh:
        g = json.load(fh)
    g["passed"] = True
    with open(gate_p, "w", encoding="utf-8") as fh:
        json.dump(g, fh)

    oof_p = os.path.join(s1_dir, "oof_predictions.csv")
    oof = pd.read_csv(oof_p)
    oof.loc[0, "y_pred_probe"] = np.nan
    oof.to_csv(oof_p, index=False)

    ok, reasons, _ = evaluate_stage1_gate_from_saved_files(
        s1_dir, split_audit_path=sp_audit,
        expected_n_add=6, expected_n_hal=3, expected_n_perm=19, expected_min_wins=4,
    )
    assert not ok
    assert any("nonfinite" in r for r in reasons)


def test_gate_strict_unrounded_boundary_logic(tmp_path):
    """Verify S <= 0 or wins < 6 or p > 0.10 fails with no rounding."""
    s1_dir = tmp_path / "stage1_fake"
    s1_dir.mkdir()
    # Build 11x15 synthetic OOF where probe equals zero except tiny worsening on 6 additives.
    adds = ["a%02d" % i for i in range(11)]
    hals = ["h%02d" % j for j in range(15)]
    rows = []
    for k, a in enumerate(adds):
        for h_i, h in enumerate(hals):
            yt = 2.0
            yp = 4.0001 if k < 6 else 1.9999  # k<6: |err|=2.0001 > |2| (loss); k>=6: win -> 5 wins
            rows.append(
                {
                    "fold": k, "additive_smiles": a, "aryl_halide_smiles": h,
                    "y_true_profile": yt, "y_pred_probe": yp, "y_pred_zero": 0.0,
                }
            )
    pd.DataFrame(rows).to_csv(s1_dir / "oof_predictions.csv", index=False)
    # p = (1 + 100) / 1000 = 0.101 (> 0.10, even though rounds to 0.10 at 2dp)
    oof_arr = pd.DataFrame(rows)
    sse_p = float(np.sum((oof_arr["y_pred_probe"] - oof_arr["y_true_profile"]) ** 2))
    sse_z = float(np.sum(oof_arr["y_true_profile"] ** 2))
    skill = 1.0 - sse_p / sse_z
    perm_rows = [
        {"perm_id": i, "skill_perm": skill + 0.01 if i < 100 else skill - 0.01}
        for i in range(999)
    ]
    pd.DataFrame(perm_rows).to_csv(s1_dir / "permutation_scores.csv", index=False)
    with open(s1_dir / "loao_fit_audit.json", "w", encoding="utf-8") as fh:
        json.dump([{"fold": i} for i in range(11)], fh)
    with open(s1_dir / "gate.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "protocol_hash": compute_protocol_hash(),
                "skill": skill, "sse_probe": sse_p, "sse_zero": sse_z,
                "n_wins": 5, "n_perm_ge": 100, "p_value": 101 / 1000.0,
                "passed": True,  # forged! must be rejected
            },
            fh,
        )
    ok, reasons, _ = evaluate_stage1_gate_from_saved_files(str(s1_dir))
    assert not ok
    assert any("failed_wins_ge_6" in r for r in reasons)
    assert any("failed_p_le_0.10" in r for r in reasons)
