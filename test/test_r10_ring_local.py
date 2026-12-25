"""Focused tests for R10 ring-local isoxazole descriptors, leakage safety, and parity."""

import ast
import json
import os
import sys

import numpy as np
from rdkit import Chem
import torch

SRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
REPO_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from analyze_r10 import analyze_r10  # noqa: E402
from jepa_feasibility import (  # noqa: E402
    build_loao_response_folds,
    build_optimization_grid,
    extract_additive_morgan_features,
)
from r10_experiment import (  # noqa: E402
    BENZISOXAZOLE_STRUCTURAL_PAIR,
    DIBENZYL_PAIR,
    ESTER_STRUCTURAL_PAIR,
    build_parser as build_r10_parser,
    fit_transform_ring_fold,
    run_permutations_cpu,
    run_permutations_torch_batched,
    run_r10_experiment,
    score_arm_loao_cpu,
)
from reaction_data import get_graph_data  # noqa: E402
from ring_local_features import (  # noqa: E402
    RING_LOCAL_DESCRIPTOR_NAMES,
    RING_LOCAL_DIM,
    extract_ring_local_isoxazole_features,
    extract_ring_local_matrix,
)

_ADDS_6 = [
    "Cc1ccno1",
    "Cc1ccon1",
    "CCOC(=O)c1cc(C)on1",
    "CCOC(=O)c1cc(OC)no1",
    DIBENZYL_PAIR[0],
    DIBENZYL_PAIR[1],
]
_HALS_3 = ["Clc1ccccc1", "Brc1ccccc1", "Ic1ccccc1"]
_LIGS_4 = ["CP(C)C", "CCP(CC)CC", "CCCP(CCC)CCC", "CP(C)CC"]
_BASES_2 = ["CN=C(N(C)C)N(C)C", "CCN=C(N(C)C)N(C)C"]
_AMINE = "Cc1ccc(N)cc1"
_CAT = "[Pd]"
_PROD = "Cc1ccc(Nc2ccccc2)cc1"
_VAL_ADDS = ["c1ccc(-c2ccno2)cc1", "c1ccc(-c2cnoc2)cc1", "c1ccc2oncc2c1"]
_TEST_ADD = "Fc1cccc(F)c1-c1ccno1"


def _idx(name: str) -> int:
    return RING_LOCAL_DESCRIPTOR_NAMES.index(name)


def _rsmi(hal: str, lig: str, base: str, add: str) -> str:
    return "%s.%s.%s.%s.%s.%s>>%s" % (hal, _AMINE, _CAT, lig, base, add, _PROD)


def test_ring_local_dimension_and_invalid_inputs():
    assert RING_LOCAL_DIM == 120
    assert len(set(RING_LOCAL_DESCRIPTOR_NAMES)) == RING_LOCAL_DIM

    bad_non_isox = extract_ring_local_isoxazole_features("c1ccccc1")
    assert not bad_non_isox.valid and bad_non_isox.reason == "no_aromatic_isoxazole_match"
    assert np.all(np.isnan(bad_non_isox.values))

    bad_smi = extract_ring_local_isoxazole_features("NOT_A_SMILES")
    assert not bad_smi.valid and bad_smi.reason == "invalid_smiles"


def test_regioisomer_discrimination_and_smiles_order_invariance():
    # 1. Dibenzylamino regioisomer pair (C5 vs C3 substitution)
    r_a = extract_ring_local_isoxazole_features(DIBENZYL_PAIR[0])
    r_b = extract_ring_local_isoxazole_features(DIBENZYL_PAIR[1])
    assert r_a.valid and r_b.valid
    assert r_a.values[_idx("asym_heavy_C3_minus_C5")] * r_b.values[_idx("asym_heavy_C3_minus_C5")] < 0.0
    assert r_a.values[_idx("asym_mr_C3_minus_C5")] * r_b.values[_idx("asym_mr_C3_minus_C5")] < 0.0
    assert r_a.values[_idx("asym_dist1_hetero_C3_minus_C5")] * r_b.values[_idx("asym_dist1_hetero_C3_minus_C5")] < 0.0
    assert abs(r_a.values[_idx("q_C3_minus_C5")] - r_b.values[_idx("q_C3_minus_C5")]) > 1e-4

    # 2. Benzisoxazole pair: 1,2-benzisoxazole (C4-C5 fused) vs 2,1-benzisoxazole (C3-C4 fused)
    b1 = extract_ring_local_isoxazole_features(BENZISOXAZOLE_STRUCTURAL_PAIR[0])
    b2 = extract_ring_local_isoxazole_features(BENZISOXAZOLE_STRUCTURAL_PAIR[1])
    assert b1.valid and b2.valid
    assert b1.values[_idx("has_fused_ring")] == 1.0 and b2.values[_idx("has_fused_ring")] == 1.0
    assert b1.values[_idx("asym_fused_C34_minus_C45")] == -1.0
    assert b2.values[_idx("asym_fused_C34_minus_C45")] == 1.0

    # 3. Ester structural pair
    e1 = extract_ring_local_isoxazole_features(ESTER_STRUCTURAL_PAIR[0])
    e2 = extract_ring_local_isoxazole_features(ESTER_STRUCTURAL_PAIR[1])
    assert e1.valid and e2.valid
    assert np.linalg.norm(e1.values - e2.values) > 1.0

    # 4. Random SMILES atom-ordering invariance
    mol = Chem.MolFromSmiles(DIBENZYL_PAIR[0])
    for _ in range(5):
        rand_smi = Chem.MolToSmiles(mol, doRandom=True)
        r_rand = extract_ring_local_isoxazole_features(rand_smi)
        assert r_rand.valid
        np.testing.assert_allclose(r_rand.values, r_a.values, rtol=1e-12, atol=1e-12)


def test_inside_fold_scaler_and_held_out_isolation():
    rng = np.random.default_rng(11)
    rsmis, ys, rids = [], [], []
    rid = 0
    a_eff = rng.normal(0.0, 5.0, size=(len(_ADDS_6), len(_HALS_3)))
    for a_i, add in enumerate(_ADDS_6):
        for h_i, hal in enumerate(_HALS_3):
            for l_i, lig in enumerate(_LIGS_4):
                for b_i, base in enumerate(_BASES_2):
                    rsmis.append(_rsmi(hal, lig, base, add))
                    ys.append(float(np.clip(45.0 + a_eff[a_i, h_i] + 2.0 * l_i + b_i, 0.0, 100.0)))
                    rids.append(rid)
                    rid += 1
    grid = build_optimization_grid(rsmis, ys, rids, check_expected_counts=False)
    xm, _ = extract_additive_morgan_features(grid.additives)
    xr, _, _ = extract_ring_local_matrix(grid.additives)
    pt, ptrue, _ = build_loao_response_folds(grid)

    # Perturb held-out additive k=2 descriptor vector wildly -> scaler & prediction for fold 2
    xr_mod = xr.copy()
    xr_mod[2] += 100.0
    _, _, mu_a, sd_a, _ = fit_transform_ring_fold(xr[[0, 1, 3, 4, 5]], xr[2:3])
    _, _, mu_b, sd_b, _ = fit_transform_ring_fold(xr_mod[[0, 1, 3, 4, 5]], xr_mod[2:3])
    np.testing.assert_array_equal(mu_a, mu_b)
    np.testing.assert_array_equal(sd_a, sd_b)

    # Constant column inside training fold must map to 0.0 safely (no NaN/Inf).
    xr_const = xr.copy()
    xr_const[:, 0] = 7.0
    tr_s, te_s, _, _, active = fit_transform_ring_fold(xr_const[:5], xr_const[5:6])
    assert not active[0]
    assert np.all(tr_s[:, 0] == 0.0) and np.all(te_s[:, 0] == 0.0)

    # CPU vs PyTorch batched permutation equivalence across ALL 3 arms.
    perms = np.stack([np.random.default_rng(42).permutation(len(_ADDS_6)) for _ in range(15)], axis=0)
    for arm in ("A_morgan", "B_ring_local", "C_morgan_plus_ring_local"):
        cpu_s, _ = run_permutations_cpu(arm, xm, xr, pt, ptrue, perms, alpha=1.0)
        bat_s, _ = run_permutations_torch_batched(
            arm, xm, xr, pt, ptrue, perms, device=torch.device("cpu"), alpha=1.0
        )
        np.testing.assert_allclose(cpu_s, bat_s, rtol=1e-11, atol=1e-11)

    # Changing held-out additive yields cannot alter its fold prediction for ANY arm.
    ys_mod = list(ys)
    held_add = grid.additives[2]
    for i, r in enumerate(rsmis):
        if r.endswith("." + held_add + ">>" + _PROD):
            ys_mod[i] = 98.0
    grid_mod = build_optimization_grid(rsmis, ys_mod, rids, check_expected_counts=False)
    pt_m, ptrue_m, _ = build_loao_response_folds(grid_mod)
    for arm in ("A_morgan", "B_ring_local", "C_morgan_plus_ring_local"):
        pa, _, _, _, _ = score_arm_loao_cpu(arm, xm, xr, pt, ptrue, alpha=1.0)
        pb, _, _, _, _ = score_arm_loao_cpu(arm, xm, xr, pt_m, ptrue_m, alpha=1.0)
        np.testing.assert_array_equal(pa[2], pb[2])


def test_val_and_outer_test_sentinels_and_full_pipeline_archive(tmp_path):
    def _build(dst: str, val_shift: float, test_shift: float) -> str:
        os.makedirs(dst, exist_ok=True)
        all_adds = sorted(_ADDS_6 + _VAL_ADDS)
        rng = np.random.default_rng(31)
        a_eff = rng.normal(0.0, 5.0, size=(len(all_adds), len(_HALS_3)))
        tr_r, tr_y, va_r, va_y = [], [], [], []
        for a_i, add in enumerate(all_adds):
            for h_i, hal in enumerate(_HALS_3):
                for l_i, lig in enumerate(_LIGS_4):
                    for b_i, base in enumerate(_BASES_2):
                        y = float(np.clip(45.0 + a_eff[a_i, h_i] + 2.0 * l_i + b_i, 0.0, 100.0))
                        if a_i % 3 == 0:
                            y = float(np.clip(y + val_shift, 0.0, 100.0))
                        r = _rsmi(hal, lig, base, add)
                        if l_i < 3:
                            tr_r.append(r)
                            tr_y.append(y)
                        else:
                            va_r.append(r)
                            va_y.append(y)
        te_r = [_rsmi(h, _LIGS_4[0], _BASES_2[0], _TEST_ADD) for h in _HALS_3]
        te_y = [float(np.clip(v + test_shift, 0.0, 100.0)) for v in (20.0, 50.0, 80.0)]
        get_graph_data(tr_r, 6, 1, filename=os.path.join(dst, "train.npz"), y_list=tr_y, verbose=False)
        get_graph_data(va_r, 6, 1, filename=os.path.join(dst, "valid.npz"), y_list=va_y, verbose=False)
        get_graph_data(te_r, 6, 1, filename=os.path.join(dst, "test.npz"), y_list=te_y, verbose=False)
        return dst

    d1 = _build(str(tmp_path / "d1"), 0.0, 0.0)
    d2 = _build(str(tmp_path / "d2"), 30.0, -12.0)
    o1 = str(tmp_path / "o1")
    o2 = str(tmp_path / "o2")
    drv = str(tmp_path / "fake_drive")
    run_r10_experiment(
        d1, o1, device_str="cpu", n_permutations=19, perm_seed=42,
        check_expected_counts=False, allow_non_test3_for_test=True,
    )
    run_r10_experiment(
        d2, o2, device_str="cpu", n_permutations=19, perm_seed=42,
        check_expected_counts=False, allow_non_test3_for_test=True,
    )
    for rel in (
        "results/oof_predictions_all_arms.csv",
        "results/pooled_metrics_all_arms.csv",
        "results/permutation_scores_all_arms.csv",
        "descriptors/ring_local_matrix_opt11.csv",
    ):
        with open(os.path.join(o1, rel), "rb") as f1, open(os.path.join(o2, rel), "rb") as f2:
            assert f1.read() == f2.read()

    ana = analyze_r10(o1, drive_sync_dir=drv, build_archive=True)
    assert ana["archive"]["drive_verified"] is True
    for png_p, pdf_p in ana["figures"].values():
        assert os.path.isfile(png_p) and os.path.isfile(pdf_p)
    assert os.path.isfile(ana["report_md"]) and os.path.isfile(ana["handoff_md"])


def test_r10_colab_notebook_syntax_clean_outputs_and_cli_compat():
    nb_path = os.path.join(REPO_DIR, "colab", "r10-ring-local-features.ipynb")
    assert os.path.isfile(nb_path)
    with open(nb_path, "r", encoding="utf-8") as fh:
        nb = json.load(fh)
    assert nb["nbformat"] == 4
    parser = build_r10_parser()
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell.get("outputs", []) == []
        assert cell.get("execution_count") is None
        ast.parse("".join(cell["source"]))
    parsed = parser.parse_args([
        "--input", "Data/npz/bh/test3", "--out", "/tmp/r10",
        "--device", "cuda", "--require-l4-high-ram",
    ])
    assert parsed.require_l4_high_ram is True
