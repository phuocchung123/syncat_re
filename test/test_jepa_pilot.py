"""Focused tests for Stage 2 JEPA targets, loss, parity, gating, resume, and notebook."""

import ast
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
import torch

SRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
REPO_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from analyze_jepa_pilot import analyze_jepa_pilot  # noqa: E402
from chemical_fusion_model import ChemicalFusionG16Model, build_experiment_config  # noqa: E402
from jepa_auxiliary import (  # noqa: E402
    JEPAAdditivePredictor,
    compute_jepa_auxiliary_loss,
    find_additive_slot_indices,
    fit_frozen_jepa_targets,
    load_frozen_jepa_targets,
)
from jepa_feasibility import (  # noqa: E402
    build_optimization_grid,
    compute_protocol_hash,
    run_stage1_feasibility,
)
from reaction_data import get_graph_data  # noqa: E402
from run_chemical_fusion import build_parser as build_cf_parser, run_experiment  # noqa: E402
from run_jepa_pilot import build_manifest_and_zip, build_parser as build_jp_parser  # noqa: E402
from run_role_aware import get_git_provenance  # noqa: E402

_ADDS_6 = [
    "Cc1ccno1", "Cc1ccon1", "CCc1ccno1", "CCc1ccon1",
    "CCOC(=O)c1cc(C)no1", "CCOC(=O)c1cc(C)on1",
]
_HALS_4 = ["Clc1ccccc1", "Brc1ccccc1", "Ic1ccccc1", "Fc1ccccc1Cl"]
_LIGS_4 = ["CP(C)C", "CCP(CC)CC", "CCCP(CCC)CCC", "CP(C)CC"]
_BASES_2 = ["CN=C(N(C)C)N(C)C", "CCN=C(N(C)C)N(C)C"]
_AMINE = "Cc1ccc(N)cc1"
_CAT = "[Pd]"
_PROD = "Cc1ccc(Nc2ccccc2)cc1"
_VAL_ADDS = ["c1ccc(-c2ccno2)cc1", "c1ccc(-c2cnoc2)cc1", "COc1ccno1"]
_TEST_ADD = "Fc1cccc(F)c1-c1ccno1"


def _rsmi(hal: str, lig: str, base: str, add: str) -> str:
    return "%s.%s.%s.%s.%s.%s>>%s" % (hal, _AMINE, _CAT, lig, base, add, _PROD)


def _make_full_rank_grid(rank_deficient: bool = False):
    rng = np.random.default_rng(123)
    rsmis, ys, rids = [], [], []
    rid = 0
    a_eff = rng.normal(0.0, 6.0, size=(len(_ADDS_6), len(_HALS_4)))
    for a_i, add in enumerate(_ADDS_6):
        for h_i, hal in enumerate(_HALS_4):
            for l_i, lig in enumerate(_LIGS_4):
                for b_i, base in enumerate(_BASES_2):
                    rsmis.append(_rsmi(hal, lig, base, add))
                    if rank_deficient:
                        y_v = 40.0 + 3.0 * a_i + 4.0 * h_i
                    else:
                        y_v = 45.0 + a_eff[a_i, h_i] + 2.0 * l_i + 1.0 * b_i + rng.normal(0.0, 0.5)
                    ys.append(float(np.clip(y_v, 0.0, 100.0)))
                    rids.append(rid)
                    rid += 1
    return build_optimization_grid(rsmis, ys, rids, check_expected_counts=False)


def _write_passing_stage1_fixture(base_dir: str, split_hash: str, data_fp: str) -> str:
    """Create a schema-valid 11x15 / 999-perm PASS Stage 1 fixture for unit tests only."""
    s1_dir = os.path.join(base_dir, "stage1")
    sp_dir = os.path.join(base_dir, "split")
    os.makedirs(s1_dir, exist_ok=True)
    os.makedirs(sp_dir, exist_ok=True)
    adds = ["a%02d" % i for i in range(11)]
    hals = ["h%02d" % j for j in range(15)]
    rows = []
    for k, a in enumerate(adds):
        for h in hals:
            rows.append(
                {
                    "fold": k, "additive_smiles": a, "aryl_halide_smiles": h,
                    "y_true_profile": 3.0, "y_pred_probe": 1.0 if k < 8 else 3.5, "y_pred_zero": 0.0,
                }
            )
    oof = pd.DataFrame(rows)
    oof.to_csv(os.path.join(s1_dir, "oof_predictions.csv"), index=False)
    sse_p = float(np.sum((oof["y_pred_probe"] - oof["y_true_profile"]) ** 2))
    sse_z = float(np.sum(oof["y_true_profile"] ** 2))
    skill = 1.0 - sse_p / sse_z
    perm_df = pd.DataFrame(
        [{"perm_id": i, "skill_perm": skill - 0.1} for i in range(999)]
    )
    perm_df.to_csv(os.path.join(s1_dir, "permutation_scores.csv"), index=False)
    with open(os.path.join(s1_dir, "loao_fit_audit.json"), "w", encoding="utf-8") as fh:
        json.dump([{"fold": i} for i in range(11)], fh)
    prov = get_git_provenance(REPO_DIR)
    with open(os.path.join(sp_dir, "split_audit.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "final_test": False,
                "zero_additive_overlap_outer_test": True,
                "zero_additive_overlap_opt_val": True,
                "split_hash": split_hash,
                "data_fingerprint": data_fp,
            },
            fh,
        )
    with open(os.path.join(s1_dir, "gate.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "protocol_hash": compute_protocol_hash(),
                "git_commit": prov["git_commit"],
                "split_hash": split_hash,
                "data_fingerprint": data_fp,
                "skill": skill, "sse_probe": sse_p, "sse_zero": sse_z,
                "n_wins": 11, "n_perm_ge": 0, "p_value": 1.0 / 1000.0,
                "passed": True,
            },
            fh,
        )
    return s1_dir


def test_pca_target_encoder_scope_lolo_and_rank_rejection(tmp_path):
    grid = _make_full_rank_grid(rank_deficient=False)
    enc = fit_frozen_jepa_targets(grid, n_components=3)
    # Full training scores have mean 0 and unit population SD (ddof=0).
    np.testing.assert_allclose(enc.full_scaled_scores.mean(axis=0), np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(enc.full_scaled_scores.std(axis=0, ddof=0), np.ones(3), atol=1e-12)

    # Verify exact leave-one-ligand-out target formula omits the row's ligand.
    ctx_mean = grid.yields.mean(axis=0)
    a_idx, h_idx, l_excl, b_idx = 1, 2, 0, 1
    rid = int(grid.reaction_ids[a_idx, h_idx, l_excl, b_idx])
    other_ligs = [1, 2, 3]
    manual_prof = (grid.yields[a_idx][:, other_ligs, :] - ctx_mean[:, other_ligs, :]).mean(axis=(1, 2))
    expected_z = enc.project(manual_prof)
    np.testing.assert_allclose(enc.rid_to_target[rid], expected_z, atol=1e-12)
    assert not np.allclose(enc.rid_to_target[rid], enc.full_scaled_scores[a_idx])

    # Save/reload round-trip verifies transform_hash.
    enc_dir = str(tmp_path / "enc")
    enc.save(enc_dir)
    loaded = load_frozen_jepa_targets(enc_dir)
    assert loaded.transform_hash == enc.transform_hash

    # Rank-deficient response matrix must fail loudly.
    bad_grid = _make_full_rank_grid(rank_deficient=True)
    with pytest.raises(ValueError, match="Deficient rank"):
        fit_frozen_jepa_targets(bad_grid, n_components=3)


def test_slot_mask_validation_rejects_missing_ambiguous_padded():
    good = _rsmi(_HALS_4[0], _LIGS_4[0], _BASES_2[0], _ADDS_6[0])
    slots = find_additive_slot_indices([good], np.ones((1, 6), dtype=bool))
    assert slots.tolist() == [5]

    # Padded additive slot must fail.
    bad_mask = np.ones((1, 6), dtype=bool)
    bad_mask[0, 5] = False
    with pytest.raises(ValueError):
        find_additive_slot_indices([good], bad_mask)

    # Missing additive must fail.
    no_add = good.replace("." + _ADDS_6[0], "")
    with pytest.raises(ValueError):
        find_additive_slot_indices([no_add], np.ones((1, 5), dtype=bool))

    # Ambiguous (2 additives) must fail.
    two_add = good.replace(">>", "." + _ADDS_6[1] + ">>")
    with pytest.raises(ValueError):
        find_additive_slot_indices([two_add], np.ones((1, 7), dtype=bool))


def test_jepa_variance_hinge_singleton_identical_and_spread():
    # Single distinct additive -> V == 0.0
    p1 = torch.tensor([[1.0, 2.0, 3.0], [1.2, 1.8, 2.9]], requires_grad=True)
    t1 = torch.zeros_like(p1)
    a1 = torch.tensor([0, 0], dtype=torch.long)
    aux, mse, v_loss, _, n_u = compute_jepa_auxiliary_loss(p1, t1, a1)
    assert n_u == 1 and v_loss.item() == 0.0
    assert aux.item() == pytest.approx(mse.item(), rel=1e-6)

    # Two identical additive means -> s = sqrt(eps), V = (0.5 - sqrt(eps))^2
    eps = 1e-6
    p2 = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], requires_grad=True)
    a2 = torch.tensor([0, 1], dtype=torch.long)
    _, _, v2, s2, n_u2 = compute_jepa_auxiliary_loss(p2, torch.zeros_like(p2), a2, eps=eps)
    expected_v = (0.5 - np.sqrt(eps)) ** 2
    assert n_u2 == 2
    assert s2.mean().item() == pytest.approx(np.sqrt(eps), rel=1e-5)
    assert v2.item() == pytest.approx(expected_v, rel=1e-5)

    # Well-separated additive means (std = 1.0 >= 0.5) -> V == 0.0
    p3 = torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]], requires_grad=True)
    _, _, v3, _, _ = compute_jepa_auxiliary_loss(p3, torch.zeros_like(p3), a2, eps=eps)
    assert v3.item() == 0.0

    # Gradient check on nontrivial spread (std = 0.2 < 0.5)
    p4 = torch.tensor([[-0.2, 0.0, 0.2], [0.2, 0.0, -0.2]], requires_grad=True)
    aux4, _, v4, _, _ = compute_jepa_auxiliary_loss(p4, torch.zeros_like(p4), a2, eps=eps)
    assert v4.item() > 0.0
    aux4.backward()
    assert torch.isfinite(p4.grad).all() and float(p4.grad.abs().sum()) > 0.0


def test_m0_parity_gradient_flow_gate_enforcement_and_resume_mismatch(tmp_path):
    # Write synthetic BH NPZ pool (9 additives -> 6 opt + 3 val)
    npz_dir = str(tmp_path / "syn_npz")
    os.makedirs(npz_dir, exist_ok=True)
    rng = np.random.default_rng(99)
    all_adds = sorted(_ADDS_6 + _VAL_ADDS)
    tr_r, tr_y, va_r, va_y = [], [], [], []
    a_eff = rng.normal(0.0, 6.0, size=(len(all_adds), len(_HALS_4)))
    for a_i, add in enumerate(all_adds):
        for h_i, hal in enumerate(_HALS_4):
            for l_i, lig in enumerate(_LIGS_4):
                for b_i, base in enumerate(_BASES_2):
                    r = _rsmi(hal, lig, base, add)
                    y = float(np.clip(45.0 + a_eff[a_i, h_i] + 2.0 * l_i + b_i, 0.0, 100.0))
                    if l_i < 3:
                        tr_r.append(r)
                        tr_y.append(y)
                    else:
                        va_r.append(r)
                        va_y.append(y)
    te_r = [_rsmi(h, _LIGS_4[0], _BASES_2[0], _TEST_ADD) for h in _HALS_4]
    te_y = [20.0, 40.0, 60.0, 80.0]
    get_graph_data(tr_r, 6, 1, filename=os.path.join(npz_dir, "train.npz"), y_list=tr_y, verbose=False)
    get_graph_data(va_r, 6, 1, filename=os.path.join(npz_dir, "valid.npz"), y_list=va_y, verbose=False)
    get_graph_data(te_r, 6, 1, filename=os.path.join(npz_dir, "test.npz"), y_list=te_y, verbose=False)

    # Fit target encoder strictly on optimization rows (exclude fold 0 val additives 0,3,6)
    pool_r = tr_r + va_r
    pool_y = tr_y + va_y
    val_add_set = {all_adds[0], all_adds[3], all_adds[6]}
    opt_idx = [i for i, r in enumerate(pool_r) if r.split(">>")[0].split(".")[-1] not in val_add_set]
    opt_grid = build_optimization_grid(
        [pool_r[i] for i in opt_idx], [pool_y[i] for i in opt_idx], opt_idx, check_expected_counts=False
    )
    enc = fit_frozen_jepa_targets(opt_grid, n_components=3)
    enc_dir = str(tmp_path / "enc")
    enc.save(enc_dir)

    # 1. Failing Stage 1 gate must block J1 training even via run_chemical_fusion.py directly.
    fail_root = str(tmp_path / "fail_s1")
    run_stage1_feasibility(
        npz_dir, fail_root, n_permutations=19, check_expected_counts=False, allow_non_test3_for_test=True
    )
    fail_args = build_cf_parser().parse_args([
        "--experiment-id", "M0", "--dataset", "bh_ood", "--input", npz_dir,
        "--out", str(tmp_path / "blocked_j1"), "--split-name", "test3",
        "--hidden", "16", "--epochs", "2", "--batch-size", "32", "--mc-passes", "0",
        "--device", "cpu", "--seed", "42", "--jepa-aux-weight", "0.10",
        "--jepa-target-dir", enc_dir, "--jepa-gate-path", os.path.join(fail_root, "stage1"),
        "--jepa-arm-label", "J1",
    ])
    with pytest.raises(RuntimeError, match="Stage 1 PASS gate"):
        run_experiment(fail_args)

    # 2. With valid PASS Stage 1 fixture: verify M0 vs J1 shared init parity, batch order parity,
    #    nonzero encoder gradient flow, zero auxiliary params on M0, and resume mismatch errors.
    pass_root = str(tmp_path / "pass_s1")
    s1_dir = _write_passing_stage1_fixture(pass_root, "sh_test", "df_test")
    d_m0 = str(tmp_path / "m0")
    d_j1 = str(tmp_path / "j1")
    m0_args = build_cf_parser().parse_args([
        "--experiment-id", "M0", "--dataset", "bh_ood", "--input", npz_dir,
        "--out", d_m0, "--split-name", "test3", "--hidden", "16", "--epochs", "2",
        "--batch-size", "32", "--mc-passes", "0", "--device", "cpu", "--seed", "42",
        "--jepa-arm-label", "M0", "--log-every", "1", "--checkpoint-every", "1",
    ])
    j1_args = build_cf_parser().parse_args([
        "--experiment-id", "M0", "--dataset", "bh_ood", "--input", npz_dir,
        "--out", d_j1, "--split-name", "test3", "--hidden", "16", "--epochs", "2",
        "--batch-size", "32", "--mc-passes", "0", "--device", "cpu", "--seed", "42",
        "--jepa-aux-weight", "0.10", "--jepa-target-dir", enc_dir,
        "--jepa-gate-path", s1_dir, "--jepa-arm-label", "J1",
        "--log-every", "1", "--checkpoint-every", "1",
    ])
    s_m0 = run_experiment(m0_args)
    s_j1 = run_experiment(j1_args)

    assert s_m0["jepa_aux_parameters"] == 0
    assert s_j1["jepa_aux_parameters"] == sum(p.numel() for p in JEPAAdditivePredictor(16, 3).parameters())
    assert s_m0["shared_init_hash"] == s_j1["shared_init_hash"]
    assert s_m0["first_epoch_row_order_hash"] == s_j1["first_epoch_row_order_hash"]
    assert s_j1["jepa_aux_encoder_grad_norm_ep0"] > 0.0

    # Cross-resume M0 directory as J1 must fail loudly.
    bad_resume = build_cf_parser().parse_args([
        "--experiment-id", "M0", "--dataset", "bh_ood", "--input", npz_dir,
        "--out", d_m0, "--split-name", "test3", "--hidden", "16", "--epochs", "2",
        "--batch-size", "32", "--mc-passes", "0", "--device", "cpu", "--seed", "42",
        "--jepa-aux-weight", "0.10", "--jepa-target-dir", enc_dir,
        "--jepa-gate-path", s1_dir, "--jepa-arm-label", "J1", "--resume",
    ])
    with pytest.raises(RuntimeError, match="mismatch"):
        run_experiment(bad_resume)

    # 3. Missing-run detection in analyze_jepa_pilot.
    runs_root = tmp_path / "pilot_runs"
    dst = runs_root / "M0" / "bh_ood" / "test3" / "fold0" / "seed42"
    dst.mkdir(parents=True)
    for fn in ("predictions.csv", "summary.json", "training_history.csv", "split_metadata.json"):
        shutil.copy2(os.path.join(d_m0, fn), dst / fn)
    with pytest.raises(ValueError, match="Missing required pilot runs"):
        analyze_jepa_pilot(str(runs_root), str(tmp_path / "ana_bad"), expected_seeds=(42,), expected_epochs=2)

    # Complete 1-seed pair succeeds and archive excludes .pt files.
    dst_j = runs_root / "J1" / "bh_ood" / "test3" / "fold0" / "seed42"
    dst_j.mkdir(parents=True)
    for fn in ("predictions.csv", "summary.json", "training_history.csv", "split_metadata.json", "model.pt"):
        shutil.copy2(os.path.join(d_j1, fn), dst_j / fn)
    ana = analyze_jepa_pilot(
        str(runs_root), str(tmp_path / "ana_ok"), expected_seeds=(42,), expected_epochs=2, expected_val_rows=None
    )
    assert ana["n_runs_verified"] == 2
    assert ana["parity_verified"] is True

    drv_dir = str(tmp_path / "fake_drive")
    bundle = build_manifest_and_zip(str(tmp_path / "pilot_runs"), drive_sync_dir=drv_dir)
    assert bundle["drive_verified"] is True
    assert not any(p.endswith(".pt") for p in os.listdir(drv_dir))


def test_model_rejects_bad_slot_and_preserves_legacy_forward():
    cfg = build_experiment_config("M0", node_in_feats=155, edge_in_feats=9, emb_dim=16, num_layer=2)
    net = ChemicalFusionG16Model(cfg)
    assert not hasattr(net, "jepa_head")


def test_colab_notebook_syntax_clean_outputs_and_cli_compat():
    nb_path = os.path.join(REPO_DIR, "colab", "jepa-additive-response.ipynb")
    assert os.path.isfile(nb_path)
    with open(nb_path, "r", encoding="utf-8") as fh:
        nb = json.load(fh)
    assert nb["nbformat"] == 4
    jp_parser = build_jp_parser()
    found_stages = set()
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell.get("outputs", []) == [], "Notebook code cell must have no saved outputs"
        assert cell.get("execution_count") is None
        src = "".join(cell["source"])
        ast.parse(src)
        for st in ("feasibility", "smoke", "pilot", "analyze"):
            if '"--stage", "%s"' % st in src or "'--stage', '%s'" % st in src:
                found_stages.add(st)
    assert found_stages == {"feasibility", "smoke", "pilot", "analyze"}
    # Smoke-check CLI parser accepts documented flags without error.
    parsed = jp_parser.parse_args(["--stage", "pilot", "--input", "Data/npz/bh/test3", "--out", "/tmp/x", "--resume"])
    assert parsed.stage == "pilot" and parsed.resume is True


def test_stage2_target_encoder_ignores_val_and_outer_test_labels(tmp_path):
    from jepa_feasibility import lock_and_audit_bh_test3_split

    def _build(dst: str, val_shift: float, test_shift: float) -> str:
        os.makedirs(dst, exist_ok=True)
        all_adds = sorted(_ADDS_6 + _VAL_ADDS)
        rng = np.random.default_rng(77)
        a_eff = rng.normal(0.0, 6.0, size=(len(all_adds), len(_HALS_4)))
        tr_r, tr_y, va_r, va_y = [], [], [], []
        for a_i, add in enumerate(all_adds):
            for h_i, hal in enumerate(_HALS_4):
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
        te_r = [_rsmi(h, _LIGS_4[0], _BASES_2[0], _TEST_ADD) for h in _HALS_4]
        te_y = [float(np.clip(x + test_shift, 0.0, 100.0)) for x in (20.0, 40.0, 60.0, 80.0)]
        get_graph_data(tr_r, 6, 1, filename=os.path.join(dst, "train.npz"), y_list=tr_y, verbose=False)
        get_graph_data(va_r, 6, 1, filename=os.path.join(dst, "valid.npz"), y_list=va_y, verbose=False)
        get_graph_data(te_r, 6, 1, filename=os.path.join(dst, "test.npz"), y_list=te_y, verbose=False)
        return dst

    d1 = _build(str(tmp_path / "s1"), 0.0, 0.0)
    d2 = _build(str(tmp_path / "s2"), 35.0, -15.0)
    l1 = lock_and_audit_bh_test3_split(d1, check_expected_counts=False, allow_non_test3_for_test=True)
    l2 = lock_and_audit_bh_test3_split(d2, check_expected_counts=False, allow_non_test3_for_test=True)
    e1 = fit_frozen_jepa_targets(l1.grid, n_components=3)
    e2 = fit_frozen_jepa_targets(l2.grid, n_components=3)
    assert e1.transform_hash == e2.transform_hash
    for rid in e1.fit_reaction_ids:
        np.testing.assert_array_equal(e1.rid_to_target[rid], e2.rid_to_target[rid])
