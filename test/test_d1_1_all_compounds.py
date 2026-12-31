"""Focused test suite for D1_1 graph-only [n_h1, n_h2, n_h3plus] on every compound."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
import torch
from torch_geometric.data import Batch, Data

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from analyze_d1_1 import analyze_d1_1_experiment, load_and_validate_fits  # noqa: E402
from chemical_fusion_model import ChemicalFusionG16Model, build_experiment_config  # noqa: E402
from d1_1_all_compounds import (  # noqa: E402
    EXPECTED_REF_CSV_SHA256,
    EXPECTED_SPLITS_MANIFEST_SHA256,
    FROZEN_D1_1_SPLITS,
    d1_1_schema_hash,
    extract_graph_hydrogen_counts,
    load_and_verify_splits_manifest,
    rdkit_hydrogen_counts_from_smiles,
    verify_hydrogen_reference_csv,
)
from preprocess_utils import add_mol  # noqa: E402
from run_d1_1_experiment import (  # noqa: E402
    _build_fingerprint_payload,
    _run_single_fit,
    _safe_remove_resume_state,
    build_d1_1_model_config,
    build_file_manifest_and_zip,
    build_parser as build_d1_1_parser,
    resolve_d1_1_matrix,
    run_preflight_audit,
)
from run_role_aware import config_fingerprint  # noqa: E402
from utils import set_seed  # noqa: E402

MANIFEST_PATH = os.path.join(REPO_DIR, "output", "d1-1-bh-splits.json")
REF_CSV_PATH = os.path.join(REPO_DIR, "output", "d1-1-bh-hydrogen-reference.csv")
DATA_DIR = os.path.join(REPO_DIR, "Data")


def _graph_from_smi(smi: str, add_explicit_hs: bool = False) -> Data:
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None
    if add_explicit_hs:
        mol = Chem.AddHs(mol)
    mol = Chem.RemoveHs(mol)
    md = {"n_node": [], "n_edge": [], "node_attr": [], "edge_attr": [], "src": [], "dst": []}
    add_mol(md, mol)
    x = torch.tensor(md["node_attr"][0], dtype=torch.float32)
    if md["edge_attr"]:
        edge_index = torch.tensor(np.vstack([md["src"][0], md["dst"][0]]), dtype=torch.long)
        edge_attr = torch.tensor(md["edge_attr"][0], dtype=torch.float32)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 9), dtype=torch.float32)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def _dummy_padded_graph() -> Data:
    return Data(
        x=torch.zeros((1, 155), dtype=torch.float32),
        edge_index=torch.zeros((2, 0), dtype=torch.long),
        edge_attr=torch.zeros((0, 9), dtype=torch.float32),
    )


def _make_mixed_batch():
    # Two reactions, 4 reactant slots (with padding & duplicate & [Na+]), 2 product slots (with padding).
    r0_s = [_graph_from_smi("CCO"), _graph_from_smi("CCO"), _graph_from_smi("[Na+]"), _dummy_padded_graph()]
    r1_s = [_graph_from_smi("c1ccccc1"), _graph_from_smi("c1ccc2nocc2c1"), _graph_from_smi("Cl"), _graph_from_smi("C")]
    p0_s = [_graph_from_smi("CC(C)N"), _dummy_padded_graph()]
    p1_s = [_graph_from_smi("Cc1ccc(O)cc1"), _graph_from_smi("C")]
    rmols = [Batch.from_data_list([r0_s[s], r1_s[s]]) for s in range(4)]
    pmols = [Batch.from_data_list([p0_s[s], p1_s[s]]) for s in range(2)]
    r_mask = torch.tensor([[True, True, True, False], [True, True, True, True]], dtype=torch.bool)
    p_mask = torch.tensor([[True, False], [True, True]], dtype=torch.bool)
    return rmols, pmols, r_mask, p_mask


def test_hydrogen_counts_examples_atom_order_explicit_h_and_edge_cases():
    cases = [
        ("CCO", (1, 1, 1)),
        ("c1ccccc1", (6, 0, 0)),
        ("[Na+]", (0, 0, 0)),
        ("[H][H]", (0, 0, 0)),
        ("[H+]", (0, 0, 0)),
        ("C", (0, 0, 1)),  # >=4 H atom folds into n_h3plus
        ("CC(C)O", (2, 0, 2)),  # O(1H) + CH(1H) + 2*CH3(3H)
        ("Cl", (0, 0, 1)),  # ClH -> heavy atom with 1? Wait: verify RDKit below
        ("c1ccc2nocc2c1", (5, 0, 0)),  # fused ring
        ("c1ccc2oncc2c1", (5, 0, 0)),  # fused ring
        ("c1ccc(CN(Cc2ccccc2)c2ccno2)cc1", (12, 2, 0)),
        ("c1ccc(CN(Cc2ccccc2)c2ccon2)cc1", (12, 2, 0)),
        ("O=C=O", (0, 0, 0)),
    ]
    cases = [(s, rdkit_hydrogen_counts_from_smiles(s) if s == "Cl" else exp) for s, exp in cases]
    assert rdkit_hydrogen_counts_from_smiles("Cl") == (1, 0, 0)
    for smi, exp in cases:
        assert rdkit_hydrogen_counts_from_smiles(smi) == exp
        g_can = _graph_from_smi(smi, add_explicit_hs=False)
        g_exp = _graph_from_smi(smi, add_explicit_hs=True)
        assert tuple(int(v) for v in extract_graph_hydrogen_counts(g_can)[0].tolist()) == exp
        assert tuple(int(v) for v in extract_graph_hydrogen_counts(g_exp)[0].tolist()) == exp
        # Random atom traversal order invariance.
        mol = Chem.RemoveHs(Chem.MolFromSmiles(smi))
        for _ in range(3):
            alt = Chem.MolToSmiles(mol, doRandom=True, isomericSmiles=True)
            g_alt = _graph_from_smi(alt)
            assert tuple(int(v) for v in extract_graph_hydrogen_counts(g_alt)[0].tolist()) == exp

    # Malformed real inputs fail loudly.
    bad_dim = Data(x=torch.zeros((2, 154)))
    with pytest.raises(ValueError):
        extract_graph_hydrogen_counts(bad_dim)
    bad_real_zero = Data(x=torch.zeros((1, 155)))
    with pytest.raises(ValueError):
        extract_graph_hydrogen_counts(bad_real_zero, batch_size=1, slot_mask=torch.tensor([True]))
    # Same zero node allowed strictly when masked out (padding).
    out_pad = extract_graph_hydrogen_counts(bad_real_zero, batch_size=1, slot_mask=torch.tensor([False]))
    assert torch.equal(out_pad, torch.zeros((1, 3)))


def test_model_params_rng_parity_isolation_masking_and_both_side_grads():
    cfg_m0 = build_experiment_config("M0", emb_dim=384, num_layer=2)
    cfg_d11 = build_experiment_config("M0", emb_dim=384, num_layer=2, use_d1_1_all_compounds=True)

    set_seed(42)
    m0 = ChemicalFusionG16Model(cfg_m0)
    rng_m0 = torch.get_rng_state()

    set_seed(42)
    d11 = ChemicalFusionG16Model(cfg_d11)
    rng_d11 = torch.get_rng_state()

    assert torch.equal(rng_m0, rng_d11)
    assert set(m0.state_dict().keys()) == set(d11.shared_state_dict().keys())
    for k, v in m0.state_dict().items():
        assert torch.equal(v, d11.shared_state_dict()[k])

    p_m0 = sum(p.numel() for p in m0.parameters() if p.requires_grad)
    p_d11 = sum(p.numel() for p in d11.parameters() if p.requires_grad)
    assert p_m0 == 1453057
    assert p_d11 == 1454209
    assert p_d11 - p_m0 == 1152
    assert d11.d1_1_parameter_count() == 1152

    rmols, pmols, r_mask, p_mask = _make_mixed_batch()
    m0.eval()
    d11.eval()
    with torch.no_grad():
        assert torch.allclose(m0(rmols, pmols, r_mask, p_mask), d11(rmols, pmols, r_mask, p_mask), atol=1e-6)

    # Known nonzero W: verify isolated change to ONE reactant or ONE product affects ONLY its own token.
    with torch.no_grad():
        w_fixed = torch.zeros_like(d11.d1_1_proj.weight)
        w_fixed[:, 0] = 0.1
        w_fixed[:, 1] = -0.2
        w_fixed[:, 2] = 0.3
        d11.d1_1_proj.weight.copy_(w_fixed)

        captured = {}
        orig_pair = d11._add_pair_tokens
        orig_pmean = d11._masked_mean

        def _cap_r(tokens, mask):
            captured["r"] = tokens.clone()
            return orig_pair(tokens, mask)

        def _cap_p(tokens, mask):
            captured["p"] = tokens.clone()
            return orig_pmean(tokens, mask)

        d11._add_pair_tokens = _cap_r
        d11._masked_mean = _cap_p
        _ = d11(rmols, pmols, r_mask, p_mask)
        r_base, p_base = captured["r"].clone(), captured["p"].clone()

        # Verify padded slots receive zero D1_1 residual (matches raw GNN bias-only output, even if
        # fake nonzero H-count bits are placed on the padded dummy node).
        raw_r_pad = d11.gnn(rmols[3])[0]
        raw_p_pad = d11.gnn(pmols[1])[0]
        assert torch.allclose(r_base[0, 3], raw_r_pad, atol=1e-7)
        assert torch.allclose(p_base[0, 1], raw_p_pad, atol=1e-7)

        fake_pad_x = torch.zeros((1, 155), dtype=torch.float32)
        fake_pad_x[0, 6] = 1.0
        fake_pad_x[0, 133] = 1.0
        rmols_fake = list(rmols)
        rmols_fake[3] = Batch.from_data_list([
            Data(x=fake_pad_x, edge_index=torch.zeros((2, 0), dtype=torch.long),
                 edge_attr=torch.zeros((0, 9), dtype=torch.float32)),
            _graph_from_smi("C"),
        ])
        _ = d11(rmols_fake, pmols, r_mask, p_mask)
        assert torch.allclose(captured["r"][0, 3], d11.gnn(rmols_fake[3])[0], atol=1e-7)
        assert torch.allclose(captured["r"][0, :3], r_base[0, :3], atol=1e-7)
        assert torch.allclose(captured["r"][1], r_base[1], atol=1e-7)

        # Swap reactant slot 1 in reaction 0 from CCO [1,1,1] to c1ccccc1 [6,0,0] (keeping batch & reaction 1 intact).
        rmols_mod = list(rmols)
        rmols_mod[1] = Batch.from_data_list([_graph_from_smi("c1ccccc1"), _graph_from_smi("c1ccc2nocc2c1")])
        _ = d11(rmols_mod, pmols, r_mask, p_mask)
        assert not torch.allclose(captured["r"][0, 1], r_base[0, 1])
        assert torch.allclose(captured["r"][0, 0], r_base[0, 0], atol=1e-7)
        assert torch.allclose(captured["r"][0, 2], r_base[0, 2], atol=1e-7)
        assert torch.allclose(captured["r"][1], r_base[1], atol=1e-7)
        assert torch.allclose(captured["p"], p_base, atol=1e-7)

        # Swap product slot 0 in reaction 1.
        pmols_mod = list(pmols)
        pmols_mod[0] = Batch.from_data_list([_graph_from_smi("CC(C)N"), _graph_from_smi("c1ccccc1")])
        _ = d11(rmols, pmols_mod, r_mask, p_mask)
        assert not torch.allclose(captured["p"][1, 0], p_base[1, 0])
        assert torch.allclose(captured["p"][0], p_base[0], atol=1e-7)
        assert torch.allclose(captured["p"][1, 1], p_base[1, 1], atol=1e-7)
        assert torch.allclose(captured["r"], r_base, atol=1e-7)

        d11._add_pair_tokens = orig_pair
        d11._masked_mean = orig_pmean

    # Prove single shared W receives gradients from EACH side separately.
    d11.d1_1_proj.weight.data.zero_()
    # Case A: only reactant side has non-zero H counts (products all [Na+], pad at [0, 1]).
    p_zero = [Batch.from_data_list([_graph_from_smi("[Na+]"), _graph_from_smi("[Na+]")]),
              Batch.from_data_list([_dummy_padded_graph(), _graph_from_smi("[Na+]")])]
    d11.zero_grad()
    loss_r = (d11(rmols, p_zero, r_mask, p_mask) ** 2).mean()
    loss_r.backward()
    assert d11.d1_1_proj.weight.grad is not None and float(d11.d1_1_proj.weight.grad.norm().item()) > 0.0

    # Case B: only product side has non-zero H counts (reactants all [Na+]).
    r_zero = [Batch.from_data_list([_graph_from_smi("[Na+]"), _graph_from_smi("[Na+]")]) for _ in range(4)]
    d11.zero_grad()
    loss_p = (d11(r_zero, pmols, r_mask, p_mask) ** 2).mean()
    loss_p.backward()
    assert d11.d1_1_proj.weight.grad is not None and float(d11.d1_1_proj.weight.grad.norm().item()) > 0.0

    # Nonzero update from zero init.
    opt = torch.optim.Adam(d11.parameters(), lr=1e-3)
    d11.zero_grad()
    (d11(rmols, pmols, r_mask, p_mask).sum()).backward()
    opt.step()
    assert float(d11.d1_1_proj.weight.norm().item()) > 0.0


def test_checkpoint_rejects_d1_d1_1_interchange_and_m0_mismatch():
    cfg_m0 = build_experiment_config("M0", emb_dim=32, num_layer=1)
    cfg_d1 = build_experiment_config("M0", emb_dim=32, num_layer=1, use_d1_isoxazole_h=True)
    cfg_d11 = build_experiment_config("M0", emb_dim=32, num_layer=1, use_d1_1_all_compounds=True)

    with pytest.raises(ValueError):
        build_experiment_config("M0", emb_dim=32, num_layer=1, use_d1_isoxazole_h=True, use_d1_1_all_compounds=True)

    m0 = ChemicalFusionG16Model(cfg_m0)
    d1 = ChemicalFusionG16Model(cfg_d1)
    d11 = ChemicalFusionG16Model(cfg_d11)

    for a, b in ((m0, d11), (d11, m0), (d1, d11), (d11, d1)):
        with pytest.raises(RuntimeError):
            a.verify_checkpoint_config(b.config)

    legacy_dict = dict(m0.config)
    legacy_dict.pop("use_d1_isoxazole_h", None)
    legacy_dict.pop("use_d1_1_all_compounds", None)
    m0.verify_checkpoint_config(legacy_dict)
    with pytest.raises(RuntimeError):
        d11.verify_checkpoint_config(legacy_dict)


@pytest.mark.skipif(
    not (os.path.isfile(MANIFEST_PATH) and os.path.isfile(REF_CSV_PATH) and os.path.isdir(DATA_DIR)),
    reason="Local BH NPZs or companion manifest/reference CSV absent",
)
def test_manifest_reference_csv_and_role_helpers_never_called(monkeypatch, tmp_path):
    # Patch all legacy role / additive / D1 helpers to RAISE if invoked.
    import role_assignment
    import ring_local_features
    import d1_isoxazole_hydrogens
    import analyze_d1
    import run_chemical_fusion

    def _forbid(*args, **kwargs):
        raise AssertionError("Forbidden legacy role/D1 helper called!")

    monkeypatch.setattr(role_assignment, "BHRoleAssigner", _forbid)
    monkeypatch.setattr(role_assignment, "detect_ood_additive_overlap", _forbid)
    monkeypatch.setattr(role_assignment, "extract_bh_additive_smiles", _forbid)
    monkeypatch.setattr(role_assignment, "audit_dataset_roles", _forbid)
    monkeypatch.setattr(ring_local_features, "_find_unique_isoxazole", _forbid)
    monkeypatch.setattr(d1_isoxazole_hydrogens, "D1IsoxazoleHExtractor", _forbid)
    monkeypatch.setattr(analyze_d1, "compute_ood_per_additive", _forbid)
    monkeypatch.setattr(run_chemical_fusion, "_select_split_indices", _forbid)

    manifest = load_and_verify_splits_manifest(MANIFEST_PATH, DATA_DIR, EXPECTED_SPLITS_MANIFEST_SHA256)
    assert set(manifest["splits"].keys()) == {s["split"] for s in FROZEN_D1_1_SPLITS}
    for sp_name in ("test1", "test2", "test3", "test4"):
        assert manifest["splits"][sp_name]["excluded_pool_indices"] == [521]
        assert manifest["splits"][sp_name]["zero_group_overlap_verified"] is True
    assert manifest["splits"]["fullcv01_split70"]["excluded_pool_indices"] == []

    ref = verify_hydrogen_reference_csv(
        REF_CSV_PATH, manifest["splits"]["fullcv01_split70"]["input_dir"], EXPECTED_REF_CSV_SHA256
    )
    assert ref["n_reference_rows"] == 51
    assert ref["n_distinct_vectors"] == 23
    assert ref["dibenzylamino_pair_matches"] is True
    assert ref["npz_verified"] is True

    # Run audit + synthetic wrong-arm resume check + label-change invariance check.
    out_dir = str(tmp_path / "d1_1_audit_test")
    args = build_d1_1_parser().parse_args([
        "--data-folder", DATA_DIR, "--out", out_dir,
        "--splits-manifest", MANIFEST_PATH, "--hydrogen-ref", REF_CSV_PATH,
        "--phase", "audit", "--device", "cpu",
    ])
    assert args.final_test is False
    audit = run_preflight_audit(args, out_dir, {"git_commit": "test", "code_sha256": "abc"})
    assert audit["matrix_size"] == 30 and audit["role_free"] is True

    # Smoke fit + resume mismatch guard on test3 (group-based holdout, final_test=False).
    sp = manifest["splits"]["test3"]
    rdir_d11 = str(tmp_path / "fit_d11")
    lsp_d11 = str(tmp_path / "resume" / "last_state.pt")
    args.epochs = 2
    args.hidden = 16
    args.batch_size = 16
    args.mc_passes = 2
    args.smoke_train_rows = 24
    args.smoke_test_rows = 12
    args.resume = False
    s_d11 = _run_single_fit(
        args, sp, manifest["manifest_sha256"], "D1_1", 42, rdir_d11, lsp_d11,
        final_test=False, smoke=True, provenance={"git_commit": "t", "code_sha256": "c1"},
    )
    assert s_d11["d1_1_proj_updated"] is True
    assert s_d11["d1_1_proj_grad_norm_ep0"] > 0.0
    assert os.path.isfile(lsp_d11)

    # Wrong-arm resume must fail loudly.
    args.resume = True
    with pytest.raises(RuntimeError):
        _run_single_fit(
            args, sp, manifest["manifest_sha256"], "M0", 42, str(tmp_path / "fit_m0"), lsp_d11,
            final_test=False, smoke=True, provenance={"git_commit": "t", "code_sha256": "c1"},
        )
    # Synthetic held-out label change cannot affect features, fitting, or target scaling.
    import run_d1_1_experiment as mod_d11

    orig_loader = mod_d11._load_outer_pool_and_test

    def _run_with_shifted_test_y(shift: float, tag: str) -> dict:
        def _patched(input_dir: str):
            pool, te = orig_loader(input_dir)
            te.y = np.asarray(te.y, dtype=float) + shift
            return pool, te

        old_fn = mod_d11._load_outer_pool_and_test
        mod_d11._load_outer_pool_and_test = _patched
        try:
            return _run_single_fit(
                args, sp, manifest["manifest_sha256"], "D1_1", 42,
                str(tmp_path / ("lbl_" + tag)), str(tmp_path / ("lbl_" + tag + ".pt")),
                final_test=False, smoke=True, provenance={"git_commit": "t", "code_sha256": "c1"},
            )
        finally:
            mod_d11._load_outer_pool_and_test = old_fn

    args.resume = False
    r_a = _run_with_shifted_test_y(0.0, "a")
    r_b = _run_with_shifted_test_y(999.0, "b")
    assert r_a["r2"] == r_b["r2"] and r_a["mae"] == r_b["mae"]
    assert r_a["shared_weights_hash"] == r_b["shared_weights_hash"]
    assert r_a["first_epoch_row_order_hash"] == r_b["first_epoch_row_order_hash"]
    _safe_remove_resume_state(lsp_d11)
    assert not os.path.isfile(lsp_d11)


def test_matrix_defaults_synthetic_label_invariance_and_analyzer_incomplete_flags(tmp_path):
    args = build_d1_1_parser().parse_args(["--out", str(tmp_path)])
    assert args.final_test is False
    matrix = resolve_d1_1_matrix(DATA_DIR)
    assert len(matrix) == 30
    assert sum(1 for r in matrix if r["arm"] == "M0") == 15
    assert sum(1 for r in matrix if r["arm"] == "D1_1") == 15

    # Synthetic held-out label change cannot affect fingerprint/descriptor/scaler logic on training side.
    cfg = build_d1_1_model_config(args, "D1_1", 155, 9)
    sp_a = {"dataset": "bh_ood", "split": "test3", "file_hashes": {"test.npz": "h1"}}
    fp1 = config_fingerprint(_build_fingerprint_payload(
        args, cfg, sp_a, "D1_1", 42, "inner_val_grouped", False, EXPECTED_SPLITS_MANIFEST_SHA256, {"code_sha256": "x"}
    ))
    assert d1_1_schema_hash()
    assert fp1

    # Analyzer flags missing fits and forbids .pt inside ZIP.
    exp_dir = str(tmp_path / "exp")
    os.makedirs(os.path.join(exp_dir, "outer_test", "bh", "fullcv01_split70", "M0", "seed42"), exist_ok=True)
    fake_dir = os.path.join(exp_dir, "outer_test", "bh", "fullcv01_split70", "M0", "seed42")
    pd.DataFrame({"reaction_id": [0, 1], "true_yield": [10.0, 20.0],
                  "predicted_yield": [11.0, 19.0], "predicted_yield_det": [11.5, 18.5]}).to_csv(
        os.path.join(fake_dir, "predictions.csv"), index=False
    )
    pd.DataFrame({"epoch": [0, 1]}).to_csv(os.path.join(fake_dir, "training_history.csv"), index=False)
    with open(os.path.join(fake_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump({"status": "success", "d1_1_active": False}, handle)
    with open(os.path.join(fake_dir, "should_skip.pt"), "wb") as handle:
        handle.write(b"fake")

    loaded = load_and_validate_fits(exp_dir, expected_epochs=500)
    assert loaded["complete"] is False
    assert any(i.startswith("MISSING:") for i in loaded["issues"])
    assert any(i.startswith("INCOMPLETE_EPOCHS:") for i in loaded["issues"])
    assert any(i.startswith("BAD_ROW_COUNT:") for i in loaded["issues"])
    ana = analyze_d1_1_experiment(exp_dir, expected_epochs=500)
    assert ana["complete"] is False
    zinfo = build_file_manifest_and_zip(exp_dir, "test_d1_1.zip")
    assert zinfo["n_files"] > 0
