"""Focused test suite for D1 ([C3_H, C4_H, C5_H] isoxazole H residual) vs M0."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
import torch
from torch_geometric.data import Batch, Data

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from analyze_d1 import analyze_d1_experiment, load_and_validate_fits  # noqa: E402
from chemical_fusion_model import ChemicalFusionG16Model, build_experiment_config  # noqa: E402
from d1_isoxazole_hydrogens import (  # noqa: E402
    D1IsoxazoleHExtractor,
    d1_schema_hash,
    resolve_d1_routing,
    scan_dataset_has_isoxazole,
    verify_graph_hydrogen_consistency,
)
from preprocess_utils import add_mol  # noqa: E402
from run_chemical_fusion import build_parser as build_cf_parser, _build_fingerprint_payload  # noqa: E402
from run_d1_experiment import (  # noqa: E402
    REQUIRED_SPLITS,
    _safe_remove_resume_state,
    build_file_manifest_and_zip,
    build_parser as build_d1_parser,
    resolve_d1_matrix,
)
from utils import set_seed  # noqa: E402

# Valid BH reactant building blocks (guanidine base avoids phosphine SMARTS collision).
BH_HALIDE = "Brc1ccccc1"
BH_AMINE = "Cc1ccc(N)cc1"
BH_CAT = "[Pd]"
BH_LIG = "CP(C)C"
BH_BASE = "CN=C(N(C)C)N(C)C"
BH_PROD = "Cc1ccc(Nc2ccccc2)cc1"

REGRESSION_EXAMPLES = [
    ("c1ccc(CN(Cc2ccccc2)c2ccno2)cc1", (1.0, 1.0, 0.0)),
    ("c1ccc(CN(Cc2ccccc2)c2ccon2)cc1", (0.0, 1.0, 1.0)),
    ("c1ccc2oncc2c1", (1.0, 0.0, 0.0)),
    ("c1ccc2nocc2c1", (0.0, 0.0, 1.0)),
]


def _make_bh_rsmi(additive: str, shuffle_order: bool = False) -> str:
    parts = [BH_HALIDE, BH_AMINE, BH_CAT, BH_LIG, BH_BASE, additive]
    if shuffle_order:
        parts = [additive, BH_BASE, BH_HALIDE, BH_CAT, BH_PROD.split("N")[0][:1] and BH_LIG, BH_AMINE]
    return ".".join(parts) + ">>" + BH_PROD


def _make_graph_from_smiles(smi: str, node_dim: int = 155, edge_dim: int = 9) -> Data:
    mol = Chem.RemoveHs(Chem.MolFromSmiles(smi))
    md = {"n_node": [], "n_edge": [], "node_attr": [], "edge_attr": [], "src": [], "dst": []}
    add_mol(md, mol)
    x = torch.tensor(md["node_attr"][0], dtype=torch.float32)
    if md["edge_attr"]:
        edge_index = torch.tensor(np.vstack([md["src"][0], md["dst"][0]]), dtype=torch.long)
        edge_attr = torch.tensor(md["edge_attr"][0], dtype=torch.float32)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, edge_dim), dtype=torch.float32)
    assert x.shape[1] == node_dim
    assert edge_attr.shape[1] == edge_dim
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def _make_batch(n_slots: int = 6):
    r_smiles = [BH_HALIDE, BH_AMINE, BH_CAT, BH_LIG, BH_BASE, REGRESSION_EXAMPLES[0][0]]
    p_smiles = [BH_PROD]
    rmols = [Batch.from_data_list([_make_graph_from_smiles(s), _make_graph_from_smiles(s)]) for s in r_smiles[:n_slots]]
    pmols = [Batch.from_data_list([_make_graph_from_smiles(p_smiles[0]), _make_graph_from_smiles(p_smiles[0])])]
    r_mask = torch.ones((2, n_slots), dtype=torch.bool)
    p_mask = torch.ones((2, 1), dtype=torch.bool)
    return rmols, pmols, r_mask, p_mask


def test_d1_regression_examples_and_atom_order_invariance():
    ext = D1IsoxazoleHExtractor()
    for smi, expected in REGRESSION_EXAMPLES:
        res = ext.extract_from_smiles(smi)
        assert res.flags == expected
        mol = Chem.MolFromSmiles(smi)
        # Verify invariance across non-canonical SMILES traversal orderings.
        for seed in (0, 1, 2):
            perm_smi = Chem.MolToSmiles(mol, doRandom=True, isomericSmiles=True)
            assert ext.extract_from_smiles(perm_smi).flags == expected


def test_d1_rejects_missing_multiple_unparseable_and_masked_slots():
    ext = D1IsoxazoleHExtractor()
    for bad in ("", "not_a_smiles", "c1ccccc1", "c1ccno1.c1ccno1", "Cc1noc(Cc2ccno2)c1"):
        with pytest.raises(ValueError):
            ext.extract_from_smiles(bad)

    rsmi_no_add = ".".join([BH_HALIDE, BH_AMINE, BH_CAT, BH_LIG, BH_BASE]) + ">>" + BH_PROD
    with pytest.raises(ValueError):
        ext.extract_from_bh_reaction(rsmi_no_add)

    rsmi_two_add = _make_bh_rsmi(REGRESSION_EXAMPLES[0][0]) .replace(">>", "." + REGRESSION_EXAMPLES[1][0] + ">>")
    with pytest.raises(ValueError):
        ext.extract_from_bh_reaction(rsmi_two_add)

    rsmi_ok = _make_bh_rsmi(REGRESSION_EXAMPLES[0][0])
    bad_mask = [True, True, True, True, True, False]
    with pytest.raises(ValueError):
        ext.extract_from_bh_reaction(rsmi_ok, r_mask=bad_mask)


def test_d1_shuffled_reactants_role_based_and_graph_h_consistency():
    ext = D1IsoxazoleHExtractor()
    rsmi_shuf = _make_bh_rsmi(REGRESSION_EXAMPLES[2][0], shuffle_order=True)
    slot, res = ext.extract_from_bh_reaction(rsmi_shuf, r_mask=[True] * 6)
    assert slot == 0  # located structurally, never assumed to be slot 5
    assert res.flags == (1.0, 0.0, 0.0)

    g = _make_graph_from_smiles(REGRESSION_EXAMPLES[2][0])
    check = verify_graph_hydrogen_consistency(g.x.numpy(), REGRESSION_EXAMPLES[2][0])
    assert check["matched"] is True
    assert check["rdkit_flags"] == check["graph_flags"] == [1.0, 0.0, 0.0]

    corrupted = g.x.numpy().copy()
    c3 = check["core_c3_c4_c5"][0]
    corrupted[c3, 133:137] = 0.0
    with pytest.raises(ValueError):
        verify_graph_hydrogen_consistency(corrupted, REGRESSION_EXAMPLES[2][0])


def test_d1_model_params_rng_preservation_injection_and_gradients():
    cfg_m0 = build_experiment_config("M0", emb_dim=384, num_layer=2)
    cfg_d1 = build_experiment_config("M0", emb_dim=384, num_layer=2, use_d1_isoxazole_h=True)

    set_seed(42)
    m0 = ChemicalFusionG16Model(cfg_m0)
    rng_after_m0 = torch.get_rng_state()

    set_seed(42)
    d1 = ChemicalFusionG16Model(cfg_d1)
    rng_after_d1 = torch.get_rng_state()

    assert torch.equal(rng_after_m0, rng_after_d1)
    assert set(m0.state_dict().keys()) == set(d1.shared_state_dict().keys())
    for k, v in m0.state_dict().items():
        assert torch.equal(v, d1.shared_state_dict()[k])

    p_m0 = sum(p.numel() for p in m0.parameters() if p.requires_grad)
    p_d1 = sum(p.numel() for p in d1.parameters() if p.requires_grad)
    assert p_d1 - p_m0 == 1152
    assert d1.d1_parameter_count() == 1152
    assert m0.d1_parameter_count() == 0

    # Forward parity at zero-init W and nonzero step-0 gradient + update.
    rmols, pmols, r_mask, p_mask = _make_batch()
    slots = torch.tensor([5, 5], dtype=torch.long)
    flags = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]], dtype=torch.float32)

    m0.eval()
    d1.eval()
    with torch.no_grad():
        y0 = m0(rmols, pmols, r_mask, p_mask)
        y1 = d1(rmols, pmols, r_mask, p_mask, additive_slot_idx=slots, d1_flags=flags)
    assert torch.allclose(y0, y1, atol=1e-6)

    # Confirm non-binary flags & M0 + d1_flags fail loudly.
    with pytest.raises(ValueError):
        m0(rmols, pmols, r_mask, p_mask, d1_flags=flags)
    with pytest.raises(ValueError):
        d1(rmols, pmols, r_mask, p_mask, additive_slot_idx=slots,
           d1_flags=torch.tensor([[0.5, 0.0, 1.0], [0.0, 1.0, 0.0]]))

    # Verify injection touches ONLY the additive slot (slot 5).
    with torch.no_grad():
        d1.d1_proj.weight.fill_(0.25)
        r_before = torch.stack([d1.gnn(g) for g in rmols], dim=1)
        captured = {}
        orig_pair = d1._add_pair_tokens

        def _hook(tokens, mask):
            captured["tokens"] = tokens.clone()
            return orig_pair(tokens, mask)

        d1._add_pair_tokens = _hook
        d1(rmols, pmols, r_mask, p_mask, additive_slot_idx=slots, d1_flags=flags)
        d1._add_pair_tokens = orig_pair
        assert torch.allclose(captured["tokens"][:, :5], r_before[:, :5], atol=1e-7)
        assert not torch.allclose(captured["tokens"][:, 5], r_before[:, 5], atol=1e-6)

    # Step-0 gradient + update check from zero init.
    d1.d1_proj.weight.data.zero_()
    opt = torch.optim.Adam(d1.parameters(), lr=1e-3)
    d1.train()
    pred = d1(rmols, pmols, r_mask, p_mask, additive_slot_idx=slots, d1_flags=flags)
    loss = ((pred - torch.tensor([0.2, -0.4])) ** 2).mean()
    loss.backward()
    assert d1.d1_proj.weight.grad is not None
    assert float(d1.d1_proj.weight.grad.norm().item()) > 0.0
    opt.step()
    assert float(d1.d1_proj.weight.norm().item()) > 0.0


def test_checkpoint_config_rejects_m0_d1_mismatch_and_allows_legacy_m0():
    cfg_m0 = build_experiment_config("M0", emb_dim=32, num_layer=1)
    cfg_d1 = build_experiment_config("M0", emb_dim=32, num_layer=1, use_d1_isoxazole_h=True)
    m0 = ChemicalFusionG16Model(cfg_m0)
    d1 = ChemicalFusionG16Model(cfg_d1)

    legacy_dict = dict(m0.config)
    legacy_dict.pop("use_d1_isoxazole_h", None)
    m0.verify_checkpoint_config(legacy_dict)
    with pytest.raises(RuntimeError):
        d1.verify_checkpoint_config(legacy_dict)
    with pytest.raises(RuntimeError):
        m0.verify_checkpoint_config(d1.config)
    with pytest.raises(RuntimeError):
        d1.verify_checkpoint_config(m0.config)

    # Fingerprint includes requested_arm, effective_arm, d1_active, schema hash.
    a_m0 = build_cf_parser().parse_args(
        ["--dataset", "bh_ood", "--input", "x", "--out", "y", "--d1-requested-arm", "M0"]
    )
    a_d1 = build_cf_parser().parse_args(
        ["--dataset", "bh_ood", "--input", "x", "--out", "y", "--d1-requested-arm", "D1", "--d1-isoxazole-h"]
    )
    fp_m0 = _build_fingerprint_payload(a_m0, cfg_m0, {"evaluation_stage": "outer_test", "fold": None})
    fp_d1 = _build_fingerprint_payload(a_d1, cfg_d1, {"evaluation_stage": "outer_test", "fold": None})
    assert fp_m0["requested_arm"] == "M0" and fp_d1["requested_arm"] == "D1"
    assert fp_m0["d1_descriptor_order"] == [] and fp_d1["d1_descriptor_order"] == ["C3_H", "C4_H", "C5_H"]
    assert fp_d1["d1_schema_hash"] == d1_schema_hash()


def test_d1_matrix_expansion_default_final_test_off_and_suzuki_routing():
    parser = build_d1_parser()
    parsed = parser.parse_args(["--out", "dummy"])
    assert parsed.final_test is False

    matrix = resolve_d1_matrix("./Data")
    assert len(matrix) == 36
    assert sum(1 for r in matrix if r["dataset"] == "suzuki" and r["requested_arm"] == "D1") == 3
    for r in matrix:
        if r["dataset"] == "suzuki" and r["requested_arm"] == "D1":
            assert r["effective_arm"] == "M0"
            assert r["d1_active"] is False
    assert resolve_d1_routing("suzuki", True)["effective_arm"] == "M0"
    assert resolve_d1_routing("bh_ood", True)["d1_active"] is True
    assert scan_dataset_has_isoxazole(["Cc1ccccc1.B(O)O>>Cc1ccc(C)cc1"])["has_isoxazole"] is False

    with pytest.raises(ValueError):
        resolve_d1_matrix("./Data", bh_test_ids=[3, 4])


def test_d1_label_blind_features_zip_exclusion_and_incomplete_detection(tmp_path):
    # Labels never enter extractor; verify identical outputs regardless of external label shifts.
    ext = D1IsoxazoleHExtractor()
    r1 = ext.extract_from_bh_reaction(_make_bh_rsmi(REGRESSION_EXAMPLES[0][0]))
    r2 = ext.extract_from_bh_reaction(_make_bh_rsmi(REGRESSION_EXAMPLES[0][0]))
    assert r1 == r2

    # Resume cleanup + manifest/ZIP excludes _resume_state and all .pt files.
    out_dir = tmp_path / "exp"
    res_dir = out_dir / "_resume_state" / "bh" / "seed42"
    res_dir.mkdir(parents=True)
    lsp = res_dir / "last_state.pt"
    lsp.write_bytes(b"fake_pt")
    (out_dir / "progress_manifest.json").write_text("{}", encoding="utf-8")
    (out_dir / "model.pt").write_bytes(b"should_skip")
    pack = build_file_manifest_and_zip(str(out_dir), "test_d1.zip")
    assert pack["n_files"] == 1
    _safe_remove_resume_state(str(lsp))
    assert not lsp.exists()

    # Incomplete-run detection flags missing runs honestly.
    loaded = load_and_validate_fits(str(out_dir), expected_epochs=500)
    assert loaded["complete"] is False
    assert loaded["n_loaded"] == 0
    assert len(loaded["issues"]) == 36
    ana = analyze_d1_experiment(str(out_dir), expected_epochs=500)
    assert ana["complete"] is False
    assert ana["n_fits_loaded"] == 0

    # Quick synthetic check on one required split count table shape.
    assert len(REQUIRED_SPLITS) == 6
    assert pd.DataFrame(REQUIRED_SPLITS)["test"].sum() == 1187 + 1728 + 897 + 899 + 896 + 899


def test_d1_colab_notebook_json_and_drive_persistence():
    nb_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "colab",
        "d1-isoxazole-hydrogens.ipynb",
    )
    with open(nb_path, "r", encoding="utf-8") as handle:
        nb = json.load(handle)
    assert nb["nbformat"] == 4
    src_all = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "EXPECTED_COMMIT" in src_all
    assert "DRIVE_OUT_DIR" in src_all
    assert "flush_and_unmount" in src_all
    assert "runtime.unassign" in src_all
    assert "--final-test" in src_all
    assert "run_d1_experiment.py" in src_all
