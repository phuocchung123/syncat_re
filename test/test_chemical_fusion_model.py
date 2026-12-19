"""Unit tests for ChemicalFusionG16Model: M0 parity, M0-M7 invariants, and gradients."""

import copy
import os
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

SRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
if TEST_DIR not in sys.path:
    sys.path.insert(0, TEST_DIR)

from chemical_features import ELECTRONIC_RAW_DIM, PHYSCHEM_RAW_DIM  # noqa: E402
from chemical_fusion_model import (  # noqa: E402
    ChemicalFusionG16Model,
    EXPERIMENT_CONFIGS,
    build_experiment_config,
)
from model import model as LegacySynCatModel  # noqa: E402
from test_regression_smoke import (  # noqa: E402
    EDGE_DIM,
    NODE_DIM,
    _build_synthetic_dataset,
    _split_batch,
)
from utils import collate_reaction_graphs, set_seed  # noqa: E402


def _make_batch_with_chem(rmol_max_cnt=4, pmol_max_cnt=2, morgan_dim=32, repeated=False):
    set_seed(42)
    ds = _build_synthetic_dataset(
        y_values=np.array([25.0, 75.0], dtype=float),
        rmol_max_cnt=rmol_max_cnt,
        pmol_max_cnt=pmol_max_cnt,
    )
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_reaction_graphs)
    raw = next(iter(loader))
    rmols, pmols, r_dummy, p_dummy, labels = _split_batch(raw, rmol_max_cnt, pmol_max_cnt)
    r_mask = torch.as_tensor(np.asarray(r_dummy, dtype=bool))
    p_mask = torch.as_tensor(np.asarray(p_dummy, dtype=bool))
    if repeated and rmol_max_cnt >= 2:
        # Make slot 1 identical to slot 0 for row 0
        rmols = list(rmols)
        rmols[1] = copy.deepcopy(rmols[0])
        r_mask[:, 1] = r_mask[:, 0]

    chem = {
        "r_morgan": torch.randn(2, rmol_max_cnt, morgan_dim),
        "r_morgan_valid": r_mask.clone(),
        "p_morgan": torch.randn(2, pmol_max_cnt, morgan_dim),
        "p_morgan_valid": p_mask.clone(),
        "r_physchem": torch.randn(2, rmol_max_cnt, PHYSCHEM_RAW_DIM),
        "r_physchem_valid": r_mask.unsqueeze(-1).expand(2, rmol_max_cnt, PHYSCHEM_RAW_DIM).clone(),
        "p_physchem": torch.randn(2, pmol_max_cnt, PHYSCHEM_RAW_DIM),
        "p_physchem_valid": p_mask.unsqueeze(-1).expand(2, pmol_max_cnt, PHYSCHEM_RAW_DIM).clone(),
        "r_electronic": torch.randn(2, rmol_max_cnt, ELECTRONIC_RAW_DIM),
        "r_electronic_valid": r_mask.unsqueeze(-1).expand(
            2, rmol_max_cnt, ELECTRONIC_RAW_DIM
        ).clone(),
        "p_electronic": torch.randn(2, pmol_max_cnt, ELECTRONIC_RAW_DIM),
        "p_electronic_valid": p_mask.unsqueeze(-1).expand(
            2, pmol_max_cnt, ELECTRONIC_RAW_DIM
        ).clone(),
    }
    if repeated and rmol_max_cnt >= 2:
        for key in ("r_morgan", "r_physchem", "r_electronic"):
            chem[key][:, 1] = chem[key][:, 0]
            chem[key + "_valid"][:, 1] = chem[key + "_valid"][:, 0]
    return rmols, pmols, r_mask, p_mask, chem, labels


def test_m0_numerical_parity_with_legacy_g16():
    """M0 must match src/model.py G16 numerically given identical weights and eval mode."""
    set_seed(123)
    legacy = LegacySynCatModel(
        node_in_feats=NODE_DIM,
        edge_in_feats=EDGE_DIM,
        num_layer=2,
        emb_dim=16,
        drop_ratio=0.0,
        num_attention_layer=2,
        num_heads=16,
        reaction_combine="concat",
        attention_on="none",
        reactant_tokens="comb",
        reactant_pooling="rn",
        head="mlp",
        encoder="dmpnn",
    ).eval()

    cfg = build_experiment_config(
        "M0", node_in_feats=NODE_DIM, edge_in_feats=EDGE_DIM, emb_dim=16, num_layer=2,
        drop_ratio=0.0, morgan_dim=32, morgan_hidden=8, physchem_hidden=8, electronic_hidden=8,
    )
    m0 = ChemicalFusionG16Model(cfg).eval()
    m0.load_legacy_g16_state_dict(legacy.state_dict())

    rmols, pmols, r_mask, p_mask, _chem, _labels = _make_batch_with_chem(rmol_max_cnt=4, pmol_max_cnt=2)
    with torch.no_grad():
        pred_legacy, vec_legacy = legacy(
            rmols, pmols, r_mask.tolist(), p_mask.tolist(), torch.device("cpu")
        )
        pred_m0, diag_m0 = m0(rmols, pmols, r_mask, p_mask, return_diagnostics=True)

    assert m0.fusion is None
    assert pred_m0.shape == pred_legacy.shape == (2,)
    torch.testing.assert_close(pred_m0, pred_legacy, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        diag_m0["reaction_vectors"],
        torch.tensor(vec_legacy, dtype=torch.float32),
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.parametrize("exp_id", sorted(EXPERIMENT_CONFIGS.keys()))
def test_m0_to_m7_shapes_invariance_masking_and_gradients(exp_id):
    set_seed(42)
    cfg = build_experiment_config(
        exp_id,
        node_in_feats=NODE_DIM,
        edge_in_feats=EDGE_DIM,
        emb_dim=16,
        num_layer=2,
        drop_ratio=0.0,
        fusion_dropout=0.0,
        morgan_dim=32,
        morgan_hidden=8,
        physchem_hidden=8,
        electronic_hidden=8,
    )
    net = ChemicalFusionG16Model(cfg).eval()
    rmols, pmols, r_mask, p_mask, chem, _labels = _make_batch_with_chem(
        rmol_max_cnt=4, pmol_max_cnt=2, morgan_dim=32
    )
    # Guarantee at least one padded reactant slot (row 1, slot 3) and one padded product slot
    r_mask[1, 3] = False
    p_mask[1, 1] = False

    with torch.no_grad():
        pred_base, diag = net(rmols, pmols, r_mask, p_mask, chem_features=chem, return_diagnostics=True)
    assert pred_base.shape == (2,)
    assert torch.isfinite(pred_base).all()
    assert diag["reaction_vectors"].shape == (2, 32)

    # Joint reactant permutation invariance
    perm = [2, 0, 3, 1]
    chem_perm = dict(chem)
    for key in ("r_morgan", "r_morgan_valid", "r_physchem", "r_physchem_valid",
                "r_electronic", "r_electronic_valid"):
        chem_perm[key] = chem[key][:, perm]
    with torch.no_grad():
        pred_perm = net(
            [rmols[i] for i in perm], pmols, r_mask[:, perm], p_mask, chem_features=chem_perm
        )
    torch.testing.assert_close(pred_perm, pred_base, atol=1e-5, rtol=1e-5)

    # Padding invariance on BOTH graph and chemical features
    rmols_pad = copy.deepcopy(rmols)
    row1_mask = rmols_pad[3].batch == 1
    rmols_pad[3].x[row1_mask] = rmols_pad[3].x[row1_mask] + 50.0
    chem_pad = {k: v.clone() for k, v in chem.items()}
    for key in ("r_morgan", "r_physchem", "r_electronic"):
        chem_pad[key][1, 3] = chem_pad[key][1, 3] + 100.0
        chem_pad[key + "_valid"][1, 3] = True
    with torch.no_grad():
        pred_pad = net(rmols_pad, pmols, r_mask, p_mask, chem_features=chem_pad)
    torch.testing.assert_close(pred_pad, pred_base, atol=1e-5, rtol=1e-5)

    # Product chemical feature fusion changes prediction iff fusion enabled and product slot real
    if cfg.fusion_enabled:
        chem_prod = {k: v.clone() for k, v in chem.items()}
        for key in ("p_morgan", "p_physchem", "p_electronic"):
            chem_prod[key][0, 0] = chem_prod[key][0, 0] + 10.0
        with torch.no_grad():
            pred_prod = net(rmols, pmols, r_mask, p_mask, chem_features=chem_prod)
        assert not torch.allclose(pred_prod[0], pred_base[0])
        torch.testing.assert_close(pred_prod[1], pred_base[1], atol=1e-5, rtol=1e-5)

    # Backward pass: finite nonzero gradients through enabled fusion branches & alphas
    net.train()
    net.zero_grad()
    loss = net(rmols, pmols, r_mask, p_mask, chem_features=chem).square().mean()
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)
    if net.fusion is not None:
        for bname in net.fusion.enabled_branches():
            alpha_param = getattr(net.fusion, "alpha_" + bname)
            assert alpha_param.grad is not None and alpha_param.grad.abs().item() > 0.0


def test_zero_alpha_m7_matches_m0_and_repeated_components():
    set_seed(55)
    m0_cfg = build_experiment_config(
        "M0", node_in_feats=NODE_DIM, edge_in_feats=EDGE_DIM, emb_dim=16, num_layer=2,
        drop_ratio=0.0, morgan_dim=32, morgan_hidden=8, physchem_hidden=8, electronic_hidden=8,
    )
    m7_cfg = build_experiment_config(
        "M7", node_in_feats=NODE_DIM, edge_in_feats=EDGE_DIM, emb_dim=16, num_layer=2,
        drop_ratio=0.0, fusion_dropout=0.0, fusion_init_alpha=0.0,
        morgan_dim=32, morgan_hidden=8, physchem_hidden=8, electronic_hidden=8,
    )
    m0 = ChemicalFusionG16Model(m0_cfg).eval()
    m7 = ChemicalFusionG16Model(m7_cfg).eval()
    m7.load_state_dict(m0.state_dict(), strict=False)

    rmols, pmols, r_mask, p_mask, chem, _labels = _make_batch_with_chem(
        rmol_max_cnt=3, pmol_max_cnt=1, morgan_dim=32, repeated=True
    )
    with torch.no_grad():
        p0 = m0(rmols, pmols, r_mask, p_mask)
        p7 = m7(rmols, pmols, r_mask, p_mask, chem_features=chem)
    torch.testing.assert_close(p7, p0, atol=1e-5, rtol=1e-5)
    assert torch.isfinite(p7).all()
