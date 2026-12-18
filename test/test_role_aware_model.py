"""Unit tests for RoleAwareYieldModel end-to-end forward/backward, controls, and checkpoints."""

import copy
import io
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

from role_assignment import ChemicalRole, role_pair_id  # noqa: E402
from role_aware import RoleAwareConfig, RoleAwareYieldModel  # noqa: E402
from test_regression_smoke import (  # noqa: E402
    EDGE_DIM,
    NODE_DIM,
    _build_synthetic_dataset,
    _split_batch,
)
from utils import collate_reaction_graphs, set_seed  # noqa: E402


def _make_model_batch(rmol_max_cnt=4, pmol_max_cnt=1):
    set_seed(42)
    ds = _build_synthetic_dataset(
        y_values=np.array([35.0, 80.0], dtype=float),
        rmol_max_cnt=rmol_max_cnt,
        pmol_max_cnt=pmol_max_cnt,
    )
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_reaction_graphs)
    raw = next(iter(loader))
    rmols, pmols, _, p_dummy, labels = _split_batch(raw, rmol_max_cnt, pmol_max_cnt)
    if rmol_max_cnt == 4:
        r_roles = torch.tensor([[1, 4, 5, 6], [1, 4, 6, 0]], dtype=torch.long)
    elif rmol_max_cnt == 1:
        r_roles = torch.tensor([[1], [6]], dtype=torch.long)
    else:
        r_roles = torch.arange(1, rmol_max_cnt + 1, dtype=torch.long).unsqueeze(0).repeat(2, 1)
    r_mask = r_roles > 0
    p_mask = torch.as_tensor(np.asarray(p_dummy, dtype=bool))
    return {
        "rmols": rmols,
        "pmols": pmols,
        "r_mask": r_mask,
        "p_mask": p_mask,
        "r_role_ids": r_roles,
        "labels": labels,
    }


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        {"reactant_tokens": "comb", "role_embedding": "none", "interaction": "shared_rn"},
        {"role_embedding": "none", "interaction": "shared_rn"},
        {"role_embedding": "add", "interaction": "shared_rn"},
        {"role_embedding": "concat", "interaction": "shared_rn"},
        {"role_embedding": "film", "interaction": "shared_rn"},
        {"role_embedding": "film", "interaction": "role_mlp"},
        {"role_embedding": "film", "interaction": "bilinear", "bilinear_mode": "shared"},
        {
            "role_embedding": "film",
            "interaction": "bilinear",
            "bilinear_mode": "shared",
            "role_pair_gating": True,
        },
        {
            "role_embedding": "film",
            "interaction": "bilinear",
            "bilinear_mode": "residual",
            "role_pair_gating": True,
        },
        {"role_embedding": "film", "interaction": "role_attention", "interaction_heads": 4},
        {"role_embedding": "film", "interaction": "heterogeneous"},
        {"role_embedding": "film", "interaction": "none"},
        {
            "role_embedding": "film",
            "interaction": "bilinear",
            "bilinear_mode": "shared",
            "prediction_head": "additive_scalar",
        },
        {"role_embedding": "film", "interaction": "bilinear", "use_product_branch": False},
    ],
)
def test_role_aware_model_forward_backward_permutation_and_padding(cfg_kwargs):
    set_seed(42)
    cfg = RoleAwareConfig(
        node_in_feats=NODE_DIM,
        edge_in_feats=EDGE_DIM,
        encoder="dmpnn",
        depth=2,
        emb_dim=16,
        dropout=0.0,
        role_dim=8,
        interaction_rank=8,
        **cfg_kwargs,
    )
    net = RoleAwareYieldModel(cfg).eval()
    batch = _make_model_batch(rmol_max_cnt=4, pmol_max_cnt=1)

    with torch.no_grad():
        pred_base, diag = net(batch, return_diagnostics=True)
    assert pred_base.shape == (2,)
    assert torch.isfinite(pred_base).all()
    if cfg.prediction_head == "additive_scalar":
        reconstructed = (
            diag["global_bias"]
            + diag["product_contribution"]
            + diag["main_contributions"].sum(dim=1)
            + diag["pair_contributions"].sum(dim=1)
        )
        torch.testing.assert_close(reconstructed, pred_base, atol=1e-5, rtol=1e-5)

    # Joint permutation of reactant graphs, mask, and role IDs -> identical predictions
    perm = [2, 0, 3, 1]
    batch_perm = {
        "rmols": [batch["rmols"][i] for i in perm],
        "pmols": batch["pmols"],
        "r_mask": batch["r_mask"][:, perm],
        "p_mask": batch["p_mask"],
        "r_role_ids": batch["r_role_ids"][:, perm],
    }
    with torch.no_grad():
        pred_perm = net(batch_perm)
    torch.testing.assert_close(pred_perm, pred_base, atol=1e-5, rtol=1e-5)

    # Corrupting padded slot (row 1, slot 3 only) leaves predictions unchanged
    batch_noisy = {
        "rmols": copy.deepcopy(batch["rmols"]),
        "pmols": batch["pmols"],
        "r_mask": batch["r_mask"],
        "p_mask": batch["p_mask"],
        "r_role_ids": batch["r_role_ids"].clone(),
    }
    row1_nodes = batch_noisy["rmols"][3].batch == 1
    batch_noisy["rmols"][3].x[row1_nodes] = batch_noisy["rmols"][3].x[row1_nodes] + 10.0
    batch_noisy["r_role_ids"][1, 3] = int(ChemicalRole.ADDITIVE)
    with torch.no_grad():
        pred_noisy = net(batch_noisy)
    torch.testing.assert_close(pred_noisy, pred_base, atol=1e-5, rtol=1e-5)

    # Backward pass propagates finite gradients
    net.train()
    net.zero_grad()
    loss = net(batch).square().mean()
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    assert any((g != 0).any() for g in grads)


def test_role_aware_single_reactant_and_checkpoint_roundtrip():
    set_seed(99)
    cfg = RoleAwareConfig(
        node_in_feats=NODE_DIM,
        edge_in_feats=EDGE_DIM,
        encoder="dmpnn",
        depth=2,
        emb_dim=16,
        dropout=0.0,
        role_dim=8,
        role_embedding="film",
        interaction="bilinear",
        bilinear_mode="shared",
        interaction_rank=8,
        role_pair_gating=True,
    )
    net = RoleAwareYieldModel(cfg).eval()
    batch_1 = _make_model_batch(rmol_max_cnt=1, pmol_max_cnt=1)
    with torch.no_grad():
        pred_1 = net(batch_1)
    assert pred_1.shape == (2,) and torch.isfinite(pred_1).all()

    # Checkpoint save/reload parity + mismatch rejection
    buf = io.BytesIO()
    torch.save({"model_config": net.config, "model_state_dict": net.state_dict()}, buf)
    buf.seek(0)
    ckpt = torch.load(buf, weights_only=False)
    reloaded = RoleAwareYieldModel.from_config(ckpt["model_config"]).eval()
    reloaded.verify_checkpoint_config(ckpt["model_config"])
    reloaded.load_state_dict(ckpt["model_state_dict"])

    batch_4 = _make_model_batch(rmol_max_cnt=4, pmol_max_cnt=1)
    with torch.no_grad():
        torch.testing.assert_close(reloaded(batch_4), net(batch_4))

    wrong_cfg = dict(ckpt["model_config"], interaction_rank=16)
    with pytest.raises(RuntimeError, match="Checkpoint model_config mismatch"):
        reloaded.verify_checkpoint_config(wrong_cfg)


def test_role_aware_reproducibility_and_role_pair_ablation_control():
    batch = _make_model_batch(rmol_max_cnt=4, pmol_max_cnt=1)
    cfg = RoleAwareConfig(
        node_in_feats=NODE_DIM,
        edge_in_feats=EDGE_DIM,
        depth=2,
        emb_dim=16,
        dropout=0.0,
        role_dim=8,
        role_embedding="film",
        interaction="bilinear",
        bilinear_mode="shared",
        interaction_rank=8,
        role_pair_gating=True,
    )
    set_seed(77)
    m1 = RoleAwareYieldModel(cfg).eval()
    set_seed(77)
    m2 = RoleAwareYieldModel(cfg).eval()
    with torch.no_grad():
        torch.testing.assert_close(m1(batch), m2(batch))

    # Control C5: ablate ELECTROPHILE__ADDITIVE changes prediction when that pair is present
    ah_add = role_pair_id(ChemicalRole.ELECTROPHILE, ChemicalRole.ADDITIVE)
    cfg_ablate = RoleAwareConfig.from_dict(
        dict(cfg.to_dict(), ablate_role_pair_ids=[ah_add])
    )
    m_ablate = RoleAwareYieldModel(cfg_ablate).eval()
    m_ablate.load_state_dict(m1.state_dict())
    with torch.no_grad():
        p_full, d_full = m1(batch, return_diagnostics=True)
        p_abl, d_abl = m_ablate(batch, return_diagnostics=True)
    assert not torch.allclose(p_full, p_abl)
    assert not (d_abl["pair_role_ids"] == ah_add).any()
    assert (d_full["pair_role_ids"] == ah_add).any()
