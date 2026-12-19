"""Unit tests for ChemicalResidualFusion layer behavior, masking, and gradients."""

import os
import sys

import pytest
import torch

SRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from chemical_fusion import ChemicalResidualFusion  # noqa: E402


def test_only_enabled_branches_instantiated_and_init_alpha():
    f_none = ChemicalResidualFusion(emb_dim=16)
    assert f_none.enabled_branches() == ()
    assert f_none.morgan_proj is None and f_none.physchem_proj is None
    assert f_none.electronic_proj is None
    assert f_none.get_coefficients() == {}

    f_morgan = ChemicalResidualFusion(emb_dim=16, use_morgan=True, morgan_dim=32, morgan_hidden=8)
    assert f_morgan.enabled_branches() == ("morgan",)
    assert f_morgan.physchem_proj is None and f_morgan.electronic_proj is None
    assert pytest.approx(f_morgan.get_coefficients()["morgan"], abs=1e-7) == 0.01

    f_all = ChemicalResidualFusion(
        emb_dim=16,
        use_morgan=True,
        use_physchem=True,
        use_electronic=True,
        morgan_dim=32,
        morgan_hidden=8,
        physchem_raw_dim=14,
        physchem_hidden=8,
        electronic_raw_dim=16,
        electronic_hidden=8,
    )
    assert f_all.enabled_branches() == ("morgan", "physchem", "electronic")
    coeffs = f_all.get_coefficients()
    for key in ("morgan", "physchem", "electronic"):
        assert pytest.approx(coeffs[key], abs=1e-7) == 0.01


def test_zero_alpha_recovers_baseline_and_invalid_slot_masking():
    torch.manual_seed(0)
    fusion = ChemicalResidualFusion(
        emb_dim=16,
        use_morgan=True,
        use_physchem=True,
        use_electronic=True,
        morgan_dim=32,
        morgan_hidden=8,
        physchem_raw_dim=14,
        physchem_hidden=8,
        electronic_raw_dim=16,
        electronic_hidden=8,
        init_alpha=0.0,
        dropout=0.0,
    ).eval()
    h_g = torch.randn(2, 3, 16)
    mol_mask = torch.tensor([[True, True, False], [True, False, False]])
    morgan = torch.randn(2, 3, 32)
    morgan_valid = torch.tensor([[True, True, False], [True, False, False]])
    physchem = torch.randn(2, 3, 14)
    physchem_valid = torch.ones(2, 3, 14, dtype=torch.bool)
    electronic = torch.randn(2, 3, 16)
    electronic_valid = torch.ones(2, 3, 16, dtype=torch.bool)
    # Mark molecule (0, 1) as having completely invalid electronic descriptors.
    electronic_valid[0, 1, :] = False

    out = fusion(
        h_g,
        mol_mask,
        morgan=morgan,
        morgan_valid=morgan_valid,
        physchem=physchem,
        physchem_valid=physchem_valid,
        electronic=electronic,
        electronic_valid=electronic_valid,
    )
    expected = h_g * mol_mask.unsqueeze(-1).to(h_g.dtype)
    torch.testing.assert_close(out, expected, atol=0.0, rtol=0.0)

    # Enable electronic branch only; invalid slot (0, 1) must stay identical to h_g
    with torch.no_grad():
        fusion.alpha_electronic.fill_(1.0)
    out_e = fusion(
        h_g,
        mol_mask,
        morgan=morgan,
        morgan_valid=morgan_valid,
        physchem=physchem,
        physchem_valid=physchem_valid,
        electronic=electronic,
        electronic_valid=electronic_valid,
    )
    torch.testing.assert_close(out_e[0, 1], h_g[0, 1], atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_e[0, 2], torch.zeros(16), atol=0.0, rtol=0.0)
    assert not torch.allclose(out_e[0, 0], h_g[0, 0])


def test_gradients_flow_through_branches_and_alphas_and_diagnostics():
    torch.manual_seed(7)
    fusion = ChemicalResidualFusion(
        emb_dim=16,
        use_morgan=True,
        use_physchem=True,
        use_electronic=True,
        morgan_dim=32,
        morgan_hidden=8,
        physchem_raw_dim=14,
        physchem_hidden=8,
        electronic_raw_dim=16,
        electronic_hidden=8,
        init_alpha=0.01,
        dropout=0.0,
    )
    h_g = torch.randn(2, 3, 16, requires_grad=True)
    mol_mask = torch.tensor([[True, True, False], [True, True, True]])
    morgan = torch.randn(2, 3, 32)
    morgan_valid = mol_mask.clone()
    physchem = torch.randn(2, 3, 14)
    physchem_valid = mol_mask.unsqueeze(-1).expand(2, 3, 14).clone()
    electronic = torch.randn(2, 3, 16)
    electronic_valid = mol_mask.unsqueeze(-1).expand(2, 3, 16).clone()

    fused, diag = fusion(
        h_g,
        mol_mask,
        morgan=morgan,
        morgan_valid=morgan_valid,
        physchem=physchem,
        physchem_valid=physchem_valid,
        electronic=electronic,
        electronic_valid=electronic_valid,
        return_diagnostics=True,
    )
    assert fused.shape == (2, 3, 16)
    assert set(diag.keys()) == {"morgan", "physchem", "electronic"}
    for bname in ("morgan", "physchem", "electronic"):
        assert torch.isfinite(diag[bname]["mean_rel_norm"])
        assert torch.isfinite(diag[bname]["agg_norm_ratio"])

    loss = fused.square().mean()
    loss.backward()
    assert h_g.grad is not None and torch.isfinite(h_g.grad).all()
    for alpha in (fusion.alpha_morgan, fusion.alpha_physchem, fusion.alpha_electronic):
        assert alpha.grad is not None and torch.isfinite(alpha.grad).all()
        assert alpha.grad.abs().item() > 0.0
    for proj in (fusion.morgan_proj, fusion.physchem_proj, fusion.electronic_proj):
        grads = [p.grad for p in proj.parameters() if p.grad is not None]
        assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)
        assert any((g != 0).any() for g in grads)
