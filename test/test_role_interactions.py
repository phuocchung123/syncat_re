"""Unit tests for molecular interaction modules (I0-I4 and pair enumeration)."""

import os
import sys

import pytest
import torch

SRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from role_assignment import ChemicalRole, role_pair_id  # noqa: E402
from role_interactions import (  # noqa: E402
    LowRankBilinearInteraction,
    build_interaction_module,
    build_valid_pairs,
)


def _make_batch(batch_size=3, num_slots=6, emb_dim=16):
    torch.manual_seed(7)
    z = torch.randn(batch_size, num_slots, emb_dim)
    role_ids = torch.tensor(
        [
            [1, 2, 3, 4, 5, 6],
            [1, 4, 5, 6, 0, 0],
            [1, 7, 7, 8, 0, 0],
        ],
        dtype=torch.long,
    )[:batch_size, :num_slots]
    mask = role_ids > 0
    return z, role_ids, mask


def test_valid_pair_enumeration_excludes_self_duplicates_and_ablated():
    _, role_ids, mask = _make_batch(batch_size=2, num_slots=5, emb_dim=8)
    # Row 0: 5 real slots -> 10 pairs. Row 1: 4 real slots -> 6 pairs.
    idx_i, idx_j, pair_mask, pair_roles = build_valid_pairs(mask, role_ids)
    assert idx_i.numel() == 10
    assert (idx_i < idx_j).all()  # No self-interactions, no duplicates
    assert len(set(zip(idx_i.tolist(), idx_j.tolist()))) == 10
    assert int(pair_mask[0].sum().item()) == 10
    assert int(pair_mask[1].sum().item()) == 6
    assert (pair_roles[~pair_mask] == 0).all()

    # Ablate ELECTROPHILE__BASE pair (roles 1 and 5)
    target_pid = role_pair_id(ChemicalRole.ELECTROPHILE, ChemicalRole.BASE)
    _, _, ablated_mask, ablated_roles = build_valid_pairs(
        mask, role_ids, ablate_role_pair_ids=(target_pid,)
    )
    assert not (ablated_roles == target_pid).any()
    assert int(ablated_mask[0].sum().item()) == 9

    # Single-molecule edge case (N=1 -> 0 pairs)
    one_mask = torch.ones((2, 1), dtype=torch.bool)
    one_roles = torch.ones((2, 1), dtype=torch.long)
    i1, j1, pm1, pr1 = build_valid_pairs(one_mask, one_roles)
    assert i1.numel() == 0 and j1.numel() == 0
    assert pm1.shape == (2, 0) and pr1.shape == (2, 0)


def test_low_rank_bilinear_exact_formula_and_sum_before_projection_parity():
    torch.manual_seed(11)
    z, role_ids, mask = _make_batch(batch_size=2, num_slots=5, emb_dim=16)
    for mode in ("shared", "residual"):
        for gated in (False, True):
            mod = LowRankBilinearInteraction(
                emb_dim=16,
                rank=8,
                role_dim=8,
                bilinear_mode=mode,
                role_pair_gating=gated,
                interaction_dropout=0.0,
            ).eval()
            out, pair_terms, diag = mod(
                z, role_ids, mask, return_diagnostics=True, return_pair_vectors=True
            )
            # Manual naive projection-per-pair sum must match sum-before-projection
            expected = torch.zeros_like(out)
            idx_i, idx_j = diag["pair_indices"]
            for b in range(z.shape[0]):
                n_valid = 0
                acc = torch.zeros(16)
                for p_idx in range(idx_i.numel()):
                    if diag["pair_mask"][b, p_idx]:
                        acc = acc + mod.out_proj(pair_terms[b, p_idx]) - mod.out_proj.bias
                        n_valid += 1
                if n_valid > 0:
                    acc = acc + mod.out_proj.bias
                expected[b] = acc
            torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
            # Padded diagnostics strictly zero
            assert torch.equal(
                diag["pair_norms"][~diag["pair_mask"]],
                torch.zeros_like(diag["pair_norms"][~diag["pair_mask"]]),
            )


@pytest.mark.parametrize(
    "kind,kwargs",
    [
        ("none", {}),
        ("shared_rn", {}),
        ("role_mlp", {"include_abs_diff": False}),
        ("role_mlp", {"include_abs_diff": True}),
        ("bilinear", {"bilinear_mode": "shared", "role_pair_gating": False, "rank": 8}),
        ("bilinear", {"bilinear_mode": "shared", "role_pair_gating": True, "rank": 8}),
        ("bilinear", {"bilinear_mode": "residual", "role_pair_gating": True, "rank": 8}),
        ("role_attention", {"num_layers": 1, "num_heads": 4}),
        ("heterogeneous", {"num_layers": 1}),
    ],
)
def test_interaction_permutation_padding_and_gradients(kind, kwargs):
    z, role_ids, mask = _make_batch(batch_size=3, num_slots=6, emb_dim=16)
    mod = build_interaction_module(
        kind=kind, emb_dim=16, role_dim=8, dropout=0.0, **kwargs
    ).eval()

    out_base, diag_base = mod(z, role_ids, mask, return_diagnostics=True)
    assert torch.isfinite(out_base).all()
    if diag_base["pair_norms"].numel() > 0:
        assert torch.equal(
            diag_base["pair_norms"][~diag_base["pair_mask"]],
            torch.zeros_like(diag_base["pair_norms"][~diag_base["pair_mask"]]),
        )

    # 1. Padding noise invariance (corrupt padded embeddings and padded roles)
    z_noisy = z.clone()
    z_noisy[~mask] = 1e5
    roles_noisy = role_ids.clone()
    roles_noisy[~mask] = int(ChemicalRole.LIGAND)
    out_noisy = mod(z_noisy, roles_noisy, mask)
    torch.testing.assert_close(out_noisy, out_base, atol=1e-5, rtol=1e-5)

    # 2. Joint molecule-role permutation invariance (pair_summary) or equivariance (token_update)
    perm = torch.tensor([3, 5, 0, 4, 1, 2], dtype=torch.long)
    out_perm = mod(z[:, perm], role_ids[:, perm], mask[:, perm])
    if mod.output_mode == "pair_summary":
        torch.testing.assert_close(out_perm, out_base, atol=1e-5, rtol=1e-5)
    else:
        torch.testing.assert_close(out_perm, out_base[:, perm], atol=1e-5, rtol=1e-5)

    # 3. Attention mask verification for role_attention
    if kind == "role_attention":
        att = diag_base["attention_weights"]
        # Padded rows and columns of attention matrix must be identically zero
        for b in range(z.shape[0]):
            for i in range(z.shape[1]):
                for j in range(z.shape[1]):
                    if not (mask[b, i] and mask[b, j]):
                        assert att[b, i, j].item() == 0.0

    # 4. Gradient propagation and numerical stability (even with identical duplicate tokens!)
    if kind != "none":
        mod.train()
        z_dup = z.clone()
        # Make slots 1 and 2 identical on row 2 (mimics repeated O / [K+] in SM)
        z_dup[2, 2] = z_dup[2, 1]
        z_dup.requires_grad_(True)
        loss = mod(z_dup, role_ids, mask).square().mean()
        loss.backward()
        assert z_dup.grad is not None and torch.isfinite(z_dup.grad).all()
        assert torch.equal(z_dup.grad[~mask], torch.zeros_like(z_dup.grad[~mask]))
        grads = [p.grad for p in mod.parameters() if p.grad is not None]
        assert len(grads) > 0
        assert all(torch.isfinite(g).all() for g in grads)
        assert any((g != 0).any() for g in grads)
