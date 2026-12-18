"""Unit tests for role embedding and FiLM modulation modules (R0-R3)."""

import os
import sys

import pytest
import torch

SRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from role_assignment import ChemicalRole, NUM_ROLES  # noqa: E402
from role_embeddings import (  # noqa: E402
    AdditiveRoleEmbedding,
    ConcatenatedRoleEmbedding,
    FiLMRoleEmbedding,
    NoRoleEmbedding,
    ROLE_EMBEDDING_TYPES,
    build_role_embedding,
)


def _sample_inputs(batch_size=3, num_slots=6, emb_dim=16):
    torch.manual_seed(42)
    h = torch.randn(batch_size, num_slots, emb_dim)
    role_ids = torch.tensor(
        [
            [1, 2, 3, 4, 5, 6],
            [1, 4, 5, 6, 0, 0],
            [1, 10, 7, 8, 8, 0],
        ],
        dtype=torch.long,
    )[:batch_size, :num_slots]
    mask = role_ids > 0
    return h, role_ids, mask


@pytest.mark.parametrize("kind", ROLE_EMBEDDING_TYPES)
def test_role_embedding_shapes_and_padding_mask_invariance(kind):
    h, role_ids, mask = _sample_inputs(batch_size=3, num_slots=6, emb_dim=16)
    module = build_role_embedding(kind, emb_dim=16, role_dim=8, dropout=0.0).eval()

    out_clean = module(h, role_ids, mask)
    assert out_clean.shape == h.shape
    assert torch.isfinite(out_clean).all()

    # Padded slots must be identically zero
    assert torch.equal(out_clean[~mask], torch.zeros_like(out_clean[~mask]))

    # Corrupting padded embeddings and padded role_ids must not change any output
    h_noisy = h.clone()
    h_noisy[~mask] = 1e6
    roles_noisy = role_ids.clone()
    roles_noisy[~mask] = int(ChemicalRole.ADDITIVE)

    out_noisy = module(h_noisy, roles_noisy, mask)
    torch.testing.assert_close(out_noisy, out_clean, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("kind", ROLE_EMBEDDING_TYPES)
def test_role_embedding_joint_permutation_equivariance(kind):
    h, role_ids, mask = _sample_inputs(batch_size=3, num_slots=6, emb_dim=16)
    module = build_role_embedding(kind, emb_dim=16, role_dim=8, dropout=0.0).eval()

    out_orig = module(h, role_ids, mask)
    perm = torch.tensor([5, 2, 0, 4, 1, 3], dtype=torch.long)
    out_perm = module(h[:, perm], role_ids[:, perm], mask[:, perm])
    torch.testing.assert_close(out_perm, out_orig[:, perm], atol=1e-6, rtol=1e-6)


def test_film_identity_init_and_exact_modulation_formula():
    h, role_ids, mask = _sample_inputs(batch_size=2, num_slots=6, emb_dim=16)
    film = FiLMRoleEmbedding(emb_dim=16, role_dim=8, init_scale=1e-3).eval()

    # Close to identity at initialization
    out_init = film(h, role_ids, mask)
    h_masked = h * mask.unsqueeze(-1).to(h.dtype)
    max_diff = (out_init - h_masked).abs().max().item()
    assert max_diff < 1e-2

    # UNKNOWN role embedding starts at zero -> exact identity modulation at init
    unk_roles = torch.full_like(role_ids, int(ChemicalRole.UNKNOWN))
    unk_roles = torch.where(mask, unk_roles, torch.zeros_like(unk_roles))
    torch.testing.assert_close(film(h, unk_roles, mask), h_masked, atol=1e-7, rtol=1e-7)

    # Exact algebraic check: z = (1 + gamma) * h + beta
    gamma, beta = film.compute_modulation(role_ids, mask)
    expected = ((1.0 + gamma) * h_masked + beta) * mask.unsqueeze(-1).to(h.dtype)
    torch.testing.assert_close(out_init, expected, atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("kind", ("add", "concat", "film"))
def test_role_embedding_gradient_propagation_and_pad_frozen(kind):
    h, role_ids, mask = _sample_inputs(batch_size=3, num_slots=6, emb_dim=16)
    h = h.clone().requires_grad_(True)
    module = build_role_embedding(kind, emb_dim=16, role_dim=8, dropout=0.0)
    module.train()

    out = module(h, role_ids, mask)
    loss = out.square().mean()
    loss.backward()

    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert (h.grad[mask] != 0).any()
    assert torch.equal(h.grad[~mask], torch.zeros_like(h.grad[~mask]))

    emb_grad = module.role_embedding.weight.grad
    assert emb_grad is not None and torch.isfinite(emb_grad).all()
    # PAD row (0) must stay exactly zero with zero gradient
    assert torch.equal(emb_grad[0], torch.zeros_like(emb_grad[0]))
    assert torch.equal(
        module.role_embedding.weight[0], torch.zeros_like(module.role_embedding.weight[0])
    )
    # Active present roles must receive nonzero gradients on step 0
    present_roles = sorted({int(r) for r in role_ids[mask].tolist()})
    assert any((emb_grad[r] != 0).any() for r in present_roles)

    for p in module.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_role_embedding_variants_and_exact_parameter_counts():
    d, r = 384, 32
    r0 = build_role_embedding("none", emb_dim=d, role_dim=r)
    r1 = build_role_embedding("add", emb_dim=d, role_dim=r)
    r1_mlp = build_role_embedding("add", emb_dim=d, role_dim=r, use_post_mlp=True)
    r2_1 = build_role_embedding("concat", emb_dim=d, role_dim=r, num_mlp_layers=1)
    r2_2 = build_role_embedding("concat", emb_dim=d, role_dim=r, num_mlp_layers=2)
    r3 = build_role_embedding("film", emb_dim=d, role_dim=r)

    assert isinstance(r0, NoRoleEmbedding)
    assert isinstance(r1, AdditiveRoleEmbedding)
    assert isinstance(r2_1, ConcatenatedRoleEmbedding)
    assert isinstance(r3, FiLMRoleEmbedding)

    def n_params(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    assert n_params(r0) == 0
    assert n_params(r1) == NUM_ROLES * r + r * d  # 12,640
    assert n_params(r1_mlp) == n_params(r1) + 2 * (d * d + d)  # 308,320
    assert n_params(r2_1) == NUM_ROLES * r + (d + r) * d + d  # 160,480
    assert n_params(r2_2) == n_params(r2_1) + d * d + d  # 308,320
    assert n_params(r3) == NUM_ROLES * r + r * (2 * d) + (2 * d)  # 25,696

    with pytest.raises(ValueError, match="role_embedding must be one of"):
        build_role_embedding("invalid", emb_dim=16)
    with pytest.raises(ValueError, match="num_mlp_layers must be 1 or 2"):
        ConcatenatedRoleEmbedding(emb_dim=16, num_mlp_layers=3)
