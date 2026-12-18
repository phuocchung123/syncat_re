"""Role-aware molecular interaction modules for reaction-yield regression.

Implements modular pairwise and relational interaction mechanisms over
individual molecular embeddings:
- ``none`` (C4): zero pairwise interaction (main effects only).
- ``shared_rn`` (I0): existing shared relation-network pair MLP control.
- ``role_mlp`` (I1): role-conditioned pairwise MLP with canonical symmetric
  unordered role-pair embeddings.
- ``bilinear`` (I2): low-rank bilinear interactions (``shared`` base + role
  modulation or ``residual`` per-role projection) with optional role-pair
  gating and exact sum-before-projection aggregation.
- ``role_attention`` (I3): multi-head self-attention with learned role-pair
  attention biases and strict query/key padding masks.
- ``heterogeneous`` (I4): relational message passing over the complete valid
  molecular interaction graph.
"""

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from role_assignment import (
    NUM_ROLES,
    NUM_UNORDERED_ROLE_PAIRS,
    compute_role_pair_ids,
)

INTERACTION_TYPES = (
    "none",
    "shared_rn",
    "role_mlp",
    "bilinear",
    "role_attention",
    "heterogeneous",
)
BILINEAR_MODES = ("shared", "residual")


def build_valid_pairs(
    mask: torch.Tensor,
    role_ids: torch.Tensor,
    ablate_role_pair_ids: Sequence[int] = (),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Enumerate unique unordered pairs ``i < j`` with strict padding masking.

    Returns ``(idx_i, idx_j, pair_mask, pair_role_ids)`` where ``idx_i`` and
    ``idx_j`` have shape ``[P]``, and ``pair_mask`` / ``pair_role_ids`` have
    shape ``[B, P]``. Any pair touching a padded slot or listed in
    ``ablate_role_pair_ids`` is masked to ``False`` (and its pair role ID set
    to ``0``).
    """
    batch_size, num_slots = mask.shape
    device = mask.device
    if num_slots < 2:
        empty_idx = torch.empty(0, dtype=torch.long, device=device)
        empty_mask = torch.zeros((batch_size, 0), dtype=torch.bool, device=device)
        empty_roles = torch.zeros((batch_size, 0), dtype=torch.long, device=device)
        return empty_idx, empty_idx, empty_mask, empty_roles

    idx_i, idx_j = torch.triu_indices(num_slots, num_slots, offset=1, device=device)
    pair_mask = mask[:, idx_i] & mask[:, idx_j]
    safe_roles = torch.where(mask, role_ids, torch.zeros_like(role_ids))
    pair_role_ids = compute_role_pair_ids(safe_roles[:, idx_i], safe_roles[:, idx_j])

    if ablate_role_pair_ids:
        ablate_tensor = torch.tensor(
            [int(pid) for pid in ablate_role_pair_ids],
            dtype=torch.long,
            device=device,
        )
        blocked = torch.isin(pair_role_ids, ablate_tensor)
        pair_mask = pair_mask & (~blocked)

    pair_role_ids = torch.where(
        pair_mask, pair_role_ids, torch.zeros_like(pair_role_ids)
    )
    return idx_i, idx_j, pair_mask, pair_role_ids


def _empty_diagnostics(
    batch_size: int, device: torch.device, dtype: torch.dtype
) -> Dict[str, torch.Tensor]:
    """Standardized empty diagnostics dict when no valid pairs exist."""
    return {
        "pair_indices": (
            torch.empty(0, dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.long, device=device),
        ),
        "pair_mask": torch.zeros((batch_size, 0), dtype=torch.bool, device=device),
        "pair_role_ids": torch.zeros((batch_size, 0), dtype=torch.long, device=device),
        "pair_norms": torch.zeros((batch_size, 0), dtype=dtype, device=device),
    }


class NoPairInteraction(nn.Module):
    """Control C4: removes all pairwise interactions while returning zero tensors."""

    output_mode = "pair_summary"

    def __init__(self, emb_dim: int, **kwargs) -> None:
        del kwargs
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.config = {"kind": "none", "emb_dim": self.emb_dim}

    def forward(
        self,
        features: torch.Tensor,
        role_ids: torch.Tensor,
        mask: torch.Tensor,
        return_diagnostics: bool = False,
        return_pair_vectors: bool = False,
    ):
        del role_ids, mask
        batch_size = features.shape[0]
        zero_summary = features.new_zeros((batch_size, self.emb_dim))
        diag = (
            _empty_diagnostics(batch_size, features.device, features.dtype)
            if return_diagnostics
            else None
        )
        if return_pair_vectors:
            empty_vec = features.new_zeros((batch_size, 0, self.emb_dim))
            return zero_summary, empty_vec, diag
        if return_diagnostics:
            return zero_summary, diag
        return zero_summary


class SharedPairInteraction(nn.Module):
    """I0 control: shared symmetric relation-network pair MLP ``g([z_i+z_j, z_i*z_j])``."""

    output_mode = "pair_summary"

    def __init__(
        self,
        emb_dim: int,
        dropout: float = 0.1,
        ablate_role_pair_ids: Sequence[int] = (),
        **kwargs,
    ) -> None:
        del kwargs
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.dropout_rate = float(dropout)
        self.ablate_role_pair_ids = tuple(int(p) for p in ablate_role_pair_ids)
        self.pair_mlp = nn.Sequential(
            nn.Linear(2 * self.emb_dim, self.emb_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.emb_dim, self.emb_dim),
        )
        self.config = {
            "kind": "shared_rn",
            "emb_dim": self.emb_dim,
            "dropout": self.dropout_rate,
            "ablate_role_pair_ids": list(self.ablate_role_pair_ids),
        }

    def forward(
        self,
        features: torch.Tensor,
        role_ids: torch.Tensor,
        mask: torch.Tensor,
        return_diagnostics: bool = False,
        return_pair_vectors: bool = False,
    ):
        batch_size = features.shape[0]
        idx_i, idx_j, pair_mask, pair_role_ids = build_valid_pairs(
            mask, role_ids, ablate_role_pair_ids=self.ablate_role_pair_ids
        )
        if idx_i.numel() == 0:
            zero_summary = features.new_zeros((batch_size, self.emb_dim))
            diag = (
                _empty_diagnostics(batch_size, features.device, features.dtype)
                if return_diagnostics
                else None
            )
            if return_pair_vectors:
                return (
                    zero_summary,
                    features.new_zeros((batch_size, 0, self.emb_dim)),
                    diag,
                )
            return (zero_summary, diag) if return_diagnostics else zero_summary

        z = features * mask.unsqueeze(-1).to(features.dtype)
        z_i = z[:, idx_i]
        z_j = z[:, idx_j]
        pair_desc = torch.cat((z_i + z_j, z_i * z_j), dim=-1)
        pair_mask_f = pair_mask.unsqueeze(-1).to(features.dtype)
        pair_out = self.pair_mlp(pair_desc) * pair_mask_f
        pair_sum = pair_out.sum(dim=1)

        diag = None
        if return_diagnostics:
            diag = {
                "pair_indices": (idx_i, idx_j),
                "pair_mask": pair_mask,
                "pair_role_ids": pair_role_ids,
                "pair_norms": pair_out.detach().norm(dim=-1) * pair_mask.to(z.dtype),
            }
        if return_pair_vectors:
            return pair_sum, pair_out, diag
        if return_diagnostics:
            return pair_sum, diag
        return pair_sum


class RoleConditionedPairMLP(nn.Module):
    """I1: role-conditioned pairwise MLP over unordered unique pairs ``i < j``.

    Default ``include_abs_diff=False`` (I1b) uses ``[z_i+z_j, z_i*z_j, e_ij]``
    to avoid parameter bloat and non-smooth subgradients on identical repeated
    fragments. When ``include_abs_diff=True`` (I1a), appends smoothed
    ``sqrt((z_i - z_j)^2 + 1e-8)``.
    """

    output_mode = "pair_summary"

    def __init__(
        self,
        emb_dim: int,
        role_dim: int = 32,
        dropout: float = 0.1,
        num_role_pairs: int = NUM_UNORDERED_ROLE_PAIRS,
        include_abs_diff: bool = False,
        ablate_role_pair_ids: Sequence[int] = (),
        **kwargs,
    ) -> None:
        del kwargs
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.role_dim = int(role_dim)
        self.dropout_rate = float(dropout)
        self.num_role_pairs = int(num_role_pairs)
        self.include_abs_diff = bool(include_abs_diff)
        self.ablate_role_pair_ids = tuple(int(p) for p in ablate_role_pair_ids)

        self.role_pair_embedding = nn.Embedding(
            self.num_role_pairs, self.role_dim, padding_idx=0
        )
        nn.init.normal_(self.role_pair_embedding.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.role_pair_embedding.weight[0].zero_()

        in_dim = (3 if self.include_abs_diff else 2) * self.emb_dim + self.role_dim
        self.pair_mlp = nn.Sequential(
            nn.Linear(in_dim, self.emb_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.emb_dim, self.emb_dim),
        )
        self.config = {
            "kind": "role_mlp",
            "emb_dim": self.emb_dim,
            "role_dim": self.role_dim,
            "dropout": self.dropout_rate,
            "num_role_pairs": self.num_role_pairs,
            "include_abs_diff": self.include_abs_diff,
            "ablate_role_pair_ids": list(self.ablate_role_pair_ids),
        }

    def forward(
        self,
        features: torch.Tensor,
        role_ids: torch.Tensor,
        mask: torch.Tensor,
        return_diagnostics: bool = False,
        return_pair_vectors: bool = False,
    ):
        batch_size = features.shape[0]
        idx_i, idx_j, pair_mask, pair_role_ids = build_valid_pairs(
            mask, role_ids, ablate_role_pair_ids=self.ablate_role_pair_ids
        )
        if idx_i.numel() == 0:
            zero_summary = features.new_zeros((batch_size, self.emb_dim))
            diag = (
                _empty_diagnostics(batch_size, features.device, features.dtype)
                if return_diagnostics
                else None
            )
            if return_pair_vectors:
                return (
                    zero_summary,
                    features.new_zeros((batch_size, 0, self.emb_dim)),
                    diag,
                )
            return (zero_summary, diag) if return_diagnostics else zero_summary

        z = features * mask.unsqueeze(-1).to(features.dtype)
        z_i = z[:, idx_i]
        z_j = z[:, idx_j]
        pair_emb = self.role_pair_embedding(pair_role_ids)
        parts = [z_i + z_j, z_i * z_j]
        if self.include_abs_diff:
            # Smooth L1 difference avoids undefined gradient at z_i == z_j.
            parts.append(torch.sqrt((z_i - z_j).square() + 1e-8))
        parts.append(pair_emb)
        pair_desc = torch.cat(parts, dim=-1)

        pair_mask_f = pair_mask.unsqueeze(-1).to(features.dtype)
        pair_out = self.pair_mlp(pair_desc) * pair_mask_f
        pair_sum = pair_out.sum(dim=1)

        diag = None
        if return_diagnostics:
            diag = {
                "pair_indices": (idx_i, idx_j),
                "pair_mask": pair_mask,
                "pair_role_ids": pair_role_ids,
                "pair_norms": pair_out.detach().norm(dim=-1) * pair_mask.to(z.dtype),
            }
        if return_pair_vectors:
            return pair_sum, pair_out, diag
        if return_diagnostics:
            return pair_sum, diag
        return pair_sum


class LowRankBilinearInteraction(nn.Module):
    """I2: low-rank role-aware bilinear interactions with optional role-pair gating.

    Two parameterizations share a common chemistry basis so rare or ``UNKNOWN``
    roles degrade gracefully instead of producing untrained random projections:
    - ``shared``: ``u_i = (1 + alpha_{r_i}) * (U_shared z_i) + delta_{r_i}``
    - ``residual``: ``u_i = (U_shared + Delta_U_{r_i}) z_i`` with ``Delta_U``
      initialized near zero.

    Uses exact sum-before-projection (``W_out(sum_{i<j} q_ij)``), reducing
    pair-activation memory from ``O(B * P * D)`` to ``O(B * P * r)``.
    """

    output_mode = "pair_summary"

    def __init__(
        self,
        emb_dim: int,
        rank: int = 32,
        num_roles: int = NUM_ROLES,
        role_dim: int = 32,
        num_role_pairs: int = NUM_UNORDERED_ROLE_PAIRS,
        bilinear_mode: str = "shared",
        role_pair_gating: bool = False,
        interaction_dropout: float = 0.0,
        ablate_role_pair_ids: Sequence[int] = (),
        use_out_proj: bool = True,
        **kwargs,
    ) -> None:
        del kwargs
        super().__init__()
        if rank < 1:
            raise ValueError("interaction_rank must be >= 1, got %d" % int(rank))
        mode = str(bilinear_mode).strip().lower()
        if mode not in BILINEAR_MODES:
            raise ValueError(
                "bilinear_mode must be one of %s, got %r"
                % (list(BILINEAR_MODES), bilinear_mode)
            )

        self.emb_dim = int(emb_dim)
        self.rank = int(rank)
        self.num_roles = int(num_roles)
        self.role_dim = int(role_dim)
        self.num_role_pairs = int(num_role_pairs)
        self.bilinear_mode = mode
        self.role_pair_gating = bool(role_pair_gating)
        self.interaction_dropout_rate = float(interaction_dropout)
        self.ablate_role_pair_ids = tuple(int(p) for p in ablate_role_pair_ids)

        self.shared_proj = nn.Linear(self.emb_dim, self.rank, bias=False)
        if self.bilinear_mode == "shared":
            self.role_scale = nn.Embedding(self.num_roles, self.rank, padding_idx=0)
            self.role_shift = nn.Embedding(self.num_roles, self.rank, padding_idx=0)
            nn.init.normal_(self.role_scale.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.role_shift.weight)
            with torch.no_grad():
                self.role_scale.weight[0].zero_()
                if self.num_roles > 10:
                    self.role_scale.weight[10].zero_()
            self.role_delta_proj = None
        else:
            # Residual per-role low-rank projection [num_roles, emb_dim, rank]
            self.role_delta_proj = nn.Parameter(
                torch.empty(self.num_roles, self.emb_dim, self.rank)
            )
            nn.init.normal_(self.role_delta_proj, mean=0.0, std=1e-3)
            with torch.no_grad():
                self.role_delta_proj[0].zero_()
                if self.num_roles > 10:
                    self.role_delta_proj[10].zero_()
            self.role_scale = None
            self.role_shift = None

        if self.role_pair_gating:
            self.role_pair_embedding = nn.Embedding(
                self.num_role_pairs, self.role_dim, padding_idx=0
            )
            nn.init.normal_(self.role_pair_embedding.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.role_pair_embedding.weight[0].zero_()
            self.gate_proj = nn.Linear(self.role_dim, self.rank)
            nn.init.normal_(self.gate_proj.weight, mean=0.0, std=1e-2)
            nn.init.zeros_(self.gate_proj.bias)
        else:
            self.role_pair_embedding = None
            self.gate_proj = None

        self.pair_dropout = nn.Dropout(self.interaction_dropout_rate)
        self.use_out_proj = bool(use_out_proj)
        self.out_proj = (
            nn.Linear(self.rank, self.emb_dim) if self.use_out_proj else None
        )

        self.config = {
            "kind": "bilinear",
            "emb_dim": self.emb_dim,
            "rank": self.rank,
            "num_roles": self.num_roles,
            "role_dim": self.role_dim,
            "num_role_pairs": self.num_role_pairs,
            "bilinear_mode": self.bilinear_mode,
            "role_pair_gating": self.role_pair_gating,
            "interaction_dropout": self.interaction_dropout_rate,
            "ablate_role_pair_ids": list(self.ablate_role_pair_ids),
            "use_out_proj": self.use_out_proj,
        }

    def project_molecules(
        self, z: torch.Tensor, safe_roles: torch.Tensor, mask_f: torch.Tensor
    ) -> torch.Tensor:
        """Project masked molecular features ``[B, N, D]`` to ``[B, N, r]``."""
        u_base = self.shared_proj(z)
        if self.bilinear_mode == "shared":
            scale = 1.0 + self.role_scale(safe_roles)
            shift = self.role_shift(safe_roles)
            u = scale * u_base + shift
        else:
            # Zero out PAD slice of residual matrix before indexing
            delta_w = self.role_delta_proj.clone()
            delta_w[0] = 0.0
            role_w = delta_w[safe_roles]  # [B, N, D, r]
            u_delta = torch.einsum("bnd,bndr->bnr", z, role_w)
            u = u_base + u_delta
        return u * mask_f

    def forward(
        self,
        features: torch.Tensor,
        role_ids: torch.Tensor,
        mask: torch.Tensor,
        return_diagnostics: bool = False,
        return_pair_vectors: bool = False,
    ):
        batch_size = features.shape[0]
        idx_i, idx_j, pair_mask, pair_role_ids = build_valid_pairs(
            mask, role_ids, ablate_role_pair_ids=self.ablate_role_pair_ids
        )
        if idx_i.numel() == 0:
            zero_summary = features.new_zeros((batch_size, self.emb_dim))
            diag = (
                _empty_diagnostics(batch_size, features.device, features.dtype)
                if return_diagnostics
                else None
            )
            if return_pair_vectors:
                return (
                    zero_summary,
                    features.new_zeros((batch_size, 0, self.rank)),
                    diag,
                )
            return (zero_summary, diag) if return_diagnostics else zero_summary

        mask_f = mask.unsqueeze(-1).to(features.dtype)
        z = features * mask_f
        safe_roles = torch.where(mask, role_ids, torch.zeros_like(role_ids))
        u = self.project_molecules(z, safe_roles, mask_f)

        pair_prod = u[:, idx_i] * u[:, idx_j]  # [B, P, r]
        pair_mask_f = pair_mask.unsqueeze(-1).to(features.dtype)
        gate_values = None
        if self.role_pair_gating:
            e_ij = self.role_pair_embedding(pair_role_ids)
            gate_values = torch.sigmoid(self.gate_proj(e_ij)) * pair_mask_f
            pair_terms = gate_values * pair_prod
        else:
            pair_terms = pair_prod * pair_mask_f

        # Exact sum-before-projection in R^r -> R^D (only when valid pairs exist)
        pair_terms_drop = self.pair_dropout(pair_terms) * pair_mask_f
        pooled_r = pair_terms_drop.sum(dim=1)  # [B, r]
        has_any_pair = pair_mask.any(dim=1, keepdim=True).to(features.dtype)
        pair_sum = (
            self.out_proj(pooled_r) * has_any_pair
            if self.out_proj is not None
            else features.new_zeros((batch_size, self.emb_dim))
        )

        diag = None
        if return_diagnostics:
            diag = {
                "pair_indices": (idx_i, idx_j),
                "pair_mask": pair_mask,
                "pair_role_ids": pair_role_ids,
                "pair_norms": pair_terms.detach().norm(dim=-1) * pair_mask.to(z.dtype),
            }
            if gate_values is not None:
                diag["pair_gates"] = (
                    gate_values.detach().mean(dim=-1) * pair_mask.to(z.dtype)
                )

        if return_pair_vectors:
            return pair_sum, pair_terms, diag
        if return_diagnostics:
            return pair_sum, diag
        return pair_sum


class _RoleBiasedAttentionBlock(nn.Module):
    """Single pre-LN residual multi-head attention layer with role-pair bias."""

    def __init__(
        self,
        emb_dim: int,
        num_heads: int,
        num_roles: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if num_heads < 1 or emb_dim % num_heads != 0:
            raise ValueError(
                "num_heads (%d) must divide emb_dim (%d)" % (num_heads, emb_dim)
            )
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.num_roles = num_roles

        self.norm = nn.LayerNorm(emb_dim)
        self.q_proj = nn.Linear(emb_dim, emb_dim)
        self.k_proj = nn.Linear(emb_dim, emb_dim)
        self.v_proj = nn.Linear(emb_dim, emb_dim)
        self.o_proj = nn.Linear(emb_dim, emb_dim)
        self.role_bias = nn.Embedding(num_roles * num_roles, num_heads)
        nn.init.zeros_(self.role_bias.weight)
        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        safe_roles: torch.Tensor,
        mask: torch.Tensor,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size, length, _ = x.shape
        mask_f = mask.unsqueeze(-1).to(x.dtype)
        h = self.norm(x * mask_f)

        def split_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(batch_size, length, self.num_heads, self.head_dim).transpose(
                1, 2
            )

        q = split_heads(self.q_proj(h)) * self.scale
        k = split_heads(self.k_proj(h))
        v = split_heads(self.v_proj(h))
        scores = torch.matmul(q, k.transpose(-2, -1))  # [B, H, N, N]

        pair_ord = safe_roles.unsqueeze(2) * self.num_roles + safe_roles.unsqueeze(1)
        bias = self.role_bias(pair_ord).permute(0, 3, 1, 2)  # [B, H, N, N]
        scores = scores + bias

        key_mask = mask[:, None, None, :]
        scores = scores.masked_fill(~key_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        # Zero both padded queries and padded keys strictly
        valid_2d = mask[:, None, :, None] & mask[:, None, None, :]
        weights = weights * valid_2d.to(weights.dtype)

        ctx = torch.matmul(weights, v)
        ctx = ctx.transpose(1, 2).reshape(batch_size, length, self.emb_dim)
        updated = (x + self.out_dropout(self.o_proj(ctx))) * mask_f
        avg_weights = weights.detach().mean(dim=1) if return_weights else None
        return updated, avg_weights


class RoleBiasedAttentionInteraction(nn.Module):
    """I3 (Stage C optional): stacked role-biased multi-head self-attention."""

    output_mode = "token_update"

    def __init__(
        self,
        emb_dim: int,
        num_layers: int = 1,
        num_heads: int = 8,
        num_roles: int = NUM_ROLES,
        dropout: float = 0.1,
        **kwargs,
    ) -> None:
        del kwargs
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1, got %d" % int(num_layers))
        self.emb_dim = int(emb_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.num_roles = int(num_roles)
        self.dropout_rate = float(dropout)
        self.layers = nn.ModuleList(
            [
                _RoleBiasedAttentionBlock(
                    self.emb_dim, self.num_heads, self.num_roles, self.dropout_rate
                )
                for _ in range(self.num_layers)
            ]
        )
        self.config = {
            "kind": "role_attention",
            "emb_dim": self.emb_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "num_roles": self.num_roles,
            "dropout": self.dropout_rate,
        }

    def forward(
        self,
        features: torch.Tensor,
        role_ids: torch.Tensor,
        mask: torch.Tensor,
        return_diagnostics: bool = False,
        return_pair_vectors: bool = False,
    ):
        del return_pair_vectors
        safe_roles = torch.where(mask, role_ids, torch.zeros_like(role_ids))
        x = features * mask.unsqueeze(-1).to(features.dtype)
        last_weights = None
        for idx, layer in enumerate(self.layers):
            want_w = return_diagnostics and (idx == self.num_layers - 1)
            x, last_weights = layer(x, safe_roles, mask, return_weights=want_w)

        if not return_diagnostics:
            return x
        idx_i, idx_j, pair_mask, pair_role_ids = build_valid_pairs(mask, role_ids)
        diag = {
            "pair_indices": (idx_i, idx_j),
            "pair_mask": pair_mask,
            "pair_role_ids": pair_role_ids,
            "attention_weights": last_weights,
            "pair_norms": (
                0.5 * (last_weights[:, idx_i, idx_j] + last_weights[:, idx_j, idx_i])
                * pair_mask.to(x.dtype)
                if idx_i.numel() > 0
                else x.new_zeros((x.shape[0], 0))
            ),
        }
        return x, diag


class _HeterogeneousLayer(nn.Module):
    """Single relational message-passing layer over the molecular interaction graph."""

    def __init__(
        self,
        emb_dim: int,
        role_dim: int,
        num_roles: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_roles = num_roles
        self.edge_embedding = nn.Embedding(num_roles * num_roles, role_dim)
        nn.init.normal_(self.edge_embedding.weight, mean=0.0, std=0.02)
        self.message_mlp = nn.Sequential(
            nn.Linear(2 * emb_dim + role_dim, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * emb_dim, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
        )
        self.norm = nn.LayerNorm(emb_dim)

    def forward(
        self,
        h: torch.Tensor,
        safe_roles: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_slots, emb_dim = h.shape
        mask_f = mask.unsqueeze(-1).to(h.dtype)
        h = h * mask_f
        if num_slots < 2:
            return h, h.new_zeros((batch_size, num_slots, num_slots))

        h_i = h.unsqueeze(2).expand(batch_size, num_slots, num_slots, emb_dim)
        h_j = h.unsqueeze(1).expand(batch_size, num_slots, num_slots, emb_dim)
        edge_type = safe_roles.unsqueeze(2) * self.num_roles + safe_roles.unsqueeze(1)
        e_ij = self.edge_embedding(edge_type)

        not_self = ~torch.eye(num_slots, dtype=torch.bool, device=h.device).unsqueeze(0)
        edge_mask = mask.unsqueeze(2) & mask.unsqueeze(1) & not_self
        edge_mask_f = edge_mask.unsqueeze(-1).to(h.dtype)

        messages = self.message_mlp(torch.cat((h_i, h_j, e_ij), dim=-1)) * edge_mask_f
        agg = messages.sum(dim=2)
        updated = self.norm((h + self.update_mlp(torch.cat((h, agg), dim=-1))) * mask_f)
        return updated * mask_f, messages.detach().norm(dim=-1) * edge_mask.to(h.dtype)


class HeterogeneousInteraction(nn.Module):
    """I4 (Stage C optional): relational message passing over molecule graphs."""

    output_mode = "token_update"

    def __init__(
        self,
        emb_dim: int,
        role_dim: int = 32,
        num_layers: int = 1,
        num_roles: int = NUM_ROLES,
        dropout: float = 0.1,
        **kwargs,
    ) -> None:
        del kwargs
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1, got %d" % int(num_layers))
        self.emb_dim = int(emb_dim)
        self.role_dim = int(role_dim)
        self.num_layers = int(num_layers)
        self.num_roles = int(num_roles)
        self.dropout_rate = float(dropout)
        self.layers = nn.ModuleList(
            [
                _HeterogeneousLayer(
                    self.emb_dim, self.role_dim, self.num_roles, self.dropout_rate
                )
                for _ in range(self.num_layers)
            ]
        )
        self.config = {
            "kind": "heterogeneous",
            "emb_dim": self.emb_dim,
            "role_dim": self.role_dim,
            "num_layers": self.num_layers,
            "num_roles": self.num_roles,
            "dropout": self.dropout_rate,
        }

    def forward(
        self,
        features: torch.Tensor,
        role_ids: torch.Tensor,
        mask: torch.Tensor,
        return_diagnostics: bool = False,
        return_pair_vectors: bool = False,
    ):
        del return_pair_vectors
        safe_roles = torch.where(mask, role_ids, torch.zeros_like(role_ids))
        x = features * mask.unsqueeze(-1).to(features.dtype)
        last_msg_norms = None
        for layer in self.layers:
            x, last_msg_norms = layer(x, safe_roles, mask)

        if not return_diagnostics:
            return x
        idx_i, idx_j, pair_mask, pair_role_ids = build_valid_pairs(mask, role_ids)
        diag = {
            "pair_indices": (idx_i, idx_j),
            "pair_mask": pair_mask,
            "pair_role_ids": pair_role_ids,
            "pair_norms": (
                0.5 * (last_msg_norms[:, idx_i, idx_j] + last_msg_norms[:, idx_j, idx_i])
                * pair_mask.to(x.dtype)
                if idx_i.numel() > 0
                else x.new_zeros((x.shape[0], 0))
            ),
        }
        return x, diag


def build_interaction_module(
    kind: str,
    emb_dim: int,
    role_dim: int = 32,
    dropout: float = 0.1,
    rank: int = 32,
    num_layers: int = 1,
    num_heads: int = 8,
    num_roles: int = NUM_ROLES,
    bilinear_mode: str = "shared",
    role_pair_gating: bool = False,
    include_abs_diff: bool = False,
    interaction_dropout: float = 0.0,
    ablate_role_pair_ids: Sequence[int] = (),
    use_out_proj: bool = True,
) -> nn.Module:
    """Factory constructing one of ``INTERACTION_TYPES``."""
    mode = str(kind).strip().lower()
    if mode not in INTERACTION_TYPES:
        raise ValueError(
            "interaction must be one of %s, got %r" % (list(INTERACTION_TYPES), kind)
        )
    if mode == "none":
        return NoPairInteraction(emb_dim=emb_dim)
    if mode == "shared_rn":
        return SharedPairInteraction(
            emb_dim=emb_dim,
            dropout=dropout,
            ablate_role_pair_ids=ablate_role_pair_ids,
        )
    if mode == "role_mlp":
        return RoleConditionedPairMLP(
            emb_dim=emb_dim,
            role_dim=role_dim,
            dropout=dropout,
            include_abs_diff=include_abs_diff,
            ablate_role_pair_ids=ablate_role_pair_ids,
        )
    if mode == "bilinear":
        return LowRankBilinearInteraction(
            emb_dim=emb_dim,
            rank=rank,
            num_roles=num_roles,
            role_dim=role_dim,
            bilinear_mode=bilinear_mode,
            role_pair_gating=role_pair_gating,
            interaction_dropout=interaction_dropout,
            ablate_role_pair_ids=ablate_role_pair_ids,
            use_out_proj=use_out_proj,
        )
    if mode == "role_attention":
        return RoleBiasedAttentionInteraction(
            emb_dim=emb_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            num_roles=num_roles,
            dropout=dropout,
        )
    return HeterogeneousInteraction(
        emb_dim=emb_dim,
        role_dim=role_dim,
        num_layers=num_layers,
        num_roles=num_roles,
        dropout=dropout,
    )
