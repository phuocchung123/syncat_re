"""Role embedding and role-conditioned molecular feature modulation modules.

Implements four independently configurable role-conditioning mechanisms:
- ``none`` (R0): pass-through with strict padding mask.
- ``add`` (R1): additive learned role embedding projected into ``emb_dim``.
- ``concat`` (R2): concatenation ``[h_i || e_i]`` fused via a shared MLP.
- ``film`` (R3): feature-wise linear modulation ``(1 + gamma_i) * h_i + beta_i``
  initialized near the identity transformation.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from role_assignment import ChemicalRole, NUM_ROLES

ROLE_EMBEDDING_TYPES = ("none", "add", "concat", "film")


def _init_role_embedding_table(
    embedding: nn.Embedding,
    init_std: float = 0.02,
    zero_unknown: bool = True,
) -> None:
    """Initialize role vectors with small variance; keep PAD (and optionally UNKNOWN) at zero."""
    nn.init.normal_(embedding.weight, mean=0.0, std=init_std)
    with torch.no_grad():
        if embedding.padding_idx is not None:
            embedding.weight[embedding.padding_idx].zero_()
        unknown_idx = int(ChemicalRole.UNKNOWN)
        if zero_unknown and unknown_idx < embedding.num_embeddings:
            embedding.weight[unknown_idx].zero_()


class NoRoleEmbedding(nn.Module):
    """R0 control: passes molecular embeddings unchanged while enforcing the padding mask."""

    def __init__(self, emb_dim: int, num_roles: int = NUM_ROLES, role_dim: int = 32):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.num_roles = int(num_roles)
        self.role_dim = int(role_dim)
        self.config = {
            "kind": "none",
            "emb_dim": self.emb_dim,
            "num_roles": self.num_roles,
            "role_dim": self.role_dim,
        }

    def forward(
        self,
        molecular_embeddings: torch.Tensor,
        role_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        del role_ids
        mask_f = mask.unsqueeze(-1).to(molecular_embeddings.dtype)
        return molecular_embeddings * mask_f


class AdditiveRoleEmbedding(nn.Module):
    """R1: adds projected learned role embeddings to molecular embeddings.

    Optionally applies a shared nonlinear transform after addition so role
    information can interact with molecular features before pooling.
    """

    def __init__(
        self,
        emb_dim: int,
        num_roles: int = NUM_ROLES,
        role_dim: int = 32,
        dropout: float = 0.1,
        use_post_mlp: bool = False,
    ) -> None:
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.num_roles = int(num_roles)
        self.role_dim = int(role_dim)
        self.dropout_rate = float(dropout)
        self.use_post_mlp = bool(use_post_mlp)

        self.role_embedding = nn.Embedding(
            self.num_roles, self.role_dim, padding_idx=int(ChemicalRole.PAD)
        )
        _init_role_embedding_table(self.role_embedding, init_std=0.02, zero_unknown=True)
        self.role_projection = nn.Linear(self.role_dim, self.emb_dim, bias=False)
        if self.use_post_mlp:
            self.post_transform: Optional[nn.Module] = nn.Sequential(
                nn.Linear(self.emb_dim, self.emb_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout_rate),
                nn.Linear(self.emb_dim, self.emb_dim),
            )
        else:
            self.post_transform = None

        self.config = {
            "kind": "add",
            "emb_dim": self.emb_dim,
            "num_roles": self.num_roles,
            "role_dim": self.role_dim,
            "dropout": self.dropout_rate,
            "use_post_mlp": self.use_post_mlp,
        }

    def forward(
        self,
        molecular_embeddings: torch.Tensor,
        role_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        mask_f = mask.unsqueeze(-1).to(molecular_embeddings.dtype)
        safe_roles = torch.where(mask, role_ids, torch.zeros_like(role_ids))
        role_feats = self.role_embedding(safe_roles)
        z = (molecular_embeddings + self.role_projection(role_feats)) * mask_f
        if self.post_transform is not None:
            z = self.post_transform(z) * mask_f
        return z


class ConcatenatedRoleEmbedding(nn.Module):
    """R2: concatenates molecular and role embeddings through a shared MLP."""

    def __init__(
        self,
        emb_dim: int,
        num_roles: int = NUM_ROLES,
        role_dim: int = 32,
        dropout: float = 0.1,
        num_mlp_layers: int = 1,
    ) -> None:
        super().__init__()
        if num_mlp_layers not in (1, 2):
            raise ValueError(
                "num_mlp_layers must be 1 or 2, got %d" % int(num_mlp_layers)
            )
        self.emb_dim = int(emb_dim)
        self.num_roles = int(num_roles)
        self.role_dim = int(role_dim)
        self.dropout_rate = float(dropout)
        self.num_mlp_layers = int(num_mlp_layers)

        self.role_embedding = nn.Embedding(
            self.num_roles, self.role_dim, padding_idx=int(ChemicalRole.PAD)
        )
        _init_role_embedding_table(self.role_embedding, init_std=0.02, zero_unknown=True)

        layers = [
            nn.Linear(self.emb_dim + self.role_dim, self.emb_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
        ]
        if self.num_mlp_layers == 2:
            layers.append(nn.Linear(self.emb_dim, self.emb_dim))
        self.role_fusion = nn.Sequential(*layers)

        self.config = {
            "kind": "concat",
            "emb_dim": self.emb_dim,
            "num_roles": self.num_roles,
            "role_dim": self.role_dim,
            "dropout": self.dropout_rate,
            "num_mlp_layers": self.num_mlp_layers,
        }

    def forward(
        self,
        molecular_embeddings: torch.Tensor,
        role_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        mask_f = mask.unsqueeze(-1).to(molecular_embeddings.dtype)
        safe_roles = torch.where(mask, role_ids, torch.zeros_like(role_ids))
        h_masked = molecular_embeddings * mask_f
        role_feats = self.role_embedding(safe_roles) * mask_f
        fused = self.role_fusion(torch.cat((h_masked, role_feats), dim=-1))
        return fused * mask_f


class FiLMRoleEmbedding(nn.Module):
    """R3: Feature-wise Linear Modulation (FiLM) conditioned on chemical role.

    Applies ``z_i = (1 + gamma_i) * h_i + beta_i`` masked to zero on padding
    slots. Initialized close to identity (``beta = 0``, tiny ``gamma`` weights)
    so training starts near the unmodulated baseline while preserving nonzero
    step-0 gradients through ``role_embedding``.
    """

    def __init__(
        self,
        emb_dim: int,
        num_roles: int = NUM_ROLES,
        role_dim: int = 32,
        init_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.num_roles = int(num_roles)
        self.role_dim = int(role_dim)
        self.init_scale = float(init_scale)

        self.role_embedding = nn.Embedding(
            self.num_roles, self.role_dim, padding_idx=int(ChemicalRole.PAD)
        )
        _init_role_embedding_table(self.role_embedding, init_std=0.02, zero_unknown=True)
        self.role_film = nn.Linear(self.role_dim, 2 * self.emb_dim)
        nn.init.normal_(self.role_film.weight, mean=0.0, std=self.init_scale)
        nn.init.zeros_(self.role_film.bias)

        self.config = {
            "kind": "film",
            "emb_dim": self.emb_dim,
            "num_roles": self.num_roles,
            "role_dim": self.role_dim,
            "init_scale": self.init_scale,
        }

    def compute_modulation(
        self, role_ids: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return masked ``(gamma, beta)`` modulation tensors of shape ``[B, N, D]``."""
        safe_roles = torch.where(mask, role_ids, torch.zeros_like(role_ids))
        role_feats = self.role_embedding(safe_roles)
        gamma, beta = self.role_film(role_feats).chunk(2, dim=-1)
        mask_f = mask.unsqueeze(-1).to(gamma.dtype)
        return gamma * mask_f, beta * mask_f

    def forward(
        self,
        molecular_embeddings: torch.Tensor,
        role_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        mask_f = mask.unsqueeze(-1).to(molecular_embeddings.dtype)
        gamma, beta = self.compute_modulation(role_ids, mask)
        z = (1.0 + gamma) * (molecular_embeddings * mask_f) + beta
        return z * mask_f


def build_role_embedding(
    kind: str,
    emb_dim: int,
    num_roles: int = NUM_ROLES,
    role_dim: int = 32,
    dropout: float = 0.1,
    **kwargs,
) -> nn.Module:
    """Factory constructing one of ``ROLE_EMBEDDING_TYPES``."""
    mode = str(kind).strip().lower()
    if mode not in ROLE_EMBEDDING_TYPES:
        raise ValueError(
            "role_embedding must be one of %s, got %r"
            % (list(ROLE_EMBEDDING_TYPES), kind)
        )
    if mode == "none":
        return NoRoleEmbedding(emb_dim=emb_dim, num_roles=num_roles, role_dim=role_dim)
    if mode == "add":
        return AdditiveRoleEmbedding(
            emb_dim=emb_dim,
            num_roles=num_roles,
            role_dim=role_dim,
            dropout=dropout,
            use_post_mlp=bool(kwargs.get("use_post_mlp", False)),
        )
    if mode == "concat":
        return ConcatenatedRoleEmbedding(
            emb_dim=emb_dim,
            num_roles=num_roles,
            role_dim=role_dim,
            dropout=dropout,
            num_mlp_layers=int(kwargs.get("num_mlp_layers", 1)),
        )
    return FiLMRoleEmbedding(
        emb_dim=emb_dim,
        num_roles=num_roles,
        role_dim=role_dim,
        init_scale=float(kwargs.get("init_scale", 1e-3)),
    )
