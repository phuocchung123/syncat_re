"""Role-Aware Molecular Interaction Network for reaction-yield regression.

Reuses SynCat's existing molecular encoders (``DMPNN`` / ``GIN``) and composes
configurable role embeddings (``R0-R3``), pairwise/relational interactions
(``I0-I4``), pooling alternatives (``sum``, ``mean``, ``rn``, ``role_aware``),
and prediction heads (``H1 latent_mlp`` or ``H2 additive_scalar``).
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from dmpnn import DMPNN
from gin import GIN
from model import ENCODERS, REACTION_COMBINE_DIMS
from role_assignment import NUM_ROLES
from role_embeddings import ROLE_EMBEDDING_TYPES, build_role_embedding
from role_interactions import (
    BILINEAR_MODES,
    INTERACTION_TYPES,
    build_interaction_module,
)

POOLING_TYPES = ("sum", "mean", "rn", "role_aware")
PREDICTION_HEADS = ("latent_mlp", "additive_scalar")
TOKEN_MODES = ("ind", "comb")


@dataclass
class RoleAwareConfig:
    """Complete serializable configuration of ``RoleAwareYieldModel``."""

    node_in_feats: int = 155
    edge_in_feats: int = 9
    encoder: str = "dmpnn"
    depth: int = 2
    emb_dim: int = 384
    dropout: float = 0.1
    num_roles: int = NUM_ROLES
    role_embedding: str = "none"
    role_dim: int = 32
    role_add_post_mlp: bool = False
    role_concat_layers: int = 1
    interaction: str = "shared_rn"
    interaction_rank: int = 32
    interaction_layers: int = 1
    interaction_heads: int = 8
    bilinear_mode: str = "shared"
    role_pair_gating: bool = False
    role_mlp_abs_diff: bool = False
    interaction_dropout: float = 0.0
    pooling: str = "role_aware"
    prediction_head: str = "latent_mlp"
    reaction_combine: str = "concat"
    reactant_tokens: str = "ind"
    use_product_branch: bool = True
    ablate_role_pair_ids: Tuple[int, ...] = ()
    capacity_match_hidden: int = 0  # Optional extra main MLP width for control C1

    def validate(self) -> None:
        if self.encoder not in ENCODERS:
            raise ValueError("encoder must be in %s" % (ENCODERS,))
        if self.role_embedding not in ROLE_EMBEDDING_TYPES:
            raise ValueError("role_embedding must be in %s" % (ROLE_EMBEDDING_TYPES,))
        if self.interaction not in INTERACTION_TYPES:
            raise ValueError("interaction must be in %s" % (INTERACTION_TYPES,))
        if self.bilinear_mode not in BILINEAR_MODES:
            raise ValueError("bilinear_mode must be in %s" % (BILINEAR_MODES,))
        if self.pooling not in POOLING_TYPES:
            raise ValueError("pooling must be in %s" % (POOLING_TYPES,))
        if self.prediction_head not in PREDICTION_HEADS:
            raise ValueError("prediction_head must be in %s" % (PREDICTION_HEADS,))
        if self.reaction_combine not in REACTION_COMBINE_DIMS:
            raise ValueError(
                "reaction_combine must be in %s" % (sorted(REACTION_COMBINE_DIMS),)
            )
        if self.reactant_tokens not in TOKEN_MODES:
            raise ValueError("reactant_tokens must be in %s" % (TOKEN_MODES,))
        if self.reactant_tokens == "comb" and self.role_embedding != "none":
            raise ValueError(
                "reactant_tokens='comb' is only valid for role_embedding='none' (E0 BASE)"
            )
        if self.prediction_head == "additive_scalar" and self.interaction in (
            "role_attention",
            "heterogeneous",
        ):
            raise ValueError(
                "additive_scalar head requires pair_summary interaction "
                "(none, shared_rn, role_mlp, or bilinear)"
            )

    def to_dict(self) -> dict:
        data = asdict(self)
        data["ablate_role_pair_ids"] = list(self.ablate_role_pair_ids)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "RoleAwareConfig":
        payload = dict(data)
        if "ablate_role_pair_ids" in payload:
            payload["ablate_role_pair_ids"] = tuple(
                int(x) for x in payload["ablate_role_pair_ids"]
            )
        return cls(**payload)


class RoleAwareYieldModel(nn.Module):
    """Modular Role-Aware Molecular Interaction Network for yield prediction."""

    def __init__(self, config: RoleAwareConfig) -> None:
        super().__init__()
        if isinstance(config, dict):
            config = RoleAwareConfig.from_dict(config)
        config.validate()
        self.cfg = config
        self.config = config.to_dict()

        encoder_cls = GIN if config.encoder == "gine" else DMPNN
        self.gnn = encoder_cls(
            config.node_in_feats,
            config.edge_in_feats,
            config.depth,
            config.emb_dim,
            config.dropout,
        )

        self.role_emb = build_role_embedding(
            kind=config.role_embedding,
            emb_dim=config.emb_dim,
            num_roles=config.num_roles,
            role_dim=config.role_dim,
            dropout=config.dropout,
            use_post_mlp=config.role_add_post_mlp,
            num_mlp_layers=config.role_concat_layers,
        )

        self.interaction_module = build_interaction_module(
            kind=config.interaction,
            emb_dim=config.emb_dim,
            role_dim=config.role_dim,
            dropout=config.dropout,
            rank=config.interaction_rank,
            num_layers=config.interaction_layers,
            num_heads=config.interaction_heads,
            num_roles=config.num_roles,
            bilinear_mode=config.bilinear_mode,
            role_pair_gating=config.role_pair_gating,
            include_abs_diff=config.role_mlp_abs_diff,
            interaction_dropout=config.interaction_dropout,
            ablate_role_pair_ids=config.ablate_role_pair_ids,
            use_out_proj=(config.prediction_head == "latent_mlp"),
        )

        if config.prediction_head == "latent_mlp":
            main_hidden = (
                config.capacity_match_hidden
                if config.capacity_match_hidden > 0
                else config.emb_dim
            )
            self.main_mlp: Optional[nn.Module] = nn.Sequential(
                nn.Linear(config.emb_dim, main_hidden),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(main_hidden, config.emb_dim),
            )
            self.reactant_norm: Optional[nn.Module] = nn.LayerNorm(config.emb_dim)
            in_dim = REACTION_COMBINE_DIMS[config.reaction_combine] * config.emb_dim
            self.regressor: Optional[nn.Module] = nn.Sequential(
                nn.Linear(in_dim, config.emb_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.emb_dim, 1),
            )
            self.global_bias = None
            self.main_scalar_head = None
            self.pair_scalar_head = None
            self.product_scalar_head = None
        else:
            self.main_mlp = None
            self.reactant_norm = None
            self.regressor = None
            self.global_bias = nn.Parameter(torch.zeros(1))
            half = max(16, config.emb_dim // 2)
            self.main_scalar_head = nn.Sequential(
                nn.Linear(config.emb_dim, half),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(half, 1),
            )
            pair_vec_dim = (
                config.interaction_rank
                if config.interaction == "bilinear"
                else config.emb_dim
            )
            self.pair_scalar_head = nn.Linear(pair_vec_dim, 1, bias=False)
            self.product_scalar_head = nn.Sequential(
                nn.Linear(config.emb_dim, half),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(half, 1),
            )

    @classmethod
    def from_config(cls, config_dict: dict) -> "RoleAwareYieldModel":
        return cls(RoleAwareConfig.from_dict(config_dict))

    def verify_checkpoint_config(self, saved_config: dict) -> None:
        """Raise RuntimeError if checkpoint architecture disagrees with this model."""
        if saved_config is None:
            raise RuntimeError("Checkpoint is missing required 'model_config' metadata")
        mismatched = {
            k: (saved_config.get(k), v)
            for k, v in self.config.items()
            if k != "dropout" and saved_config.get(k) != v
        }
        if mismatched:
            raise RuntimeError(
                "Checkpoint model_config mismatch (checkpoint vs current): %s"
                % (mismatched,)
            )

    def encode_molecules(self, graphs) -> torch.Tensor:
        """Encode a list of per-slot PyG Batch objects into ``[B, S, D]``."""
        return torch.stack([self.gnn(g) for g in graphs], dim=1)

    def apply_role_embeddings(
        self,
        molecular_embeddings: torch.Tensor,
        role_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply configured role conditioning and strict padding mask."""
        return self.role_emb(molecular_embeddings, role_ids, mask)

    @staticmethod
    def _expand_comb_tokens(
        tokens: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Historical G16 pair-sum token expansion (used strictly for E0 BASE)."""
        num_slots = tokens.shape[1]
        tokens = tokens * mask.unsqueeze(-1).to(tokens.dtype)
        idx_i, idx_j = torch.triu_indices(
            num_slots, num_slots, offset=1, device=tokens.device
        )
        pair_tokens = tokens[:, idx_i] + tokens[:, idx_j]
        pair_mask = mask[:, idx_i] & mask[:, idx_j]
        exp_tokens = torch.cat((tokens, pair_tokens), dim=1)
        exp_mask = torch.cat((mask, pair_mask), dim=1)
        exp_roles = torch.zeros(
            exp_mask.shape, dtype=torch.long, device=tokens.device
        )
        return exp_tokens, exp_mask, exp_roles

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.unsqueeze(-1).to(x.dtype)
        denom = weights.sum(dim=1).clamp(min=1.0)
        return (x * weights).sum(dim=1) / denom

    @staticmethod
    def _masked_sum(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.unsqueeze(-1).to(x.dtype)
        return (x * weights).sum(dim=1)

    def compute_main_effects(
        self, features: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Pool main molecular embeddings into ``[B, D]``."""
        mask_f = mask.unsqueeze(-1).to(features.dtype)
        transformed = self.main_mlp(features * mask_f) * mask_f
        if self.cfg.pooling == "mean":
            return self._masked_mean(transformed, mask)
        return transformed.sum(dim=1)

    def compute_interactions(
        self,
        features: torch.Tensor,
        role_ids: torch.Tensor,
        mask: torch.Tensor,
        return_diagnostics: bool = False,
        return_pair_vectors: bool = False,
    ):
        """Dispatch to configured interaction module."""
        return self.interaction_module(
            features,
            role_ids,
            mask,
            return_diagnostics=return_diagnostics,
            return_pair_vectors=return_pair_vectors,
        )

    def _combine_sides(self, r: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        mode = self.cfg.reaction_combine
        if mode == "concat":
            return torch.cat((r, p), dim=1)
        if mode == "sum":
            return r + p
        if mode == "sub":
            return p - r
        if mode == "mul":
            return r * p
        if mode == "concat_sub":
            return torch.cat((r, p, p - r), dim=1)
        return torch.cat((r, p, torch.abs(p - r), r * p), dim=1)

    def aggregate_reaction(
        self,
        main: torch.Tensor,
        pairs: Optional[torch.Tensor],
        products: torch.Tensor,
        product_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Aggregate reactant main+pair summaries with product summary into reaction vector."""
        reactant_vec = (
            self.reactant_norm(main + pairs)
            if pairs is not None
            else self.reactant_norm(main)
        )
        if self.cfg.use_product_branch:
            product_vec = self._masked_mean(products, product_mask)
        else:
            product_vec = reactant_vec.new_zeros(reactant_vec.shape)
        return self._combine_sides(reactant_vec, product_vec)

    def _forward_additive_scalar(
        self,
        z: torch.Tensor,
        r_roles: torch.Tensor,
        r_mask: torch.Tensor,
        p_tokens: torch.Tensor,
        p_mask: torch.Tensor,
        return_diagnostics: bool,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
        """H2: explicit scalar decomposition ``b0 + prod + sum main_i + sum pair_ij``."""
        mask_f = r_mask.unsqueeze(-1).to(z.dtype)
        main_scalars = self.main_scalar_head(z * mask_f).squeeze(-1) * r_mask.to(
            z.dtype
        )
        _, pair_vecs, diag = self.compute_interactions(
            z,
            r_roles,
            r_mask,
            return_diagnostics=return_diagnostics,
            return_pair_vectors=True,
        )
        if pair_vecs.shape[1] > 0:
            pair_scalars = self.pair_scalar_head(pair_vecs).squeeze(-1)
            if diag is not None:
                pair_scalars = pair_scalars * diag["pair_mask"].to(z.dtype)
            pair_total = pair_scalars.sum(dim=1)
        else:
            pair_scalars = z.new_zeros((z.shape[0], 0))
            pair_total = z.new_zeros((z.shape[0],))

        if self.cfg.use_product_branch:
            prod_vec = self._masked_mean(p_tokens, p_mask)
            prod_scalar = self.product_scalar_head(prod_vec).squeeze(-1)
        else:
            prod_scalar = z.new_zeros((z.shape[0],))

        pred = self.global_bias + prod_scalar + main_scalars.sum(dim=1) + pair_total
        if not return_diagnostics:
            return pred, None
        diag = dict(diag or {})
        diag["global_bias"] = self.global_bias.detach().expand(z.shape[0])
        diag["product_contribution"] = prod_scalar.detach()
        diag["main_contributions"] = main_scalars.detach()
        diag["pair_contributions"] = pair_scalars.detach()
        diag["role_ids"] = r_roles.detach()
        diag["molecule_mask"] = r_mask.detach()
        return pred, diag

    def forward(self, batch: Dict[str, Any], return_diagnostics: bool = False):
        """Run forward pass on a reaction batch dictionary.

        Expected keys in ``batch``:
        - ``rmols``: list of ``N`` PyG Batch objects.
        - ``pmols``: list of ``P`` PyG Batch objects.
        - ``r_mask``: bool tensor ``[B, N]``.
        - ``p_mask``: bool tensor ``[B, P]``.
        - ``r_role_ids``: long tensor ``[B, N]`` (0 for padded slots).
        """
        r_tokens = self.encode_molecules(batch["rmols"])
        p_tokens = self.encode_molecules(batch["pmols"])
        r_mask = batch["r_mask"].to(device=r_tokens.device, dtype=torch.bool)
        p_mask = batch["p_mask"].to(device=p_tokens.device, dtype=torch.bool)
        r_roles = batch["r_role_ids"].to(device=r_tokens.device, dtype=torch.long)

        if self.cfg.reactant_tokens == "comb":
            r_tokens, r_mask, r_roles = self._expand_comb_tokens(r_tokens, r_mask)

        z = self.apply_role_embeddings(r_tokens, r_roles, r_mask)

        if self.cfg.prediction_head == "additive_scalar":
            pred, diag = self._forward_additive_scalar(
                z, r_roles, r_mask, p_tokens, p_mask, return_diagnostics
            )
            return (pred, diag) if return_diagnostics else pred

        diag = None
        if self.interaction_module.output_mode == "token_update":
            if return_diagnostics:
                z_inter, diag = self.compute_interactions(
                    z, r_roles, r_mask, return_diagnostics=True
                )
            else:
                z_inter = self.compute_interactions(
                    z, r_roles, r_mask, return_diagnostics=False
                )
            main_vec = self.compute_main_effects(z_inter, r_mask)
            pair_vec = None
        else:
            main_vec = self.compute_main_effects(z, r_mask)
            if return_diagnostics:
                pair_vec, diag = self.compute_interactions(
                    z, r_roles, r_mask, return_diagnostics=True
                )
            else:
                pair_vec = self.compute_interactions(
                    z, r_roles, r_mask, return_diagnostics=False
                )

        reaction_vec = self.aggregate_reaction(main_vec, pair_vec, p_tokens, p_mask)
        pred = self.regressor(reaction_vec).squeeze(-1)

        if not return_diagnostics:
            return pred
        diag = dict(diag or {})
        diag["role_ids"] = r_roles.detach()
        diag["molecule_mask"] = r_mask.detach()
        diag["reaction_vector"] = reaction_vec.detach()
        return pred, diag
