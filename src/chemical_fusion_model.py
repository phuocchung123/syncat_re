"""G16 reaction-yield model with optional molecule-level chemical feature fusion.

Reuses SynCat's existing ``DMPNN`` / ``GIN`` encoders and ``RelationPooling``
from ``src/model.py`` directly, preserving G16's attribute names (``gnn``,
``reactant_pool``, ``regressor``), hidden width (384), depth (2), pair-sum
token expansion, relation network pooling, masked-mean product pooling,
concatenated reaction representation, and 2-layer MLP regression head.

When all chemical branches are disabled (``M0``), ``self.fusion`` is ``None``
and the model is architecturally and numerically equivalent to ``src/model.py``
G16 while eliminating per-forward ``.tolist()`` GPU-to-CPU synchronization.
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from chemical_features import (
    ChemicalFeatureConfig,
    DEFAULT_MORGAN_CHIRALITY,
    DEFAULT_MORGAN_DIM,
    DEFAULT_MORGAN_RADIUS,
    ELECTRONIC_RAW_DIM,
    PHYSCHEM_RAW_DIM,
)
from chemical_fusion import ChemicalResidualFusion
from dmpnn import DMPNN
from gin import GIN
from model import ENCODERS, REACTION_COMBINE_DIMS, RelationPooling

EXPERIMENT_CONFIGS: Dict[str, Dict[str, Any]] = {
    # Stage A — Single-branch ablations + matched baseline
    "M0": {"stage": "A", "use_morgan": False, "use_physchem": False, "use_electronic": False},
    "M1": {"stage": "A", "use_morgan": True, "use_physchem": False, "use_electronic": False},
    "M2": {"stage": "A", "use_morgan": False, "use_physchem": True, "use_electronic": False},
    "M3": {"stage": "A", "use_morgan": False, "use_physchem": False, "use_electronic": True},
    # Stage B — Multi-branch combinations
    "M4": {"stage": "B", "use_morgan": True, "use_physchem": True, "use_electronic": False},
    "M5": {"stage": "B", "use_morgan": True, "use_physchem": False, "use_electronic": True},
    "M6": {"stage": "B", "use_morgan": False, "use_physchem": True, "use_electronic": True},
    "M7": {"stage": "B", "use_morgan": True, "use_physchem": True, "use_electronic": True},
}

STAGE_CONFIGS: Dict[str, Tuple[str, ...]] = {
    "stage_a": ("M0", "M1", "M2", "M3"),
    "stage_b": ("M4", "M5", "M6", "M7"),
}


@dataclass
class ChemicalFusionConfig:
    """Complete serializable configuration for ``ChemicalFusionG16Model``."""

    experiment_id: str = "M0"
    node_in_feats: int = 155
    edge_in_feats: int = 9
    encoder: str = "dmpnn"
    num_layer: int = 2
    emb_dim: int = 384
    drop_ratio: float = 0.1
    reaction_combine: str = "concat"
    reactant_tokens: str = "comb"
    reactant_pooling: str = "rn"
    head: str = "mlp"
    use_morgan: bool = False
    use_physchem: bool = False
    use_electronic: bool = False
    morgan_dim: int = DEFAULT_MORGAN_DIM
    morgan_hidden: int = 128
    morgan_radius: int = DEFAULT_MORGAN_RADIUS
    morgan_include_chirality: bool = DEFAULT_MORGAN_CHIRALITY
    physchem_raw_dim: int = PHYSCHEM_RAW_DIM
    physchem_hidden: int = 64
    physchem_include_mask: bool = True
    electronic_raw_dim: int = ELECTRONIC_RAW_DIM
    electronic_hidden: int = 64
    electronic_include_mask: bool = True
    fusion_init_alpha: float = 0.01
    fusion_dropout: float = 0.1
    use_d1_isoxazole_h: bool = False
    use_d1_1_all_compounds: bool = False

    @property
    def fusion_enabled(self) -> bool:
        return bool(self.use_morgan or self.use_physchem or self.use_electronic)

    @property
    def d1_enabled(self) -> bool:
        return bool(self.use_d1_isoxazole_h)

    @property
    def d1_1_enabled(self) -> bool:
        return bool(self.use_d1_1_all_compounds)

    def _validate_structure_fields(self) -> None:
        if self.encoder not in ENCODERS:
            raise ValueError("encoder must be one of %s, got %r" % (list(ENCODERS), self.encoder))
        if int(self.num_layer) < 1 or int(self.emb_dim) < 1:
            raise ValueError("num_layer and emb_dim must be >= 1")
        for attr, expected in (
            ("reaction_combine", "concat"),
            ("reactant_tokens", "comb"),
            ("reactant_pooling", "rn"),
            ("head", "mlp"),
        ):
            if getattr(self, attr) != expected:
                raise ValueError(
                    "ChemicalFusionG16Model preserves G16 %s=%r, got %r"
                    % (attr, expected, getattr(self, attr))
                )

    def validate(self) -> None:
        self._validate_structure_fields()
        for attr in (
            "morgan_dim", "morgan_hidden",
            "physchem_raw_dim", "physchem_hidden",
            "electronic_raw_dim", "electronic_hidden",
        ):
            if int(getattr(self, attr)) < 1:
                raise ValueError("%s must be >= 1" % attr)
        if self.use_d1_isoxazole_h and self.use_d1_1_all_compounds:
            raise ValueError("D1 and D1_1 projections cannot both be enabled on the same model")
        if self.fusion_enabled and (self.use_d1_isoxazole_h or self.use_d1_1_all_compounds):
            raise ValueError("D1/D1_1 hydrogen residuals cannot be combined with global chemical fusion branches")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ChemicalFusionConfig":
        valid_fields = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(payload.keys()) - valid_fields)
        if unknown:
            raise ValueError("Unknown ChemicalFusionConfig keys: %s" % (unknown,))
        return cls(**payload)

    def to_feature_config(self) -> ChemicalFeatureConfig:
        return ChemicalFeatureConfig(
            use_morgan=self.use_morgan,
            use_physchem=self.use_physchem,
            use_electronic=self.use_electronic,
            morgan_radius=self.morgan_radius,
            morgan_dim=self.morgan_dim,
            morgan_include_chirality=self.morgan_include_chirality,
            physchem_include_mask=self.physchem_include_mask,
            electronic_include_mask=self.electronic_include_mask,
        )

    def to_legacy_g16_config(self) -> Dict[str, Any]:
        """Return constructor dict matching ``src/model.py`` G16 exactly."""
        return {
            "node_in_feats": int(self.node_in_feats),
            "edge_in_feats": int(self.edge_in_feats),
            "num_layer": int(self.num_layer),
            "emb_dim": int(self.emb_dim),
            "drop_ratio": float(self.drop_ratio),
            "num_attention_layer": 2,
            "num_heads": 16,
            "reaction_combine": "concat",
            "attention_on": "none",
            "reactant_tokens": "comb",
            "reactant_pooling": "rn",
            "head": "mlp",
            "encoder": str(self.encoder),
        }


def build_experiment_config(experiment_id: str, **overrides: Any) -> ChemicalFusionConfig:
    """Create a validated ``ChemicalFusionConfig`` for one of ``M0``-``M7``."""
    key = str(experiment_id).strip().upper()
    if key not in EXPERIMENT_CONFIGS:
        raise ValueError(
            "Unknown experiment_id %r (expected one of %s)"
            % (experiment_id, sorted(EXPERIMENT_CONFIGS))
        )
    spec = {k: v for k, v in EXPERIMENT_CONFIGS[key].items() if k != "stage"}
    params = dict(spec)
    params.update(overrides)
    params["experiment_id"] = key
    cfg = ChemicalFusionConfig(**params)
    cfg.validate()
    return cfg


def is_legacy_g16_config(saved_config: Dict[str, Any]) -> bool:
    """Return True if ``saved_config`` looks like a ``src/model.py`` G16 config."""
    return (
        "use_morgan" not in saved_config
        and saved_config.get("attention_on") == "none"
        and saved_config.get("reactant_tokens") == "comb"
        and saved_config.get("reactant_pooling") == "rn"
        and saved_config.get("head") == "mlp"
        and saved_config.get("reaction_combine", "concat") == "concat"
    )


class ChemicalFusionG16Model(nn.Module):
    """D-MPNN/GINE + G16 Relation Network with optional residual chemical feature fusion."""

    def __init__(self, config: ChemicalFusionConfig) -> None:
        super().__init__()
        if isinstance(config, dict):
            config = ChemicalFusionConfig.from_dict(config)
        config.validate()
        self.cfg = config
        self.config = config.to_dict()

        encoder_cls = GIN if config.encoder == "gine" else DMPNN
        self.gnn = encoder_cls(
            config.node_in_feats,
            config.edge_in_feats,
            config.num_layer,
            config.emb_dim,
            config.drop_ratio,
        )

        # Only instantiate fusion when at least one non-graph branch is enabled.
        if config.fusion_enabled:
            self.fusion: Optional[ChemicalResidualFusion] = ChemicalResidualFusion(
                emb_dim=config.emb_dim,
                use_morgan=config.use_morgan,
                use_physchem=config.use_physchem,
                use_electronic=config.use_electronic,
                morgan_dim=config.morgan_dim,
                morgan_hidden=config.morgan_hidden,
                physchem_raw_dim=config.physchem_raw_dim,
                physchem_hidden=config.physchem_hidden,
                physchem_include_mask=config.physchem_include_mask,
                electronic_raw_dim=config.electronic_raw_dim,
                electronic_hidden=config.electronic_hidden,
                electronic_include_mask=config.electronic_include_mask,
                init_alpha=config.fusion_init_alpha,
                dropout=config.fusion_dropout,
            )
        else:
            self.fusion = None

        self.reactant_pool = RelationPooling(config.emb_dim, config.drop_ratio)
        input_dim = REACTION_COMBINE_DIMS["concat"] * config.emb_dim
        self.regressor = nn.Sequential(
            nn.Linear(input_dim, config.emb_dim),
            nn.ReLU(),
            nn.Dropout(config.drop_ratio),
            nn.Linear(config.emb_dim, 1),
        )

        # Optional D1 / D1_1 residual: zero-initialized Linear(3, hidden, bias=False)
        # constructed LAST under preserved RNG state so shared weights and
        # random stream match M0 identically.
        if config.use_d1_isoxazole_h or config.use_d1_1_all_compounds:
            cpu_rng = torch.get_rng_state()
            cuda_rng = (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available() and torch.cuda.is_initialized()
                else None
            )
            try:
                proj: nn.Linear = nn.Linear(3, config.emb_dim, bias=False)
                nn.init.zeros_(proj.weight)
                self.d1_proj: Optional[nn.Linear] = proj if config.use_d1_isoxazole_h else None
                self.d1_1_proj: Optional[nn.Linear] = proj if config.use_d1_1_all_compounds else None
            finally:
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state_all(cuda_rng)
        else:
            self.d1_proj = None
            self.d1_1_proj = None

    @classmethod
    def from_config(cls, config_dict: Dict[str, Any]) -> "ChemicalFusionG16Model":
        if is_legacy_g16_config(config_dict):
            cfg = ChemicalFusionConfig(
                experiment_id="M0",
                node_in_feats=int(config_dict["node_in_feats"]),
                edge_in_feats=int(config_dict["edge_in_feats"]),
                encoder=str(config_dict.get("encoder", "dmpnn")),
                num_layer=int(config_dict["num_layer"]),
                emb_dim=int(config_dict["emb_dim"]),
                drop_ratio=float(config_dict["drop_ratio"]),
            )
            return cls(cfg)
        return cls(ChemicalFusionConfig.from_dict(config_dict))

    def _verify_legacy_config(self, saved_config: Dict[str, Any], allow_legacy_g16: bool) -> None:
        if not allow_legacy_g16 or self.cfg.fusion_enabled:
            raise RuntimeError(
                "Legacy G16 checkpoint can only be loaded into M0 with allow_legacy_g16=True"
            )
        legacy_expected = self.cfg.to_legacy_g16_config()
        ignored = ("drop_ratio", "num_attention_layer", "num_heads")
        mismatched = {
            k: (saved_config.get(k), v)
            for k, v in legacy_expected.items()
            if k not in ignored and saved_config.get(k) != v
        }
        if mismatched:
            raise RuntimeError(
                "Legacy G16 checkpoint mismatch (checkpoint vs current): %s" % (mismatched,)
            )

    def verify_checkpoint_config(
        self, saved_config: Dict[str, Any], allow_legacy_g16: bool = False
    ) -> None:
        """Raise RuntimeError if checkpoint architecture disagrees with this model."""
        if not saved_config:
            raise RuntimeError("Checkpoint is missing required 'model_config' metadata")
        if is_legacy_g16_config(saved_config):
            self._verify_legacy_config(saved_config, allow_legacy_g16)
            return
        ignored_keys = {"drop_ratio", "fusion_dropout", "experiment_id", "fusion_init_alpha"}
        mismatched = {}
        for k, v in self.config.items():
            if k in ignored_keys:
                continue
            saved_v = (
                saved_config.get(k, False)
                if k in ("use_d1_isoxazole_h", "use_d1_1_all_compounds")
                else saved_config.get(k)
            )
            if saved_v != v:
                mismatched[k] = (saved_v, v)
        if mismatched:
            raise RuntimeError(
                "Checkpoint model_config mismatch (checkpoint vs current): %s" % (mismatched,)
            )

    def d1_parameter_count(self) -> int:
        """Return trainable parameter count of the optional D1 projection (0 for M0)."""
        if self.d1_proj is None:
            return 0
        return sum(p.numel() for p in self.d1_proj.parameters() if p.requires_grad)

    def d1_1_parameter_count(self) -> int:
        """Return trainable parameter count of the optional D1_1 projection (0 for M0)."""
        if self.d1_1_proj is None:
            return 0
        return sum(p.numel() for p in self.d1_1_proj.parameters() if p.requires_grad)

    def shared_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return ``state_dict`` excluding ``d1_proj.*`` and ``d1_1_proj.*`` for init parity."""
        return {
            k: v
            for k, v in self.state_dict().items()
            if not (k.startswith("d1_proj.") or k.startswith("d1_1_proj."))
        }

    def load_legacy_g16_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """Load weights strictly from a ``src/model.py`` G16 checkpoint into ``M0``."""
        if self.cfg.fusion_enabled:
            raise RuntimeError("Cannot load legacy G16 state_dict into fusion-enabled model")
        self.load_state_dict(state_dict, strict=True)

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.unsqueeze(-1).to(x.dtype)
        count = weights.sum(dim=1).clamp(min=1.0)
        return (x * weights).sum(dim=1) / count

    @staticmethod
    def _add_pair_tokens(
        tokens: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact G16 unordered pair-sum token expansion without Python `.item()` loops."""
        num_slots = tokens.shape[1]
        tokens = tokens * mask.unsqueeze(-1).to(tokens.dtype)
        if num_slots < 2:
            return tokens, mask
        idx_i, idx_j = torch.triu_indices(
            num_slots, num_slots, offset=1, device=tokens.device
        )
        pair_tokens = tokens[:, idx_i] + tokens[:, idx_j]
        pair_mask = mask[:, idx_i] & mask[:, idx_j]
        return (
            torch.cat((tokens, pair_tokens), dim=1),
            torch.cat((mask, pair_mask), dim=1),
        )

    def _fuse_side(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        prefix: str,
        chem_features: Optional[Dict[str, torch.Tensor]],
        return_diagnostics: bool,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Dict[str, torch.Tensor]]]]:
        """Apply residual fusion to one reaction side (reactants or products)."""
        if self.fusion is None:
            return tokens, ({} if return_diagnostics else None)
        if chem_features is None:
            raise ValueError(
                "chem_features dictionary is required when chemical fusion is enabled"
            )
        return (
            self.fusion(
                tokens,
                mask,
                morgan=chem_features.get(prefix + "morgan"),
                morgan_valid=chem_features.get(prefix + "morgan_valid"),
                physchem=chem_features.get(prefix + "physchem"),
                physchem_valid=chem_features.get(prefix + "physchem_valid"),
                electronic=chem_features.get(prefix + "electronic"),
                electronic_valid=chem_features.get(prefix + "electronic_valid"),
                return_diagnostics=return_diagnostics,
            )
            if return_diagnostics
            else (
                self.fusion(
                    tokens,
                    mask,
                    morgan=chem_features.get(prefix + "morgan"),
                    morgan_valid=chem_features.get(prefix + "morgan_valid"),
                    physchem=chem_features.get(prefix + "physchem"),
                    physchem_valid=chem_features.get(prefix + "physchem_valid"),
                    electronic=chem_features.get(prefix + "electronic"),
                    electronic_valid=chem_features.get(prefix + "electronic_valid"),
                    return_diagnostics=False,
                ),
                None,
            )
        )

    def get_fusion_coefficients(self) -> Dict[str, float]:
        """Return current scalar fusion coefficients (empty dict for ``M0``)."""
        if self.fusion is None:
            return {}
        return self.fusion.get_coefficients()

    def _validate_additive_slot(
        self, r_tokens: torch.Tensor, r_mask_b: torch.Tensor, additive_slot_idx: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if additive_slot_idx is None:
            raise ValueError(
                "additive_slot_idx is required when return_additive_embedding=True or D1 is enabled"
            )
        bsz, n_slots, _ = r_tokens.shape
        slot_t = additive_slot_idx.to(device=r_tokens.device, dtype=torch.long)
        if slot_t.ndim != 1 or int(slot_t.shape[0]) != int(bsz):
            raise ValueError("additive_slot_idx must be 1D matching batch size %d" % int(bsz))
        if bool(torch.any((slot_t < 0) | (slot_t >= n_slots)).item()):
            raise ValueError("additive_slot_idx out of bounds for %d reactant slots" % int(n_slots))
        batch_arange = torch.arange(bsz, device=r_tokens.device)
        if not bool(torch.all(r_mask_b[batch_arange, slot_t]).item()):
            raise ValueError("additive_slot_idx points to a padded/masked reactant slot")
        return batch_arange, slot_t

    def _apply_d1_residual(
        self,
        r_tokens: torch.Tensor,
        batch_arange: Optional[torch.Tensor],
        slot_t: Optional[torch.Tensor],
        d1_flags: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.d1_proj is None:
            if d1_flags is not None:
                raise ValueError("d1_flags provided but D1 projection is disabled on this model")
            return r_tokens
        if d1_flags is None:
            raise ValueError("d1_flags is required when D1 projection is enabled")
        bsz = int(r_tokens.shape[0])
        flags_t = d1_flags.to(device=r_tokens.device, dtype=r_tokens.dtype)
        if flags_t.ndim != 2 or int(flags_t.shape[0]) != bsz or int(flags_t.shape[1]) != 3:
            raise ValueError("d1_flags must have shape [%d, 3], got %s" % (bsz, tuple(flags_t.shape)))
        if not bool(torch.all(torch.isfinite(flags_t)).item()):
            raise ValueError("d1_flags contains non-finite values")
        if not bool(torch.all((flags_t == 0.0) | (flags_t == 1.0)).item()):
            raise ValueError("d1_flags must be strictly binary {0.0, 1.0}")
        delta = self.d1_proj(flags_t)
        d1_res = torch.zeros_like(r_tokens)
        d1_res = d1_res.index_put((batch_arange, slot_t), delta)
        return r_tokens + d1_res

    def forward(
        self,
        rmols: List[Any],
        pmols: List[Any],
        r_mask: torch.Tensor,
        p_mask: torch.Tensor,
        chem_features: Optional[Dict[str, torch.Tensor]] = None,
        return_diagnostics: bool = False,
        additive_slot_idx: Optional[torch.Tensor] = None,
        return_additive_embedding: bool = False,
        d1_flags: Optional[torch.Tensor] = None,
    ):
        """Run forward pass on per-slot PyG Batch lists, masks, and chemical features.

        When ``return_additive_embedding=False`` (default), returns ``preds`` ``[B]``
        (or ``(preds, diag)`` when ``return_diagnostics=True``). When enabled for
        training-only auxiliary tasks, also extracts the live, undetached additive
        D-MPNN vector strictly before G16 pair expansion.
        """
        r_tokens = torch.stack([self.gnn(g) for g in rmols], dim=1)
        p_tokens = torch.stack([self.gnn(g) for g in pmols], dim=1)
        r_mask_b = r_mask.to(device=r_tokens.device, dtype=torch.bool)
        p_mask_b = p_mask.to(device=p_tokens.device, dtype=torch.bool)

        add_emb: Optional[torch.Tensor] = None
        batch_arange: Optional[torch.Tensor] = None
        slot_t: Optional[torch.Tensor] = None
        if return_additive_embedding or self.d1_proj is not None:
            batch_arange, slot_t = self._validate_additive_slot(r_tokens, r_mask_b, additive_slot_idx)
            if return_additive_embedding:
                add_emb = r_tokens[batch_arange, slot_t]
        r_tokens = self._apply_d1_residual(r_tokens, batch_arange, slot_t, d1_flags)

        if self.d1_1_proj is not None:
            from d1_1_all_compounds import extract_side_hydrogen_counts

            r_counts = extract_side_hydrogen_counts(rmols, r_mask_b, validate_real=True)
            p_counts = extract_side_hydrogen_counts(pmols, p_mask_b, validate_real=True)
            r_mask_f = r_mask_b.unsqueeze(-1).to(r_tokens.dtype)
            p_mask_f = p_mask_b.unsqueeze(-1).to(p_tokens.dtype)
            r_tokens = r_tokens + self.d1_1_proj(r_counts.to(r_tokens.dtype) * r_mask_f) * r_mask_f
            p_tokens = p_tokens + self.d1_1_proj(p_counts.to(p_tokens.dtype) * p_mask_f) * p_mask_f

        # Residual chemical fusion happens at the individual molecule level,
        # strictly BEFORE G16 constructs pairwise combination tokens.
        r_tokens, r_diag = self._fuse_side(
            r_tokens, r_mask_b, "r_", chem_features, return_diagnostics
        )
        p_tokens, p_diag = self._fuse_side(
            p_tokens, p_mask_b, "p_", chem_features, return_diagnostics
        )

        # G16 pair-sum token expansion -> Relation Network pooling.
        exp_r_tokens, exp_r_mask = self._add_pair_tokens(r_tokens, r_mask_b)
        reactant_vectors = self.reactant_pool(exp_r_tokens, exp_r_mask)
        product_vectors = self._masked_mean(p_tokens, p_mask_b)

        reaction_vectors = torch.cat((reactant_vectors, product_vectors), dim=1)
        preds = self.regressor(reaction_vectors).squeeze(-1)

        if not return_diagnostics:
            return (preds, add_emb) if return_additive_embedding else preds
        diag: Dict[str, Any] = {
            "fusion_coefficients": self.get_fusion_coefficients(),
            "reactant_fusion": r_diag or {},
            "product_fusion": p_diag or {},
            "reaction_vectors": reaction_vectors.detach(),
        }
        if return_additive_embedding:
            diag["additive_embedding"] = add_emb
        return preds, diag
