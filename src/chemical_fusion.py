"""Residual chemical feature fusion module for individual molecular embeddings.

Fuses complementary non-graph molecular representations into the D-MPNN (or GINE)
molecular embedding BEFORE reaction-level token expansion or pooling:

    h = h_g + alpha_f * h_f + alpha_p * h_p + alpha_e * h_e

Only enabled branches and their learnable scalar coefficients (initialized to
``0.01``) are instantiated. No extra LayerNorm is added to the graph path ``h_g``.
Padding slots and molecules without valid features in a branch are masked to
strict zero so invalid descriptors never inject learned bias vectors.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

BRANCH_NAMES = ("morgan", "physchem", "electronic")


def _build_projection_mlp(
    in_dim: int, hidden_dim: int, out_dim: int, dropout: float
) -> nn.Sequential:
    """Two-layer SiLU projection MLP mapping a chemical feature vector into ``out_dim``."""
    return nn.Sequential(
        nn.Linear(int(in_dim), int(hidden_dim)),
        nn.SiLU(),
        nn.Dropout(float(dropout)),
        nn.Linear(int(hidden_dim), int(out_dim)),
    )


def _branch_relative_norms(
    contrib: torch.Tensor, base: torch.Tensor, eff_mask: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """Compute detached masked relative norm diagnostics over valid molecule slots."""
    eps = 1e-12
    valid_bool = eff_mask.squeeze(-1) > 0.5
    c_norm = contrib.detach().norm(dim=-1)
    b_norm = base.detach().norm(dim=-1)
    mask_f = valid_bool.to(c_norm.dtype)
    denom_count = mask_f.sum().clamp(min=1.0)
    mean_rel = ((c_norm / (b_norm + eps)) * mask_f).sum() / denom_count
    agg_ratio = (c_norm * mask_f).sum() / ((b_norm * mask_f).sum() + eps)
    contrib_mean = (c_norm * mask_f).sum() / denom_count
    return {
        "mean_rel_norm": mean_rel,
        "agg_norm_ratio": agg_ratio,
        "mean_contrib_norm": contrib_mean,
        "valid_slot_count": mask_f.sum(),
    }


def _check_branch_tensor(
    name: str,
    feat: Optional[torch.Tensor],
    valid: Optional[torch.Tensor],
    expected_shape: Tuple[int, int, int],
    expect_vector_mask: bool,
) -> None:
    """Validate batch/slot/feature dimensions for one chemical branch."""
    if feat is None or valid is None:
        raise ValueError("Enabled branch %r requires both value and valid tensors" % name)
    if tuple(feat.shape) != expected_shape:
        raise ValueError(
            "Branch %r tensor shape %s != expected %s"
            % (name, tuple(feat.shape), expected_shape)
        )
    exp_mask_shape = expected_shape if expect_vector_mask else expected_shape[:2]
    if tuple(valid.shape) != exp_mask_shape:
        raise ValueError(
            "Branch %r valid mask shape %s != expected %s"
            % (name, tuple(valid.shape), exp_mask_shape)
        )


class ChemicalResidualFusion(nn.Module):
    """Modular residual fusion of Morgan, physicochemical, and electronic branches."""

    def __init__(
        self,
        emb_dim: int = 384,
        use_morgan: bool = False,
        use_physchem: bool = False,
        use_electronic: bool = False,
        morgan_dim: int = 2048,
        morgan_hidden: int = 128,
        physchem_raw_dim: int = 14,
        physchem_hidden: int = 64,
        physchem_include_mask: bool = True,
        electronic_raw_dim: int = 16,
        electronic_hidden: int = 64,
        electronic_include_mask: bool = True,
        init_alpha: float = 0.01,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.use_morgan = bool(use_morgan)
        self.use_physchem = bool(use_physchem)
        self.use_electronic = bool(use_electronic)
        self.morgan_dim = int(morgan_dim)
        self.morgan_hidden = int(morgan_hidden)
        self.physchem_raw_dim = int(physchem_raw_dim)
        self.physchem_hidden = int(physchem_hidden)
        self.physchem_include_mask = bool(physchem_include_mask)
        self.electronic_raw_dim = int(electronic_raw_dim)
        self.electronic_hidden = int(electronic_hidden)
        self.electronic_include_mask = bool(electronic_include_mask)
        self.init_alpha = float(init_alpha)
        self.dropout = float(dropout)

        if self.use_morgan:
            self.morgan_proj: Optional[nn.Module] = _build_projection_mlp(
                self.morgan_dim, self.morgan_hidden, self.emb_dim, self.dropout
            )
            self.alpha_morgan: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor(self.init_alpha, dtype=torch.float32)
            )
        else:
            self.morgan_proj = None
            self.alpha_morgan = None

        if self.use_physchem:
            in_p = self.physchem_raw_dim * (2 if self.physchem_include_mask else 1)
            self.physchem_proj: Optional[nn.Module] = _build_projection_mlp(
                in_p, self.physchem_hidden, self.emb_dim, self.dropout
            )
            self.alpha_physchem: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor(self.init_alpha, dtype=torch.float32)
            )
        else:
            self.physchem_proj = None
            self.alpha_physchem = None

        if self.use_electronic:
            in_e = self.electronic_raw_dim * (2 if self.electronic_include_mask else 1)
            self.electronic_proj: Optional[nn.Module] = _build_projection_mlp(
                in_e, self.electronic_hidden, self.emb_dim, self.dropout
            )
            self.alpha_electronic: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor(self.init_alpha, dtype=torch.float32)
            )
        else:
            self.electronic_proj = None
            self.alpha_electronic = None

    def enabled_branches(self) -> Tuple[str, ...]:
        """Return tuple of instantiated fusion branch names in fixed order."""
        out = []
        if self.use_morgan:
            out.append("morgan")
        if self.use_physchem:
            out.append("physchem")
        if self.use_electronic:
            out.append("electronic")
        return tuple(out)

    def get_coefficients(self) -> Dict[str, float]:
        """Return detached scalar fusion coefficients for all enabled branches."""
        coeffs: Dict[str, float] = {}
        if self.alpha_morgan is not None:
            coeffs["morgan"] = float(self.alpha_morgan.detach().item())
        if self.alpha_physchem is not None:
            coeffs["physchem"] = float(self.alpha_physchem.detach().item())
        if self.alpha_electronic is not None:
            coeffs["electronic"] = float(self.alpha_electronic.detach().item())
        return coeffs

    def _run_descriptor_branch(
        self,
        name: str,
        proj: nn.Module,
        alpha: nn.Parameter,
        feat: Optional[torch.Tensor],
        valid: Optional[torch.Tensor],
        raw_dim: int,
        include_mask: bool,
        h_g: torch.Tensor,
        mol_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project one descriptor branch and gate by slot validity."""
        batch_size, num_slots, _ = h_g.shape
        _check_branch_tensor(
            name, feat, valid, (batch_size, num_slots, raw_dim), expect_vector_mask=True
        )
        feat_t = feat.to(device=h_g.device, dtype=h_g.dtype)
        valid_b = valid.to(device=h_g.device, dtype=torch.bool)
        # Zero invalid entries explicitly before projection (never rely on caller alone).
        feat_safe = torch.where(valid_b, feat_t, torch.zeros_like(feat_t))
        if include_mask:
            proj_in = torch.cat((feat_safe, valid_b.to(h_g.dtype)), dim=-1)
        else:
            proj_in = feat_safe
        slot_valid = mol_mask & valid_b.any(dim=-1)
        eff_mask = slot_valid.unsqueeze(-1).to(h_g.dtype)
        contrib = alpha.to(h_g.dtype) * (proj(proj_in) * eff_mask)
        return contrib, eff_mask

    def _run_morgan_branch(
        self,
        feat: Optional[torch.Tensor],
        valid: Optional[torch.Tensor],
        h_g: torch.Tensor,
        mol_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project Morgan count fingerprints and gate by slot validity."""
        batch_size, num_slots, _ = h_g.shape
        _check_branch_tensor(
            "morgan",
            feat,
            valid,
            (batch_size, num_slots, self.morgan_dim),
            expect_vector_mask=False,
        )
        feat_t = feat.to(device=h_g.device, dtype=h_g.dtype)
        valid_b = valid.to(device=h_g.device, dtype=torch.bool)
        eff_mask = (mol_mask & valid_b).unsqueeze(-1).to(h_g.dtype)
        feat_safe = feat_t * eff_mask
        contrib = self.alpha_morgan.to(h_g.dtype) * (self.morgan_proj(feat_safe) * eff_mask)
        return contrib, eff_mask

    def forward(
        self,
        h_g: torch.Tensor,
        mol_mask: torch.Tensor,
        morgan: Optional[torch.Tensor] = None,
        morgan_valid: Optional[torch.Tensor] = None,
        physchem: Optional[torch.Tensor] = None,
        physchem_valid: Optional[torch.Tensor] = None,
        electronic: Optional[torch.Tensor] = None,
        electronic_valid: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ):
        """Fuse enabled branches into ``h_g`` of shape ``[B, S, D]`` and mask padding."""
        mask_b = mol_mask.to(device=h_g.device, dtype=torch.bool)
        mask_f = mask_b.unsqueeze(-1).to(h_g.dtype)
        fused = h_g
        diag: Optional[Dict[str, Dict[str, torch.Tensor]]] = {} if return_diagnostics else None

        if self.use_morgan and self.morgan_proj is not None and self.alpha_morgan is not None:
            contrib, eff_mask = self._run_morgan_branch(morgan, morgan_valid, h_g, mask_b)
            fused = fused + contrib
            if diag is not None:
                diag["morgan"] = _branch_relative_norms(contrib, h_g, eff_mask)

        if self.use_physchem and self.physchem_proj is not None and self.alpha_physchem is not None:
            contrib, eff_mask = self._run_descriptor_branch(
                "physchem",
                self.physchem_proj,
                self.alpha_physchem,
                physchem,
                physchem_valid,
                self.physchem_raw_dim,
                self.physchem_include_mask,
                h_g,
                mask_b,
            )
            fused = fused + contrib
            if diag is not None:
                diag["physchem"] = _branch_relative_norms(contrib, h_g, eff_mask)

        if (
            self.use_electronic
            and self.electronic_proj is not None
            and self.alpha_electronic is not None
        ):
            contrib, eff_mask = self._run_descriptor_branch(
                "electronic",
                self.electronic_proj,
                self.alpha_electronic,
                electronic,
                electronic_valid,
                self.electronic_raw_dim,
                self.electronic_include_mask,
                h_g,
                mask_b,
            )
            fused = fused + contrib
            if diag is not None:
                diag["electronic"] = _branch_relative_norms(contrib, h_g, eff_mask)

        fused = fused * mask_f
        if return_diagnostics:
            return fused, diag
        return fused
