"""Stage 2 — Frozen PCA response-target encoder, JEPA-inspired head, and loss.

J1 is a supervised, JEPA-inspired auxiliary task: optimization-set yields
define its regression targets. Training rows use leave-one-ligand-out profiles
projected onto a frozen 3-component PCA basis fit strictly on the 11
optimization additives. Evaluation never uses the auxiliary head, additive IDs,
profiles, or targets.
"""

from dataclasses import dataclass
import hashlib
import json
import math
import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from analyze_additive_errors import _atomic_csv_dump, _atomic_json_dump
from jepa_feasibility import (
    OptimizationGrid,
    compute_protocol_hash,
    evaluate_stage1_gate_from_saved_files,
)
from role_assignment import BHRoleAssigner, ChemicalRole

JEPA_TARGET_DIM = 3
JEPA_LOSS_WEIGHT = 0.10
JEPA_VAR_WEIGHT = 0.10
JEPA_VAR_FLOOR = 0.5
JEPA_VAR_EPS = 1e-6
JEPA_HEAD_SEED_OFFSET = 100003


def _sha256_canonical(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _float_hex_list(arr: np.ndarray) -> List[str]:
    return [float(x).hex() for x in np.asarray(arr, dtype=np.float64).ravel().tolist()]


def hash_state_dict(state_dict: Dict[str, torch.Tensor]) -> str:
    """Return deterministic SHA-256 over parameter names, dtypes, shapes, and values."""
    digest = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def hash_row_order(reaction_ids: Sequence[int]) -> str:
    """Return deterministic SHA-256 of the exact minibatch reaction-ID order."""
    return _sha256_canonical([int(r) for r in reaction_ids])


def find_additive_slot_indices(
    rsmis: Sequence[str],
    r_masks: np.ndarray,
) -> np.ndarray:
    """Locate the single unmasked BH additive reactant slot per reaction.

    Strictly rejects missing, ambiguous (>1), or padded (mask=False) additive slots.
    """
    if len(rsmis) != int(r_masks.shape[0]):
        raise ValueError(
            "rsmis length %d != r_masks rows %d" % (len(rsmis), int(r_masks.shape[0]))
        )
    assigner = BHRoleAssigner(validate_structure=True, allow_reordered=True)
    slots = np.full(len(rsmis), -1, dtype=np.int64)
    for row_idx, rsmi in enumerate(rsmis):
        mask_row = np.asarray(r_masks[row_idx], dtype=bool)
        assignment = assigner.assign(rsmi)
        if assignment.status == "failed":
            raise ValueError("Role assignment failed for row %d: %r (%s)" % (row_idx, rsmi, assignment.notes))
        assignment.validate_against_mask(mask_row)
        raw_add_slots = [
            i for i, role in enumerate(assignment.reactant_roles)
            if role == ChemicalRole.ADDITIVE
        ]
        if len(raw_add_slots) != 1:
            raise ValueError(
                "Expected exactly 1 BH additive slot for row %d, found %d: %r"
                % (row_idx, len(raw_add_slots), rsmi)
            )
        slot = int(raw_add_slots[0])
        if slot >= len(mask_row) or not bool(mask_row[slot]):
            raise ValueError(
                "BH additive slot %d is padded/out-of-bounds for row %d: %r"
                % (slot, row_idx, rsmi)
            )
        slots[row_idx] = slot
    return slots


@dataclass
class FrozenJEPATargetEncoder:
    """Frozen 3-PC PCA response encoder fit strictly on optimization rows."""

    column_order: List[str]            # canonical sorted aryl halides [15]
    additive_order: List[str]          # canonical sorted optimization additives [11]
    ligand_order: List[str]            # canonical sorted ligands [4]
    base_order: List[str]              # canonical sorted bases [3]
    profile_mean: np.ndarray           # float64 [n_hal]
    components: np.ndarray             # float64 [k, n_hal]
    score_mean: np.ndarray             # float64 [k]
    score_std: np.ndarray              # float64 [k], ddof=0
    singular_values: np.ndarray        # float64 [k]
    explained_variance: np.ndarray     # float64 [k]
    explained_variance_ratio: np.ndarray  # float64 [k]
    total_variance: float
    full_profile_matrix: np.ndarray    # float64 [n_add, n_hal]
    full_scaled_scores: np.ndarray     # float64 [n_add, k]
    fit_reaction_ids: List[int]        # sorted optimization reaction IDs
    fit_ids_hash: str
    transform_hash: str
    rid_to_target: Dict[int, np.ndarray]        # rid -> float64 [k] leave-one-ligand-out
    rid_to_additive_id: Dict[int, int]          # rid -> int additive index in additive_order
    rid_to_ligand_idx: Dict[int, int]           # rid -> int ligand index in ligand_order

    @property
    def target_dim(self) -> int:
        return int(self.components.shape[0])

    def project(self, profiles: np.ndarray) -> np.ndarray:
        """Project ``[..., n_hal]`` profile(s) through the frozen PCA + standardization."""
        arr = np.asarray(profiles, dtype=np.float64)
        if arr.shape[-1] != len(self.column_order):
            raise ValueError(
                "Profile dim %d != expected %d" % (arr.shape[-1], len(self.column_order))
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite value passed into FrozenJEPATargetEncoder.project")
        raw = (arr - self.profile_mean) @ self.components.T
        scaled = (raw - self.score_mean) / self.score_std
        if not np.all(np.isfinite(scaled)):
            raise ValueError("Non-finite projected target produced")
        return scaled

    def build_lookup_tensors(
        self, max_reaction_id: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build dense reaction_id lookups (non-training entries are NaN / -1)."""
        size = int(max_reaction_id) + 1
        dim = self.target_dim
        target_tbl = torch.full((size, dim), float("nan"), dtype=torch.float32, device=device)
        add_tbl = torch.full((size,), -1, dtype=torch.long, device=device)
        for rid, vec in self.rid_to_target.items():
            if rid < 0 or rid >= size:
                raise ValueError("reaction_id %d out of lookup capacity %d" % (rid, size))
            target_tbl[rid] = torch.as_tensor(vec, dtype=torch.float32, device=device)
            add_tbl[rid] = int(self.rid_to_additive_id[rid])
        return target_tbl, add_tbl

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "target_dim": self.target_dim,
            "column_order": list(self.column_order),
            "additive_order": list(self.additive_order),
            "ligand_order": list(self.ligand_order),
            "base_order": list(self.base_order),
            "profile_mean": [float(x) for x in self.profile_mean],
            "components": [[float(v) for v in row] for row in self.components],
            "score_mean": [float(x) for x in self.score_mean],
            "score_std": [float(x) for x in self.score_std],
            "singular_values": [float(x) for x in self.singular_values],
            "explained_variance": [float(x) for x in self.explained_variance],
            "explained_variance_ratio": [float(x) for x in self.explained_variance_ratio],
            "total_variance": float(self.total_variance),
            "n_fit_reactions": len(self.fit_reaction_ids),
            "fit_reaction_ids": list(self.fit_reaction_ids),
            "fit_ids_hash": self.fit_ids_hash,
            "transform_hash": self.transform_hash,
            "leave_one_ligand_out": True,
            "pca_basis_scope": "shared_across_optimization_set_only",
        }

    def save(self, out_dir: str) -> str:
        """Persist frozen encoder JSON, exact float64 NPZ, and row-level target CSV."""
        os.makedirs(out_dir, exist_ok=True)
        meta_path = os.path.join(out_dir, "target_encoder.json")
        _atomic_json_dump(meta_path, self.to_metadata_dict())
        rids_sorted = sorted(self.rid_to_target.keys())
        targets_arr = np.vstack([self.rid_to_target[r] for r in rids_sorted]).astype(np.float64)
        add_arr = np.asarray([self.rid_to_additive_id[r] for r in rids_sorted], dtype=np.int64)
        lig_arr = np.asarray([self.rid_to_ligand_idx[r] for r in rids_sorted], dtype=np.int64)
        npz_path = os.path.join(out_dir, "target_encoder.npz")
        np.savez_compressed(
            npz_path,
            profile_mean=self.profile_mean,
            components=self.components,
            score_mean=self.score_mean,
            score_std=self.score_std,
            singular_values=self.singular_values,
            explained_variance=self.explained_variance,
            explained_variance_ratio=self.explained_variance_ratio,
            full_profile_matrix=self.full_profile_matrix,
            full_scaled_scores=self.full_scaled_scores,
            rids=np.asarray(rids_sorted, dtype=np.int64),
            lolo_targets=targets_arr,
            add_ids=add_arr,
            lig_ids=lig_arr,
        )
        rows = []
        for idx, rid in enumerate(rids_sorted):
            row: Dict[str, Any] = {
                "reaction_id": int(rid),
                "additive_smiles": self.additive_order[int(add_arr[idx])],
                "ligand_excluded": self.ligand_order[int(lig_arr[idx])],
            }
            for d in range(self.target_dim):
                row["z%d" % d] = float(targets_arr[idx, d])
            rows.append(row)
        _atomic_csv_dump(os.path.join(out_dir, "lolo_targets.csv"), pd.DataFrame(rows))
        return meta_path


def _compute_transform_hash(
    column_order: Sequence[str],
    additive_order: Sequence[str],
    ligand_order: Sequence[str],
    base_order: Sequence[str],
    profile_mean: np.ndarray,
    components: np.ndarray,
    score_mean: np.ndarray,
    score_std: np.ndarray,
    fit_ids_hash: str,
) -> str:
    payload = {
        "column_order": list(column_order),
        "additive_order": list(additive_order),
        "ligand_order": list(ligand_order),
        "base_order": list(base_order),
        "profile_mean_hex": _float_hex_list(profile_mean),
        "components_hex": _float_hex_list(components),
        "score_mean_hex": _float_hex_list(score_mean),
        "score_std_hex": _float_hex_list(score_std),
        "fit_ids_hash": fit_ids_hash,
    }
    return _sha256_canonical(payload)


def _build_lolo_target_maps(
    grid: OptimizationGrid,
    centered_y: np.ndarray,
    profile_mean: np.ndarray,
    components: np.ndarray,
    score_mean: np.ndarray,
    score_std: np.ndarray,
) -> Tuple[Dict[int, np.ndarray], Dict[int, int], Dict[int, int]]:
    """Compute leave-one-ligand-out frozen PCA target maps for every optimization row."""
    n_add, n_hal, n_lig, n_base = grid.yields.shape
    rid_to_target: Dict[int, np.ndarray] = {}
    rid_to_add: Dict[int, int] = {}
    rid_to_lig: Dict[int, int] = {}
    for l_excl in range(n_lig):
        other_ligs = [j for j in range(n_lig) if j != l_excl]
        lolo_prof = centered_y[:, :, other_ligs, :].mean(axis=(2, 3))  # [n_add, n_hal]
        lolo_z = ((lolo_prof - profile_mean[None, :]) @ components.T - score_mean[None, :]) / score_std[None, :]
        if not np.all(np.isfinite(lolo_z)):
            raise ValueError("Non-finite leave-one-ligand-out JEPA target")
        for a_i in range(n_add):
            z_vec = lolo_z[a_i].astype(np.float64, copy=True)
            for h_i in range(n_hal):
                for b_i in range(n_base):
                    rid = int(grid.reaction_ids[a_i, h_i, l_excl, b_i])
                    if rid in rid_to_target:
                        raise ValueError("Duplicate reaction_id %d in optimization grid" % rid)
                    rid_to_target[rid] = z_vec
                    rid_to_add[rid] = int(a_i)
                    rid_to_lig[rid] = int(l_excl)
    return rid_to_target, rid_to_add, rid_to_lig


def _fit_pca_basis(
    full_prof: np.ndarray, k: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit deterministic full-SVD PCA basis and unit-SD scaling on full opt profiles."""
    n_add = int(full_prof.shape[0])
    profile_mean = full_prof.mean(axis=0)
    prof_c = full_prof - profile_mean[None, :]
    _, s_vals, vt = np.linalg.svd(prof_c, full_matrices=False)
    if s_vals.size < k or s_vals[0] <= 0.0:
        raise ValueError("Deficient PCA rank in optimization response matrix")
    rank_tol = 1e-10 * max(1.0, float(s_vals[0]))
    if float(s_vals[k - 1]) <= rank_tol:
        raise ValueError(
            "Deficient rank: singular value[%d]=%.3e <= tol=%.3e"
            % (k - 1, float(s_vals[k - 1]), rank_tol)
        )
    components = np.array(vt[:k], dtype=np.float64, copy=True)
    for comp_i in range(k):
        imax = int(np.argmax(np.abs(components[comp_i])))
        if components[comp_i, imax] < 0.0:
            components[comp_i] *= -1.0
    raw_scores = prof_c @ components.T
    score_mean = raw_scores.mean(axis=0)
    score_std = raw_scores.std(axis=0, ddof=0)
    if not (np.all(np.isfinite(score_mean)) and np.all(np.isfinite(score_std))):
        raise ValueError("Non-finite PCA score statistics")
    if np.any(score_std <= 1e-10):
        raise ValueError("Degenerate PCA score SD detected: %s" % (score_std.tolist(),))
    ev_all = (s_vals ** 2) / float(max(1, n_add - 1))
    total_var = float(np.sum(ev_all))
    if not math.isfinite(total_var) or total_var <= 0.0:
        raise ValueError("Degenerate total variance in optimization response matrix")
    return (
        profile_mean,
        components,
        score_mean,
        score_std,
        np.array(s_vals[:k], dtype=np.float64, copy=True),
        ev_all[:k],
        ev_all[:k] / total_var,
        total_var,
    )


def fit_frozen_jepa_targets(
    grid: OptimizationGrid,
    n_components: int = JEPA_TARGET_DIM,
) -> FrozenJEPATargetEncoder:
    """Fit frozen PCA target encoder strictly on the optimization grid.

    Uses all optimization additives for each context mean ``m(c)`` to fit the
    shared 3-component PCA basis, then projects each additive's leave-one-ligand-out
    profile (averaged over the other ``n_lig - 1`` ligands and all bases) through
    that frozen transform. Fails loudly on deficient rank or degenerate scales.
    """
    k = int(n_components)
    n_add, n_hal, n_lig, _ = grid.yields.shape
    if k < 1 or n_add <= k or n_hal < k or n_lig < 2:
        raise ValueError(
            "Invalid grid shape %s for %d-component LOLO PCA" % (grid.yields.shape, k)
        )
    ctx_mean = grid.yields.mean(axis=0)
    centered_y = grid.yields - ctx_mean[None, ...]
    full_prof = centered_y.mean(axis=(2, 3))
    (
        profile_mean, components, score_mean, score_std,
        s_vals_k, ev_k, ev_ratio_k, total_var,
    ) = _fit_pca_basis(full_prof, k)
    scaled_full_scores = (
        ((full_prof - profile_mean[None, :]) @ components.T) - score_mean[None, :]
    ) / score_std[None, :]
    rid_to_target, rid_to_add, rid_to_lig = _build_lolo_target_maps(
        grid, centered_y, profile_mean, components, score_mean, score_std
    )
    fit_rids = sorted(rid_to_target.keys())
    fit_ids_hash = _sha256_canonical(fit_rids)
    t_hash = _compute_transform_hash(
        grid.halides, grid.additives, grid.ligands, grid.bases,
        profile_mean, components, score_mean, score_std, fit_ids_hash,
    )
    return FrozenJEPATargetEncoder(
        column_order=list(grid.halides),
        additive_order=list(grid.additives),
        ligand_order=list(grid.ligands),
        base_order=list(grid.bases),
        profile_mean=profile_mean,
        components=components,
        score_mean=score_mean,
        score_std=score_std,
        singular_values=s_vals_k,
        explained_variance=ev_k,
        explained_variance_ratio=ev_ratio_k,
        total_variance=total_var,
        full_profile_matrix=full_prof,
        full_scaled_scores=scaled_full_scores,
        fit_reaction_ids=fit_rids,
        fit_ids_hash=fit_ids_hash,
        transform_hash=t_hash,
        rid_to_target=rid_to_target,
        rid_to_additive_id=rid_to_add,
        rid_to_ligand_idx=rid_to_lig,
    )


def load_frozen_jepa_targets(encoder_dir: str) -> FrozenJEPATargetEncoder:
    """Load and hash-verify a previously saved ``FrozenJEPATargetEncoder``."""
    meta_path = os.path.join(encoder_dir, "target_encoder.json")
    npz_path = os.path.join(encoder_dir, "target_encoder.npz")
    with open(meta_path, "r", encoding="utf-8") as handle:
        meta = json.load(handle)
    with np.load(npz_path, allow_pickle=False) as data:
        profile_mean = np.asarray(data["profile_mean"], dtype=np.float64)
        components = np.asarray(data["components"], dtype=np.float64)
        score_mean = np.asarray(data["score_mean"], dtype=np.float64)
        score_std = np.asarray(data["score_std"], dtype=np.float64)
        singular_values = np.asarray(data["singular_values"], dtype=np.float64)
        explained_variance = np.asarray(data["explained_variance"], dtype=np.float64)
        explained_variance_ratio = np.asarray(data["explained_variance_ratio"], dtype=np.float64)
        full_profile_matrix = np.asarray(data["full_profile_matrix"], dtype=np.float64)
        full_scaled_scores = np.asarray(data["full_scaled_scores"], dtype=np.float64)
        rids = np.asarray(data["rids"], dtype=np.int64)
        lolo_targets = np.asarray(data["lolo_targets"], dtype=np.float64)
        add_ids = np.asarray(data["add_ids"], dtype=np.int64)
        lig_ids = np.asarray(data["lig_ids"], dtype=np.int64)

    fit_rids = [int(r) for r in meta["fit_reaction_ids"]]
    fit_ids_hash = _sha256_canonical(fit_rids)
    recomp_hash = _compute_transform_hash(
        meta["column_order"], meta["additive_order"], meta["ligand_order"], meta["base_order"],
        profile_mean, components, score_mean, score_std, fit_ids_hash,
    )
    if recomp_hash != meta["transform_hash"]:
        raise RuntimeError(
            "JEPA target encoder transform_hash mismatch: %s != %s"
            % (recomp_hash, meta["transform_hash"])
        )
    rid_to_target = {int(r): lolo_targets[i].copy() for i, r in enumerate(rids)}
    rid_to_add = {int(r): int(add_ids[i]) for i, r in enumerate(rids)}
    rid_to_lig = {int(r): int(lig_ids[i]) for i, r in enumerate(rids)}
    return FrozenJEPATargetEncoder(
        column_order=list(meta["column_order"]),
        additive_order=list(meta["additive_order"]),
        ligand_order=list(meta["ligand_order"]),
        base_order=list(meta["base_order"]),
        profile_mean=profile_mean,
        components=components,
        score_mean=score_mean,
        score_std=score_std,
        singular_values=singular_values,
        explained_variance=explained_variance,
        explained_variance_ratio=explained_variance_ratio,
        total_variance=float(meta["total_variance"]),
        full_profile_matrix=full_profile_matrix,
        full_scaled_scores=full_scaled_scores,
        fit_reaction_ids=fit_rids,
        fit_ids_hash=fit_ids_hash,
        transform_hash=recomp_hash,
        rid_to_target=rid_to_target,
        rid_to_additive_id=rid_to_add,
        rid_to_ligand_idx=rid_to_lig,
    )


class JEPAAdditivePredictor(nn.Module):
    """Training-only LayerNorm + Linear predictor mapping additive embedding to 3D code."""

    def __init__(self, emb_dim: int, target_dim: int = JEPA_TARGET_DIM) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(int(emb_dim))
        self.proj = nn.Linear(int(emb_dim), int(target_dim))

    def forward(self, additive_emb: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(additive_emb))


def compute_jepa_auxiliary_loss(
    pred_codes: torch.Tensor,
    target_codes: torch.Tensor,
    additive_ids: torch.Tensor,
    var_floor: float = JEPA_VAR_FLOOR,
    var_weight: float = JEPA_VAR_WEIGHT,
    eps: float = JEPA_VAR_EPS,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Compute ``MSE_embedding + var_weight * V`` with additive-grouped variance hinge.

    Returns ``(aux_loss, mse_embedding, var_loss, group_coord_std, n_distinct_additives)``.
    When fewer than 2 distinct additives appear in the minibatch, ``V = 0``.
    """
    if pred_codes.ndim != 2 or target_codes.shape != pred_codes.shape:
        raise ValueError(
            "pred_codes %s and target_codes %s must be matching 2D tensors"
            % (tuple(pred_codes.shape), tuple(target_codes.shape))
        )
    if additive_ids.ndim != 1 or additive_ids.shape[0] != pred_codes.shape[0]:
        raise ValueError("additive_ids must be 1D matching batch size")
    if bool(torch.any(additive_ids < 0).item()):
        raise RuntimeError("Invalid negative additive_id detected in JEPA batch")
    if not (torch.all(torch.isfinite(pred_codes)) and torch.all(torch.isfinite(target_codes))):
        raise RuntimeError("Non-finite values detected in JEPA codes or targets")

    mse_emb = torch.mean((pred_codes - target_codes) ** 2)
    uniq_ids, inv = torch.unique(additive_ids, sorted=True, return_inverse=True)
    n_uniq = int(uniq_ids.numel())
    dim = int(pred_codes.shape[1])

    if n_uniq < 2:
        var_loss = pred_codes.new_zeros(())
        coord_std = pred_codes.new_zeros((dim,))
    else:
        group_sums = pred_codes.new_zeros((n_uniq, dim))
        group_sums.index_add_(0, inv, pred_codes)
        counts = pred_codes.new_zeros((n_uniq, 1))
        counts.index_add_(0, inv, pred_codes.new_ones((pred_codes.shape[0], 1)))
        group_means = group_sums / counts
        centered = group_means - group_means.mean(dim=0, keepdim=True)
        pop_var = (centered ** 2).mean(dim=0)
        coord_std = torch.sqrt(pop_var + float(eps))
        hinge = torch.relu(float(var_floor) - coord_std)
        var_loss = torch.mean(hinge ** 2)

    aux_loss = mse_emb + float(var_weight) * var_loss
    return aux_loss, mse_emb, var_loss, coord_std, n_uniq


@dataclass
class JEPARuntimeContext:
    """Training-only runtime state for J1 (empty/disabled for legacy M0)."""

    enabled: bool = False
    arm_label: str = ""
    weight: float = 0.0
    var_weight: float = JEPA_VAR_WEIGHT
    var_floor: float = JEPA_VAR_FLOOR
    var_eps: float = JEPA_VAR_EPS
    target_transform_hash: str = ""
    stage1_gate_hash: str = ""
    head: Any = None
    target_tbl: Any = None
    add_id_tbl: Any = None
    slot_tbl: Any = None
    encoder_grad_norm_ep0: Any = None

    @property
    def aux_param_count(self) -> int:
        if not self.enabled or self.head is None:
            return 0
        return sum(p.numel() for p in self.head.parameters() if p.requires_grad)

    def fingerprint_fields(self) -> Dict[str, Any]:
        return {
            "arm_label": self.arm_label,
            "jepa_enabled": bool(self.enabled),
            "jepa_aux_weight": float(self.weight),
            "jepa_var_weight": float(self.var_weight),
            "jepa_var_floor": float(self.var_floor),
            "jepa_var_eps": float(self.var_eps),
            "jepa_target_transform_hash": self.target_transform_hash,
            "jepa_stage1_gate_hash": self.stage1_gate_hash,
        }


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_raw_reactant_masks(dataset) -> np.ndarray:
    masks = np.zeros((len(dataset), int(dataset.rmol_max_cnt)), dtype=bool)
    for pos in range(len(dataset)):
        item = dataset[pos]
        masks[pos] = np.asarray(item[2], dtype=bool)
    return masks


def build_jepa_runtime_context(
    args,
    train_ds,
    eval_ds,
    emb_dim: int,
    device: torch.device,
) -> JEPARuntimeContext:
    """Validate Stage 1 gate, load frozen targets, and initialize isolated J1 head.

    When ``--jepa-aux-weight == 0.0``, returns a disabled context with zero
    auxiliary parameters and zero RNG consumption.
    """
    weight = float(getattr(args, "jepa_aux_weight", 0.0))
    arm_label = str(getattr(args, "jepa_arm_label", "") or "")
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError("--jepa-aux-weight must be finite and >= 0.0, got %r" % (weight,))
    if weight == 0.0:
        return JEPARuntimeContext(enabled=False, arm_label=arm_label)
    if args.dataset not in ("bh", "bh_ood"):
        raise ValueError("J1 auxiliary task is supported only for BH/BH OOD, got %r" % (args.dataset,))
    if bool(getattr(args, "final_test", False)):
        raise RuntimeError("J1 pilot refuses final_test=True")

    gate_dir = getattr(args, "jepa_gate_path", None)
    target_dir = getattr(args, "jepa_target_dir", None)
    if not gate_dir or not target_dir:
        raise ValueError(
            "Both --jepa-gate-path and --jepa-target-dir are required when --jepa-aux-weight > 0"
        )
    split_audit_path = os.path.join(os.path.dirname(os.path.abspath(gate_dir)), "split", "split_audit.json")
    expected_commit = getattr(args, "jepa_expected_commit", None) or None
    passed, reasons, _ = evaluate_stage1_gate_from_saved_files(
        gate_dir,
        split_audit_path=split_audit_path,
        expected_commit=expected_commit,
        expected_protocol_hash=compute_protocol_hash(),
    )
    if not passed:
        raise RuntimeError("Stage 1 PASS gate check failed; blocking J1 training: %s" % (reasons,))

    gate_file = os.path.join(gate_dir, "gate.json")
    gate_hash = _file_sha256(gate_file)
    encoder = load_frozen_jepa_targets(target_dir)

    tr_rid_set = {int(r) for r in train_ds.reaction_ids}
    ev_rid_set = {int(r) for r in eval_ds.reaction_ids}
    if tr_rid_set & ev_rid_set:
        raise RuntimeError("Leakage error: train and eval reaction_ids overlap")
    if tr_rid_set != set(encoder.fit_reaction_ids):
        raise RuntimeError(
            "JEPA target encoder fit_reaction_ids do not exactly match training optimization rows"
        )
    if ev_rid_set & set(encoder.fit_reaction_ids):
        raise RuntimeError("Leakage error: JEPA target encoder includes eval reaction_ids")

    r_masks = _extract_raw_reactant_masks(train_ds)
    slots = find_additive_slot_indices(train_ds.rsmi, r_masks)
    max_rid = max(max(tr_rid_set, default=0), max(ev_rid_set, default=0))
    target_tbl, add_id_tbl = encoder.build_lookup_tensors(max_rid, device)
    slot_tbl = torch.full((max_rid + 1,), -1, dtype=torch.long, device=device)
    slot_tbl[torch.as_tensor(train_ds.reaction_ids, dtype=torch.long, device=device)] = torch.as_tensor(
        slots, dtype=torch.long, device=device
    )

    # Isolate head initialization so global RNG matches M0 identically.
    fork_devices = [device.index if device.index is not None else 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(int(args.seed) + JEPA_HEAD_SEED_OFFSET)
        if device.type == "cuda":
            torch.cuda.manual_seed(int(args.seed) + JEPA_HEAD_SEED_OFFSET)
        head = JEPAAdditivePredictor(emb_dim=int(emb_dim), target_dim=encoder.target_dim).to(device)

    return JEPARuntimeContext(
        enabled=True,
        arm_label=arm_label or "J1",
        weight=weight,
        var_weight=float(getattr(args, "jepa_var_weight", JEPA_VAR_WEIGHT)),
        var_floor=float(getattr(args, "jepa_var_floor", JEPA_VAR_FLOOR)),
        var_eps=float(getattr(args, "jepa_var_eps", JEPA_VAR_EPS)),
        target_transform_hash=encoder.transform_hash,
        stage1_gate_hash=gate_hash,
        head=head,
        target_tbl=target_tbl,
        add_id_tbl=add_id_tbl,
        slot_tbl=slot_tbl,
    )


def verify_jepa_resume_payload(ckpt: Dict[str, Any], ctx: JEPARuntimeContext) -> None:
    """Strictly check arm and JEPA auxiliary settings/state when resuming."""
    saved_enabled = bool(ckpt.get("jepa_enabled", False))
    if saved_enabled != bool(ctx.enabled):
        raise RuntimeError("Resume jepa_enabled mismatch: saved=%s current=%s" % (saved_enabled, ctx.enabled))
    saved_arm = str(ckpt.get("arm_label", "") or "")
    if ctx.arm_label and saved_arm and saved_arm != ctx.arm_label:
        raise RuntimeError("Resume arm_label mismatch: saved=%r current=%r" % (saved_arm, ctx.arm_label))
    if not ctx.enabled:
        if ckpt.get("jepa_head_state_dict") is not None:
            raise RuntimeError("Unexpected jepa_head_state_dict found in M0 checkpoint")
        return
    for key, cur_v in (
        ("jepa_aux_weight", ctx.weight),
        ("jepa_var_weight", ctx.var_weight),
        ("jepa_var_floor", ctx.var_floor),
        ("jepa_var_eps", ctx.var_eps),
    ):
        sav_v = float(ckpt.get(key, -1.0))
        if not math.isclose(sav_v, float(cur_v), rel_tol=0.0, abs_tol=1e-12):
            raise RuntimeError("Resume %s mismatch: saved=%r current=%r" % (key, sav_v, cur_v))
    for key, cur_s in (
        ("jepa_target_transform_hash", ctx.target_transform_hash),
        ("jepa_stage1_gate_hash", ctx.stage1_gate_hash),
    ):
        if str(ckpt.get(key, "")) != str(cur_s):
            raise RuntimeError("Resume %s mismatch: saved=%r current=%r" % (key, ckpt.get(key), cur_s))
    head_sd = ckpt.get("jepa_head_state_dict")
    if head_sd is None:
        raise RuntimeError("J1 checkpoint is missing required jepa_head_state_dict")
    ctx.head.load_state_dict(head_sd, strict=True)


def compute_jepa_batch_loss(
    ctx: JEPARuntimeContext,
    net,
    add_emb: torch.Tensor,
    reaction_ids: Sequence[int],
    mse_yield: torch.Tensor,
    check_encoder_grad: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Compute weighted J1 auxiliary loss on live additive embeddings and verify grads."""
    rids_t = torch.as_tensor(reaction_ids, dtype=torch.long, device=add_emb.device)
    if int(rids_t.min().item()) < 0 or int(rids_t.max().item()) >= int(ctx.add_id_tbl.shape[0]):
        raise RuntimeError("Training batch reaction_id out of JEPA table bounds")
    target_codes = ctx.target_tbl[rids_t]
    add_ids = ctx.add_id_tbl[rids_t]
    if bool(torch.any(add_ids < 0).item()) or not bool(torch.all(torch.isfinite(target_codes)).item()):
        raise RuntimeError("Leakage error: non-training reaction_id in JEPA training batch")

    pred_codes = ctx.head(add_emb)
    aux_loss, mse_emb, var_loss, coord_std, n_uniq = compute_jepa_auxiliary_loss(
        pred_codes, target_codes, add_ids,
        var_floor=ctx.var_floor, var_weight=ctx.var_weight, eps=ctx.var_eps,
    )
    weighted_aux = float(ctx.weight) * aux_loss
    if check_encoder_grad:
        target_param = getattr(net.gnn, "bond_input", None)
        enc_param = (
            target_param.weight
            if target_param is not None and hasattr(target_param, "weight")
            else next(p for p in net.gnn.parameters() if p.requires_grad)
        )
        grad = torch.autograd.grad(weighted_aux, enc_param, retain_graph=True, allow_unused=False)[0]
        ctx.encoder_grad_norm_ep0 = float(torch.linalg.vector_norm(grad.detach()).item())

    total_loss = mse_yield + weighted_aux
    raw_std_mean = float(pred_codes.detach().std(dim=0, unbiased=False).mean().item())
    c_std_list = [float(x) for x in coord_std.detach().cpu().tolist()]
    return total_loss, {
        "mse_emb": float(mse_emb.detach().item()),
        "var_loss": float(var_loss.detach().item()),
        "aux_loss": float(aux_loss.detach().item()),
        "weighted_aux": float(weighted_aux.detach().item()),
        "coord_std": c_std_list,
        "code_std_mean": float(np.mean(c_std_list)) if n_uniq >= 2 else float("nan"),
        "raw_code_std_mean": raw_std_mean,
        "n_uniq_add": int(n_uniq),
    }


def summarize_jepa_epoch(
    buckets: List[Dict[str, Any]], mean_mse_yield: float, ctx: JEPARuntimeContext
) -> Dict[str, Any]:
    if not ctx.enabled or not buckets:
        return {}
    w_aux = float(np.mean([b["weighted_aux"] for b in buckets]))
    c_mat = np.asarray([b["coord_std"] for b in buckets if b["n_uniq_add"] >= 2], dtype=np.float64)
    c_means = c_mat.mean(axis=0).tolist() if c_mat.size else [float("nan")] * 3
    return {
        "train_jepa_mse_emb": float(np.mean([b["mse_emb"] for b in buckets])),
        "train_jepa_var_loss": float(np.mean([b["var_loss"] for b in buckets])),
        "train_jepa_aux_loss": float(np.mean([b["aux_loss"] for b in buckets])),
        "train_jepa_weighted_aux_loss": w_aux,
        "train_jepa_code_std_c0": float(c_means[0]),
        "train_jepa_code_std_c1": float(c_means[1]) if len(c_means) > 1 else float("nan"),
        "train_jepa_code_std_c2": float(c_means[2]) if len(c_means) > 2 else float("nan"),
        "train_jepa_code_std_mean": float(np.nanmean(c_means)),
        "train_jepa_batch_raw_code_std_mean": float(np.mean([b["raw_code_std_mean"] for b in buckets])),
        "train_jepa_n_additives_per_batch_mean": float(np.mean([b["n_uniq_add"] for b in buckets])),
        "train_jepa_aux_to_yield_ratio": (
            (w_aux / mean_mse_yield) if (mean_mse_yield and mean_mse_yield > 0.0) else float("nan")
        ),
    }


def lookup_batch_additive_slots(
    ctx: JEPARuntimeContext, reaction_ids: Sequence[int], device: torch.device
) -> torch.Tensor:
    rids_t = torch.as_tensor(reaction_ids, dtype=torch.long, device=device)
    if int(rids_t.min().item()) < 0 or int(rids_t.max().item()) >= int(ctx.slot_tbl.shape[0]):
        raise RuntimeError("Training batch reaction_id out of JEPA slot-table bounds")
    slots = ctx.slot_tbl[rids_t]
    if bool(torch.any(slots < 0).item()):
        raise RuntimeError("Leakage error: non-training reaction_id missing additive slot")
    return slots
