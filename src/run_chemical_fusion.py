"""Single-experiment CLI runner for G16 Chemical Feature Fusion (M0-M7).

Preserves the Step 1 training recipe (Adam lr=1e-3, wd=1e-5, batch 128,
500 epochs, MSE on z-scored targets, MultiStepLR at 400/450 gamma=0.1,
shuffled epochs, no early stopping, last-epoch checkpoint, 30 MC-dropout
passes, prediction clipping) with strict split isolation, BH OOD overlap
removal, training-only descriptor & target normalization, exact resume from
``last_state.pt``, and full provenance logging.
"""

import argparse
import json
import logging
import math
import os
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch

from artifact_io import atomic_output_path
from chemical_features import (
    ChemicalFeatureCache,
    ChemicalFeatureConfig,
    DescriptorScaler,
    ELECTRONIC_DESCRIPTOR_NAMES,
    MoleculeFeatureTable,
    PHYSCHEM_DESCRIPTOR_NAMES,
    gather_batch_chemical_features,
    prepare_partition_features,
)
from chemical_fusion_model import (
    ChemicalFusionConfig,
    ChemicalFusionG16Model,
    EXPERIMENT_CONFIGS,
    build_experiment_config,
)
from d1_isoxazole_hydrogens import (
    D1_DESCRIPTOR_NAMES,
    D1IsoxazoleHExtractor,
    d1_schema_hash,
    extract_d1_for_dataset,
    resolve_d1_routing,
    scan_dataset_has_isoxazole,
)
from jepa_auxiliary import (
    JEPA_VAR_EPS,
    JEPA_VAR_FLOOR,
    JEPA_VAR_WEIGHT,
    JEPARuntimeContext,
    build_jepa_runtime_context,
    compute_jepa_batch_loss,
    hash_row_order,
    hash_state_dict,
    lookup_batch_additive_slots,
    summarize_jepa_epoch,
    verify_jepa_resume_payload,
)
from matched_difference_loss import (
    BHMatchedPairIndex,
    build_bh_matched_pair_index,
    compute_matched_difference_loss,
)
from recipe import target_upper_bound
from role_assignment import detect_ood_additive_overlap, extract_bh_additive_smiles
from run_role_aware import (
    _atomic_csv_dump,
    _atomic_json_dump,
    _load_outer_pool_and_test,
    _resolve_device,
    _smoke_select_bh_ood,
    config_fingerprint,
    fit_training_scaler,
    get_git_provenance,
    make_grouped_additive_folds,
    make_random_inner_folds,
)
from training import _restore_rng, _rng_state
from utils import set_seed
from validation import clip_yields, compute_regression_metrics, enable_mc_dropout

DEFAULT_MILESTONES = (400, 450)
EVAL_STAGE_INNER_GROUPED = "inner_val_grouped"
EVAL_STAGE_INNER_RANDOM = "inner_val_random"
EVAL_STAGE_OUTER_TEST = "outer_test"


class ChemicalFusionSubsetDataset(Dataset):
    """Index-sliced GraphDataset paired with compact molecule-table slot indices."""

    def __init__(
        self,
        base_dataset,
        indices: Sequence[int],
        feature_table: MoleculeFeatureTable,
        r_mol_idx: np.ndarray,
        p_mol_idx: np.ndarray,
        reaction_ids: Sequence[int],
        d1_slot_idx: Optional[np.ndarray] = None,
        d1_flags: Optional[np.ndarray] = None,
    ) -> None:
        self.base = base_dataset
        self.indices = [int(i) for i in indices]
        self.rmol_max_cnt = int(base_dataset.rmol_max_cnt)
        self.pmol_max_cnt = int(base_dataset.pmol_max_cnt)
        self.node_dim = int(base_dataset.rmol_node_attr[0].shape[1])
        self.edge_dim = int(base_dataset.rmol_edge_attr[0].shape[1])
        self.feature_table = feature_table
        self.r_mol_idx = np.asarray(r_mol_idx, dtype=np.int32)
        self.p_mol_idx = np.asarray(p_mol_idx, dtype=np.int32)
        self.reaction_ids = [int(rid) for rid in reaction_ids]
        self.d1_slot_idx = None if d1_slot_idx is None else np.asarray(d1_slot_idx, dtype=np.int64)
        self.d1_flags = None if d1_flags is None else np.asarray(d1_flags, dtype=np.float32)
        self.y = np.asarray([base_dataset.y[i] for i in self.indices], dtype=float)
        self.rsmi = [base_dataset.rsmi[i] for i in self.indices]

        if (self.d1_slot_idx is None) != (self.d1_flags is None):
            raise ValueError("d1_slot_idx and d1_flags must both be set or both be None")
        if self.d1_slot_idx is not None:
            if self.d1_slot_idx.shape != (len(self.indices),):
                raise ValueError("d1_slot_idx shape mismatch: %s" % (self.d1_slot_idx.shape,))
            if self.d1_flags.shape != (len(self.indices), 3):
                raise ValueError("d1_flags shape mismatch: %s" % (self.d1_flags.shape,))

        if self.r_mol_idx.shape != (len(self.indices), self.rmol_max_cnt):
            raise ValueError(
                "r_mol_idx shape %s != expected (%d, %d)"
                % (self.r_mol_idx.shape, len(self.indices), self.rmol_max_cnt)
            )
        if self.p_mol_idx.shape != (len(self.indices), self.pmol_max_cnt):
            raise ValueError(
                "p_mol_idx shape %s != expected (%d, %d)"
                % (self.p_mol_idx.shape, len(self.indices), self.pmol_max_cnt)
            )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple:
        base_item = self.base[self.indices[idx]]
        r_cnt = self.rmol_max_cnt
        p_cnt = self.pmol_max_cnt
        rmols = base_item[:r_cnt]
        pmols = base_item[r_cnt: r_cnt + p_cnt]
        r_dummy = base_item[-4]
        p_dummy = base_item[-3]
        label = float(base_item[-2])
        rsmi = base_item[-1]
        item_tuple = (
            rmols,
            pmols,
            r_dummy,
            p_dummy,
            self.r_mol_idx[idx],
            self.p_mol_idx[idx],
            label,
            rsmi,
            self.reaction_ids[idx],
        )
        if self.d1_slot_idx is not None and self.d1_flags is not None:
            return item_tuple + (int(self.d1_slot_idx[idx]), self.d1_flags[idx])
        return item_tuple


def make_collate_fn(table: MoleculeFeatureTable):
    """Build a DataLoader collate function gathering aligned features from ``table``."""

    def _collate(samples: list) -> Dict[str, Any]:
        r_cnt = len(samples[0][0])
        p_cnt = len(samples[0][1])
        rmols = [Batch.from_data_list([s[0][j] for s in samples]) for j in range(r_cnt)]
        pmols = [Batch.from_data_list([s[1][j] for s in samples]) for j in range(p_cnt)]
        r_mask = torch.as_tensor(np.asarray([s[2] for s in samples], dtype=bool))
        p_mask = torch.as_tensor(np.asarray([s[3] for s in samples], dtype=bool))
        r_idx = np.asarray([s[4] for s in samples], dtype=np.int32)
        p_idx = np.asarray([s[5] for s in samples], dtype=np.int32)
        raw_chem = gather_batch_chemical_features(table, r_idx, p_idx)
        chem_tensors: Dict[str, torch.Tensor] = {}
        for key, arr in raw_chem.items():
            dtype = torch.bool if key.endswith("_valid") else torch.float32
            chem_tensors[key] = torch.as_tensor(arr, dtype=dtype)
        labels = torch.tensor([s[6] for s in samples], dtype=torch.float32)
        out: Dict[str, Any] = {
            "rmols": rmols,
            "pmols": pmols,
            "r_mask": r_mask,
            "p_mask": p_mask,
            "chem_features": chem_tensors,
            "labels": labels,
            "rsmis": [s[7] for s in samples],
            "reaction_ids": [s[8] for s in samples],
        }
        if len(samples[0]) > 9:
            out["d1_slot_idx"] = torch.tensor([s[9] for s in samples], dtype=torch.long)
            out["d1_flags"] = torch.as_tensor(np.asarray([s[10] for s in samples], dtype=np.float32))
        return out

    return _collate


def _batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    chem_dev = {k: v.to(device, non_blocking=True) for k, v in batch["chem_features"].items()}
    out: Dict[str, Any] = {
        "rmols": [g.to(device, non_blocking=True) for g in batch["rmols"]],
        "pmols": [g.to(device, non_blocking=True) for g in batch["pmols"]],
        "r_mask": batch["r_mask"].to(device, non_blocking=True),
        "p_mask": batch["p_mask"].to(device, non_blocking=True),
        "chem_features": chem_dev,
        "labels": batch["labels"].to(device, non_blocking=True),
        "rsmis": batch["rsmis"],
        "reaction_ids": batch["reaction_ids"],
    }
    if "d1_slot_idx" in batch:
        out["d1_slot_idx"] = batch["d1_slot_idx"].to(device, non_blocking=True)
        out["d1_flags"] = batch["d1_flags"].to(device, non_blocking=True)
    return out


def _extract_side_masks(dataset, indices: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Read reactant and product boolean dummy masks directly from a GraphDataset."""
    r_masks = np.zeros((len(indices), dataset.rmol_max_cnt), dtype=bool)
    p_masks = np.zeros((len(indices), dataset.pmol_max_cnt), dtype=bool)
    for pos, row_idx in enumerate(indices):
        item = dataset[row_idx]
        r_masks[pos] = np.asarray(item[-4], dtype=bool)
        p_masks[pos] = np.asarray(item[-3], dtype=bool)
    return r_masks, p_masks


def _verify_zero_ood_overlap(
    train_rsmis: Sequence[str], test_rsmis: Sequence[str], context: str
) -> None:
    """Assert strictly zero shared canonical additives between OOD train and test rows."""
    tr_adds = {extract_bh_additive_smiles(r) for r in train_rsmis}
    te_adds = {extract_bh_additive_smiles(r) for r in test_rsmis}
    shared = sorted(tr_adds & te_adds)
    if shared:
        raise RuntimeError(
            "OOD additive leakage detected in %s: %d shared additives: %s"
            % (context, len(shared), shared)
        )


def _select_split_indices(args, pool, test_ds, is_bh_ood: bool) -> Dict[str, Any]:
    """Lock outer test set, clean BH OOD overlap, and build deterministic inner folds."""
    pool_indices = list(range(len(pool)))
    overlap_info = None
    if is_bh_ood:
        overlap_info = detect_ood_additive_overlap(pool.rsmi, test_ds.rsmi)
        excluded = set(overlap_info["excluded_train_indices"])
        pool_indices = [i for i in pool_indices if i not in excluded]
        clean_rsmis_check = [pool.rsmi[i] for i in pool_indices]
        _verify_zero_ood_overlap(clean_rsmis_check, test_ds.rsmi, "clean_outer_pool_vs_test")

    if getattr(args, "smoke", False):
        if args.final_test:
            raise ValueError("--smoke cannot be combined with --final-test")
        max_pool = min(len(pool_indices), int(getattr(args, "smoke_train_rows", 64)))
        max_test = min(len(test_ds), int(getattr(args, "smoke_test_rows", 32)))
        if is_bh_ood:
            pool_indices = _smoke_select_bh_ood(pool.rsmi, pool_indices, max_pool)
        else:
            pool_indices = pool_indices[:max_pool]
        test_indices = list(range(max_test))
    else:
        test_indices = list(range(len(test_ds)))

    fold_additives: Optional[Dict[int, List[str]]] = None
    if args.final_test:
        train_indices = list(pool_indices)
        eval_base = test_ds
        eval_indices = test_indices
        eval_kind = EVAL_STAGE_OUTER_TEST
    else:
        clean_rsmis = [pool.rsmi[i] for i in pool_indices]
        if is_bh_ood:
            folds, fold_additives = make_grouped_additive_folds(
                clean_rsmis, n_folds=int(args.n_folds)
            )
        else:
            folds = make_random_inner_folds(
                len(pool_indices), n_folds=int(args.n_folds), seed=int(args.cv_seed)
            )
        if not (0 <= int(args.fold) < len(folds)):
            raise ValueError("--fold must lie in [0, %d), got %d" % (len(folds), int(args.fold)))
        val_pos = set(folds[int(args.fold)])
        train_indices = [
            pool_indices[p] for p in range(len(pool_indices)) if p not in val_pos
        ]
        eval_indices = [pool_indices[p] for p in folds[int(args.fold)]]
        eval_base = pool
        eval_kind = EVAL_STAGE_INNER_GROUPED if is_bh_ood else EVAL_STAGE_INNER_RANDOM

    return {
        "pool_indices": pool_indices,
        "train_indices": train_indices,
        "eval_base": eval_base,
        "eval_indices": eval_indices,
        "eval_kind": eval_kind,
        "overlap_info": overlap_info,
        "fold_additives": fold_additives,
    }


def _load_or_init_cache(
    feature_cfg: ChemicalFeatureConfig, cache_dir: Optional[str]
) -> Tuple[ChemicalFeatureCache, Optional[str]]:
    cache = ChemicalFeatureCache(config=feature_cfg, cache_dir=cache_dir)
    if not cache_dir:
        return cache, None
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(
        cache_dir, "chemical_features_%s.npz" % feature_cfg.cache_key()
    )
    if os.path.isfile(cache_path):
        cache.load_disk_cache(cache_path)
    return cache, cache_path


def _extract_split_features(
    args,
    pool,
    eval_base,
    train_indices: Sequence[int],
    eval_indices: Sequence[int],
    model_cfg: ChemicalFusionConfig,
) -> Dict[str, Any]:
    """Compute canonical-SMILES features and fit descriptor scalers strictly on training rows."""
    t_start = time.perf_counter()
    tr_rsmis = [pool.rsmi[i] for i in train_indices]
    ev_rsmis = [eval_base.rsmi[i] for i in eval_indices]
    tr_r_masks, tr_p_masks = _extract_side_masks(pool, train_indices)
    ev_r_masks, ev_p_masks = _extract_side_masks(eval_base, eval_indices)

    need_features = model_cfg.fusion_enabled or bool(getattr(args, "audit_coverage", False))
    if not need_features:
        empty_tbl = MoleculeFeatureTable(
            canonical_smiles=["<PAD>"],
            morgan=None,
            morgan_valid=None,
            physchem=None,
            physchem_valid=None,
            electronic=None,
            electronic_valid=None,
        )
        tr_zero_r = np.zeros((len(train_indices), pool.rmol_max_cnt), dtype=np.int32)
        tr_zero_p = np.zeros((len(train_indices), pool.pmol_max_cnt), dtype=np.int32)
        ev_zero_r = np.zeros((len(eval_indices), eval_base.rmol_max_cnt), dtype=np.int32)
        ev_zero_p = np.zeros((len(eval_indices), eval_base.pmol_max_cnt), dtype=np.int32)
        train_ds = ChemicalFusionSubsetDataset(
            pool, train_indices, empty_tbl, tr_zero_r, tr_zero_p, train_indices
        )
        eval_ds = ChemicalFusionSubsetDataset(
            eval_base, eval_indices, empty_tbl, ev_zero_r, ev_zero_p, eval_indices
        )
        return {
            "train_ds": train_ds,
            "eval_ds": eval_ds,
            "physchem_scaler": None,
            "electronic_scaler": None,
            "coverage": {"audited": False, "train": None, "eval": None},
            "feature_extraction_sec": time.perf_counter() - t_start,
        }

    feature_cfg = model_cfg.to_feature_config()
    cache, cache_path = _load_or_init_cache(
        feature_cfg, getattr(args, "feature_cache_dir", None)
    )
    # FIT scalers strictly on unique canonical molecules from train_ds ONLY.
    tr_pack = prepare_partition_features(
        tr_rsmis,
        pool.rmol_max_cnt,
        pool.pmol_max_cnt,
        feature_cfg,
        cache,
        r_masks=tr_r_masks,
        p_masks=tr_p_masks,
        fit_scalers=True,
    )
    # TRANSFORM eval_ds with training-fitted scalers (fit_scalers=False).
    ev_pack = prepare_partition_features(
        ev_rsmis,
        eval_base.rmol_max_cnt,
        eval_base.pmol_max_cnt,
        feature_cfg,
        cache,
        r_masks=ev_r_masks,
        p_masks=ev_p_masks,
        physchem_scaler=tr_pack["physchem_scaler"],
        electronic_scaler=tr_pack["electronic_scaler"],
        fit_scalers=False,
    )
    if cache_path is not None:
        cache.save_disk_cache(cache_path)

    train_ds = ChemicalFusionSubsetDataset(
        pool,
        train_indices,
        tr_pack["table"],
        tr_pack["r_mol_idx"],
        tr_pack["p_mol_idx"],
        train_indices,
    )
    eval_ds = ChemicalFusionSubsetDataset(
        eval_base,
        eval_indices,
        ev_pack["table"],
        ev_pack["r_mol_idx"],
        ev_pack["p_mol_idx"],
        eval_indices,
    )
    coverage = {
        "audited": True,
        "cache_hits": int(cache.hits),
        "cache_misses": int(cache.misses),
        "n_cached_unique_molecules": len(cache),
        "train": tr_pack["coverage"],
        "eval": ev_pack["coverage"],
    }
    return {
        "train_ds": train_ds,
        "eval_ds": eval_ds,
        "physchem_scaler": tr_pack["physchem_scaler"],
        "electronic_scaler": tr_pack["electronic_scaler"],
        "coverage": coverage,
        "feature_extraction_sec": time.perf_counter() - t_start,
    }


def prepare_chemical_fusion_datasets(args, model_cfg: ChemicalFusionConfig) -> Dict[str, Any]:
    """Build leakage-free train/eval datasets, scalers, split audit, and coverage report."""
    pool, test_ds = _load_outer_pool_and_test(args.input)
    is_bh_ood = args.dataset == "bh_ood" or (
        args.dataset == "bh" and str(args.split_name).lower().startswith("test")
    )
    split_pack = _select_split_indices(args, pool, test_ds, is_bh_ood)
    train_indices = split_pack["train_indices"]
    eval_base = split_pack["eval_base"]
    eval_indices = split_pack["eval_indices"]

    # Double-check zero additive overlap on inner grouped validation split as well.
    if is_bh_ood:
        tr_rsmis = [pool.rsmi[i] for i in train_indices]
        ev_rsmis = [eval_base.rsmi[i] for i in eval_indices]
        _verify_zero_ood_overlap(tr_rsmis, ev_rsmis, split_pack["eval_kind"])

    # Also check disjoint row indices for inner validation.
    if not args.final_test and set(train_indices) & set(eval_indices):
        raise RuntimeError("Train and inner validation row indices overlap")

    feat_pack = _extract_split_features(
        args, pool, eval_base, train_indices, eval_indices, model_cfg
    )
    d1_meta = _attach_d1_features(
        args, pool, eval_base, train_indices, eval_indices,
        feat_pack["train_ds"], feat_pack["eval_ds"],
    )
    split_meta = {
        "dataset": args.dataset,
        "split_name": args.split_name,
        "input_dir": os.path.abspath(args.input),
        "final_test": bool(args.final_test),
        "evaluation_stage": split_pack["eval_kind"],
        "fold": None if args.final_test else int(args.fold),
        "n_folds": int(args.n_folds),
        "cv_seed": int(args.cv_seed),
        "outer_test_locked": True,
        "n_outer_pool_original": len(pool),
        "n_outer_pool_clean": len(split_pack["pool_indices"]),
        "n_train": len(train_indices),
        "n_eval": len(eval_indices),
        "n_outer_test_total": len(test_ds),
        "ood_overlap_audit": split_pack["overlap_info"],
        "zero_shared_additives_verified": bool(is_bh_ood),
        "fold_additives": split_pack["fold_additives"],
        "smoke": bool(getattr(args, "smoke", False)),
        "d1_meta": d1_meta,
    }
    feat_pack["split_meta"] = split_meta
    feat_pack["d1_meta"] = d1_meta
    return feat_pack


def _resolve_d1_state(args) -> Dict[str, Any]:
    d1_req = bool(getattr(args, "d1_isoxazole_h", False))
    routing = resolve_d1_routing(args.dataset, d1_req)
    req_override = str(getattr(args, "d1_requested_arm", "") or "").strip().upper()
    if req_override:
        if req_override not in ("M0", "D1"):
            raise ValueError("--d1-requested-arm must be M0 or D1, got %r" % (req_override,))
        if (req_override == "D1") != d1_req:
            raise ValueError("--d1-requested-arm=%s conflicts with --d1-isoxazole-h=%s" % (req_override, d1_req))
        routing["requested_arm"] = req_override
    return routing


def _attach_d1_features(
    args,
    pool,
    eval_base,
    train_indices: Sequence[int],
    eval_indices: Sequence[int],
    train_ds: ChemicalFusionSubsetDataset,
    eval_ds: ChemicalFusionSubsetDataset,
) -> Dict[str, Any]:
    routing = _resolve_d1_state(args)
    if not bool(getattr(args, "d1_isoxazole_h", False)):
        return {
            **routing,
            "d1_descriptor_order": [],
            "d1_schema_hash": "",
            "train_coverage_ratio": None,
            "eval_coverage_ratio": None,
        }
    if not routing["d1_active"]:
        tr_scan = scan_dataset_has_isoxazole([pool.rsmi[i] for i in train_indices])
        ev_scan = scan_dataset_has_isoxazole([eval_base.rsmi[i] for i in eval_indices])
        if tr_scan["has_isoxazole"] or ev_scan["has_isoxazole"]:
            raise RuntimeError(
                "Suzuki bypass check failed: unexpected aromatic isoxazole found (train=%s, eval=%s)"
                % (tr_scan["isoxazole_matching_tokens"], ev_scan["isoxazole_matching_tokens"])
            )
        return {
            **routing,
            "d1_descriptor_order": [],
            "d1_schema_hash": d1_schema_hash(),
            "suzuki_scan_train": tr_scan,
            "suzuki_scan_eval": ev_scan,
            "train_coverage_ratio": 0.0,
            "eval_coverage_ratio": 0.0,
        }
    ext = D1IsoxazoleHExtractor()
    tr_d1 = extract_d1_for_dataset(pool, train_indices, extractor=ext, verify_graph_h=True)
    ev_d1 = extract_d1_for_dataset(eval_base, eval_indices, extractor=ext, verify_graph_h=True)
    train_ds.d1_slot_idx = tr_d1["slot_idx"]
    train_ds.d1_flags = tr_d1["flags"]
    eval_ds.d1_slot_idx = ev_d1["slot_idx"]
    eval_ds.d1_flags = ev_d1["flags"]
    return {
        **routing,
        "d1_descriptor_order": list(D1_DESCRIPTOR_NAMES),
        "d1_schema_hash": tr_d1["schema_hash"],
        "train_coverage_ratio": tr_d1["coverage_ratio"],
        "eval_coverage_ratio": ev_d1["coverage_ratio"],
        "train_n_unique_additives": tr_d1["n_unique_additives"],
        "eval_n_unique_additives": ev_d1["n_unique_additives"],
        "train_n_graph_h_verified_unique": tr_d1["n_graph_h_verified_unique"],
        "eval_n_graph_h_verified_unique": ev_d1["n_graph_h_verified_unique"],
        "train_additive_rows": tr_d1["additive_rows"],
        "eval_additive_rows": ev_d1["additive_rows"],
    }


def build_model_config_from_args(
    args, node_dim: int, edge_dim: int
) -> ChemicalFusionConfig:
    """Build validated ``ChemicalFusionConfig`` for one of ``M0``-``M7``."""
    routing = _resolve_d1_state(args)
    if routing["d1_active"] and str(args.experiment_id).strip().upper() != "M0":
        raise ValueError("D1 requires base architecture M0 (got %r)" % (args.experiment_id,))
    return build_experiment_config(
        args.experiment_id,
        node_in_feats=int(node_dim),
        edge_in_feats=int(edge_dim),
        encoder=str(args.encoder),
        num_layer=int(args.depth),
        emb_dim=int(args.hidden),
        drop_ratio=float(args.dropout),
        morgan_dim=int(args.morgan_dim),
        morgan_hidden=int(args.morgan_hidden),
        morgan_radius=int(args.morgan_radius),
        morgan_include_chirality=not bool(getattr(args, "no_morgan_chirality", False)),
        physchem_hidden=int(args.physchem_hidden),
        physchem_include_mask=not bool(getattr(args, "no_descriptor_mask", False)),
        electronic_hidden=int(args.electronic_hidden),
        electronic_include_mask=not bool(getattr(args, "no_descriptor_mask", False)),
        fusion_init_alpha=float(args.fusion_init_alpha),
        fusion_dropout=float(args.fusion_dropout),
        use_d1_isoxazole_h=bool(routing["d1_active"]),
    )


def _serialize_scalers(
    physchem_scaler: Optional[DescriptorScaler],
    electronic_scaler: Optional[DescriptorScaler],
) -> Dict[str, Optional[Dict[str, Any]]]:
    return {
        "physchem": physchem_scaler.to_dict() if physchem_scaler is not None else None,
        "electronic": electronic_scaler.to_dict() if electronic_scaler is not None else None,
    }


def _save_checkpoint(
    path: str,
    net: ChemicalFusionG16Model,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.MultiStepLR,
    epochs_completed: int,
    y_mean: float,
    y_std: float,
    scalers: Dict[str, Optional[Dict[str, Any]]],
    feature_config: Dict[str, Any],
    fp: str,
    seed: int,
    provenance: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Atomically write complete checkpoint with scalers, optimizer, scheduler, and RNG."""
    payload: Dict[str, Any] = {
        "epoch": max(0, int(epochs_completed) - 1),
        "epochs_completed": int(epochs_completed),
        "model_state_dict": net.state_dict(),
        "model_config": net.config,
        "feature_config": feature_config,
        "descriptor_scalers": scalers,
        "target_scaler": {"mean": float(y_mean), "std": float(y_std)},
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scheduler_type": "multistep",
        "rng": _rng_state(),
        "config_fingerprint": fp,
        "seed": int(seed),
        "provenance": provenance,
    }
    if extra:
        payload.update(extra)
    with atomic_output_path(path) as tmp:
        torch.save(payload, tmp)


def load_chemical_fusion_checkpoint(
    checkpoint_path: str,
    device: str = "cpu",
    expected_config: Optional[Dict[str, Any]] = None,
    allow_legacy_g16: bool = False,
) -> Tuple[ChemicalFusionG16Model, Dict[str, Any], Dict[str, Optional[DescriptorScaler]]]:
    """Load checkpoint, validate architecture & descriptor scalers, and restore weights."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    saved_cfg = ckpt.get("model_config")
    net = ChemicalFusionG16Model.from_config(saved_cfg)
    if expected_config is not None:
        exp_net_cfg = ChemicalFusionConfig.from_dict(expected_config)
        ChemicalFusionG16Model(exp_net_cfg).verify_checkpoint_config(
            saved_cfg, allow_legacy_g16=allow_legacy_g16
        )
    net.verify_checkpoint_config(saved_cfg, allow_legacy_g16=True)

    scalers_raw = ckpt.get("descriptor_scalers") or {}
    restored_scalers: Dict[str, Optional[DescriptorScaler]] = {
        "physchem": None,
        "electronic": None,
    }
    if net.cfg.use_physchem:
        p_raw = scalers_raw.get("physchem")
        if p_raw is None:
            raise RuntimeError("Checkpoint missing fitted 'physchem' descriptor scaler")
        p_scaler = DescriptorScaler.from_dict(p_raw)
        p_scaler.verify_compatible(
            {"feature_group": "physchem", "descriptor_names": PHYSCHEM_DESCRIPTOR_NAMES,
             "descriptor_ordering": list(range(len(PHYSCHEM_DESCRIPTOR_NAMES)))}
        )
        restored_scalers["physchem"] = p_scaler
    if net.cfg.use_electronic:
        e_raw = scalers_raw.get("electronic")
        if e_raw is None:
            raise RuntimeError("Checkpoint missing fitted 'electronic' descriptor scaler")
        e_scaler = DescriptorScaler.from_dict(e_raw)
        e_scaler.verify_compatible(
            {"feature_group": "electronic", "descriptor_names": ELECTRONIC_DESCRIPTOR_NAMES,
             "descriptor_ordering": list(range(len(ELECTRONIC_DESCRIPTOR_NAMES)))}
        )
        restored_scalers["electronic"] = e_scaler

    net.load_state_dict(ckpt["model_state_dict"], strict=True)
    net.to(device)
    return net, ckpt, restored_scalers


def _collect_environment_info(device: torch.device, provenance: Dict[str, Any]) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": str(device),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cpu_count": os.cpu_count(),
        "git_commit": provenance.get("git_commit"),
        "git_dirty": provenance.get("git_dirty"),
        "code_sha256": provenance.get("code_sha256"),
    }
    try:
        import rdkit

        info["rdkit"] = rdkit.__version__
    except Exception:
        info["rdkit"] = "unknown"
    try:
        import torch_geometric

        info["torch_geometric"] = torch_geometric.__version__
    except Exception:
        info["torch_geometric"] = "unknown"
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        info["gpu_name"] = torch.cuda.get_device_name(device)
        info["gpu_vram_gb"] = round(float(props.total_memory) / (1024 ** 3), 2)
    return info


def _validate_difference_loss_weight(args) -> float:
    weight = float(getattr(args, "difference_loss_weight", 0.0))
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError(
            "--difference-loss-weight must be finite and >= 0.0, got %r" % (weight,)
        )
    if weight > 0.0 and args.dataset not in ("bh", "bh_ood"):
        raise ValueError(
            "--difference-loss-weight > 0 is currently supported only for BH/BH OOD, got %r"
            % (args.dataset,)
        )
    return weight


def _build_train_pair_tables(
    args,
    train_ds: ChemicalFusionSubsetDataset,
    eval_ds: ChemicalFusionSubsetDataset,
    device: torch.device,
    diff_weight: float,
) -> Tuple[Optional[BHMatchedPairIndex], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    if diff_weight <= 0.0:
        return None, None
    if not args.final_test and (set(train_ds.reaction_ids) & set(eval_ds.reaction_ids)):
        raise RuntimeError("Leakage error: train and eval reaction_ids overlap")
    max_rid = max(
        max(train_ds.reaction_ids, default=0),
        max(eval_ds.reaction_ids, default=0),
    )
    pair_index = build_bh_matched_pair_index(
        train_ds.rsmi, train_ds.reaction_ids, min_reaction_id_capacity=max_rid
    )
    return pair_index, pair_index.build_lookup_tensors(device)


def _compute_batch_loss_and_pairs(
    pred: torch.Tensor,
    target_scaled: torch.Tensor,
    loss_fn: torch.nn.Module,
    reaction_ids: Sequence[int],
    diff_loss_weight: float,
    pair_tables: Optional[Tuple[torch.Tensor, torch.Tensor]],
    unique_pairs_epoch: set,
) -> Tuple[torch.Tensor, float, float, float, int]:
    mse_loss = loss_fn(pred, target_scaled)
    mse_val = float(mse_loss.detach().item())
    if diff_loss_weight <= 0.0 or pair_tables is None:
        return mse_loss, mse_val, 0.0, 0.0, 0
    ctx_tbl, add_tbl = pair_tables
    rids_t = torch.as_tensor(reaction_ids, dtype=torch.long, device=pred.device)
    if int(rids_t.min().item()) < 0 or int(rids_t.max().item()) >= int(ctx_tbl.shape[0]):
        raise RuntimeError("Training batch reaction_id out of pair-table bounds")
    ctx_ids = ctx_tbl[rids_t]
    add_ids = add_tbl[rids_t]
    if not bool(torch.all(ctx_ids >= 0).item()):
        raise RuntimeError("Leakage error: non-training reaction_id in training batch")
    diff_loss, n_pairs, idx_i, idx_j = compute_matched_difference_loss(
        pred, target_scaled, ctx_ids, add_ids
    )
    diff_val = float(diff_loss.detach().item()) if n_pairs > 0 else float("nan")
    weighted_val = float(diff_loss_weight) * diff_val if n_pairs > 0 else 0.0
    total_loss = mse_loss + float(diff_loss_weight) * diff_loss if n_pairs > 0 else mse_loss
    if n_pairs > 0:
        rids_np = [int(r) for r in reaction_ids]
        for a, b in zip(idx_i.detach().cpu().tolist(), idx_j.detach().cpu().tolist()):
            ra, rb = rids_np[a], rids_np[b]
            unique_pairs_epoch.add((ra, rb) if ra < rb else (rb, ra))
    return total_loss, mse_val, diff_val, weighted_val, n_pairs


def _summarize_epoch_aux_stats(
    mse_losses: List[float],
    diff_losses: List[float],
    weighted_diffs: List[float],
    batch_pair_counts: List[int],
    n_unique_pairs: int,
    diff_loss_weight: float,
) -> Dict[str, Any]:
    n_batches = len(batch_pair_counts)
    zero_batches = sum(1 for c in batch_pair_counts if c == 0)
    mean_mse = float(np.mean(mse_losses)) if mse_losses else float("nan")
    mean_diff = float(np.mean(diff_losses)) if diff_losses else float("nan")
    mean_wdiff = float(np.mean(weighted_diffs)) if weighted_diffs else 0.0
    ratio = (mean_wdiff / mean_mse) if (mean_mse and mean_mse > 0.0) else float("nan")
    return {
        "train_mse_loss": mean_mse,
        "train_diff_loss": mean_diff if diff_loss_weight > 0.0 else 0.0,
        "train_weighted_diff_loss": mean_wdiff,
        "train_diff_to_mse_ratio": ratio,
        "mean_pairs_per_batch": float(np.mean(batch_pair_counts)) if n_batches else 0.0,
        "total_pairs_in_epoch": int(sum(batch_pair_counts)),
        "pct_zero_pair_batches": (100.0 * zero_batches / n_batches) if n_batches else 0.0,
        "n_unique_matched_pairs_epoch": int(n_unique_pairs),
        "n_batches": n_batches,
        "n_zero_pair_batches": zero_batches,
    }


def _forward_model_batch(
    net: ChemicalFusionG16Model,
    batch: Dict[str, Any],
    return_diagnostics: bool = False,
    additive_slot_idx: Optional[torch.Tensor] = None,
    return_additive_embedding: bool = False,
):
    d1_kwargs: Dict[str, Any] = {}
    if net.d1_proj is not None:
        d1_kwargs["d1_flags"] = batch["d1_flags"]
        d1_kwargs["additive_slot_idx"] = batch["d1_slot_idx"]
    elif additive_slot_idx is not None:
        d1_kwargs["additive_slot_idx"] = additive_slot_idx
    return net(
        batch["rmols"],
        batch["pmols"],
        batch["r_mask"],
        batch["p_mask"],
        chem_features=batch["chem_features"],
        return_diagnostics=return_diagnostics,
        return_additive_embedding=return_additive_embedding,
        **d1_kwargs,
    )


def _train_one_epoch(
    net: ChemicalFusionG16Model,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    y_mean: float,
    y_std: float,
    diff_loss_weight: float = 0.0,
    pair_tables: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    jepa_ctx: Optional[JEPARuntimeContext] = None,
    record_row_order: bool = False,
) -> Tuple[float, Dict[str, Optional[float]], Dict[str, Any]]:
    net.train()
    losses: List[float] = []
    mse_losses: List[float] = []
    diff_losses: List[float] = []
    weighted_diffs: List[float] = []
    batch_pair_counts: List[int] = []
    unique_pairs_epoch: set = set()
    jepa_buckets: List[Dict[str, Any]] = []
    ep_rids_seen: List[int] = []
    labels_all: List[float] = []
    preds_all: List[float] = []
    d1_grad_ep0: Optional[float] = None
    jepa_on = jepa_ctx is not None and jepa_ctx.enabled

    for b_idx, raw_batch in enumerate(loader):
        if record_row_order:
            ep_rids_seen.extend(int(r) for r in raw_batch["reaction_ids"])
        batch = _batch_to_device(raw_batch, device)
        target_scaled = (batch["labels"] - y_mean) / y_std
        if jepa_on:
            slots = lookup_batch_additive_slots(jepa_ctx, batch["reaction_ids"], device)
            pred, add_emb = _forward_model_batch(
                net, batch, return_diagnostics=False,
                additive_slot_idx=slots, return_additive_embedding=True,
            )
            loss, mse_v, diff_v, wdiff_v, n_pairs = _compute_batch_loss_and_pairs(
                pred, target_scaled, loss_fn, batch["reaction_ids"],
                diff_loss_weight, pair_tables, unique_pairs_epoch,
            )
            loss, j_stats = compute_jepa_batch_loss(
                jepa_ctx, net, add_emb, batch["reaction_ids"], loss,
                check_encoder_grad=(record_row_order and b_idx == 0),
            )
            jepa_buckets.append(j_stats)
        else:
            pred = _forward_model_batch(net, batch, return_diagnostics=False)
            loss, mse_v, diff_v, wdiff_v, n_pairs = _compute_batch_loss_and_pairs(
                pred, target_scaled, loss_fn, batch["reaction_ids"],
                diff_loss_weight, pair_tables, unique_pairs_epoch,
            )
        optimizer.zero_grad()
        loss.backward()
        if record_row_order and b_idx == 0 and net.d1_proj is not None and net.d1_proj.weight.grad is not None:
            d1_grad_ep0 = float(net.d1_proj.weight.grad.detach().norm().item())
        optimizer.step()

        losses.append(float(loss.detach().item()))
        mse_losses.append(mse_v)
        if math.isfinite(diff_v):
            diff_losses.append(diff_v)
        weighted_diffs.append(wdiff_v)
        batch_pair_counts.append(n_pairs)
        labels_all.extend(batch["labels"].detach().cpu().tolist())
        preds_all.extend((pred.detach() * y_std + y_mean).cpu().tolist())

    metrics = compute_regression_metrics(labels_all, preds_all)
    aux_stats = _summarize_epoch_aux_stats(
        mse_losses, diff_losses, weighted_diffs, batch_pair_counts,
        len(unique_pairs_epoch), diff_loss_weight,
    )
    if jepa_on:
        aux_stats.update(summarize_jepa_epoch(jepa_buckets, aux_stats["train_mse_loss"], jepa_ctx))
    if d1_grad_ep0 is not None:
        aux_stats["d1_proj_grad_norm_ep0"] = d1_grad_ep0
    if net.d1_proj is not None:
        aux_stats["d1_proj_weight_norm"] = float(net.d1_proj.weight.detach().norm().item())
    if record_row_order:
        aux_stats["first_epoch_row_order_hash"] = hash_row_order(ep_rids_seen)
    return float(np.mean(losses)), metrics, aux_stats


def _accumulate_fusion_diag(
    diag: Dict[str, Any],
    side_key: str,
    buckets: Dict[Tuple[str, str], List[float]],
) -> None:
    side_map = diag.get(side_key) or {}
    for branch, stats in side_map.items():
        buckets[(side_key, branch)].append(float(stats["mean_rel_norm"].item()))
        buckets[(side_key + "_agg", branch)].append(float(stats["agg_norm_ratio"].item()))


def _evaluate_deterministic(
    net: ChemicalFusionG16Model,
    loader: DataLoader,
    device: torch.device,
    y_mean: float,
    y_std: float,
    loss_fn: Optional[torch.nn.Module] = None,
    collect_diagnostics: bool = False,
) -> Dict[str, Any]:
    net.eval()
    losses: List[float] = []
    labels_all: List[float] = []
    preds_all: List[float] = []
    rsmis_all: List[str] = []
    rids_all: List[int] = []
    n_real_r: List[int] = []
    n_real_p: List[int] = []
    diag_buckets: Dict[Tuple[str, str], List[float]] = {}

    with torch.no_grad():
        for raw_batch in loader:
            batch = _batch_to_device(raw_batch, device)
            if collect_diagnostics:
                pred, diag = _forward_model_batch(net, batch, return_diagnostics=True)
                for side in ("reactant_fusion", "product_fusion"):
                    for bname in (diag.get(side) or {}):
                        diag_buckets.setdefault((side, bname), [])
                        diag_buckets.setdefault((side + "_agg", bname), [])
                    _accumulate_fusion_diag(diag, side, diag_buckets)
            else:
                pred = _forward_model_batch(net, batch, return_diagnostics=False)
            if loss_fn is not None:
                scaled_y = (batch["labels"] - y_mean) / y_std
                losses.append(float(loss_fn(pred, scaled_y).item()))
            labels_all.extend(batch["labels"].cpu().tolist())
            preds_all.extend((pred * y_std + y_mean).cpu().tolist())
            rsmis_all.extend(batch["rsmis"])
            rids_all.extend(batch["reaction_ids"])
            n_real_r.extend(batch["r_mask"].sum(dim=1).cpu().tolist())
            n_real_p.extend(batch["p_mask"].sum(dim=1).cpu().tolist())

    branch_summary: Dict[str, Dict[str, float]] = {}
    for branch in (net.fusion.enabled_branches() if net.fusion is not None else ()):
        r_vals = diag_buckets.get(("reactant_fusion", branch), [])
        p_vals = diag_buckets.get(("product_fusion", branch), [])
        r_agg = diag_buckets.get(("reactant_fusion_agg", branch), [])
        p_agg = diag_buckets.get(("product_fusion_agg", branch), [])
        branch_summary[branch] = {
            "reactant_mean_rel_norm": float(np.mean(r_vals)) if r_vals else np.nan,
            "reactant_agg_norm_ratio": float(np.mean(r_agg)) if r_agg else np.nan,
            "product_mean_rel_norm": float(np.mean(p_vals)) if p_vals else np.nan,
            "product_agg_norm_ratio": float(np.mean(p_agg)) if p_agg else np.nan,
        }

    return {
        "loss": float(np.mean(losses)) if losses else None,
        "metrics": compute_regression_metrics(labels_all, preds_all),
        "labels": labels_all,
        "preds": preds_all,
        "rsmis": rsmis_all,
        "reaction_ids": rids_all,
        "n_real_reactants": n_real_r,
        "n_real_products": n_real_p,
        "fusion_rel_norms": branch_summary,
    }


def _evaluate_mc_dropout(
    net: ChemicalFusionG16Model,
    loader: DataLoader,
    device: torch.device,
    passes: int,
    y_mean: float,
    y_std: float,
    y_max: Optional[float],
) -> Tuple[List[float], Dict[str, Optional[float]]]:
    labels_all: List[float] = []
    preds_all: List[float] = []
    enable_mc_dropout(net)
    try:
        with torch.no_grad():
            for raw_batch in loader:
                batch = _batch_to_device(raw_batch, device)
                stack = [
                    _forward_model_batch(net, batch, return_diagnostics=False)
                    for _ in range(passes)
                ]
                mean_pred = torch.stack(stack, dim=0).mean(dim=0)
                labels_all.extend(batch["labels"].cpu().tolist())
                preds_all.extend((mean_pred * y_std + y_mean).cpu().tolist())
    finally:
        net.eval()

    if y_max is not None:
        preds_all = clip_yields(preds_all, y_max)
    return preds_all, compute_regression_metrics(labels_all, preds_all)


def _setup_run_logger(out_dir: str) -> logging.Logger:
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "console.log")
    logger = logging.getLogger("chemical_fusion.%s" % os.path.abspath(out_dir))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def _record_coeff_rows(
    coeff_rows: List[Dict[str, Any]],
    args,
    eval_kind: str,
    epoch: int,
    phase: str,
    coeffs: Dict[str, float],
    rel_norms: Dict[str, Dict[str, float]],
) -> None:
    for branch, alpha_val in coeffs.items():
        rn = rel_norms.get(branch) or {}
        coeff_rows.append(
            {
                "dataset": args.dataset,
                "split": args.split_name,
                "evaluation_stage": eval_kind,
                "fold": "final" if args.final_test else int(args.fold),
                "seed": int(args.seed),
                "experiment_id": args.experiment_id,
                "epoch": int(epoch),
                "phase": phase,
                "branch": branch,
                "alpha": float(alpha_val),
                "reactant_mean_rel_norm": rn.get("reactant_mean_rel_norm", np.nan),
                "reactant_agg_norm_ratio": rn.get("reactant_agg_norm_ratio", np.nan),
                "product_mean_rel_norm": rn.get("product_mean_rel_norm", np.nan),
                "product_agg_norm_ratio": rn.get("product_agg_norm_ratio", np.nan),
            }
        )


def _check_completed_resume(
    args, out_dir: str, fp: str, logger: logging.Logger
) -> Optional[Dict[str, Any]]:
    summary_path = os.path.join(out_dir, "summary.json")
    config_path = os.path.join(out_dir, "config.json")
    if not (args.resume and os.path.isfile(summary_path) and os.path.isfile(config_path)):
        return None
    with open(config_path, "r", encoding="utf-8") as handle:
        saved_cfg = json.load(handle)
    with open(summary_path, "r", encoding="utf-8") as handle:
        saved_sum = json.load(handle)
    if saved_sum.get("status") != "success":
        return None
    if saved_cfg.get("config_fingerprint") != fp:
        raise RuntimeError(
            "Resume mismatch in %s: existing fingerprint %s != current %s"
            % (out_dir, saved_cfg.get("config_fingerprint"), fp)
        )
    logger.info("Resuming: skipping completed matching run in %s", out_dir)
    return saved_sum


def _maybe_restore_last_state(
    args,
    last_state_path: str,
    net: ChemicalFusionG16Model,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.MultiStepLR,
    loader_gen: torch.Generator,
    scalers_dict: Dict[str, Optional[Dict[str, Any]]],
    fp: str,
    logger: logging.Logger,
    jepa_ctx: Optional[JEPARuntimeContext] = None,
) -> Tuple[int, List[Dict[str, Any]], List[Dict[str, Any]], float, str]:
    """Restore mid-training state from ``last_state.pt`` when resuming."""
    if not (args.resume and os.path.isfile(last_state_path)):
        return 0, [], [], 0.0, ""
    ckpt = torch.load(last_state_path, map_location="cpu", weights_only=False)
    if ckpt.get("config_fingerprint") != fp:
        raise RuntimeError(
            "Mid-run resume mismatch in %s: fingerprint %s != %s"
            % (last_state_path, ckpt.get("config_fingerprint"), fp)
        )
    saved_dw = float(ckpt.get("difference_loss_weight", 0.0))
    cur_dw = float(getattr(args, "difference_loss_weight", 0.0))
    if not math.isclose(saved_dw, cur_dw, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError(
            "Mid-run resume difference_loss_weight mismatch: saved=%r != current=%r"
            % (saved_dw, cur_dw)
        )
    if jepa_ctx is not None:
        verify_jepa_resume_payload(ckpt, jepa_ctx)
        if jepa_ctx.enabled and ckpt.get("jepa_aux_encoder_grad_norm_ep0") is not None:
            jepa_ctx.encoder_grad_norm_ep0 = float(ckpt["jepa_aux_encoder_grad_norm_ep0"])
    net.verify_checkpoint_config(ckpt.get("model_config"))
    _verify_saved_scalers(scalers_dict, ckpt.get("descriptor_scalers") or {})
    net.load_state_dict(ckpt["model_state_dict"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if ckpt.get("loader_rng_state") is not None:
        loader_gen.set_state(ckpt["loader_rng_state"].cpu())
    _restore_rng(ckpt.get("rng"))
    start_ep = int(ckpt.get("epochs_completed", 0))
    hist = list(ckpt.get("history_rows") or [])
    coeffs = list(ckpt.get("coeff_rows") or [])
    prev_sec = float(ckpt.get("elapsed_train_sec", 0.0))
    ep0_hash = str(ckpt.get("first_epoch_row_order_hash", "") or "")
    logger.info("Resuming mid-run from epoch %d in %s", start_ep, last_state_path)
    return start_ep, hist, coeffs, prev_sec, ep0_hash


def _verify_saved_scalers(
    current: Dict[str, Optional[Dict[str, Any]]],
    saved: Dict[str, Optional[Dict[str, Any]]],
) -> None:
    for key in ("physchem", "electronic"):
        cur_s = current.get(key)
        sav_s = saved.get(key)
        if (cur_s is None) != (sav_s is None):
            raise RuntimeError("Descriptor scaler presence mismatch for %s" % key)
        if cur_s is not None and sav_s is not None:
            DescriptorScaler.from_dict(cur_s).verify_compatible(sav_s)


def _maybe_log_epoch(
    args,
    net: ChemicalFusionG16Model,
    eval_loader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
    y_mean: float,
    y_std: float,
    eval_kind: str,
    epoch: int,
    row: Dict[str, Any],
    coeffs: Dict[str, float],
    coeff_rows: List[Dict[str, Any]],
) -> None:
    rel_norms: Dict[str, Dict[str, float]] = {}
    # NEVER evaluate or monitor outer test during training.
    if not args.final_test:
        ev_mon = _evaluate_deterministic(
            net,
            eval_loader,
            device,
            y_mean,
            y_std,
            loss_fn=loss_fn,
            collect_diagnostics=net.cfg.fusion_enabled,
        )
        row["val_loss"] = ev_mon["loss"]
        row["val_mae"] = ev_mon["metrics"]["mae"]
        row["val_rmse"] = ev_mon["metrics"]["rmse"]
        row["val_r2"] = ev_mon["metrics"]["r2"]
        rel_norms = ev_mon["fusion_rel_norms"]
    _record_coeff_rows(coeff_rows, args, eval_kind, epoch, "train_monitor", coeffs, rel_norms)
    for bname, bstats in rel_norms.items():
        row["rel_norm_r_" + bname] = bstats.get("reactant_mean_rel_norm", np.nan)
        row["rel_norm_p_" + bname] = bstats.get("product_mean_rel_norm", np.nan)


def _jepa_ckpt_extra(jepa_ctx: Optional[JEPARuntimeContext], ep0_hash: str) -> Dict[str, Any]:
    extra: Dict[str, Any] = {"first_epoch_row_order_hash": ep0_hash}
    if jepa_ctx is None:
        return extra
    extra.update(jepa_ctx.fingerprint_fields())
    if jepa_ctx.enabled:
        extra["jepa_head_state_dict"] = jepa_ctx.head.state_dict()
        extra["jepa_aux_encoder_grad_norm_ep0"] = jepa_ctx.encoder_grad_norm_ep0
    return extra


def _train_loop(
    args,
    net: ChemicalFusionG16Model,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.MultiStepLR,
    loss_fn: torch.nn.Module,
    loader_gen: torch.Generator,
    device: torch.device,
    y_mean: float,
    y_std: float,
    scalers_dict: Dict[str, Optional[Dict[str, Any]]],
    feature_cfg_dict: Dict[str, Any],
    fp: str,
    provenance: Dict[str, Any],
    eval_kind: str,
    last_state_path: str,
    start_epoch: int,
    history_rows: List[Dict[str, Any]],
    coeff_rows: List[Dict[str, Any]],
    prev_train_sec: float,
    diff_loss_weight: float = 0.0,
    pair_tables: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    jepa_ctx: Optional[JEPARuntimeContext] = None,
    first_epoch_row_order_hash: str = "",
) -> Tuple[float, str]:
    total_epochs = int(args.epochs)
    log_every = max(1, int(getattr(args, "log_every", 10)))
    ckpt_every = 1 if total_epochs <= 20 else max(1, int(getattr(args, "checkpoint_every", 25)))
    train_start = time.perf_counter()
    ep0_hash = first_epoch_row_order_hash

    for epoch in range(start_epoch, total_epochs):
        ep_start = time.perf_counter()
        tr_loss, tr_m, aux_stats = _train_one_epoch(
            net, train_loader, optimizer, loss_fn, device, y_mean, y_std,
            diff_loss_weight=diff_loss_weight,
            pair_tables=pair_tables,
            jepa_ctx=jepa_ctx,
            record_row_order=(epoch == 0),
        )
        if epoch == 0 and aux_stats.get("first_epoch_row_order_hash"):
            ep0_hash = str(aux_stats.pop("first_epoch_row_order_hash"))
        lr_now = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        coeffs = net.get_fusion_coefficients()
        row: Dict[str, Any] = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_mae": tr_m["mae"],
            "train_rmse": tr_m["rmse"],
            "train_r2": tr_m["r2"],
            "lr": lr_now,
            "epoch_sec": time.perf_counter() - ep_start,
            "peak_gpu_memory_mb": (
                float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                if device.type == "cuda"
                else np.nan
            ),
        }
        row.update({k: v for k, v in aux_stats.items() if k not in ("n_batches", "n_zero_pair_batches")})
        for bname, aval in coeffs.items():
            row["alpha_" + bname] = aval

        if (epoch == 0) or ((epoch + 1) % log_every == 0) or (epoch == total_epochs - 1):
            _maybe_log_epoch(
                args, net, eval_loader, loss_fn, device, y_mean, y_std,
                eval_kind, epoch, row, coeffs, coeff_rows,
            )

        history_rows.append(row)
        if ((epoch + 1) % ckpt_every == 0) or (epoch == total_epochs - 1):
            elapsed_now = prev_train_sec + (time.perf_counter() - train_start)
            ckpt_extra = {
                "loader_rng_state": loader_gen.get_state(),
                "history_rows": history_rows,
                "coeff_rows": coeff_rows,
                "elapsed_train_sec": elapsed_now,
                "difference_loss_weight": float(diff_loss_weight),
            }
            ckpt_extra.update(_jepa_ckpt_extra(jepa_ctx, ep0_hash))
            _save_checkpoint(
                last_state_path, net, optimizer, scheduler, epochs_completed=epoch + 1,
                y_mean=y_mean, y_std=y_std, scalers=scalers_dict,
                feature_config=feature_cfg_dict, fp=fp, seed=int(args.seed),
                provenance=provenance, extra=ckpt_extra,
            )
    return prev_train_sec + (time.perf_counter() - train_start), ep0_hash


def _write_run_artifacts(
    args,
    out_dir: str,
    split_meta: Dict[str, Any],
    model_cfg: ChemicalFusionConfig,
    n_params: int,
    fp: str,
    provenance: Dict[str, Any],
    feat_sec: float,
    train_sec: float,
    eval_sec: float,
    peak_gpu_mb: Optional[float],
    det_res: Dict[str, Any],
    mc_preds: List[float],
    mc_metrics: Dict[str, Optional[float]],
    history_rows: List[Dict[str, Any]],
    coeff_rows: List[Dict[str, Any]],
    coverage: Dict[str, Any],
    jepa_ctx: Optional[JEPARuntimeContext] = None,
    shared_init_hash: str = "",
    first_epoch_row_order_hash: str = "",
    shared_weights_hash: str = "",
    d1_param_count: int = 0,
    d1_proj_grad_norm_ep0: Optional[float] = None,
    d1_proj_weight_norm_last: float = 0.0,
) -> Dict[str, Any]:
    eval_kind = split_meta["evaluation_stage"]
    d1_meta = split_meta.get("d1_meta") or {}
    pred_df = pd.DataFrame(
        {
            "reaction_id": det_res["reaction_ids"],
            "reaction_smiles": det_res["rsmis"],
            "true_yield": det_res["labels"],
            "predicted_yield": mc_preds,
            "predicted_yield_det": det_res["preds"],
            "absolute_error": np.abs(np.asarray(det_res["labels"]) - np.asarray(mc_preds)),
            "absolute_error_det": np.abs(
                np.asarray(det_res["labels"]) - np.asarray(det_res["preds"])
            ),
            "dataset": args.dataset,
            "split": args.split_name,
            "evaluation_stage": eval_kind,
            "fold": "final" if args.final_test else int(args.fold),
            "seed": int(args.seed),
            "experiment_id": args.experiment_id,
            "n_real_reactants": det_res["n_real_reactants"],
            "n_real_products": det_res["n_real_products"],
        }
    )
    _atomic_csv_dump(os.path.join(out_dir, "predictions.csv"), pred_df)
    _atomic_csv_dump(os.path.join(out_dir, "training_history.csv"), pd.DataFrame(history_rows))
    _atomic_csv_dump(
        os.path.join(out_dir, "chemical_fusion_coefficients.csv"), pd.DataFrame(coeff_rows)
    )

    pair_cols = [
        "epoch", "train_mse_loss", "train_diff_loss", "train_weighted_diff_loss",
        "train_loss", "train_diff_to_mse_ratio", "mean_pairs_per_batch",
        "total_pairs_in_epoch", "pct_zero_pair_batches", "n_unique_matched_pairs_epoch",
    ]
    hist_df = pd.DataFrame(history_rows)
    avail_pair_cols = [c for c in pair_cols if c in hist_df.columns]
    if avail_pair_cols:
        _atomic_csv_dump(
            os.path.join(out_dir, "matched_pair_coverage.csv"), hist_df[avail_pair_cols]
        )

    cov_tr = coverage.get("train") or {}
    cov_ev = coverage.get("eval") or {}
    last_row = history_rows[-1] if history_rows else {}
    summary: Dict[str, Any] = {
        "status": "success",
        "error": "",
        "preset": getattr(args, "preset", "custom"),
        "experiment_id": args.experiment_id,
        "dataset": args.dataset,
        "split": args.split_name,
        "evaluation_stage": eval_kind,
        "fold": "final" if args.final_test else int(args.fold),
        "seed": int(args.seed),
        "smoke": bool(getattr(args, "smoke", False)),
        "config_fingerprint": fp,
        "git_commit": provenance["git_commit"],
        "code_sha256": provenance["code_sha256"],
        "cli_command": " ".join(sys.argv),
        "n_train": split_meta["n_train"],
        "n_eval": split_meta["n_eval"],
        "trainable_parameters": n_params,
        "difference_loss_weight": float(getattr(args, "difference_loss_weight", 0.0)),
        "use_morgan": bool(model_cfg.use_morgan),
        "use_physchem": bool(model_cfg.use_physchem),
        "use_electronic": bool(model_cfg.use_electronic),
        "r2": mc_metrics["r2"],
        "mae": mc_metrics["mae"],
        "rmse": mc_metrics["rmse"],
        "pearson": mc_metrics["pearson"],
        "r2_det": det_res["metrics"]["r2"],
        "mae_det": det_res["metrics"]["mae"],
        "rmse_det": det_res["metrics"]["rmse"],
        "pearson_det": det_res["metrics"]["pearson"],
        "train_r2_last": last_row.get("train_r2"),
        "train_mse_last": last_row.get("train_mse_loss"),
        "train_diff_loss_last": last_row.get("train_diff_loss"),
        "train_weighted_diff_loss_last": last_row.get("train_weighted_diff_loss"),
        "train_diff_to_mse_ratio_last": last_row.get("train_diff_to_mse_ratio"),
        "mean_pairs_per_batch": (
            float(hist_df["mean_pairs_per_batch"].mean())
            if "mean_pairs_per_batch" in hist_df.columns and not hist_df.empty
            else 0.0
        ),
        "mean_pairs_per_epoch": (
            float(hist_df["total_pairs_in_epoch"].mean())
            if "total_pairs_in_epoch" in hist_df.columns and not hist_df.empty
            else 0.0
        ),
        "pct_zero_pair_batches": (
            float(hist_df["pct_zero_pair_batches"].mean())
            if "pct_zero_pair_batches" in hist_df.columns and not hist_df.empty
            else 0.0
        ),
        "feature_extraction_sec": feat_sec,
        "train_runtime_sec": train_sec,
        "inference_runtime_sec": eval_sec,
        "sec_per_epoch": (train_sec / max(1, int(args.epochs))),
        "peak_gpu_memory_mb": peak_gpu_mb,
        "train_electronic_cov": (cov_tr.get("electronic") or {}).get("molecule_coverage_ratio"),
        "eval_electronic_cov": (cov_ev.get("electronic") or {}).get("molecule_coverage_ratio"),
        "train_physchem_cov": (cov_tr.get("physchem") or {}).get("molecule_coverage_ratio"),
        "eval_physchem_cov": (cov_ev.get("physchem") or {}).get("molecule_coverage_ratio"),
        "train_morgan_cov": (cov_tr.get("morgan") or {}).get("molecule_coverage_ratio"),
        "eval_morgan_cov": (cov_ev.get("morgan") or {}).get("molecule_coverage_ratio"),
        "shared_init_hash": shared_init_hash,
        "shared_weights_hash": shared_weights_hash,
        "first_epoch_row_order_hash": first_epoch_row_order_hash,
        "requested_arm": d1_meta.get("requested_arm", args.experiment_id),
        "effective_arm": d1_meta.get("effective_arm", args.experiment_id),
        "d1_active": bool(d1_meta.get("d1_active", False)),
        "d1_descriptor_order": d1_meta.get("d1_descriptor_order", []),
        "d1_schema_hash": d1_meta.get("d1_schema_hash", ""),
        "d1_param_count": int(d1_param_count),
        "d1_proj_grad_norm_ep0": d1_proj_grad_norm_ep0,
        "d1_proj_weight_norm_last": float(d1_proj_weight_norm_last),
        "d1_proj_updated": bool(d1_proj_weight_norm_last > 0.0),
        "jepa_enabled": bool(jepa_ctx.enabled) if jepa_ctx is not None else False,
        "jepa_aux_weight": float(jepa_ctx.weight) if jepa_ctx is not None else 0.0,
        "jepa_aux_parameters": int(jepa_ctx.aux_param_count) if jepa_ctx is not None else 0,
        "total_trainable_parameters": (
            int(n_params + jepa_ctx.aux_param_count) if jepa_ctx is not None else int(n_params)
        ),
        "jepa_target_transform_hash": jepa_ctx.target_transform_hash if jepa_ctx is not None else "",
        "jepa_stage1_gate_hash": jepa_ctx.stage1_gate_hash if jepa_ctx is not None else "",
        "jepa_aux_encoder_grad_norm_ep0": jepa_ctx.encoder_grad_norm_ep0 if jepa_ctx is not None else None,
        "train_jepa_mse_emb_last": last_row.get("train_jepa_mse_emb"),
        "train_jepa_var_loss_last": last_row.get("train_jepa_var_loss"),
        "train_jepa_code_std_mean_last": last_row.get("train_jepa_code_std_mean"),
    }
    _atomic_json_dump(os.path.join(out_dir, "summary.json"), summary)
    return summary


def _build_fingerprint_payload(
    args,
    model_cfg: ChemicalFusionConfig,
    split_meta: Dict[str, Any],
    jepa_ctx: Optional[JEPARuntimeContext] = None,
) -> Dict[str, Any]:
    payload = {
        "model_config": model_cfg.to_dict(),
        "feature_config": model_cfg.to_feature_config().to_dict(),
        "dataset": args.dataset,
        "split_name": args.split_name,
        "evaluation_stage": split_meta["evaluation_stage"],
        "fold": split_meta["fold"],
        "cv_seed": int(args.cv_seed),
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "lr_milestones": list(args.lr_milestones),
        "lr_gamma": float(args.lr_gamma),
        "mc_passes": int(args.mc_passes),
        "clip_predictions": bool(args.clip_predictions),
        "difference_loss_weight": float(getattr(args, "difference_loss_weight", 0.0)),
        "smoke": bool(args.smoke),
    }
    if jepa_ctx is not None and (jepa_ctx.enabled or jepa_ctx.arm_label):
        payload.update(jepa_ctx.fingerprint_fields())
    elif float(getattr(args, "jepa_aux_weight", 0.0)) > 0.0 or getattr(args, "jepa_arm_label", None):
        payload["arm_label"] = str(getattr(args, "jepa_arm_label", "") or "")
        payload["jepa_enabled"] = float(getattr(args, "jepa_aux_weight", 0.0)) > 0.0
        payload["jepa_aux_weight"] = float(getattr(args, "jepa_aux_weight", 0.0))
    if getattr(args, "d1_isoxazole_h", False) or getattr(args, "d1_requested_arm", ""):
        routing = _resolve_d1_state(args)
        payload["requested_arm"] = routing["requested_arm"]
        payload["effective_arm"] = routing["effective_arm"]
        payload["d1_active"] = bool(routing["d1_active"])
        payload["d1_descriptor_order"] = list(D1_DESCRIPTOR_NAMES) if routing["d1_active"] else []
        payload["d1_schema_hash"] = d1_schema_hash()
    return payload


def _resolve_eval_kind_hint(args) -> str:
    if args.final_test:
        return EVAL_STAGE_OUTER_TEST
    is_ood = args.dataset == "bh_ood" or str(args.split_name).lower().startswith("test")
    return EVAL_STAGE_INNER_GROUPED if is_ood else EVAL_STAGE_INNER_RANDOM


def _run_final_evaluation(
    args,
    net: ChemicalFusionG16Model,
    eval_loader: DataLoader,
    device: torch.device,
    loss_fn: torch.nn.Module,
    y_mean: float,
    y_std: float,
    y_max: Optional[float],
    eval_stage: str,
    coeff_rows: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[float], Dict[str, Optional[float]], float]:
    eval_start = time.perf_counter()
    det_res = _evaluate_deterministic(
        net,
        eval_loader,
        device,
        y_mean,
        y_std,
        loss_fn=loss_fn,
        collect_diagnostics=net.cfg.fusion_enabled,
    )
    if net.cfg.fusion_enabled:
        _record_coeff_rows(
            coeff_rows,
            args,
            eval_stage,
            int(args.epochs) - 1,
            "final_eval",
            net.get_fusion_coefficients(),
            det_res["fusion_rel_norms"],
        )
    if int(args.mc_passes) > 0:
        mc_preds, mc_metrics = _evaluate_mc_dropout(
            net, eval_loader, device, int(args.mc_passes), y_mean, y_std, y_max
        )
    else:
        mc_preds = (
            clip_yields(det_res["preds"], y_max) if y_max is not None else list(det_res["preds"])
        )
        mc_metrics = compute_regression_metrics(det_res["labels"], mc_preds)
    return det_res, mc_preds, mc_metrics, time.perf_counter() - eval_start


def run_experiment(args) -> Dict[str, Any]:
    """Execute one complete train + evaluate chemical-fusion experiment."""
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    logger = _setup_run_logger(out_dir)

    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    provenance = get_git_provenance(repo_dir)
    pool, _ = _load_outer_pool_and_test(args.input)
    model_cfg = build_model_config_from_args(
        args, int(pool.rmol_node_attr[0].shape[1]), int(pool.rmol_edge_attr[0].shape[1])
    )
    del pool

    # Fast fingerprint check before RDKit extraction when already completed
    # (skipped for J1 so resume also validates gate and target-transform hashes).
    if (
        float(getattr(args, "jepa_aux_weight", 0.0)) == 0.0
        and not getattr(args, "d1_isoxazole_h", False)
        and not getattr(args, "d1_requested_arm", "")
    ):
        fp_early = config_fingerprint(
            _build_fingerprint_payload(
                args,
                model_cfg,
                {
                    "evaluation_stage": _resolve_eval_kind_hint(args),
                    "fold": None if args.final_test else int(args.fold),
                },
            )
        )
        cached_summary = _check_completed_resume(args, out_dir, fp_early, logger)
        if cached_summary is not None:
            return cached_summary

    diff_loss_weight = _validate_difference_loss_weight(args)
    data_pack = prepare_chemical_fusion_datasets(args, model_cfg)
    train_ds = data_pack["train_ds"]
    eval_ds = data_pack["eval_ds"]
    split_meta = data_pack["split_meta"]
    coverage = data_pack["coverage"]
    feat_sec = float(data_pack["feature_extraction_sec"])

    set_seed(int(args.seed))
    device = _resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed))
        torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    jepa_ctx = build_jepa_runtime_context(args, train_ds, eval_ds, model_cfg.emb_dim, device)
    fp = config_fingerprint(_build_fingerprint_payload(args, model_cfg, split_meta, jepa_ctx=jepa_ctx))
    cached_summary = _check_completed_resume(args, out_dir, fp, logger)
    if cached_summary is not None:
        return cached_summary

    pair_index, pair_tables = _build_train_pair_tables(
        args, train_ds, eval_ds, device, diff_loss_weight
    )

    net = ChemicalFusionG16Model(model_cfg).to(device)
    shared_init_hash = hash_state_dict(net.state_dict())
    shared_weights_hash = hash_state_dict(net.shared_state_dict())
    d1_param_count = net.d1_parameter_count()
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    # Target scaling fit STRICTLY on optimization training rows.
    y_mean, y_std = fit_training_scaler(train_ds.y)
    y_max = target_upper_bound(train_ds.y) if bool(args.clip_predictions) else None
    scalers_dict = _serialize_scalers(
        data_pack["physchem_scaler"], data_pack["electronic_scaler"]
    )
    feature_cfg_dict = model_cfg.to_feature_config().to_dict()

    loader_gen = torch.Generator()
    loader_gen.manual_seed(int(args.seed))
    bs_train = max(1, min(int(args.batch_size), len(train_ds)))
    train_loader = DataLoader(
        train_ds,
        batch_size=bs_train,
        shuffle=True,
        generator=loader_gen,
        collate_fn=make_collate_fn(train_ds.feature_table),
        drop_last=(len(train_ds) > bs_train),
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=max(1, min(int(args.batch_size), len(eval_ds))),
        shuffle=False,
        collate_fn=make_collate_fn(eval_ds.feature_table),
        drop_last=False,
    )

    loss_fn = torch.nn.MSELoss()
    opt_params = (
        [{"params": list(net.parameters())}, {"params": list(jepa_ctx.head.parameters())}]
        if jepa_ctx.enabled
        else net.parameters()
    )
    optimizer = Adam(opt_params, lr=float(args.lr), weight_decay=float(args.weight_decay))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[int(m) for m in args.lr_milestones],
        gamma=float(args.lr_gamma),
    )
    env_info = _collect_environment_info(device, provenance)
    full_config = {
        "experiment_id": args.experiment_id,
        "preset": getattr(args, "preset", "custom"),
        "config_fingerprint": fp,
        "cli_command": " ".join(sys.argv),
        "provenance": provenance,
        "model_config": model_cfg.to_dict(),
        "feature_config": feature_cfg_dict,
        "descriptor_scalers": scalers_dict,
        "trainable_parameters": n_params,
        "shared_init_hash": shared_init_hash,
        "shared_weights_hash": shared_weights_hash,
        "d1_meta": split_meta.get("d1_meta", {}),
        "d1_param_count": int(d1_param_count),
        "jepa_auxiliary": jepa_ctx.fingerprint_fields(),
        "jepa_aux_parameters": int(jepa_ctx.aux_param_count),
        "training": {
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "lr_milestones": [int(m) for m in args.lr_milestones],
            "lr_gamma": float(args.lr_gamma),
            "seed": int(args.seed),
            "device": str(device),
            "precision": "float32",
            "mc_passes": int(args.mc_passes),
            "clip_predictions": bool(args.clip_predictions),
            "difference_loss_weight": diff_loss_weight,
            "train_matched_pairs_possible": (
                pair_index.total_possible_pairs if pair_index is not None else 0
            ),
            "train_matched_contexts": (pair_index.n_contexts if pair_index is not None else 0),
            "target_scaler": {"mean": y_mean, "std": y_std},
            "y_max_clip": y_max,
        },
    }
    _atomic_json_dump(os.path.join(out_dir, "config.json"), full_config)
    _atomic_json_dump(os.path.join(out_dir, "environment.json"), env_info)
    _atomic_json_dump(os.path.join(out_dir, "split_metadata.json"), split_meta)
    _atomic_json_dump(os.path.join(out_dir, "chemical_feature_coverage.json"), coverage)

    custom_lsp = getattr(args, "last_state_path", None)
    last_state_path = os.path.abspath(custom_lsp) if custom_lsp else os.path.join(out_dir, "last_state.pt")
    start_ep, history_rows, coeff_rows, prev_sec, ep0_hash = _maybe_restore_last_state(
        args, last_state_path, net, optimizer, scheduler, loader_gen, scalers_dict, fp, logger, jepa_ctx=jepa_ctx
    )
    logger.info(
        "Starting %s | dataset=%s split=%s stage=%s seed=%d params=%d d1_params=%d device=%s start_ep=%d jepa=%s",
        args.experiment_id,
        args.dataset,
        args.split_name,
        split_meta["evaluation_stage"],
        int(args.seed),
        n_params,
        d1_param_count,
        device,
        start_ep,
        jepa_ctx.enabled,
    )

    train_sec, ep0_hash = _train_loop(
        args,
        net,
        train_loader,
        eval_loader,
        optimizer,
        scheduler,
        loss_fn,
        loader_gen,
        device,
        y_mean,
        y_std,
        scalers_dict,
        feature_cfg_dict,
        fp,
        provenance,
        split_meta["evaluation_stage"],
        last_state_path,
        start_ep,
        history_rows,
        coeff_rows,
        prev_sec,
        diff_loss_weight=diff_loss_weight,
        pair_tables=pair_tables,
        jepa_ctx=jepa_ctx,
        first_epoch_row_order_hash=ep0_hash,
    )

    model_extra = {"difference_loss_weight": diff_loss_weight}
    model_extra.update(_jepa_ckpt_extra(jepa_ctx, ep0_hash))
    if not bool(getattr(args, "skip_save_final_model", False)):
        _save_checkpoint(
            os.path.join(out_dir, "model.pt"),
            net,
            optimizer,
            scheduler,
            epochs_completed=int(args.epochs),
            y_mean=y_mean,
            y_std=y_std,
            scalers=scalers_dict,
            feature_config=feature_cfg_dict,
            fp=fp,
            seed=int(args.seed),
            provenance=provenance,
            extra=model_extra,
        )

    d1_grad_ep0 = None
    for hrow in history_rows:
        if hrow.get("d1_proj_grad_norm_ep0") is not None:
            d1_grad_ep0 = float(hrow["d1_proj_grad_norm_ep0"])
            break
    d1_w_norm_last = float(net.d1_proj.weight.detach().norm().item()) if net.d1_proj is not None else 0.0

    det_res, mc_preds, mc_metrics, eval_sec = _run_final_evaluation(
        args, net, eval_loader, device, loss_fn, y_mean, y_std, y_max,
        split_meta["evaluation_stage"], coeff_rows,
    )

    peak_gpu_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else None
    )
    summary = _write_run_artifacts(
        args,
        out_dir,
        split_meta,
        model_cfg,
        n_params,
        fp,
        provenance,
        feat_sec,
        train_sec,
        eval_sec,
        peak_gpu_mb,
        det_res,
        mc_preds,
        mc_metrics,
        history_rows,
        coeff_rows,
        coverage,
        jepa_ctx=jepa_ctx,
        shared_init_hash=shared_init_hash,
        first_epoch_row_order_hash=ep0_hash,
        shared_weights_hash=shared_weights_hash,
        d1_param_count=d1_param_count,
        d1_proj_grad_norm_ep0=d1_grad_ep0,
        d1_proj_weight_norm_last=d1_w_norm_last,
    )
    if bool(getattr(args, "delete_last_state_on_complete", False)) and os.path.isfile(last_state_path):
        os.unlink(last_state_path)
    logger.info(
        "Done %s | R2=%s (det=%s) MAE=%.4f RMSE=%.4f train=%.1fs",
        args.experiment_id,
        "n/a" if summary["r2"] is None else "%.4f" % summary["r2"],
        "n/a" if summary["r2_det"] is None else "%.4f" % summary["r2_det"],
        summary["mae"],
        summary["rmse"],
        train_sec,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate G16 Chemical Feature Fusion (M0-M7)."
    )
    parser.add_argument(
        "--experiment-id",
        type=str,
        default="M0",
        choices=sorted(EXPERIMENT_CONFIGS.keys()),
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["bh", "bh_ood", "suzuki", "uspto", "generic"],
    )
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--split-name", type=str, default="split")
    parser.add_argument("--preset", type=str, default="custom")
    parser.add_argument("--encoder", type=str, default="dmpnn", choices=["dmpnn", "gine"])
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--morgan-dim", type=int, default=2048)
    parser.add_argument("--morgan-hidden", type=int, default=128)
    parser.add_argument("--morgan-radius", type=int, default=2)
    parser.add_argument("--no-morgan-chirality", action="store_true")
    parser.add_argument("--physchem-hidden", type=int, default=64)
    parser.add_argument("--electronic-hidden", type=int, default=64)
    parser.add_argument("--no-descriptor-mask", action="store_true")
    parser.add_argument("--fusion-init-alpha", type=float, default=0.01)
    parser.add_argument("--fusion-dropout", type=float, default=0.1)
    parser.add_argument("--feature-cache-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--lr-milestones", type=int, nargs="+", default=list(DEFAULT_MILESTONES))
    parser.add_argument("--lr-gamma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=3)
    parser.add_argument("--cv-seed", type=int, default=42)
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--mc-passes", type=int, default=30)
    parser.add_argument("--no-clip-predictions", dest="clip_predictions", action="store_false")
    parser.set_defaults(clip_predictions=True)
    parser.add_argument(
        "--difference-loss-weight",
        type=float,
        default=0.0,
        help="Optional R05 auxiliary matched-additive difference MSE loss weight (default 0.0).",
    )
    parser.add_argument("--jepa-aux-weight", type=float, default=0.0)
    parser.add_argument("--jepa-var-weight", type=float, default=JEPA_VAR_WEIGHT)
    parser.add_argument("--jepa-var-floor", type=float, default=JEPA_VAR_FLOOR)
    parser.add_argument("--jepa-var-eps", type=float, default=JEPA_VAR_EPS)
    parser.add_argument("--jepa-target-dir", type=str, default=None)
    parser.add_argument("--jepa-gate-path", type=str, default=None)
    parser.add_argument("--jepa-expected-commit", type=str, default=None)
    parser.add_argument("--jepa-arm-label", type=str, default=None)
    parser.add_argument("--d1-isoxazole-h", action="store_true")
    parser.add_argument("--d1-requested-arm", type=str, default="")
    parser.add_argument("--last-state-path", type=str, default=None)
    parser.add_argument("--skip-save-final-model", action="store_true")
    parser.add_argument("--delete-last-state-on-complete", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--audit-coverage", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-train-rows", type=int, default=64)
    parser.add_argument("--smoke-test-rows", type=int, default=32)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.smoke:
        args.epochs = min(int(args.epochs), 2)
        args.batch_size = min(int(args.batch_size), 16)
        args.mc_passes = min(int(args.mc_passes), 2)
        args.log_every = 1
        args.checkpoint_every = 1
    run_experiment(args)


if __name__ == "__main__":
    main()
