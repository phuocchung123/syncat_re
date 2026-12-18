"""Single-experiment CLI runner for the Role-Aware Molecular Interaction Network.

Implements strict split isolation, BH OOD shared-additive exclusion, yield-blind
3-fold grouped-by-additive (BH OOD) and random (BH/SM random) internal CV,
training-only z-score normalization, deterministic + MC-dropout evaluation,
masked interaction diagnostics, and complete artifact provenance logging.
"""

import argparse
from collections import defaultdict
import hashlib
import json
import logging
import os
import subprocess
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
from data import ConcatGraphDataset, GraphDataset
from recipe import target_upper_bound
from role_assignment import (
    ChemicalRole,
    assign_batch_roles,
    audit_dataset_roles,
    build_role_assigner,
    detect_ood_additive_overlap,
    export_role_vocabulary,
    extract_bh_additive_smiles,
    permute_roles_within_reactions,
    role_pair_id,
    role_pair_name,
)
from role_aware import (
    POOLING_TYPES,
    PREDICTION_HEADS,
    RoleAwareConfig,
    RoleAwareYieldModel,
)
from role_embeddings import ROLE_EMBEDDING_TYPES
from role_interactions import BILINEAR_MODES, INTERACTION_TYPES
from utils import set_seed
from validation import clip_yields, compute_regression_metrics, enable_mc_dropout

ROLE_CONTROL_MODES = ("normal", "shared_role", "permuted")
DEFAULT_MILESTONES = (400, 450)


class RoleAwareSubsetDataset(Dataset):
    """Index-sliced reaction graph dataset with cached chemical role tensors."""

    def __init__(
        self,
        base_dataset,
        indices: Sequence[int],
        r_role_ids: np.ndarray,
        statuses: Sequence[str],
        reaction_ids: Sequence[int],
    ) -> None:
        self.base = base_dataset
        self.indices = [int(i) for i in indices]
        self.rmol_max_cnt = base_dataset.rmol_max_cnt
        self.pmol_max_cnt = base_dataset.pmol_max_cnt
        self.node_dim = int(base_dataset.rmol_node_attr[0].shape[1])
        self.edge_dim = int(base_dataset.rmol_edge_attr[0].shape[1])
        self.r_role_ids = np.asarray(r_role_ids, dtype=np.int64)
        self.statuses = list(statuses)
        self.reaction_ids = [int(rid) for rid in reaction_ids]
        self.y = np.asarray([base_dataset.y[i] for i in self.indices], dtype=float)
        self.rsmi = [base_dataset.rsmi[i] for i in self.indices]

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
        return (
            rmols,
            pmols,
            r_dummy,
            p_dummy,
            self.r_role_ids[idx],
            label,
            rsmi,
            self.reaction_ids[idx],
            self.statuses[idx],
        )


def collate_role_aware_batch(samples: list) -> Dict[str, Any]:
    """Collate per-reaction graph tuples into a model-ready batch dictionary."""
    r_cnt = len(samples[0][0])
    p_cnt = len(samples[0][1])
    rmols = [Batch.from_data_list([s[0][j] for s in samples]) for j in range(r_cnt)]
    pmols = [Batch.from_data_list([s[1][j] for s in samples]) for j in range(p_cnt)]
    r_mask = torch.as_tensor(np.asarray([s[2] for s in samples], dtype=bool))
    p_mask = torch.as_tensor(np.asarray([s[3] for s in samples], dtype=bool))
    r_roles = torch.as_tensor(np.asarray([s[4] for s in samples], dtype=np.int64))
    r_roles = torch.where(r_mask, r_roles, torch.zeros_like(r_roles))
    labels = torch.tensor([s[5] for s in samples], dtype=torch.float32)
    return {
        "rmols": rmols,
        "pmols": pmols,
        "r_mask": r_mask,
        "p_mask": p_mask,
        "r_role_ids": r_roles,
        "labels": labels,
        "rsmis": [s[6] for s in samples],
        "reaction_ids": [s[7] for s in samples],
        "statuses": [s[8] for s in samples],
    }


def _batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        "rmols": [g.to(device) for g in batch["rmols"]],
        "pmols": [g.to(device) for g in batch["pmols"]],
        "r_mask": batch["r_mask"].to(device),
        "p_mask": batch["p_mask"].to(device),
        "r_role_ids": batch["r_role_ids"].to(device),
        "labels": batch["labels"].to(device),
        "rsmis": batch["rsmis"],
        "reaction_ids": batch["reaction_ids"],
        "statuses": batch["statuses"],
    }


def make_grouped_additive_folds(
    rsmis: Sequence[str], n_folds: int = 3
) -> Tuple[List[List[int]], Dict[int, List[str]]]:
    """Deterministic, yield-blind grouped CV folds over sorted canonical BH additives."""
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2, got %d" % int(n_folds))
    additives = [extract_bh_additive_smiles(r) for r in rsmis]
    unique_adds = sorted(set(additives))
    if len(unique_adds) < n_folds:
        raise ValueError(
            "Need at least %d unique additives for %d-fold grouped CV, found %d"
            % (n_folds, n_folds, len(unique_adds))
        )
    add_to_fold = {add: idx % n_folds for idx, add in enumerate(unique_adds)}
    fold_indices: List[List[int]] = [[] for _ in range(n_folds)]
    fold_additives: Dict[int, List[str]] = {f: [] for f in range(n_folds)}
    for add, fold_id in add_to_fold.items():
        fold_additives[fold_id].append(add)
    for row_idx, add in enumerate(additives):
        fold_indices[add_to_fold[add]].append(row_idx)
    return fold_indices, fold_additives


def make_random_inner_folds(
    n_samples: int, n_folds: int = 3, seed: int = 42
) -> List[List[int]]:
    """Deterministic, yield-blind random inner CV folds shared across competing models."""
    if n_samples < n_folds:
        raise ValueError("Cannot split %d samples into %d folds" % (n_samples, n_folds))
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_samples).tolist()
    return [perm[f::n_folds] for f in range(n_folds)]


def parse_ablate_role_pairs(spec: Optional[Sequence[str]]) -> Tuple[int, ...]:
    """Parse role-pair names such as ``ARYL_HALIDE__ADDITIVE`` into pair IDs."""
    if not spec:
        return ()
    alias_to_role = {role.name: role for role in ChemicalRole}
    alias_to_role["ARYL_HALIDE"] = ChemicalRole.ELECTROPHILE
    alias_to_role["AMINE"] = ChemicalRole.NUCLEOPHILE
    ids = []
    for item in spec:
        token = str(item).strip()
        if not token:
            continue
        if token.isdigit():
            ids.append(int(token))
            continue
        sep = "__" if "__" in token else "-"
        parts = [p.strip().upper() for p in token.split(sep)]
        if len(parts) != 2 or parts[0] not in alias_to_role or parts[1] not in alias_to_role:
            raise ValueError("Invalid role-pair specification: %r" % (item,))
        ids.append(role_pair_id(alias_to_role[parts[0]], alias_to_role[parts[1]]))
    return tuple(sorted(set(ids)))


def get_git_provenance(repo_dir: str) -> Dict[str, Any]:
    """Record current git commit hash, dirty flag, and source-code SHA256 fingerprint."""
    commit = "unknown"
    dirty = False
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo_dir, stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
        status = (
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=repo_dir, stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
        dirty = bool(status)
    except Exception:
        pass

    digest = hashlib.sha256()
    src_dir = os.path.join(repo_dir, "src")
    if os.path.isdir(src_dir):
        for fname in sorted(os.listdir(src_dir)):
            if fname.endswith(".py"):
                with open(os.path.join(src_dir, fname), "rb") as handle:
                    digest.update(fname.encode("utf-8"))
                    digest.update(handle.read())
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "code_sha256": digest.hexdigest()[:16],
    }


def config_fingerprint(payload: Dict[str, Any]) -> str:
    """Stable SHA256 fingerprint for resume compatibility verification."""
    canonical = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def _atomic_json_dump(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with atomic_output_path(path) as tmp:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str)


def _atomic_csv_dump(path: str, df: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with atomic_output_path(path) as tmp:
        df.to_csv(tmp, index=False)


def _apply_role_control(
    r_roles: np.ndarray,
    r_masks: np.ndarray,
    mode: str,
    perm_seed: int,
) -> np.ndarray:
    """Apply scientific control C2 (shared_role) or C3 (fixed permuted roles)."""
    if mode == "normal":
        return r_roles
    if mode == "shared_role":
        out = np.zeros_like(r_roles)
        out[r_masks] = int(ChemicalRole.UNKNOWN)
        return out
    if mode == "permuted":
        return permute_roles_within_reactions(r_roles, r_masks, seed=perm_seed)
    raise ValueError("role_control must be in %s, got %r" % (ROLE_CONTROL_MODES, mode))


def _extract_dummy_matrix(dataset, indices: Sequence[int]) -> np.ndarray:
    """Build ``[len(indices), rmol_max_cnt]`` boolean mask directly from a GraphDataset."""
    r_cnt = dataset.rmol_max_cnt
    out = np.zeros((len(indices), r_cnt), dtype=bool)
    for row_pos, idx in enumerate(indices):
        item = dataset[idx]
        out[row_pos] = np.asarray(item[-4], dtype=bool)
    return out


def _load_outer_pool_and_test(input_dir: str):
    """Load outer training pool (train+valid when present) and locked outer test set."""
    train_npz = os.path.join(input_dir, "train.npz")
    valid_npz = os.path.join(input_dir, "valid.npz")
    test_npz = os.path.join(input_dir, "test.npz")
    if not os.path.isfile(train_npz) or not os.path.isfile(test_npz):
        raise FileNotFoundError(
            "Input directory %s must contain train.npz and test.npz" % input_dir
        )
    parts = [GraphDataset(train_npz)]
    if os.path.isfile(valid_npz):
        parts.append(GraphDataset(valid_npz))
    pool = parts[0] if len(parts) == 1 else ConcatGraphDataset(parts)
    test_ds = GraphDataset(test_npz)
    return pool, test_ds


def prepare_role_aware_datasets(args) -> Tuple[
    RoleAwareSubsetDataset,
    RoleAwareSubsetDataset,
    Dict[str, Any],
    Dict[str, Any],
]:
    """Build leakage-free train and eval RoleAwareSubsetDatasets plus metadata audits."""
    pool, test_ds = _load_outer_pool_and_test(args.input)
    is_bh_ood = args.dataset == "bh_ood" or (
        args.dataset == "bh" and str(args.split_name).lower().startswith("test")
    )
    assigner_dataset = "bh" if args.dataset in ("bh", "bh_ood") else args.dataset
    assigner = build_role_assigner(
        assigner_dataset,
        **(
            {"strict_local_only": bool(getattr(args, "suzuki_strict_local", False))}
            if assigner_dataset in ("suzuki", "sm")
            else {}
        ),
    )

    # Step 1: lock outer test membership BEFORE inspecting yields and remove BH OOD overlap
    pool_indices = list(range(len(pool)))
    overlap_info = None
    if is_bh_ood and not getattr(args, "keep_ood_overlap", False):
        overlap_info = detect_ood_additive_overlap(pool.rsmi, test_ds.rsmi)
        excluded = set(overlap_info["excluded_train_indices"])
        pool_indices = [i for i in pool_indices if i not in excluded]

    # Optional tiny slice for CPU smoke tests
    if getattr(args, "smoke", False):
        max_pool = min(len(pool_indices), int(getattr(args, "smoke_train_rows", 64)))
        max_test = min(len(test_ds), int(getattr(args, "smoke_test_rows", 32)))
        if is_bh_ood:
            # Keep reactions covering >= 6 distinct additives for 3-fold grouped CV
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
        eval_kind = "outer_test"
    else:
        clean_rsmis = [pool.rsmi[i] for i in pool_indices]
        if is_bh_ood:
            folds, fold_additives = make_grouped_additive_folds(
                clean_rsmis, n_folds=args.n_folds
            )
        else:
            folds = make_random_inner_folds(
                len(pool_indices), n_folds=args.n_folds, seed=args.cv_seed
            )
        if not (0 <= args.fold < len(folds)):
            raise ValueError(
                "--fold must lie in [0, %d), got %d" % (len(folds), args.fold)
            )
        val_pos = set(folds[args.fold])
        train_indices = [
            pool_indices[p] for p in range(len(pool_indices)) if p not in val_pos
        ]
        eval_indices = [pool_indices[p] for p in folds[args.fold]]
        eval_base = pool
        eval_kind = "inner_val_grouped" if is_bh_ood else "inner_val_random"

    train_rsmis = [pool.rsmi[i] for i in train_indices]
    eval_rsmis = [eval_base.rsmi[i] for i in eval_indices]

    tr_roles, _, tr_assigns = assign_batch_roles(
        train_rsmis, assigner, pool.rmol_max_cnt, pool.pmol_max_cnt
    )
    ev_roles, _, ev_assigns = assign_batch_roles(
        eval_rsmis, assigner, eval_base.rmol_max_cnt, eval_base.pmol_max_cnt
    )

    tr_masks = _extract_dummy_matrix(pool, train_indices)
    ev_masks = _extract_dummy_matrix(eval_base, eval_indices)
    for res, mask_row in zip(tr_assigns, tr_masks):
        if res.status != "failed":
            res.validate_against_mask(mask_row)
    for res, mask_row in zip(ev_assigns, ev_masks):
        if res.status != "failed":
            res.validate_against_mask(mask_row)

    role_control = getattr(args, "role_control", "normal")
    perm_seed = int(getattr(args, "role_perm_seed", 42))
    tr_roles = _apply_role_control(tr_roles, tr_masks, role_control, perm_seed)
    ev_roles = _apply_role_control(ev_roles, ev_masks, role_control, perm_seed + 1000)

    train_ds = RoleAwareSubsetDataset(
        pool,
        train_indices,
        tr_roles,
        [a.status for a in tr_assigns],
        reaction_ids=train_indices,
    )
    eval_ds = RoleAwareSubsetDataset(
        eval_base,
        eval_indices,
        ev_roles,
        [a.status for a in ev_assigns],
        reaction_ids=eval_indices,
    )

    split_meta = {
        "dataset": args.dataset,
        "split_name": args.split_name,
        "input_dir": os.path.abspath(args.input),
        "final_test": bool(args.final_test),
        "eval_kind": eval_kind,
        "fold": None if args.final_test else int(args.fold),
        "n_folds": int(args.n_folds),
        "outer_test_locked": True,
        "n_outer_pool_original": len(pool),
        "n_outer_pool_clean": len(pool_indices),
        "n_train": len(train_ds),
        "n_eval": len(eval_ds),
        "n_outer_test_total": len(test_ds),
        "ood_overlap_audit": overlap_info,
        "fold_additives": fold_additives,
        "role_control": role_control,
    }
    role_stats = {
        "vocabulary": export_role_vocabulary(dataset=assigner_dataset),
        "train": audit_dataset_roles(train_rsmis, assigner),
        "eval": audit_dataset_roles(eval_rsmis, assigner),
    }
    return train_ds, eval_ds, split_meta, role_stats


def _smoke_select_bh_ood(
    pool_rsmis: Sequence[str], pool_indices: Sequence[int], max_rows: int
) -> List[int]:
    """Select smoke BH OOD rows spanning multiple additives so 3-fold grouped CV works."""
    by_add: Dict[str, List[int]] = defaultdict(list)
    for idx in pool_indices:
        by_add[extract_bh_additive_smiles(pool_rsmis[idx])].append(idx)
    adds = sorted(by_add.keys())
    selected: List[int] = []
    round_idx = 0
    while len(selected) < max_rows:
        added = False
        for add in adds:
            bucket = by_add[add]
            if round_idx < len(bucket):
                selected.append(bucket[round_idx])
                added = True
                if len(selected) >= max_rows:
                    break
        if not added:
            break
        round_idx += 1
    return selected


def fit_training_scaler(train_y: np.ndarray) -> Tuple[float, float]:
    """Fit z-score target normalization strictly on optimization rows."""
    arr = np.asarray(train_y, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if not np.isfinite(std) or std <= 0.0:
        std = 1.0
    return mean, std


def _train_one_epoch(
    net: RoleAwareYieldModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    y_mean: float,
    y_std: float,
    pair_l2_weight: float = 0.0,
) -> Tuple[float, Dict[str, Optional[float]]]:
    net.train()
    losses: List[float] = []
    labels_all: List[float] = []
    preds_all: List[float] = []

    for raw_batch in loader:
        batch = _batch_to_device(raw_batch, device)
        target_scaled = (batch["labels"] - y_mean) / y_std
        if pair_l2_weight > 0.0 and net.cfg.prediction_head == "additive_scalar":
            pred, diag = net(batch, return_diagnostics=True)
            reg = diag["pair_contributions"].square().mean()
            loss = loss_fn(pred, target_scaled) + pair_l2_weight * reg
        else:
            pred = net(batch, return_diagnostics=False)
            loss = loss_fn(pred, target_scaled)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(float(loss.detach().item()))
        labels_all.extend(batch["labels"].detach().cpu().tolist())
        preds_all.extend((pred.detach() * y_std + y_mean).cpu().tolist())

    metrics = compute_regression_metrics(labels_all, preds_all)
    return float(np.mean(losses)), metrics


def _evaluate_deterministic(
    net: RoleAwareYieldModel,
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
    statuses_all: List[str] = []
    valid_pairs_all: List[int] = []

    pair_norm_buckets: Dict[int, List[float]] = defaultdict(list)
    pair_gate_buckets: Dict[int, List[float]] = defaultdict(list)
    pair_scalar_buckets: Dict[int, List[float]] = defaultdict(list)

    with torch.no_grad():
        for raw_batch in loader:
            batch = _batch_to_device(raw_batch, device)
            if collect_diagnostics:
                pred, diag = net(batch, return_diagnostics=True)
            else:
                pred = net(batch, return_diagnostics=False)
                diag = None

            if loss_fn is not None:
                scaled_y = (batch["labels"] - y_mean) / y_std
                losses.append(float(loss_fn(pred, scaled_y).item()))

            labels_all.extend(batch["labels"].cpu().tolist())
            preds_all.extend((pred * y_std + y_mean).cpu().tolist())
            rsmis_all.extend(batch["rsmis"])
            rids_all.extend(batch["reaction_ids"])
            statuses_all.extend(batch["statuses"])

            n_real = batch["r_mask"].sum(dim=1).cpu().tolist()
            valid_pairs_all.extend([int(k * (k - 1) // 2) for k in n_real])

            if diag is not None and "pair_mask" in diag:
                _accumulate_pair_diagnostics(
                    diag, pair_norm_buckets, pair_gate_buckets, pair_scalar_buckets
                )

    metrics = compute_regression_metrics(labels_all, preds_all)
    return {
        "loss": float(np.mean(losses)) if losses else None,
        "metrics": metrics,
        "labels": labels_all,
        "preds": preds_all,
        "rsmis": rsmis_all,
        "reaction_ids": rids_all,
        "statuses": statuses_all,
        "valid_pairs": valid_pairs_all,
        "pair_norm_buckets": pair_norm_buckets,
        "pair_gate_buckets": pair_gate_buckets,
        "pair_scalar_buckets": pair_scalar_buckets,
    }


def _accumulate_pair_diagnostics(
    diag: Dict[str, Any],
    norm_buckets: Dict[int, List[float]],
    gate_buckets: Dict[int, List[float]],
    scalar_buckets: Dict[int, List[float]],
) -> None:
    pair_mask = diag["pair_mask"].cpu().numpy()
    if pair_mask.size == 0:
        return
    pair_roles = diag["pair_role_ids"].cpu().numpy()
    pair_norms = diag.get("pair_norms")
    norms_np = pair_norms.cpu().numpy() if pair_norms is not None else None
    gates_np = (
        diag["pair_gates"].cpu().numpy() if "pair_gates" in diag else None
    )
    scalars_np = (
        diag["pair_contributions"].cpu().numpy()
        if "pair_contributions" in diag
        else None
    )

    valid_b, valid_p = np.nonzero(pair_mask)
    for b_idx, p_idx in zip(valid_b, valid_p):
        pid = int(pair_roles[b_idx, p_idx])
        if norms_np is not None:
            norm_buckets[pid].append(float(norms_np[b_idx, p_idx]))
        if gates_np is not None:
            gate_buckets[pid].append(float(gates_np[b_idx, p_idx]))
        if scalars_np is not None:
            scalar_buckets[pid].append(float(scalars_np[b_idx, p_idx]))


def _evaluate_mc_dropout(
    net: RoleAwareYieldModel,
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
                stack = [net(batch, return_diagnostics=False) for _ in range(passes)]
                mean_pred = torch.stack(stack, dim=0).mean(dim=0)
                labels_all.extend(batch["labels"].cpu().tolist())
                preds_all.extend((mean_pred * y_std + y_mean).cpu().tolist())
    finally:
        net.eval()

    if y_max is not None:
        preds_all = clip_yields(preds_all, y_max)
    return preds_all, compute_regression_metrics(labels_all, preds_all)


def _build_interaction_stats_df(
    eval_res: Dict[str, Any], dataset_alias: str
) -> pd.DataFrame:
    rows = []
    all_pids = sorted(
        set(eval_res["pair_norm_buckets"])
        | set(eval_res["pair_gate_buckets"])
        | set(eval_res["pair_scalar_buckets"])
    )
    for pid in all_pids:
        norms = eval_res["pair_norm_buckets"].get(pid, [])
        gates = eval_res["pair_gate_buckets"].get(pid, [])
        scalars = eval_res["pair_scalar_buckets"].get(pid, [])
        rows.append(
            {
                "role_pair_id": pid,
                "role_pair_name": role_pair_name(pid, dataset=dataset_alias),
                "valid_pair_count": max(len(norms), len(gates), len(scalars)),
                "mean_pair_norm": float(np.mean(norms)) if norms else np.nan,
                "std_pair_norm": float(np.std(norms, ddof=1)) if len(norms) > 1 else np.nan,
                "mean_gate": float(np.mean(gates)) if gates else np.nan,
                "std_gate": float(np.std(gates, ddof=1)) if len(gates) > 1 else np.nan,
                "mean_scalar_contrib": float(np.mean(scalars)) if scalars else np.nan,
                "std_scalar_contrib": (
                    float(np.std(scalars, ddof=1)) if len(scalars) > 1 else np.nan
                ),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "role_pair_id",
                "role_pair_name",
                "valid_pair_count",
                "mean_pair_norm",
                "std_pair_norm",
                "mean_gate",
                "std_gate",
                "mean_scalar_contrib",
                "std_scalar_contrib",
            ]
        )
    return pd.DataFrame(rows)


def _setup_run_logger(out_dir: str) -> logging.Logger:
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "console.log")
    logger = logging.getLogger("role_aware.%s" % os.path.abspath(out_dir))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    for handler in (logging.FileHandler(log_path, mode="a", encoding="utf-8"),):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def _resolve_device(device_arg: str) -> torch.device:
    text = str(device_arg).strip().lower()
    if text in ("-1", "cpu"):
        return torch.device("cpu")
    if text == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if text.isdigit():
        return (
            torch.device("cuda:%s" % text)
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
    return torch.device(text)


def build_model_config_from_args(args, node_dim: int, edge_dim: int) -> RoleAwareConfig:
    """Create validated ``RoleAwareConfig`` from CLI arguments."""
    ablate_ids = parse_ablate_role_pairs(getattr(args, "ablate_role_pairs", None))
    return RoleAwareConfig(
        node_in_feats=node_dim,
        edge_in_feats=edge_dim,
        encoder=args.encoder,
        depth=args.depth,
        emb_dim=args.hidden,
        dropout=args.dropout,
        role_embedding=args.role_embedding,
        role_dim=args.role_dim,
        role_add_post_mlp=bool(getattr(args, "role_add_post_mlp", False)),
        role_concat_layers=int(getattr(args, "role_concat_layers", 1)),
        interaction=args.interaction,
        interaction_rank=args.interaction_rank,
        interaction_layers=args.interaction_layers,
        interaction_heads=int(getattr(args, "interaction_heads", 8)),
        bilinear_mode=getattr(args, "bilinear_mode", "shared"),
        role_pair_gating=bool(args.role_pair_gating),
        role_mlp_abs_diff=bool(getattr(args, "role_mlp_abs_diff", False)),
        interaction_dropout=float(getattr(args, "interaction_dropout", 0.0)),
        pooling=args.pooling,
        prediction_head=args.prediction_head,
        reactant_tokens=getattr(args, "reactant_tokens", "ind"),
        use_product_branch=not bool(getattr(args, "no_product_branch", False)),
        ablate_role_pair_ids=ablate_ids,
        capacity_match_hidden=int(getattr(args, "capacity_match_hidden", 0)),
    )


def run_experiment(args) -> Dict[str, Any]:
    """Execute one complete train + evaluate experiment and write all artifacts."""
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    logger = _setup_run_logger(out_dir)

    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    provenance = get_git_provenance(repo_dir)
    train_ds, eval_ds, split_meta, role_stats = prepare_role_aware_datasets(args)
    model_cfg = build_model_config_from_args(args, train_ds.node_dim, train_ds.edge_dim)

    fp_payload = {
        "model_config": model_cfg.to_dict(),
        "dataset": args.dataset,
        "split_name": args.split_name,
        "fold": split_meta["fold"],
        "final_test": split_meta["final_test"],
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "mc_passes": int(args.mc_passes),
        "role_control": split_meta["role_control"],
        "smoke": bool(args.smoke),
    }
    fp = config_fingerprint(fp_payload)

    summary_path = os.path.join(out_dir, "summary.json")
    config_path = os.path.join(out_dir, "config.json")
    if args.resume and os.path.isfile(summary_path) and os.path.isfile(config_path):
        with open(config_path, "r", encoding="utf-8") as handle:
            saved_cfg = json.load(handle)
        with open(summary_path, "r", encoding="utf-8") as handle:
            saved_sum = json.load(handle)
        if saved_sum.get("status") == "success":
            if saved_cfg.get("config_fingerprint") == fp:
                logger.info("Resuming: matching completed run found in %s", out_dir)
                return saved_sum
            raise RuntimeError(
                "Resume mismatch in %s: existing fingerprint %s != current %s"
                % (out_dir, saved_cfg.get("config_fingerprint"), fp)
            )

    set_seed(int(args.seed))
    device = _resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed))
        torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    net = RoleAwareYieldModel(model_cfg).to(device)
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    y_mean, y_std = fit_training_scaler(train_ds.y)
    y_max = target_upper_bound(train_ds.y) if getattr(args, "clip_predictions", True) else None

    bs_train = max(1, min(int(args.batch_size), len(train_ds)))
    train_loader = DataLoader(
        train_ds,
        batch_size=bs_train,
        shuffle=True,
        collate_fn=collate_role_aware_batch,
        drop_last=(len(train_ds) > bs_train),
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=max(1, min(int(args.batch_size), len(eval_ds))),
        shuffle=False,
        collate_fn=collate_role_aware_batch,
        drop_last=False,
    )

    loss_fn = torch.nn.MSELoss()
    optimizer = Adam(
        net.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
    milestones = list(getattr(args, "lr_milestones", DEFAULT_MILESTONES))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=milestones, gamma=float(getattr(args, "lr_gamma", 0.1))
    )

    full_config = {
        "experiment_id": args.experiment_id,
        "config_fingerprint": fp,
        "cli_command": " ".join(sys.argv),
        "provenance": provenance,
        "model_config": model_cfg.to_dict(),
        "trainable_parameters": n_params,
        "training": {
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "lr_milestones": milestones,
            "lr_gamma": float(getattr(args, "lr_gamma", 0.1)),
            "seed": int(args.seed),
            "device": str(device),
            "mc_passes": int(args.mc_passes),
            "clip_predictions": bool(getattr(args, "clip_predictions", True)),
            "target_scaler": {"mean": y_mean, "std": y_std},
            "pair_l2_weight": float(getattr(args, "pair_l2_weight", 0.0)),
        },
    }
    _atomic_json_dump(config_path, full_config)
    _atomic_json_dump(os.path.join(out_dir, "split_metadata.json"), split_meta)
    _atomic_json_dump(os.path.join(out_dir, "role_statistics.json"), role_stats)

    logger.info(
        "Starting %s | dataset=%s split=%s eval=%s seed=%d params=%d device=%s",
        args.experiment_id,
        args.dataset,
        args.split_name,
        split_meta["eval_kind"],
        int(args.seed),
        n_params,
        device,
    )

    train_start = time.perf_counter()
    loss_rows = []
    pair_l2_weight = float(getattr(args, "pair_l2_weight", 0.0))
    for epoch in range(int(args.epochs)):
        ep_start = time.perf_counter()
        tr_loss, tr_m = _train_one_epoch(
            net, train_loader, optimizer, loss_fn, device, y_mean, y_std, pair_l2_weight
        )
        lr_now = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        row = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_mae": tr_m["mae"],
            "train_rmse": tr_m["rmse"],
            "train_r2": tr_m["r2"],
            "lr": lr_now,
            "epoch_sec": time.perf_counter() - ep_start,
        }
        # Only monitor inner validation curves (NEVER monitor outer test during training!)
        if not args.final_test and (
            (epoch + 1) % max(1, int(getattr(args, "val_log_every", 10))) == 0
            or epoch == int(args.epochs) - 1
        ):
            ev_mon = _evaluate_deterministic(
                net, eval_loader, device, y_mean, y_std, loss_fn=loss_fn
            )
            row["val_loss"] = ev_mon["loss"]
            row["val_mae"] = ev_mon["metrics"]["mae"]
            row["val_rmse"] = ev_mon["metrics"]["rmse"]
            row["val_r2"] = ev_mon["metrics"]["r2"]
        loss_rows.append(row)

    train_runtime = time.perf_counter() - train_start
    _atomic_csv_dump(os.path.join(out_dir, "loss.csv"), pd.DataFrame(loss_rows))

    # Save last-epoch checkpoint atomically
    ckpt_path = os.path.join(out_dir, "model.pt")
    with atomic_output_path(ckpt_path) as tmp:
        torch.save(
            {
                "epoch": int(args.epochs) - 1,
                "model_state_dict": net.state_dict(),
                "model_config": model_cfg.to_dict(),
                "target_scaler": {"mean": y_mean, "std": y_std},
                "seed": int(args.seed),
                "config_fingerprint": fp,
                "provenance": provenance,
            },
            tmp,
        )

    # Final evaluation (deterministic + optional MC dropout & clipping)
    eval_start = time.perf_counter()
    det_res = _evaluate_deterministic(
        net,
        eval_loader,
        device,
        y_mean,
        y_std,
        loss_fn=loss_fn,
        collect_diagnostics=bool(args.save_diagnostics),
    )
    if int(args.mc_passes) > 0:
        mc_preds, mc_metrics = _evaluate_mc_dropout(
            net, eval_loader, device, int(args.mc_passes), y_mean, y_std, y_max
        )
    else:
        mc_preds = (
            clip_yields(det_res["preds"], y_max)
            if y_max is not None
            else list(det_res["preds"])
        )
        mc_metrics = compute_regression_metrics(det_res["labels"], mc_preds)
    eval_runtime = time.perf_counter() - eval_start

    peak_gpu_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2))
        if device.type == "cuda"
        else None
    )

    pred_df = pd.DataFrame(
        {
            "reaction_id": det_res["reaction_ids"],
            "reaction_smiles": det_res["rsmis"],
            "true_yield": det_res["labels"],
            "predicted_yield": mc_preds,
            "predicted_yield_det": det_res["preds"],
            "absolute_error": np.abs(
                np.asarray(det_res["labels"]) - np.asarray(mc_preds)
            ),
            "dataset": args.dataset,
            "split": args.split_name,
            "fold": "final" if args.final_test else int(args.fold),
            "seed": int(args.seed),
            "experiment_id": args.experiment_id,
            "role_assignment_status": det_res["statuses"],
            "number_of_valid_pairs": det_res["valid_pairs"],
        }
    )
    _atomic_csv_dump(os.path.join(out_dir, "predictions.csv"), pred_df)

    dataset_alias = "bh" if args.dataset in ("bh", "bh_ood") else args.dataset
    inter_df = _build_interaction_stats_df(det_res, dataset_alias=dataset_alias)
    _atomic_csv_dump(os.path.join(out_dir, "interaction_statistics.csv"), inter_df)

    eval_role_audit = role_stats["eval"]
    summary = {
        "status": "success",
        "experiment_id": args.experiment_id,
        "dataset": args.dataset,
        "split": args.split_name,
        "eval_kind": split_meta["eval_kind"],
        "fold": "final" if args.final_test else int(args.fold),
        "seed": int(args.seed),
        "config_fingerprint": fp,
        "git_commit": provenance["git_commit"],
        "code_sha256": provenance["code_sha256"],
        "n_train": len(train_ds),
        "n_eval": len(eval_ds),
        "trainable_parameters": n_params,
        "r2": mc_metrics["r2"],
        "mae": mc_metrics["mae"],
        "rmse": mc_metrics["rmse"],
        "pearson": mc_metrics["pearson"],
        "r2_det": det_res["metrics"]["r2"],
        "mae_det": det_res["metrics"]["mae"],
        "rmse_det": det_res["metrics"]["rmse"],
        "pearson_det": det_res["metrics"]["pearson"],
        "train_r2_last": loss_rows[-1]["train_r2"] if loss_rows else None,
        "train_runtime_sec": train_runtime,
        "inference_runtime_sec": eval_runtime,
        "peak_gpu_memory_mb": peak_gpu_mb,
        "avg_valid_pairs": float(np.mean(det_res["valid_pairs"]))
        if det_res["valid_pairs"]
        else 0.0,
        "role_assignment_coverage": eval_role_audit["reactant_known_coverage"],
        "unknown_roles": eval_role_audit["unknown_reactant_tokens"],
        "ambiguous_roles": eval_role_audit["ambiguous_tokens"],
        "role_embedding": args.role_embedding,
        "interaction": args.interaction,
        "bilinear_mode": getattr(args, "bilinear_mode", "shared"),
        "interaction_rank": int(args.interaction_rank),
        "role_pair_gating": bool(args.role_pair_gating),
        "prediction_head": args.prediction_head,
        "role_control": split_meta["role_control"],
    }
    _atomic_json_dump(summary_path, summary)
    logger.info(
        "Done %s | R2=%s (det=%s) MAE=%.4f RMSE=%.4f train=%.1fs",
        args.experiment_id,
        "n/a" if summary["r2"] is None else "%.4f" % summary["r2"],
        "n/a" if summary["r2_det"] is None else "%.4f" % summary["r2_det"],
        summary["mae"],
        summary["rmse"],
        train_runtime,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser specified in Section 14."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate a Role-Aware Molecular Interaction Network."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["bh", "bh_ood", "suzuki", "uspto", "generic"],
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Prepared NPZ directory containing train.npz, valid.npz (optional), test.npz",
    )
    parser.add_argument("--out", type=str, required=True, help="Output directory")
    parser.add_argument("--experiment-id", type=str, default="role_aware")
    parser.add_argument("--split-name", type=str, default="split")
    parser.add_argument("--encoder", type=str, default="dmpnn", choices=["dmpnn", "gine"])
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--role-embedding",
        type=str,
        default="film",
        choices=list(ROLE_EMBEDDING_TYPES),
    )
    parser.add_argument("--role-dim", type=int, default=32)
    parser.add_argument("--role-add-post-mlp", action="store_true")
    parser.add_argument("--role-concat-layers", type=int, default=1, choices=[1, 2])
    parser.add_argument(
        "--interaction",
        type=str,
        default="bilinear",
        choices=list(INTERACTION_TYPES),
    )
    parser.add_argument("--interaction-rank", type=int, default=32)
    parser.add_argument("--interaction-layers", type=int, default=1)
    parser.add_argument("--interaction-heads", type=int, default=8)
    parser.add_argument(
        "--bilinear-mode", type=str, default="shared", choices=list(BILINEAR_MODES)
    )
    parser.add_argument("--role-pair-gating", action="store_true")
    parser.add_argument("--role-mlp-abs-diff", action="store_true")
    parser.add_argument("--interaction-dropout", type=float, default=0.0)
    parser.add_argument("--pair-l2-weight", type=float, default=0.0)
    parser.add_argument(
        "--pooling", type=str, default="role_aware", choices=list(POOLING_TYPES)
    )
    parser.add_argument(
        "--prediction-head",
        type=str,
        default="latent_mlp",
        choices=list(PREDICTION_HEADS),
    )
    parser.add_argument("--reactant-tokens", type=str, default="ind", choices=["ind", "comb"])
    parser.add_argument("--no-product-branch", action="store_true")
    parser.add_argument("--ablate-role-pairs", type=str, nargs="*", default=None)
    parser.add_argument("--capacity-match-hidden", type=int, default=0)
    parser.add_argument(
        "--role-control", type=str, default="normal", choices=list(ROLE_CONTROL_MODES)
    )
    parser.add_argument("--role-perm-seed", type=int, default=42)
    parser.add_argument("--suzuki-strict-local", action="store_true")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--lr-milestones", type=int, nargs="+", default=[400, 450])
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
    parser.add_argument("--save-diagnostics", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--val-log-every", type=int, default=25)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.smoke:
        args.epochs = min(args.epochs, 2)
        args.batch_size = min(args.batch_size, 16)
        args.mc_passes = min(args.mc_passes, 2)
        args.val_log_every = 1
    run_experiment(args)


if __name__ == "__main__":
    main()
