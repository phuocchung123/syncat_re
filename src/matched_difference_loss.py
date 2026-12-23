"""Matched additive pair indexing, auxiliary difference loss, and diagnostics (R05).

Provides yield-blind BH context matching (fixing aryl halide, nucleophile,
catalyst, ligand, base, and product while varying the additive), vectorized
within-batch matched-pair difference MSE loss, pre-training batch pair-coverage
auditing, and validation-only matched-pair evaluation metrics in original yield
units.

Mathematical identity for context c with m_c distinct-additive reactions in a
batch and standardized residuals r_i = p_i - z_i:
    sum_{i<j in c} ((p_i - p_j) - (z_i - z_j))^2 = m_c * sum_{i in c} (r_i - r_bar_c)^2

Thus L_difference penalizes within-context residual spread (additive-relative
sensitivity), is invariant to any constant context offset r_bar_c, and weights
larger in-batch context clusters proportionally to m_c.

No atom mapping, no new dependencies, no extra RNG consumption, and no RDKit
parsing inside the training loop.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import pearsonr
import torch

from role_assignment import BHRoleAssigner, ChemicalRole, canonicalize_smiles


def _extract_single_role(assignment, role: ChemicalRole, label: str, rsmi: str) -> str:
    matches = [
        assignment.reactant_smiles[i]
        for i, r in enumerate(assignment.reactant_roles)
        if r == role
    ]
    if len(matches) != 1:
        raise ValueError(
            "Expected exactly 1 %s in BH reaction, found %d: %r"
            % (label, len(matches), rsmi)
        )
    can = canonicalize_smiles(matches[0])
    if can is None:
        raise ValueError("Could not canonicalize %s %r in: %r" % (label, matches[0], rsmi))
    return can


def parse_bh_context_and_additive(
    rsmi: str, assigner: Optional[BHRoleAssigner] = None
) -> Tuple[Tuple[str, str, str, str, str, str], str]:
    """Return yield-blind ``(context_key, canonical_additive)`` for a BH reaction.

    ``context_key = (aryl_halide, nucleophile, catalyst, ligand, base, product)``
    where ``product`` is the canonical product SMILES (multi-product canonical
    fragments joined in sorted order).
    """
    helper = assigner or BHRoleAssigner(validate_structure=True, allow_reordered=True)
    assignment = helper.assign(rsmi)
    aryl_halide = _extract_single_role(assignment, ChemicalRole.ELECTROPHILE, "aryl_halide", rsmi)
    nucleophile = _extract_single_role(assignment, ChemicalRole.NUCLEOPHILE, "nucleophile", rsmi)
    catalyst = _extract_single_role(assignment, ChemicalRole.CATALYST, "catalyst", rsmi)
    ligand = _extract_single_role(assignment, ChemicalRole.LIGAND, "ligand", rsmi)
    base = _extract_single_role(assignment, ChemicalRole.BASE, "base", rsmi)
    additive = _extract_single_role(assignment, ChemicalRole.ADDITIVE, "additive", rsmi)

    if not assignment.product_smiles:
        raise ValueError("BH reaction has no product SMILES: %r" % (rsmi,))
    prod_cans: List[str] = []
    for p_smi in assignment.product_smiles:
        can_p = canonicalize_smiles(p_smi)
        if can_p is None:
            raise ValueError("Could not canonicalize product %r in: %r" % (p_smi, rsmi))
        prod_cans.append(can_p)
    product_key = ".".join(sorted(prod_cans))
    context_key = (aryl_halide, nucleophile, catalyst, ligand, base, product_key)
    return context_key, additive


@dataclass
class BHMatchedPairIndex:
    """Partition-scoped matched-context and additive IDs (never global across splits)."""

    reaction_ids: List[int]
    context_ids: List[int]
    additive_ids: List[int]
    context_keys: List[Tuple[str, str, str, str, str, str]]
    additive_smiles: List[str]
    max_reaction_id: int
    total_possible_pairs: int
    context_sizes: Dict[int, int]

    @property
    def n_reactions(self) -> int:
        return len(self.reaction_ids)

    @property
    def n_contexts(self) -> int:
        return len(self.context_keys)

    @property
    def n_additives(self) -> int:
        return len(self.additive_smiles)

    def build_lookup_tensors(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build 1D ``reaction_id`` lookup tensors filled with ``-1`` for non-members."""
        size = int(self.max_reaction_id) + 1
        ctx_tbl = torch.full((size,), -1, dtype=torch.long, device=device)
        add_tbl = torch.full((size,), -1, dtype=torch.long, device=device)
        rid_t = torch.as_tensor(self.reaction_ids, dtype=torch.long, device=device)
        ctx_tbl[rid_t] = torch.as_tensor(self.context_ids, dtype=torch.long, device=device)
        add_tbl[rid_t] = torch.as_tensor(self.additive_ids, dtype=torch.long, device=device)
        return ctx_tbl, add_tbl

    def enumerate_all_pairs(self) -> List[Tuple[int, int]]:
        """Enumerate all unique unordered matched pairs ``(rid_a, rid_b)`` with ``rid_a < rid_b``."""
        by_ctx: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for rid, cid, aid in zip(self.reaction_ids, self.context_ids, self.additive_ids):
            by_ctx[cid].append((rid, aid))
        pairs: List[Tuple[int, int]] = []
        for cid in sorted(by_ctx.keys()):
            members = sorted(by_ctx[cid], key=lambda item: item[0])
            for pos_i in range(len(members)):
                rid_i, add_i = members[pos_i]
                for pos_j in range(pos_i + 1, len(members)):
                    rid_j, add_j = members[pos_j]
                    if add_i != add_j:
                        pairs.append((rid_i, rid_j))
        return pairs


def build_bh_matched_pair_index(
    rsmis: Sequence[str],
    reaction_ids: Sequence[int],
    min_reaction_id_capacity: int = 0,
) -> BHMatchedPairIndex:
    """Construct partition-only context and additive indices without inspecting yields."""
    if len(rsmis) != len(reaction_ids):
        raise ValueError("rsmis and reaction_ids must have identical length")
    if len(set(int(r) for r in reaction_ids)) != len(reaction_ids):
        raise ValueError("Duplicate reaction_ids detected in matched pair index")

    assigner = BHRoleAssigner(validate_structure=True, allow_reordered=True)
    ctx_map: Dict[Tuple[str, str, str, str, str, str], int] = {}
    add_map: Dict[str, int] = {}
    ctx_keys: List[Tuple[str, str, str, str, str, str]] = []
    add_list: List[str] = []
    rids_out: List[int] = []
    cids_out: List[int] = []
    aids_out: List[int] = []
    ctx_add_counts: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    ctx_sizes: Dict[int, int] = defaultdict(int)

    for rsmi, rid_raw in zip(rsmis, reaction_ids):
        rid = int(rid_raw)
        if rid < 0:
            raise ValueError("reaction_id must be non-negative, got %d" % rid)
        ctx_key, add_smi = parse_bh_context_and_additive(rsmi, assigner=assigner)
        if ctx_key not in ctx_map:
            ctx_map[ctx_key] = len(ctx_keys)
            ctx_keys.append(ctx_key)
        if add_smi not in add_map:
            add_map[add_smi] = len(add_list)
            add_list.append(add_smi)
        cid = ctx_map[ctx_key]
        aid = add_map[add_smi]
        rids_out.append(rid)
        cids_out.append(cid)
        aids_out.append(aid)
        ctx_sizes[cid] += 1
        ctx_add_counts[cid][aid] += 1

    total_pairs = 0
    for cid, counts in ctx_add_counts.items():
        n_c = ctx_sizes[cid]
        same_add_pairs = sum(cnt * (cnt - 1) // 2 for cnt in counts.values())
        total_pairs += (n_c * (n_c - 1) // 2) - same_add_pairs

    max_rid = max(max(rids_out, default=0), int(min_reaction_id_capacity))
    return BHMatchedPairIndex(
        reaction_ids=rids_out,
        context_ids=cids_out,
        additive_ids=aids_out,
        context_keys=ctx_keys,
        additive_smiles=add_list,
        max_reaction_id=max_rid,
        total_possible_pairs=int(total_pairs),
        context_sizes=dict(ctx_sizes),
    )


def find_batch_matched_pairs(
    context_ids: torch.Tensor,
    additive_ids: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return unique unordered in-batch matched pair indices ``(idx_i, idx_j)`` with ``i < j``.

    Requires ``context_ids[i] >= 0``, ``context_ids[i] == context_ids[j]``,
    and ``additive_ids[i] != additive_ids[j]``. Consumes zero random numbers.
    """
    if context_ids.shape != additive_ids.shape or context_ids.ndim != 1:
        raise ValueError("context_ids and additive_ids must be 1D tensors of equal shape")
    bsz = int(context_ids.shape[0])
    if bsz < 2:
        empty = context_ids.new_empty(0, dtype=torch.long)
        return empty, empty
    idx_i, idx_j = torch.triu_indices(bsz, bsz, offset=1, device=context_ids.device)
    valid = (
        (context_ids[idx_i] >= 0)
        & (context_ids[idx_i] == context_ids[idx_j])
        & (additive_ids[idx_i] != additive_ids[idx_j])
    )
    return idx_i[valid], idx_j[valid]


def compute_matched_difference_loss(
    pred_scaled: torch.Tensor,
    target_scaled: torch.Tensor,
    context_ids: torch.Tensor,
    additive_ids: torch.Tensor,
) -> Tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]:
    """Compute auxiliary matched-pair MSE on standardized predictions (no detaching/clipping).

    Returns ``(diff_loss, n_valid_pairs, idx_i, idx_j)``. When ``n_valid_pairs == 0``,
    ``diff_loss`` is an exact zero tensor on the same device and dtype.
    """
    idx_i, idx_j = find_batch_matched_pairs(context_ids, additive_ids)
    n_pairs = int(idx_i.numel())
    if n_pairs == 0:
        return pred_scaled.new_zeros(()), 0, idx_i, idx_j
    true_delta = target_scaled[idx_i] - target_scaled[idx_j]
    pred_delta = pred_scaled[idx_i] - pred_scaled[idx_j]
    diff_loss = torch.mean((pred_delta - true_delta) ** 2)
    return diff_loss, n_pairs, idx_i, idx_j


def _record_unique_pairs(
    rid_t: torch.Tensor,
    b_idx: torch.Tensor,
    ii: torch.Tensor,
    jj: torch.Tensor,
    ep: int,
    uniq_epoch0: set,
    uniq_all: set,
) -> None:
    ra = rid_t[b_idx[ii]].tolist()
    rb = rid_t[b_idx[jj]].tolist()
    for a, b in zip(ra, rb):
        key = (a, b) if a < b else (b, a)
        if ep == 0:
            uniq_epoch0.add(key)
        uniq_all.add(key)


def audit_batch_pair_coverage(
    pair_index: BHMatchedPairIndex,
    seed: int = 42,
    batch_size: int = 128,
    n_epochs: int = 500,
) -> Dict[str, Any]:
    """Simulate exact PyTorch DataLoader shuffling to audit in-batch pair coverage."""
    n = pair_index.n_reactions
    bs = max(1, min(int(batch_size), n))
    drop_last = n > bs
    gen = torch.Generator()
    gen.manual_seed(int(seed))

    ctx_t = torch.as_tensor(pair_index.context_ids, dtype=torch.long)
    add_t = torch.as_tensor(pair_index.additive_ids, dtype=torch.long)
    rid_t = torch.as_tensor(pair_index.reaction_ids, dtype=torch.long)

    pairs_per_epoch: List[int] = []
    batch_pair_counts: List[int] = []
    uniq_epoch0: set = set()
    uniq_all: set = set()

    for ep in range(int(n_epochs)):
        perm = torch.randperm(n, generator=gen)
        usable = (n // bs) * bs if drop_last else n
        ep_pairs = 0
        for start in range(0, usable, bs):
            b_idx = perm[start: start + bs]
            ii, jj = find_batch_matched_pairs(ctx_t[b_idx], add_t[b_idx])
            cnt = int(ii.numel())
            batch_pair_counts.append(cnt)
            ep_pairs += cnt
            if cnt > 0 and ep < 50:
                _record_unique_pairs(rid_t, b_idx, ii, jj, ep, uniq_epoch0, uniq_all)
        pairs_per_epoch.append(ep_pairs)

    total_batches = len(batch_pair_counts)
    zero_batches = sum(1 for c in batch_pair_counts if c == 0)
    mean_ep_pairs = float(np.mean(pairs_per_epoch)) if pairs_per_epoch else 0.0
    return {
        "seed": int(seed),
        "batch_size": bs,
        "drop_last": bool(drop_last),
        "n_epochs_simulated": int(n_epochs),
        "n_reactions": n,
        "n_contexts": pair_index.n_contexts,
        "n_additives": pair_index.n_additives,
        "total_possible_pairs": pair_index.total_possible_pairs,
        "mean_pairs_per_batch": float(np.mean(batch_pair_counts)) if total_batches else 0.0,
        "min_pairs_per_batch": int(np.min(batch_pair_counts)) if total_batches else 0,
        "max_pairs_per_batch": int(np.max(batch_pair_counts)) if total_batches else 0,
        "mean_pairs_per_epoch": mean_ep_pairs,
        "pct_zero_pair_batches": (100.0 * zero_batches / total_batches) if total_batches else 0.0,
        "unique_pairs_epoch0": len(uniq_epoch0),
        "unique_pairs_first50_epochs": len(uniq_all),
        "fraction_possible_pairs_per_epoch": (
            mean_ep_pairs / pair_index.total_possible_pairs
            if pair_index.total_possible_pairs > 0
            else 0.0
        ),
    }


def extract_oriented_matched_deltas(
    reaction_ids: Sequence[int],
    rsmis: Sequence[str],
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> Dict[str, np.ndarray]:
    """Return oriented ``rid_a < rid_b`` matched-pair true/predicted yield deltas."""
    pair_index = build_bh_matched_pair_index(rsmis, reaction_ids)
    pos_by_rid = {int(rid): pos for pos, rid in enumerate(reaction_ids)}
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    pairs = pair_index.enumerate_all_pairs()
    if not pairs:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float64)
        return {
            "rid_a": empty_i,
            "rid_b": empty_i,
            "true_delta": empty_f,
            "pred_delta": empty_f,
        }
    rid_a = np.asarray([p[0] for p in pairs], dtype=np.int64)
    rid_b = np.asarray([p[1] for p in pairs], dtype=np.int64)
    idx_a = np.asarray([pos_by_rid[p[0]] for p in pairs], dtype=np.int64)
    idx_b = np.asarray([pos_by_rid[p[1]] for p in pairs], dtype=np.int64)
    return {
        "rid_a": rid_a,
        "rid_b": rid_b,
        "true_delta": yt[idx_a] - yt[idx_b],
        "pred_delta": yp[idx_a] - yp[idx_b],
    }


def compute_matched_pair_metrics(
    reaction_ids: Sequence[int],
    rsmis: Sequence[str],
    y_true: Sequence[float],
    y_pred: Sequence[float],
    tie_eps: float = 1e-9,
) -> Dict[str, Any]:
    """Evaluate matched-pair yield difference accuracy in original yield units.

    Canonical orientation: ``delta = y[rid_a] - y[rid_b]`` with ``rid_a < rid_b``.
    Tie policy for ordering accuracy: exclude pairs with ``|true_delta| <= tie_eps``
    from the denominator; predicted ties (``|pred_delta| <= tie_eps``) on non-tied
    actual pairs are counted as incorrect.
    """
    deltas = extract_oriented_matched_deltas(reaction_ids, rsmis, y_true, y_pred)
    td = deltas["true_delta"]
    pd_arr = deltas["pred_delta"]
    n_pairs = int(td.size)
    tie_policy = (
        "exclude |true_delta| <= %.0e from denominator; count |pred_delta| <= %.0e as incorrect"
        % (tie_eps, tie_eps)
    )
    if n_pairs == 0:
        return {
            "n_matched_pairs": 0,
            "actual_mean_abs_diff": float("nan"),
            "pred_mean_abs_diff": float("nan"),
            "diff_mae": float("nan"),
            "diff_rmse": float("nan"),
            "diff_pearson": None,
            "correct_ordering_acc": float("nan"),
            "n_actual_ties": 0,
            "n_non_tied_pairs": 0,
            "n_pred_ties_on_nontied": 0,
            "orientation": "rid_a < rid_b (delta = y_a - y_b)",
            "tie_policy": tie_policy,
        }

    err = pd_arr - td
    non_tie = np.abs(td) > tie_eps
    n_non_tie = int(np.sum(non_tie))
    n_actual_ties = n_pairs - n_non_tie
    if n_non_tie > 0:
        td_nt = td[non_tie]
        pd_nt = pd_arr[non_tie]
        pred_ties = int(np.sum(np.abs(pd_nt) <= tie_eps))
        correct = int(np.sum((td_nt * pd_nt) > 0.0))
        ord_acc = float(correct / n_non_tie)
    else:
        pred_ties = 0
        ord_acc = float("nan")

    if n_pairs >= 2 and not np.isclose(np.std(td), 0.0) and not np.isclose(np.std(pd_arr), 0.0):
        corr_r, _ = pearsonr(td, pd_arr)
        diff_pearson: Optional[float] = float(corr_r)
    else:
        diff_pearson = None

    return {
        "n_matched_pairs": n_pairs,
        "actual_mean_abs_diff": float(np.mean(np.abs(td))),
        "pred_mean_abs_diff": float(np.mean(np.abs(pd_arr))),
        "diff_mae": float(np.mean(np.abs(err))),
        "diff_rmse": float(np.sqrt(np.mean(err ** 2))),
        "diff_pearson": diff_pearson,
        "correct_ordering_acc": ord_acc,
        "n_actual_ties": n_actual_ties,
        "n_non_tied_pairs": n_non_tie,
        "n_pred_ties_on_nontied": pred_ties,
        "orientation": "rid_a < rid_b (delta = y_a - y_b)",
        "tie_policy": tie_policy,
    }
