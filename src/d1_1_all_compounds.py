"""D1_1 graph-only heavy-atom hydrogen counts ([n_h1, n_h2, n_h3plus]) for every molecule.

Computes three raw integer hydrogen-count features strictly from the existing
155-dimensional PyG atom tensor ``g.x`` (columns 0:118 atomic number, heavy atoms
at 2:118; columns 133:137 attached-H bins for 1, 2, 3, >=4) for every real
molecule on both reactant and product sides.

This module uses NO chemical roles, NO isoxazole matching, NO SMARTS, NO atom
mapping, NO fixed molecule positions, and NO SMILES lookup table.
"""

from collections import defaultdict
import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
import torch
from torch_geometric.nn.pool import global_add_pool

from data import GraphDataset
from preprocess_utils import add_mol

D1_1_DESCRIPTOR_NAMES: Tuple[str, ...] = ("n_h1", "n_h2", "n_h3plus")
D1_1_DIM = len(D1_1_DESCRIPTOR_NAMES)
D1_1_SCHEMA_VERSION = 1

NODE_IN_FEATS_EXPECTED = 155
ATOM_Z_START = 0
ATOM_Z_END = 118
ATOM_HEAVY_START = 2  # Z >= 2 (excludes padding Z=0 and hydrogen Z=1)
ATOM_H_START = 133
ATOM_H_END = 137  # H counts: 1, 2, 3, >=4

EXPECTED_SPLITS_MANIFEST_SCHEMA = "d1-1-bh-splits-v1"
EXPECTED_SPLITS_MANIFEST_SHA256 = (
    "c9f3e63675c8c39f017f88e07cb6d429038a73f5d859b40fbd18a88bf1bb8107"
)
EXPECTED_REF_CSV_SHA256 = (
    "df9388cda772ea8163fcba55b979818056adc3e5588ce6fb569519506a502665"
)

DEFAULT_D1_1_ARMS: Tuple[str, ...] = ("M0", "D1_1")
DEFAULT_D1_1_SEEDS: Tuple[int, ...] = (42, 43, 44)
DEFAULT_D1_1_DATASETS: Tuple[str, ...] = ("bh", "bh_ood")

FROZEN_D1_1_SPLITS: Tuple[Dict[str, Any], ...] = (
    {
        "dataset": "bh",
        "split": "fullcv01_split70",
        "rel_dir": "npz/bh/fullcv01_split70",
        "pooled": 2768,
        "exclude": 0,
        "fit": 2768,
        "test": 1187,
    },
    {
        "dataset": "bh_ood",
        "split": "test1",
        "rel_dir": "npz/bh/test1",
        "pooled": 3058,
        "exclude": 1,
        "fit": 3057,
        "test": 897,
    },
    {
        "dataset": "bh_ood",
        "split": "test2",
        "rel_dir": "npz/bh/test2",
        "pooled": 3056,
        "exclude": 1,
        "fit": 3055,
        "test": 899,
    },
    {
        "dataset": "bh_ood",
        "split": "test3",
        "rel_dir": "npz/bh/test3",
        "pooled": 3059,
        "exclude": 1,
        "fit": 3058,
        "test": 896,
    },
    {
        "dataset": "bh_ood",
        "split": "test4",
        "rel_dir": "npz/bh/test4",
        "pooled": 3056,
        "exclude": 1,
        "fit": 3055,
        "test": 899,
    },
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file_sha256(path: str, expected_sha256: str, label: str = "file") -> str:
    if not os.path.isfile(path):
        raise FileNotFoundError("Missing required %s: %s" % (label, path))
    actual = sha256_file(path)
    if expected_sha256 and actual.lower() != expected_sha256.lower():
        raise RuntimeError(
            "SHA-256 mismatch for %s (%s): actual=%s expected=%s"
            % (label, path, actual, expected_sha256)
        )
    return actual


def d1_1_schema_hash() -> str:
    """Return SHA-256 hex digest of the frozen D1_1 graph-only descriptor schema."""
    payload = {
        "schema_version": D1_1_SCHEMA_VERSION,
        "descriptor_names": list(D1_1_DESCRIPTOR_NAMES),
        "node_in_feats": NODE_IN_FEATS_EXPECTED,
        "atomic_num_slice": [ATOM_Z_START, ATOM_Z_END],
        "heavy_slice": [ATOM_HEAVY_START, ATOM_Z_END],
        "h_bins_slice": [ATOM_H_START, ATOM_H_END],
        "h_bin_mapping": {"n_h1": [133], "n_h2": [134], "n_h3plus": [135, 136]},
        "aggregation": "global_add_pool",
        "sides": ["reactant", "product"],
        "role_free": True,
        "scaling": "none",
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _resolve_batch_index(
    g: Any, num_nodes: int, x: torch.Tensor, batch_size: Optional[int]
) -> Tuple[torch.Tensor, int]:
    raw_batch = getattr(g, "batch", None)
    if raw_batch is None:
        resolved_bs = 1 if batch_size is None else int(batch_size)
        if resolved_bs < 1:
            raise ValueError("batch_size must be >= 1, got %d" % resolved_bs)
        return torch.zeros(num_nodes, dtype=torch.long, device=x.device), resolved_bs

    batch = raw_batch.to(device=x.device, dtype=torch.long)
    if batch.ndim != 1 or int(batch.shape[0]) != num_nodes:
        raise ValueError(
            "g.batch must be 1D with length %d matching g.x rows, got %s"
            % (num_nodes, tuple(batch.shape))
        )
    if batch_size is None:
        ng = getattr(g, "num_graphs", None)
        if ng is not None:
            resolved_bs = int(ng)
        elif num_nodes > 0:
            resolved_bs = int(batch.max().item()) + 1
        else:
            resolved_bs = 1
    else:
        resolved_bs = int(batch_size)
    if resolved_bs < 1:
        raise ValueError("batch_size must be >= 1, got %d" % resolved_bs)
    if num_nodes > 0 and bool(torch.any((batch < 0) | (batch >= resolved_bs)).item()):
        raise ValueError(
            "g.batch contains out-of-range graph indices for batch_size=%d" % resolved_bs
        )
    return batch, resolved_bs


def _validate_real_nodes(
    x: torch.Tensor, batch: torch.Tensor, resolved_bs: int, mask_b: Optional[torch.Tensor]
) -> None:
    if not bool(torch.all(torch.isfinite(x)).item()):
        raise ValueError("Malformed graph input: g.x contains non-finite values")
    node_counts = global_add_pool(
        torch.ones((int(x.shape[0]), 1), dtype=torch.float32, device=x.device),
        batch,
        size=resolved_bs,
    ).squeeze(-1)
    if mask_b is not None:
        if not bool(torch.all(node_counts[mask_b] >= 1.0).item()):
            raise ValueError("Real (unmasked) molecule slot has 0 atoms in graph batch")
        real_nodes = mask_b[batch]
    else:
        real_nodes = torch.ones(int(x.shape[0]), dtype=torch.bool, device=x.device)
    if not bool(torch.any(real_nodes).item()):
        return
    rz = x[real_nodes, ATOM_Z_START:ATOM_Z_END]
    rh = x[real_nodes, ATOM_H_START:ATOM_H_END]
    if not bool(torch.all((rz == 0) | (rz == 1)).item()) or not bool(torch.all(rz.sum(dim=1) == 1).item()):
        raise ValueError("Malformed real atom: atomic-number block 0:118 must be one-hot")
    if not bool(torch.all((rh == 0) | (rh == 1)).item()) or not bool(torch.all(rh.sum(dim=1) <= 1).item()):
        raise ValueError("Malformed real atom: H-count block 133:137 must be binary with sum <= 1")


def extract_graph_hydrogen_counts(
    g: Any,
    batch_size: Optional[int] = None,
    slot_mask: Optional[torch.Tensor] = None,
    validate_real: bool = True,
) -> torch.Tensor:
    """Compute ``[batch_size, 3]`` raw ``[n_h1, n_h2, n_h3plus]`` from one PyG slot batch.

    Strictly uses ``g.x`` columns ``0:118`` (atomic number; heavy atoms ``2:118``)
    and ``133:137`` (H counts 1, 2, 3, >=4). Works on batched and unbatched graphs
    without reparsing SMILES. When ``slot_mask`` is provided, validates every
    real (masked-in) graph has >= 1 node and valid atomic/H one-hot blocks.
    """
    x = g.x
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or int(x.shape[1]) != NODE_IN_FEATS_EXPECTED:
        raise ValueError("D1_1 requires 2D g.x with %d columns" % NODE_IN_FEATS_EXPECTED)
    num_nodes = int(x.shape[0])
    batch, resolved_bs = _resolve_batch_index(g, num_nodes, x, batch_size)
    mask_b: Optional[torch.Tensor] = None
    if slot_mask is not None:
        mask_b = slot_mask.to(device=x.device, dtype=torch.bool)
        if mask_b.ndim != 1 or int(mask_b.shape[0]) != resolved_bs:
            raise ValueError("slot_mask must be 1D of length %d, got %s" % (resolved_bs, tuple(mask_b.shape)))

    if num_nodes == 0:
        if validate_real and mask_b is not None and bool(torch.any(mask_b).item()):
            raise ValueError("Real (unmasked) molecule slot received an empty graph (0 nodes)")
        return torch.zeros((resolved_bs, D1_1_DIM), dtype=x.dtype, device=x.device)
    if validate_real:
        _validate_real_nodes(x, batch, resolved_bs, mask_b)

    heavy = x[:, ATOM_HEAVY_START:ATOM_Z_END].sum(dim=1) > 0
    bins = torch.stack((x[:, 133], x[:, 134], x[:, 135] + x[:, 136]), dim=1)
    bins = bins * heavy[:, None].to(bins.dtype)
    counts = global_add_pool(bins, batch, size=resolved_bs)
    if mask_b is not None:
        counts = counts * mask_b.unsqueeze(-1).to(counts.dtype)
    if validate_real and not bool(torch.all(torch.isfinite(counts) & (counts >= 0)).item()):
        raise ValueError("Malformed D1_1 counts: non-finite or negative pooled values")
    return counts


def extract_side_hydrogen_counts(
    mols: Sequence[Any],
    side_mask: torch.Tensor,
    validate_real: bool = True,
) -> torch.Tensor:
    """Stack slot outputs as ``[B, slots, 3]`` respecting ``side_mask``."""
    bsz, n_slots = int(side_mask.shape[0]), int(side_mask.shape[1])
    if len(mols) != n_slots:
        raise ValueError(
            "Expected %d slot graphs matching mask, got %d" % (n_slots, len(mols))
        )
    slot_outs = [
        extract_graph_hydrogen_counts(
            mols[s], batch_size=bsz, slot_mask=side_mask[:, s], validate_real=validate_real
        )
        for s in range(n_slots)
    ]
    return torch.stack(slot_outs, dim=1)


def rdkit_hydrogen_counts_from_smiles(smi: str) -> Tuple[int, int, int]:
    """Independent RDKit reference ``(n_h1, n_h2, n_h3plus)`` after RemoveHs."""
    if not isinstance(smi, str) or not smi.strip():
        raise ValueError("Empty or non-string SMILES: %r" % (smi,))
    mol = Chem.MolFromSmiles(smi.strip().replace("~", "-"))
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("RDKit failed to parse SMILES: %r" % (smi,))
    mol = Chem.RemoveHs(mol)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Empty molecule after RemoveHs: %r" % (smi,))
    n_h1 = 0
    n_h2 = 0
    n_h3plus = 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        nh = int(atom.GetTotalNumHs(includeNeighbors=True))
        if nh == 1:
            n_h1 += 1
        elif nh == 2:
            n_h2 += 1
        elif nh >= 3:
            n_h3plus += 1
    return (n_h1, n_h2, n_h3plus)


def graph_from_smiles_for_check(smi: str) -> torch.Tensor:
    """Build node_attr tensor via ``preprocess_utils.add_mol`` (for verification only)."""
    mol = Chem.MolFromSmiles(smi.strip().replace("~", "-"))
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("RDKit failed to parse SMILES: %r" % (smi,))
    mol = Chem.RemoveHs(mol)
    md: Dict[str, list] = {
        "n_node": [], "n_edge": [], "node_attr": [], "edge_attr": [], "src": [], "dst": [],
    }
    add_mol(md, mol)
    return torch.tensor(md["node_attr"][0], dtype=torch.float32)


def _derive_ood_exclusions_from_groups(
    pool_group_ids: Sequence[int], test_group_ids: Sequence[int]
) -> List[int]:
    test_set = {int(g) for g in test_group_ids}
    return [i for i, gid in enumerate(pool_group_ids) if int(gid) in test_set]


def _npz_row_count(npz_path: str) -> int:
    with np.load(npz_path, allow_pickle=True) as z:
        rxn = z["reaction"].item()
        return int(np.asarray(rxn["y"]).shape[0])


def _verify_one_split_manifest(
    spec: Dict[str, Any], entry: Dict[str, Any], data_root: str
) -> Dict[str, Any]:
    sp_name = spec["split"]
    inp_dir = os.path.join(data_root, *spec["rel_dir"].split("/"))
    files_spec = entry.get("files") or {}
    if set(files_spec.keys()) != {"train.npz", "valid.npz", "test.npz"}:
        raise RuntimeError("Unexpected files spec for %s: %s" % (sp_name, list(files_spec.keys())))

    file_hashes: Dict[str, str] = {}
    row_counts: Dict[str, int] = {}
    for fn in ("train.npz", "valid.npz", "test.npz"):
        fp = os.path.join(inp_dir, fn)
        fmeta = files_spec[fn]
        file_hashes[fn] = verify_file_sha256(fp, fmeta["sha256"], label="%s/%s" % (sp_name, fn))
        nrows = _npz_row_count(fp)
        if nrows != int(fmeta["rows"]):
            raise RuntimeError("Row count mismatch for %s/%s: %d != %d" % (sp_name, fn, nrows, int(fmeta["rows"])))
        row_counts[fn] = nrows

    n_pooled = row_counts["train.npz"] + row_counts["valid.npz"]
    n_test = row_counts["test.npz"]
    if n_pooled != spec["pooled"] or n_test != spec["test"]:
        raise RuntimeError("Split count mismatch for %s: pooled=%d test=%d" % (sp_name, n_pooled, n_test))

    listed_excl = sorted(int(i) for i in entry.get("excluded_pool_indices", []))
    if len(listed_excl) != spec["exclude"]:
        raise RuntimeError("Exclusion count mismatch for %s: %d != %d" % (sp_name, len(listed_excl), spec["exclude"]))

    is_ood = spec["dataset"] == "bh_ood"
    pool_group_ids: Optional[List[int]] = None
    test_group_ids: Optional[List[int]] = None
    if is_ood:
        pool_group_ids = [int(g) for g in entry["pool_group_ids"]]
        test_group_ids = [int(g) for g in entry["test_group_ids"]]
        if len(pool_group_ids) != n_pooled or len(test_group_ids) != n_test:
            raise RuntimeError("Group ID array length mismatch for %s" % sp_name)
        derived_excl = sorted(_derive_ood_exclusions_from_groups(pool_group_ids, test_group_ids))
        if derived_excl != listed_excl:
            raise RuntimeError("Derived exclusion mismatch for %s: %s != %s" % (sp_name, derived_excl, listed_excl))
        kept_groups = {pool_group_ids[i] for i in range(n_pooled) if i not in set(derived_excl)}
        if kept_groups & set(test_group_ids):
            raise RuntimeError("Group leakage remains in %s after exclusion" % sp_name)
    elif listed_excl:
        raise RuntimeError("Random split %s must have zero exclusions" % sp_name)

    fit_indices = [i for i in range(n_pooled) if i not in set(listed_excl)]
    if len(fit_indices) != int(entry["n_fit"]) or len(fit_indices) != spec["fit"] or n_test != int(entry["n_test"]):
        raise RuntimeError("Fit/test count mismatch for %s" % sp_name)

    return {
        "dataset": spec["dataset"],
        "split": sp_name,
        "input_dir": inp_dir,
        "file_hashes": file_hashes,
        "row_counts": row_counts,
        "n_pooled": n_pooled,
        "excluded_pool_indices": listed_excl,
        "fit_pool_indices": fit_indices,
        "n_fit": len(fit_indices),
        "n_test": n_test,
        "pool_group_ids": pool_group_ids,
        "test_group_ids": test_group_ids,
        "n_unique_fit_groups": len({pool_group_ids[i] for i in fit_indices}) if pool_group_ids is not None else None,
        "n_unique_test_groups": len(set(test_group_ids)) if test_group_ids is not None else None,
        "zero_group_overlap_verified": bool(is_ood),
    }


def load_and_verify_splits_manifest(
    manifest_path: str,
    data_folder: str,
    expected_sha256: str = EXPECTED_SPLITS_MANIFEST_SHA256,
) -> Dict[str, Any]:
    """Verify frozen D1_1 split manifest SHA-256, NPZ hashes, counts, and exclusions.

    Group IDs are used strictly for split integrity, training-side grouped smoke
    holdouts, and post-prediction anonymous reporting — never inside the model.
    """
    actual_sha = verify_file_sha256(manifest_path, expected_sha256, label="splits manifest")
    with open(manifest_path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if raw.get("schema") != EXPECTED_SPLITS_MANIFEST_SCHEMA:
        raise RuntimeError("Unexpected splits manifest schema: %r" % (raw.get("schema"),))
    splits_obj = raw.get("splits")
    expected_names = {s["split"] for s in FROZEN_D1_1_SPLITS}
    if not isinstance(splits_obj, dict) or set(splits_obj.keys()) != expected_names:
        raise RuntimeError("Splits manifest missing or mismatched 'splits' entries")
    data_root = os.path.abspath(data_folder)
    verified_splits = {
        spec["split"]: _verify_one_split_manifest(spec, splits_obj[spec["split"]], data_root)
        for spec in FROZEN_D1_1_SPLITS
    }
    return {
        "schema": raw["schema"],
        "manifest_path": os.path.abspath(manifest_path),
        "manifest_sha256": actual_sha,
        "splits": verified_splits,
    }


def make_grouped_indices_from_ids(
    group_ids: Sequence[int], n_folds: int = 3
) -> Tuple[List[List[int]], Dict[int, List[int]]]:
    """Deterministic round-robin grouped K-fold using integer group IDs only."""
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2, got %d" % n_folds)
    unique_groups = sorted({int(g) for g in group_ids})
    if len(unique_groups) < n_folds:
        raise ValueError(
            "Need at least %d distinct groups for grouped CV, got %d"
            % (n_folds, len(unique_groups))
        )
    by_group: Dict[int, List[int]] = {g: [] for g in unique_groups}
    for pos, gid in enumerate(group_ids):
        by_group[int(gid)].append(pos)
    folds: List[List[int]] = [[] for _ in range(n_folds)]
    fold_groups: Dict[int, List[int]] = {f: [] for f in range(n_folds)}
    for gi, gid in enumerate(unique_groups):
        f = gi % n_folds
        folds[f].extend(by_group[gid])
        fold_groups[f].append(gid)
    for f in range(n_folds):
        folds[f].sort()
    return folds, fold_groups


def _canonical_cached(tok: str, cache: Dict[str, str]) -> str:
    cs = cache.get(tok)
    if cs is None:
        mol = Chem.RemoveHs(Chem.MolFromSmiles(tok.replace("~", "-")))
        cs = Chem.MolToSmiles(mol, isomericSmiles=True)
        cache[tok] = cs
    return cs


def _verify_npz_side_tokens(
    side: str,
    tokens: Sequence[str],
    graphs: Sequence[Any],
    expected_map: Dict[Tuple[str, str], Tuple[int, int, int]],
    observed_occ: Dict[Tuple[str, str], int],
    tok_cache: Dict[str, str],
) -> None:
    if len(graphs) != len(tokens):
        raise RuntimeError("Token/mask count mismatch on %s side: %d vs %d" % (side, len(graphs), len(tokens)))
    for tok, g in zip(tokens, graphs):
        key = (side, _canonical_cached(tok, tok_cache))
        observed_occ[key] += 1
        g_vec = tuple(int(v) for v in extract_graph_hydrogen_counts(g)[0].tolist())
        if g_vec != expected_map.get(key):
            raise RuntimeError("NPZ %s mismatch for %s: %s vs %s" % (side, key[1], g_vec, expected_map.get(key)))


def _verify_npz_against_reference(
    fullcv01_dir: str,
    expected_map: Dict[Tuple[str, str], Tuple[int, int, int]],
    expected_occ: Dict[Tuple[str, str], int],
) -> None:
    observed_occ: Dict[Tuple[str, str], int] = defaultdict(int)
    tok_cache: Dict[str, str] = {}
    for fn in ("train.npz", "valid.npz"):
        ds = GraphDataset(os.path.join(fullcv01_dir, fn))
        for idx in range(len(ds)):
            item = ds[idx]
            left, right = item[-1].split(">>")
            r_toks = [t.strip() for t in left.split(".") if t.strip()]
            p_toks = [t.strip() for t in right.split(".") if t.strip()]
            r_graphs = [item[s] for s, flag in enumerate(item[-4]) if flag]
            p_graphs = [item[ds.rmol_max_cnt + s] for s, flag in enumerate(item[-3]) if flag]
            _verify_npz_side_tokens("reactant", r_toks, r_graphs, expected_map, observed_occ, tok_cache)
            _verify_npz_side_tokens("product", p_toks, p_graphs, expected_map, observed_occ, tok_cache)
    if dict(observed_occ) != expected_occ:
        raise RuntimeError("Occurrence count mismatch between FullCV01 NPZs and reference CSV")


def verify_hydrogen_reference_csv(
    ref_csv_path: str,
    fullcv01_dir: str,
    expected_sha256: str = EXPECTED_REF_CSV_SHA256,
) -> Dict[str, Any]:
    """Verify every reference CSV row against graph-derived and RDKit counts plus NPZ tensors."""
    actual_sha = verify_file_sha256(ref_csv_path, expected_sha256, label="hydrogen reference CSV")
    df = pd.read_csv(ref_csv_path)
    required_cols = [
        "side", "canonical_smiles", "n_h1", "n_h2", "n_h3plus", "fullcv01_train_valid_occurrences",
    ]
    if list(df.columns) != required_cols:
        raise RuntimeError("Reference CSV columns mismatch: %s" % (list(df.columns),))

    from torch_geometric.data import Data

    by_vector: Dict[Tuple[int, int, int], List[str]] = defaultdict(list)
    expected_map: Dict[Tuple[str, str], Tuple[int, int, int]] = {}
    expected_occ: Dict[Tuple[str, str], int] = {}
    for _, row in df.iterrows():
        side = str(row["side"]).strip()
        smi = str(row["canonical_smiles"]).strip()
        exp_vec = (int(row["n_h1"]), int(row["n_h2"]), int(row["n_h3plus"]))
        expected_map[(side, smi)] = exp_vec
        expected_occ[(side, smi)] = int(row["fullcv01_train_valid_occurrences"])

        if rdkit_hydrogen_counts_from_smiles(smi) != exp_vec:
            raise RuntimeError("RDKit mismatch for %s %s" % (side, smi))
        g_vec = tuple(int(v) for v in extract_graph_hydrogen_counts(Data(x=graph_from_smiles_for_check(smi)))[0])
        if g_vec != exp_vec:
            raise RuntimeError("Graph mismatch for %s %s: %s != %s" % (side, smi, g_vec, exp_vec))
        alt_smi = Chem.MolToSmiles(Chem.RemoveHs(Chem.MolFromSmiles(smi)), doRandom=True, isomericSmiles=True)
        alt_vec = tuple(
            int(v) for v in extract_graph_hydrogen_counts(Data(x=graph_from_smiles_for_check(alt_smi)))[0]
        )
        if alt_vec != exp_vec:
            raise RuntimeError("Atom-order mismatch for %s %s" % (side, smi))
        by_vector[exp_vec].append("%s:%s" % (side, smi))

    _verify_npz_against_reference(fullcv01_dir, expected_map, expected_occ)
    collisions = [
        {"vector": list(vec), "count": len(names), "structures": sorted(names)}
        for vec, names in sorted(by_vector.items())
        if len(names) > 1
    ]
    return {
        "ref_csv_path": os.path.abspath(ref_csv_path),
        "ref_csv_sha256": actual_sha,
        "n_reference_rows": int(len(df)),
        "n_reactant_structures": int((df["side"] == "reactant").sum()),
        "n_product_structures": int((df["side"] == "product").sum()),
        "n_distinct_vectors": int(len(by_vector)),
        "n_collision_groups": int(len(collisions)),
        "collision_groups": collisions,
        "dibenzylamino_vector": list(expected_map[("reactant", "c1ccc(CN(Cc2ccccc2)c2ccno2)cc1")]),
        "dibenzylamino_pair_matches": (
            expected_map[("reactant", "c1ccc(CN(Cc2ccccc2)c2ccno2)cc1")]
            == expected_map[("reactant", "c1ccc(CN(Cc2ccccc2)c2ccon2)cc1")]
            == (12, 2, 0)
        ),
        "npz_verified": True,
    }


def compute_both_side_coverage(dataset, indices: Sequence[int]) -> Dict[str, Any]:
    """Verify 100% real-molecule graph coverage on both sides (zero RDKit/roles)."""
    n_rows = len(indices)
    r_real_total = 0
    p_real_total = 0
    r_valid_total = 0
    p_valid_total = 0
    r_zero_count_real = 0
    p_zero_count_real = 0
    unique_vectors: set = set()

    for idx in indices:
        item = dataset[int(idx)]
        r_cnt = int(dataset.rmol_max_cnt)
        p_cnt = int(dataset.pmol_max_cnt)
        rm = item[-4]
        pm = item[-3]
        for s in range(r_cnt):
            if bool(rm[s]):
                r_real_total += 1
                vec = extract_graph_hydrogen_counts(item[s], batch_size=1)[0]
                r_valid_total += 1
                t = (int(vec[0].item()), int(vec[1].item()), int(vec[2].item()))
                unique_vectors.add(t)
                if t == (0, 0, 0):
                    r_zero_count_real += 1
        for s in range(p_cnt):
            if bool(pm[s]):
                p_real_total += 1
                vec = extract_graph_hydrogen_counts(item[r_cnt + s], batch_size=1)[0]
                p_valid_total += 1
                t = (int(vec[0].item()), int(vec[1].item()), int(vec[2].item()))
                unique_vectors.add(t)
                if t == (0, 0, 0):
                    p_zero_count_real += 1

    return {
        "n_rows": n_rows,
        "reactant_real_slots": r_real_total,
        "reactant_valid_slots": r_valid_total,
        "reactant_coverage_ratio": (r_valid_total / r_real_total) if r_real_total else 0.0,
        "reactant_real_zero_count_slots": r_zero_count_real,
        "product_real_slots": p_real_total,
        "product_valid_slots": p_valid_total,
        "product_coverage_ratio": (p_valid_total / p_real_total) if p_real_total else 0.0,
        "product_real_zero_count_slots": p_zero_count_real,
        "n_unique_h_count_vectors": len(unique_vectors),
    }
