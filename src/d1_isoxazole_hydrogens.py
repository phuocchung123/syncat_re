"""D1 position-sensitive isoxazole C-H binary flags ([C3_H, C4_H, C5_H]).

Extracts strictly yield-blind, AAM-free binary hydrogen-occupancy flags on the
aromatic isoxazole ring in canonical order O1-N2-C3-C4-C5 for Buchwald-Hartwig
(BH / BH OOD) reactions, reusing ``BHRoleAssigner`` and ``_find_unique_isoxazole``
without running the full R10 descriptor extractor or Gasteiger charges.

Suzuki-Miyaura reactions contain no matching isoxazole additives and route
directly back to M0 (no BH role assignment, no new parameters, no residual).
"""

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem

from ring_local_features import ISOXAZOLE_SMARTS, _find_unique_isoxazole
from role_assignment import BHRoleAssigner, ChemicalRole

D1_DESCRIPTOR_NAMES: Tuple[str, ...] = ("C3_H", "C4_H", "C5_H")
D1_DIM = len(D1_DESCRIPTOR_NAMES)
D1_SCHEMA_VERSION = 1

# Exact column slice of atom_fea5 (hydrogen count 1, 2, 3, >=4) in preprocess_utils.add_mol:
# atom_fea1(118) + atom_fea2(4) + atom_fea3(6) + atom_fea4(5) = 133; width = 4 -> [133:137].
ATOM_FEA5_START = 133
ATOM_FEA5_END = 137


def d1_schema_hash() -> str:
    """Return SHA-256 hex digest of the frozen D1 descriptor schema."""
    payload = {
        "schema_version": D1_SCHEMA_VERSION,
        "smarts": ISOXAZOLE_SMARTS,
        "ring_order": ["O1", "N2", "C3", "C4", "C5"],
        "descriptor_names": list(D1_DESCRIPTOR_NAMES),
        "flag_rule": "float(mol.GetAtomWithIdx(i).GetTotalNumHs(includeNeighbors=True) > 0)",
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def resolve_d1_routing(dataset: str, d1_requested: bool) -> Dict[str, Any]:
    """Return requested arm, effective arm, and ``d1_active`` flag for a dataset.

    - M0 requested -> ``effective_arm='M0'``, ``d1_active=False`` everywhere.
    - D1 requested on ``bh`` / ``bh_ood`` -> ``effective_arm='D1'``, ``d1_active=True``.
    - D1 requested on ``suzuki`` -> bypass straight to ``effective_arm='M0'``, ``d1_active=False``.
    """
    ds = str(dataset).strip().lower()
    if not d1_requested:
        return {"requested_arm": "M0", "effective_arm": "M0", "d1_active": False, "bypass_reason": ""}
    if ds in ("bh", "bh_ood"):
        return {"requested_arm": "D1", "effective_arm": "D1", "d1_active": True, "bypass_reason": ""}
    if ds == "suzuki":
        return {
            "requested_arm": "D1",
            "effective_arm": "M0",
            "d1_active": False,
            "bypass_reason": "suzuki_no_isoxazole_additive_fallback_to_m0",
        }
    raise ValueError("Unsupported dataset for D1 routing: %r" % (dataset,))


def _parse_sanitized_mol(smi: str) -> Tuple[str, Chem.Mol]:
    if not isinstance(smi, str) or not smi.strip():
        raise ValueError("Empty or non-string additive SMILES: %r" % (smi,))
    cleaned = smi.strip().replace("~", "-")
    mol = Chem.MolFromSmiles(cleaned)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("RDKit failed to parse additive SMILES: %r" % (smi,))
    # Match reaction_data.py (which calls Chem.RemoveHs before add_mol) on the same object.
    mol = Chem.RemoveHs(mol)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Empty molecule after RemoveHs for additive SMILES: %r" % (smi,))
    can_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    return can_smi, mol


@dataclass(frozen=True)
class D1MoleculeResult:
    """Cached D1 extraction result for one canonical molecule."""

    canonical_smiles: str
    flags: Tuple[float, float, float]
    core_indices: Tuple[int, int, int, int, int]


class D1IsoxazoleHExtractor:
    """Structure-verified, canonical-SMILES-cached D1 ``[C3_H, C4_H, C5_H]`` extractor."""

    def __init__(self) -> None:
        self._assigner = BHRoleAssigner(validate_structure=True, allow_reordered=True)
        self._mol_cache: Dict[str, D1MoleculeResult] = {}

    def extract_from_smiles(self, smi: str) -> D1MoleculeResult:
        """Compute ``[C3_H, C4_H, C5_H]`` on a single sanitized RDKit molecule.

        Raises ``ValueError`` if missing, unparseable, non-isoxazole, or ambiguous.
        Never returns ``[0, 0, 0]`` as a missing-value code.
        """
        can_smi, mol = _parse_sanitized_mol(smi)
        cached = self._mol_cache.get(can_smi)
        if cached is not None:
            return cached
        core, reason = _find_unique_isoxazole(mol)
        if core is None:
            raise ValueError(
                "D1 requires exactly one aromatic isoxazole ring in additive %r (reason=%s)"
                % (smi, reason)
            )
        o1, n2, c3, c4, c5 = core
        # Match and read H counts on the exact same sanitized molecule in order (C3, C4, C5).
        flags = tuple(
            float(mol.GetAtomWithIdx(i).GetTotalNumHs(includeNeighbors=True) > 0)
            for i in (c3, c4, c5)
        )
        res = D1MoleculeResult(
            canonical_smiles=can_smi,
            flags=(flags[0], flags[1], flags[2]),
            core_indices=(o1, n2, c3, c4, c5),
        )
        self._mol_cache[can_smi] = res
        return res

    def extract_from_bh_reaction(
        self, rsmi: str, r_mask: Optional[Sequence[bool]] = None
    ) -> Tuple[int, D1MoleculeResult]:
        """Identify the unique BH additive slot structurally and return ``(slot, D1Result)``."""
        role_res = self._assigner.assign(rsmi)
        if role_res.status != "ok":
            raise ValueError(
                "BH role assignment failed/incomplete (status=%s, notes=%s): %r"
                % (role_res.status, role_res.notes, rsmi)
            )
        add_slots = [
            i for i, role in enumerate(role_res.reactant_roles) if role == ChemicalRole.ADDITIVE
        ]
        if len(add_slots) != 1:
            raise ValueError(
                "D1 requires exactly 1 BH additive per reaction, found %d: %r"
                % (len(add_slots), rsmi)
            )
        slot = int(add_slots[0])
        if r_mask is not None:
            if slot < 0 or slot >= len(r_mask):
                raise ValueError(
                    "Additive slot %d out of bounds for reactant mask length %d: %r"
                    % (slot, len(r_mask), rsmi)
                )
            if not bool(r_mask[slot]):
                raise ValueError(
                    "Additive slot %d points to a padded/masked reactant slot: %r"
                    % (slot, rsmi)
                )
        add_smi = role_res.reactant_smiles[slot]
        return slot, self.extract_from_smiles(add_smi)


def verify_graph_hydrogen_consistency(
    node_attr: np.ndarray,
    add_smi: str,
) -> Dict[str, Any]:
    """Cross-check D1 ``[C3_H, C4_H, C5_H]`` against graph ``atom_fea5`` (cols 133:137)."""
    arr = np.asarray(node_attr)
    if arr.ndim != 2 or arr.shape[1] < ATOM_FEA5_END:
        raise ValueError(
            "Expected node_attr shape [n_atoms, >=%d], got %s"
            % (ATOM_FEA5_END, arr.shape)
        )
    _, mol = _parse_sanitized_mol(add_smi)
    if mol.GetNumAtoms() != arr.shape[0]:
        raise ValueError(
            "Atom count mismatch for additive %r: RDKit=%d vs graph=%d"
            % (add_smi, mol.GetNumAtoms(), arr.shape[0])
        )
    core, reason = _find_unique_isoxazole(mol)
    if core is None:
        raise ValueError(
            "Cannot verify graph H counts; isoxazole match failed for %r (%s)"
            % (add_smi, reason)
        )
    _, _, c3, c4, c5 = core
    rdkit_flags = [
        float(mol.GetAtomWithIdx(i).GetTotalNumHs(includeNeighbors=True) > 0)
        for i in (c3, c4, c5)
    ]
    graph_flags = [
        float(np.any(arr[i, ATOM_FEA5_START:ATOM_FEA5_END].astype(bool)))
        for i in (c3, c4, c5)
    ]
    if rdkit_flags != graph_flags:
        raise ValueError(
            "Graph atom_fea5 H-flag mismatch for %r: RDKit=%s vs graph=%s"
            % (add_smi, rdkit_flags, graph_flags)
        )
    return {
        "rdkit_flags": rdkit_flags,
        "graph_flags": graph_flags,
        "core_c3_c4_c5": [int(c3), int(c4), int(c5)],
        "matched": True,
    }


def extract_d1_for_dataset(
    base_dataset,
    indices: Sequence[int],
    extractor: Optional[D1IsoxazoleHExtractor] = None,
    verify_graph_h: bool = True,
) -> Dict[str, Any]:
    """Extract D1 slots, ``[N, 3]`` flags, coverage stats, and additive summary table.

    Never reads target yields ``y``. Raises loudly on any missing/invalid/ambiguous
    additive or graph hydrogen discrepancy (requires 100% coverage).
    """
    ext = extractor if extractor is not None else D1IsoxazoleHExtractor()
    n = len(indices)
    slot_idx = np.zeros(n, dtype=np.int64)
    flags = np.zeros((n, D1_DIM), dtype=np.float32)
    counts: Counter = Counter()
    pattern_by_add: Dict[str, Tuple[float, float, float]] = {}
    graph_checked_adds: set = set()
    n_graph_verified = 0

    for pos, row_i in enumerate(indices):
        item = base_dataset[int(row_i)]
        r_mask = np.asarray(item[-4], dtype=bool)
        rsmi = item[-1]
        slot, res = ext.extract_from_bh_reaction(rsmi, r_mask=r_mask)
        slot_idx[pos] = slot
        flags[pos] = np.asarray(res.flags, dtype=np.float32)
        counts[res.canonical_smiles] += 1
        pattern_by_add[res.canonical_smiles] = res.flags

        if verify_graph_h and res.canonical_smiles not in graph_checked_adds:
            node_mat = item[slot].x.detach().cpu().numpy()
            verify_graph_hydrogen_consistency(node_mat, res.canonical_smiles)
            graph_checked_adds.add(res.canonical_smiles)
            n_graph_verified += 1

    if n > 0 and not np.all(np.isfinite(flags)):
        raise RuntimeError("Non-finite D1 flags generated")
    if n > 0 and not np.all((flags == 0.0) | (flags == 1.0)):
        raise RuntimeError("Non-binary D1 flags generated")

    additive_rows: List[Dict[str, Any]] = []
    for can_smi in sorted(counts.keys()):
        c3h, c4h, c5h = pattern_by_add[can_smi]
        additive_rows.append(
            {
                "canonical_additive_smiles": can_smi,
                "C3_H": int(c3h),
                "C4_H": int(c4h),
                "C5_H": int(c5h),
                "pattern_str": "%d%d%d" % (int(c3h), int(c4h), int(c5h)),
                "reaction_count": int(counts[can_smi]),
            }
        )

    return {
        "slot_idx": slot_idx,
        "flags": flags,
        "n_reactions": int(n),
        "n_valid": int(n),
        "coverage_ratio": 1.0 if n > 0 else 0.0,
        "n_unique_additives": len(counts),
        "n_graph_h_verified_unique": int(n_graph_verified),
        "additive_rows": additive_rows,
        "schema_hash": d1_schema_hash(),
        "descriptor_names": list(D1_DESCRIPTOR_NAMES),
    }


def scan_dataset_has_isoxazole(rsmis: Sequence[str]) -> Dict[str, Any]:
    """Read-only structure scan checking whether any reactant token matches isoxazole.

    Used to verify the Suzuki fallback without invoking ``BHRoleAssigner``.
    """
    from ring_local_features import _ISOXAZOLE_PAT

    unique_tokens: set = set()
    for rsmi in rsmis:
        left = rsmi.split(">>")[0] if ">>" in rsmi else rsmi
        for tok in left.split("."):
            tok_s = tok.strip()
            if tok_s:
                unique_tokens.add(tok_s)

    hits: List[str] = []
    unparseable: List[str] = []
    for tok in sorted(unique_tokens):
        mol = Chem.MolFromSmiles(tok.replace("~", "-"))
        if mol is None:
            unparseable.append(tok)
            continue
        if _ISOXAZOLE_PAT is not None and mol.HasSubstructMatch(_ISOXAZOLE_PAT):
            hits.append(tok)
    return {
        "n_reactions": len(rsmis),
        "n_unique_reactant_tokens": len(unique_tokens),
        "n_unparseable_tokens": len(unparseable),
        "unparseable_tokens": unparseable,
        "isoxazole_matching_tokens": hits,
        "has_isoxazole": bool(hits),
    }
