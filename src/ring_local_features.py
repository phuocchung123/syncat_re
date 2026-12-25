"""Position-sensitive RDKit ring-local descriptors for isoxazole additives (R10).

Extracts deterministic, SMILES-order-independent descriptors anchored explicitly
to isoxazole ring numbering O1-N2-C3-C4-C5 using RDKit SMARTS matching,
Gasteiger partial charges (explicit-H copy, rejecting non-finite charges),
Crippen molar-refractivity steric proxies, fused-ring indicators, and
positional electronic/steric asymmetry terms.

No atom mapping, no conformer sampling RNG, no external labels, and no new
dependencies beyond RDKit and NumPy.
"""

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

HALOGEN_ATOMIC_NUMS = frozenset({9, 17, 35, 53})
ISOXAZOLE_SMARTS = "[#8;r5;a]1:[#7;r5;a]:[#6;r5;a]:[#6;r5;a]:[#6;r5;a]:1"
_ISOXAZOLE_PAT = Chem.MolFromSmarts(ISOXAZOLE_SMARTS)
_PTABLE = Chem.GetPeriodicTable()
RING_POS_NAMES = ("C3", "C4", "C5")
RING_LOCAL_SCHEMA_VERSION = 1


def _add_per_pos(entries: List[Tuple[str, str]], suffixes: Sequence[str], group: str) -> None:
    for pos in RING_POS_NAMES:
        for suf in suffixes:
            entries.append(("%s_%s" % (suf, pos), group))


def _add_flat(entries: List[Tuple[str, str]], names: Sequence[str], group: str) -> None:
    for nm in names:
        entries.append((nm, group))


def _build_descriptor_names_and_groups() -> Tuple[Tuple[str, ...], Dict[str, str]]:
    entries: List[Tuple[str, str]] = []
    _add_per_pos(entries, (
        "is_sub", "is_fused", "exo_is_c", "exo_is_hetero",
        "exo_is_arom", "exo_is_carbonyl", "exo_is_sp3",
    ), "substitution")
    _add_flat(entries, (
        "q_O1", "q_N2", "q_C3", "q_C4", "q_C5",
        "q_ring_sum", "q_ring_abs_sum", "q_ring_std",
        "q_N2_minus_O1", "q_C3_minus_C5", "q_C3_minus_N2", "q_C5_minus_O1",
    ), "electronic")
    _add_per_pos(entries, ("q_exo_first", "q_exo_total", "q_sub_mean"), "electronic")
    _add_per_pos(entries, (
        "sub_hetero", "sub_n", "sub_o", "sub_hal", "sub_hbd", "sub_dist1_hetero",
    ), "heteroatom_env")
    _add_flat(entries, ("hetero_d2_N2", "hetero_d2_O1", "hetero_d3_N2", "hetero_d3_O1"), "heteroatom_env")
    _add_per_pos(entries, (
        "sub_heavy", "sub_mw", "sub_mr", "sub_depth",
        "sub_branch", "sub_deg1", "sub_rings", "sub_arom_atoms",
    ), "size_branching")
    _add_flat(entries, (
        "steric_d2_N2", "steric_d2_O1", "steric_d3_N2", "steric_d3_O1",
        "steric_mr_w_N2", "steric_mr_w_O1", "steric_mass_w_N2", "steric_mass_w_O1",
    ), "steric_NO")
    _add_flat(entries, (
        "has_fused_ring", "fused_C3_C4", "fused_C4_C5",
        "fused_ring_size", "fused_ring_is_arom", "fused_ring_hetero", "fused_ring_extra_heavy",
    ), "fused_ring")
    _add_flat(entries, (
        "asym_heavy_C3_minus_C5", "asym_mw_C3_minus_C5", "asym_mr_C3_minus_C5",
        "asym_depth_C3_minus_C5", "asym_branch_C3_minus_C5", "asym_deg1_C3_minus_C5",
        "asym_hetero_C3_minus_C5", "asym_dist1_hetero_C3_minus_C5",
        "asym_q_exo_first_C3_minus_C5", "asym_q_exo_total_C3_minus_C5",
        "asym_steric_d2_N2_minus_O1", "asym_steric_d3_N2_minus_O1",
        "asym_steric_mr_w_N2_minus_O1", "asym_steric_mass_w_N2_minus_O1",
        "asym_hetero_d2_N2_minus_O1", "asym_hetero_d3_N2_minus_O1",
        "asym_fused_C34_minus_C45",
    ), "asymmetry")
    return tuple(k for k, _ in entries), {k: g for k, g in entries}


RING_LOCAL_DESCRIPTOR_NAMES, RING_LOCAL_DESCRIPTOR_GROUPS = _build_descriptor_names_and_groups()
RING_LOCAL_DIM = len(RING_LOCAL_DESCRIPTOR_NAMES)


def descriptor_schema_hash() -> str:
    """Return SHA-256 hex digest of the exact ordered ring-local descriptor schema."""
    payload = {
        "schema_version": RING_LOCAL_SCHEMA_VERSION,
        "smarts": ISOXAZOLE_SMARTS,
        "names": list(RING_LOCAL_DESCRIPTOR_NAMES),
        "groups": RING_LOCAL_DESCRIPTOR_GROUPS,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass
class RingLocalResult:
    """Extraction output for a single molecule (invalid features are NaN)."""

    canonical_smiles: Optional[str]
    values: np.ndarray            # float64 [RING_LOCAL_DIM]
    valid: bool
    reason: str
    core_indices: Tuple[int, ...]


def _parse_canonical_mol(smi: str) -> Tuple[Optional[str], Optional[Chem.Mol]]:
    if not isinstance(smi, str) or not smi.strip():
        return None, None
    try:
        mol = Chem.MolFromSmiles(smi.strip().replace("~", "-"))
    except Exception:
        return None, None
    if mol is None or mol.GetNumAtoms() == 0:
        return None, None
    return Chem.MolToSmiles(mol, isomericSmiles=True), mol


def _find_unique_isoxazole(mol: Chem.Mol) -> Tuple[Optional[Tuple[int, ...]], str]:
    if _ISOXAZOLE_PAT is None:
        return None, "smarts_compile_error"
    matches = mol.GetSubstructMatches(_ISOXAZOLE_PAT, uniquify=True)
    if len(matches) == 0:
        return None, "no_aromatic_isoxazole_match"
    if len(matches) > 1:
        return None, "ambiguous_multiple_isoxazole_matches:%d" % len(matches)
    o1, n2, c3, c4, c5 = matches[0]
    if (
        mol.GetAtomWithIdx(o1).GetAtomicNum() != 8
        or mol.GetAtomWithIdx(n2).GetAtomicNum() != 7
        or mol.GetAtomWithIdx(c3).GetAtomicNum() != 6
        or mol.GetAtomWithIdx(c4).GetAtomicNum() != 6
        or mol.GetAtomWithIdx(c5).GetAtomicNum() != 6
    ):
        return None, "invalid_core_atomic_numbers"
    return (int(o1), int(n2), int(c3), int(c4), int(c5)), ""


def _compute_gasteiger_with_hs(mol: Chem.Mol) -> Tuple[Optional[Chem.Mol], Optional[np.ndarray], str]:
    try:
        mol_h = Chem.AddHs(Chem.Mol(mol))
        AllChem.ComputeGasteigerCharges(mol_h, nIter=12, throwOnParamFailure=True)
    except Exception as exc:
        return None, None, "gasteiger_error:%s" % type(exc).__name__
    charges = np.zeros(mol_h.GetNumAtoms(), dtype=np.float64)
    for idx, atom in enumerate(mol_h.GetAtoms()):
        if not atom.HasProp("_GasteigerCharge"):
            return None, None, "missing_gasteiger_prop:%s" % atom.GetSymbol()
        q_val = float(atom.GetProp("_GasteigerCharge"))
        if not math.isfinite(q_val):
            return None, None, "non_finite_gasteiger:%s" % atom.GetSymbol()
        charges[idx] = q_val
    return mol_h, charges, ""


def _find_fused_rings(mol: Chem.Mol, core: Tuple[int, ...]) -> Dict[str, float]:
    core_set = set(core)
    c3, c4, c5 = core[2], core[3], core[4]
    fused_c34 = 0.0
    fused_c45 = 0.0
    fused_sizes: List[int] = []
    fused_arom = 0.0
    fused_hetero: Set[int] = set()
    fused_extra: Set[int] = set()

    for ring in mol.GetRingInfo().AtomRings():
        r_set = set(ring)
        if r_set == core_set:
            continue
        shared = r_set & core_set
        if len(shared) < 2:
            continue
        if {c3, c4}.issubset(shared):
            fused_c34 = 1.0
        if {c4, c5}.issubset(shared):
            fused_c45 = 1.0
        fused_sizes.append(len(ring))
        if all(mol.GetAtomWithIdx(a).GetIsAromatic() for a in ring):
            fused_arom = 1.0
        for a in r_set - core_set:
            fused_extra.add(a)
            if mol.GetAtomWithIdx(a).GetAtomicNum() != 6:
                fused_hetero.add(a)

    return {
        "has_fused_ring": 1.0 if fused_sizes else 0.0,
        "fused_C3_C4": fused_c34,
        "fused_C4_C5": fused_c45,
        "fused_ring_size": float(max(fused_sizes)) if fused_sizes else 0.0,
        "fused_ring_is_arom": fused_arom,
        "fused_ring_hetero": float(len(fused_hetero)),
        "fused_ring_extra_heavy": float(len(fused_extra)),
        "_fused_atom_set": fused_extra,
    }


def _is_carbonyl_carbon(atom: Chem.Atom) -> bool:
    if atom.GetAtomicNum() != 6:
        return False
    for bond in atom.GetBonds():
        other = bond.GetOtherAtom(atom)
        if other.GetAtomicNum() == 8 and bond.GetBondTypeAsDouble() >= 1.9:
            return True
    return False


def _collect_substituent_subtree(
    mol: Chem.Mol,
    anchor_idx: int,
    core_set: Set[int],
    fused_extra: Set[int],
) -> Tuple[List[int], Dict[int, int]]:
    """BFS non-core, non-fused-bridge exocyclic substituent rooted at ``anchor_idx``."""
    anchor = mol.GetAtomWithIdx(anchor_idx)
    starts = [
        nb.GetIdx() for nb in anchor.GetNeighbors()
        if nb.GetIdx() not in core_set and nb.GetIdx() not in fused_extra
    ]
    if not starts:
        return [], {}
    dist: Dict[int, int] = {}
    q: deque = deque()
    for s in starts:
        dist[s] = 1
        q.append(s)
    while q:
        cur = q.popleft()
        for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
            ni = nb.GetIdx()
            if ni in core_set or ni in dist:
                continue
            dist[ni] = dist[cur] + 1
            q.append(ni)
    return sorted(dist.keys()), dist


def _extract_carbon_position_features(
    mol: Chem.Mol,
    mol_h: Chem.Mol,
    charges_h: np.ndarray,
    mr_contribs: Sequence[float],
    anchor_idx: int,
    pos_name: str,
    core_set: Set[int],
    fused_extra: Set[int],
    out: Dict[str, float],
) -> None:
    atom_rings = [set(r) for r in mol.GetRingInfo().AtomRings() if set(r) != core_set]
    is_fused = any(anchor_idx in r for r in atom_rings)
    subtree, dist_map = _collect_substituent_subtree(mol, anchor_idx, core_set, fused_extra)
    is_sub = 1.0 if subtree else 0.0
    out["is_sub_" + pos_name] = is_sub
    out["is_fused_" + pos_name] = 1.0 if is_fused else 0.0

    # First-shell exocyclic substituent atom(s).
    first_shell = [a for a, d in dist_map.items() if d == 1]
    out["exo_is_c_" + pos_name] = (
        1.0 if any(mol.GetAtomWithIdx(a).GetAtomicNum() == 6 for a in first_shell) else 0.0
    )
    out["exo_is_hetero_" + pos_name] = (
        1.0 if any(mol.GetAtomWithIdx(a).GetAtomicNum() != 6 for a in first_shell) else 0.0
    )
    out["exo_is_arom_" + pos_name] = (
        1.0 if any(mol.GetAtomWithIdx(a).GetIsAromatic() for a in first_shell) else 0.0
    )
    out["exo_is_carbonyl_" + pos_name] = (
        1.0 if any(_is_carbonyl_carbon(mol.GetAtomWithIdx(a)) for a in first_shell) else 0.0
    )
    out["exo_is_sp3_" + pos_name] = (
        1.0
        if any(mol.GetAtomWithIdx(a).GetHybridization() == Chem.rdchem.HybridizationType.SP3 for a in first_shell)
        else 0.0
    )
    out["sub_dist1_hetero_" + pos_name] = out["exo_is_hetero_" + pos_name]

    if not subtree:
        for pref in (
            "q_exo_first", "q_exo_total", "q_sub_mean",
            "sub_hetero", "sub_n", "sub_o", "sub_hal", "sub_hbd",
            "sub_heavy", "sub_mw", "sub_mr", "sub_depth",
            "sub_branch", "sub_deg1", "sub_rings", "sub_arom_atoms",
        ):
            out["%s_%s" % (pref, pos_name)] = 0.0
        return

    sub_set = set(subtree)
    sub_h_atoms: Set[int] = set(subtree)
    for a in subtree:
        for nb in mol_h.GetAtomWithIdx(a).GetNeighbors():
            if nb.GetAtomicNum() == 1:
                sub_h_atoms.add(nb.GetIdx())
    out["q_exo_first_" + pos_name] = float(np.mean([charges_h[a] for a in first_shell]))
    out["q_exo_total_" + pos_name] = float(sum(charges_h[a] for a in sub_h_atoms))
    out["q_sub_mean_" + pos_name] = float(np.mean([charges_h[a] for a in subtree]))

    z_list = [mol.GetAtomWithIdx(a).GetAtomicNum() for a in subtree]
    out["sub_hetero_" + pos_name] = float(sum(1 for z in z_list if z != 6))
    out["sub_n_" + pos_name] = float(sum(1 for z in z_list if z == 7))
    out["sub_o_" + pos_name] = float(sum(1 for z in z_list if z == 8))
    out["sub_hal_" + pos_name] = float(sum(1 for z in z_list if z in HALOGEN_ATOMIC_NUMS))
    out["sub_hbd_" + pos_name] = float(
        sum(
            1 for a in subtree
            if mol.GetAtomWithIdx(a).GetAtomicNum() in (7, 8)
            and mol.GetAtomWithIdx(a).GetTotalNumHs() > 0
        )
    )

    h_mass = _PTABLE.GetAtomicWeight(1)
    mw_sum = sum(
        _PTABLE.GetAtomicWeight(mol.GetAtomWithIdx(a).GetAtomicNum())
        + h_mass * mol.GetAtomWithIdx(a).GetTotalNumHs()
        for a in subtree
    )
    out["sub_heavy_" + pos_name] = float(len(subtree))
    out["sub_mw_" + pos_name] = float(mw_sum)
    out["sub_mr_" + pos_name] = float(sum(mr_contribs[a] for a in subtree))
    out["sub_depth_" + pos_name] = float(max(dist_map.values()))
    out["sub_branch_" + pos_name] = float(sum(1 for a in subtree if mol.GetAtomWithIdx(a).GetDegree() >= 3))
    out["sub_deg1_" + pos_name] = float(max(mol.GetAtomWithIdx(a).GetDegree() for a in first_shell))
    out["sub_rings_" + pos_name] = float(sum(1 for r in atom_rings if r & sub_set))
    out["sub_arom_atoms_" + pos_name] = float(sum(1 for a in subtree if mol.GetAtomWithIdx(a).GetIsAromatic()))


def _extract_site_proxies(
    mol: Chem.Mol,
    mr_contribs: Sequence[float],
    core: Tuple[int, ...],
    out: Dict[str, float],
) -> None:
    core_set = set(core)
    dmat = Chem.GetDistanceMatrix(mol)
    for label, site_idx in (("N2", core[1]), ("O1", core[0])):
        d2_heavy = 0.0
        d3_heavy = 0.0
        het_d2 = 0.0
        het_d3 = 0.0
        mr_w = 0.0
        mass_w = 0.0
        for j in range(mol.GetNumAtoms()):
            if j in core_set:
                continue
            dist = float(dmat[site_idx, j])
            if not math.isfinite(dist) or dist <= 0.0:
                continue
            atom = mol.GetAtomWithIdx(j)
            is_het = atom.GetAtomicNum() != 6
            if dist <= 2.0:
                d2_heavy += 1.0
                if is_het:
                    het_d2 += 1.0
            if dist <= 3.0:
                d3_heavy += 1.0
                if is_het:
                    het_d3 += 1.0
            inv_d2 = 1.0 / (dist * dist)
            mr_w += float(mr_contribs[j]) * inv_d2
            mass_w += float(_PTABLE.GetAtomicWeight(atom.GetAtomicNum())) * inv_d2
        out["steric_d2_" + label] = d2_heavy
        out["steric_d3_" + label] = d3_heavy
        out["hetero_d2_" + label] = het_d2
        out["hetero_d3_" + label] = het_d3
        out["steric_mr_w_" + label] = float(mr_w)
        out["steric_mass_w_" + label] = float(mass_w)


def _fill_asymmetry_features(out: Dict[str, float]) -> None:
    c3_c5_pairs = (
        ("asym_heavy_C3_minus_C5", "sub_heavy_C3", "sub_heavy_C5"),
        ("asym_mw_C3_minus_C5", "sub_mw_C3", "sub_mw_C5"),
        ("asym_mr_C3_minus_C5", "sub_mr_C3", "sub_mr_C5"),
        ("asym_depth_C3_minus_C5", "sub_depth_C3", "sub_depth_C5"),
        ("asym_branch_C3_minus_C5", "sub_branch_C3", "sub_branch_C5"),
        ("asym_deg1_C3_minus_C5", "sub_deg1_C3", "sub_deg1_C5"),
        ("asym_hetero_C3_minus_C5", "sub_hetero_C3", "sub_hetero_C5"),
        ("asym_dist1_hetero_C3_minus_C5", "sub_dist1_hetero_C3", "sub_dist1_hetero_C5"),
        ("asym_q_exo_first_C3_minus_C5", "q_exo_first_C3", "q_exo_first_C5"),
        ("asym_q_exo_total_C3_minus_C5", "q_exo_total_C3", "q_exo_total_C5"),
        ("asym_steric_d2_N2_minus_O1", "steric_d2_N2", "steric_d2_O1"),
        ("asym_steric_d3_N2_minus_O1", "steric_d3_N2", "steric_d3_O1"),
        ("asym_steric_mr_w_N2_minus_O1", "steric_mr_w_N2", "steric_mr_w_O1"),
        ("asym_steric_mass_w_N2_minus_O1", "steric_mass_w_N2", "steric_mass_w_O1"),
        ("asym_hetero_d2_N2_minus_O1", "hetero_d2_N2", "hetero_d2_O1"),
        ("asym_hetero_d3_N2_minus_O1", "hetero_d3_N2", "hetero_d3_O1"),
        ("asym_fused_C34_minus_C45", "fused_C3_C4", "fused_C4_C5"),
    )
    for dst, lhs, rhs in c3_c5_pairs:
        out[dst] = float(out[lhs] - out[rhs])


def extract_ring_local_isoxazole_features(smi: str) -> RingLocalResult:
    """Compute all position-sensitive ring-local descriptors for one isoxazole additive."""
    can, mol = _parse_canonical_mol(smi)
    nan_vec = np.full(RING_LOCAL_DIM, np.nan, dtype=np.float64)
    if can is None or mol is None:
        return RingLocalResult(None, nan_vec, False, "invalid_smiles", ())
    core, core_err = _find_unique_isoxazole(mol)
    if core is None:
        return RingLocalResult(can, nan_vec, False, core_err, ())
    mol_h, charges_h, q_err = _compute_gasteiger_with_hs(mol)
    if mol_h is None or charges_h is None:
        return RingLocalResult(can, nan_vec, False, q_err, core)
    try:
        crippen = rdMolDescriptors._CalcCrippenContribs(mol)
        mr_contribs = [float(pair[1]) for pair in crippen]
    except Exception as exc:
        return RingLocalResult(can, nan_vec, False, "crippen_mr_error:%s" % type(exc).__name__, core)
    if not all(math.isfinite(x) for x in mr_contribs):
        return RingLocalResult(can, nan_vec, False, "non_finite_crippen_mr", core)

    o1, n2, c3, c4, c5 = core
    core_set = set(core)
    out: Dict[str, float] = {}

    q_core = [float(charges_h[i]) for i in core]
    out["q_O1"], out["q_N2"], out["q_C3"], out["q_C4"], out["q_C5"] = q_core
    out["q_ring_sum"] = float(sum(q_core))
    out["q_ring_abs_sum"] = float(sum(abs(v) for v in q_core))
    out["q_ring_std"] = float(np.std(q_core, ddof=0))
    out["q_N2_minus_O1"] = float(out["q_N2"] - out["q_O1"])
    out["q_C3_minus_C5"] = float(out["q_C3"] - out["q_C5"])
    out["q_C3_minus_N2"] = float(out["q_C3"] - out["q_N2"])
    out["q_C5_minus_O1"] = float(out["q_C5"] - out["q_O1"])

    fused_info = _find_fused_rings(mol, core)
    fused_extra = fused_info.pop("_fused_atom_set")
    out.update(fused_info)

    for pos_name, anchor_idx in (("C3", c3), ("C4", c4), ("C5", c5)):
        _extract_carbon_position_features(
            mol, mol_h, charges_h, mr_contribs, anchor_idx, pos_name, core_set, fused_extra, out
        )
    _extract_site_proxies(mol, mr_contribs, core, out)
    _fill_asymmetry_features(out)

    vec = np.asarray([out[name] for name in RING_LOCAL_DESCRIPTOR_NAMES], dtype=np.float64)
    if not np.all(np.isfinite(vec)):
        return RingLocalResult(can, nan_vec, False, "non_finite_descriptor_output", core)
    return RingLocalResult(can, vec, True, "", core)


def extract_ring_local_matrix(additives: Sequence[str]) -> Tuple[np.ndarray, Dict[str, Any], str]:
    """Extract ``[N, D]`` float64 ring-local matrix + coverage audit + SHA-256 hash."""
    rows: List[np.ndarray] = []
    details: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    for smi in additives:
        res = extract_ring_local_isoxazole_features(smi)
        rows.append(res.values)
        details.append(
            {
                "input_smiles": smi,
                "canonical_smiles": res.canonical_smiles,
                "valid": bool(res.valid),
                "reason": res.reason,
                "core_indices_O1_N2_C3_C4_C5": list(res.core_indices),
            }
        )
        if not res.valid:
            failures.append({"smiles": smi, "reason": res.reason})

    mat = np.vstack(rows).astype(np.float64)
    if failures:
        raise ValueError("Ring-local extraction failed on %d additive(s): %s" % (len(failures), failures))
    n_add = int(mat.shape[0])
    stds = mat.std(axis=0, ddof=0)
    const_cols = [RING_LOCAL_DESCRIPTOR_NAMES[j] for j in range(RING_LOCAL_DIM) if stds[j] <= 1e-12]
    coverage = {
        "schema_version": RING_LOCAL_SCHEMA_VERSION,
        "schema_hash": descriptor_schema_hash(),
        "smarts": ISOXAZOLE_SMARTS,
        "n_molecules": n_add,
        "n_valid": n_add - len(failures),
        "n_failed": len(failures),
        "coverage_ratio": 1.0 if n_add > 0 else 0.0,
        "n_descriptors": RING_LOCAL_DIM,
        "n_constant_descriptors_across_pool": len(const_cols),
        "constant_descriptors_across_pool": const_cols,
        "descriptor_names": list(RING_LOCAL_DESCRIPTOR_NAMES),
        "descriptor_groups": RING_LOCAL_DESCRIPTOR_GROUPS,
        "molecules": details,
        "failures": failures,
    }
    digest = hashlib.sha256()
    contig = np.ascontiguousarray(mat)
    digest.update(str(contig.dtype).encode("utf-8"))
    digest.update(str(contig.shape).encode("utf-8"))
    digest.update(contig.tobytes())
    return mat, coverage, digest.hexdigest()
