"""RDKit chemical feature extraction, canonical-SMILES caching, and training-only scaling.

Provides three independent, configurable non-graph molecular feature groups
(no atom-to-atom mapping, no xTB/DFT dependencies):

- F1 (``morgan``): Morgan count fingerprints via ``rdFingerprintGenerator``
  (radius 2, size 2048, chirality included, ``log1p`` transformed counts).
- F2 (``physchem``): 14 RDKit physicochemical descriptors with validity masks.
- F3 (``electronic``): 16 RDKit Gasteiger partial-charge statistics (global,
  nitrogen, oxygen, halogen) with explicit validity masks and missing-atom /
  non-finite charge reporting.

Invalid or missing descriptors are stored as ``NaN`` in raw arrays with
``valid_mask = False`` so they are never silently treated as valid zeros.
"""

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors

from artifact_io import atomic_output_path

HALOGEN_ATOMIC_NUMS = frozenset({9, 17, 35, 53})  # F, Cl, Br, I
DEFAULT_MORGAN_RADIUS = 2
DEFAULT_MORGAN_DIM = 2048
DEFAULT_MORGAN_CHIRALITY = True
DEFAULT_ZERO_VAR_EPS = 1e-12
FEATURE_SCHEMA_VERSION = 1


def _canonical_and_mol(raw_smi: str) -> Tuple[Optional[str], Optional[Chem.Mol]]:
    """Normalize ``~`` to ``-`` (matching reaction_data.py) and return (canonical SMILES, Mol)."""
    if not isinstance(raw_smi, str):
        return None, None
    cleaned = raw_smi.strip().replace("~", "-")
    if not cleaned:
        return None, None
    try:
        mol = Chem.MolFromSmiles(cleaned)
    except Exception:
        return None, None
    if mol is None or mol.GetNumAtoms() == 0:
        return None, None
    try:
        can_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        return None, None
    return can_smi, mol


def _safe_mol_wt(mol: Chem.Mol) -> float:
    return float(Descriptors.MolWt(mol))


def _safe_logp(mol: Chem.Mol) -> float:
    return float(Crippen.MolLogP(mol))


def _safe_tpsa(mol: Chem.Mol) -> float:
    return float(rdMolDescriptors.CalcTPSA(mol))


def _safe_hbd(mol: Chem.Mol) -> float:
    return float(Lipinski.NumHDonors(mol))


def _safe_hba(mol: Chem.Mol) -> float:
    return float(Lipinski.NumHAcceptors(mol))


def _safe_rotatable_bonds(mol: Chem.Mol) -> float:
    return float(Lipinski.NumRotatableBonds(mol))


def _safe_ring_count(mol: Chem.Mol) -> float:
    return float(rdMolDescriptors.CalcNumRings(mol))


def _safe_aromatic_ring_count(mol: Chem.Mol) -> float:
    return float(rdMolDescriptors.CalcNumAromaticRings(mol))


def _safe_fraction_csp3(mol: Chem.Mol) -> float:
    return float(rdMolDescriptors.CalcFractionCSP3(mol))


def _safe_heavy_atom_count(mol: Chem.Mol) -> float:
    return float(Lipinski.HeavyAtomCount(mol))


def _safe_heteroatom_count(mol: Chem.Mol) -> float:
    return float(rdMolDescriptors.CalcNumHeteroatoms(mol))


def _safe_molar_refractivity(mol: Chem.Mol) -> float:
    return float(Crippen.MolMR(mol))


def _safe_formal_charge(mol: Chem.Mol) -> float:
    return float(Chem.GetFormalCharge(mol))


def _safe_num_stereocenters(mol: Chem.Mol) -> float:
    return float(rdMolDescriptors.CalcNumAtomStereoCenters(mol))


PHYSCHEM_DESCRIPTOR_SPECS: Tuple[Tuple[str, Any, str], ...] = (
    ("mol_wt", _safe_mol_wt, "rdkit.Chem.Descriptors.MolWt"),
    ("logp", _safe_logp, "rdkit.Chem.Crippen.MolLogP"),
    ("tpsa", _safe_tpsa, "rdkit.Chem.rdMolDescriptors.CalcTPSA"),
    ("hbd", _safe_hbd, "rdkit.Chem.Lipinski.NumHDonors"),
    ("hba", _safe_hba, "rdkit.Chem.Lipinski.NumHAcceptors"),
    ("rotatable_bonds", _safe_rotatable_bonds, "rdkit.Chem.Lipinski.NumRotatableBonds"),
    ("ring_count", _safe_ring_count, "rdkit.Chem.rdMolDescriptors.CalcNumRings"),
    (
        "aromatic_ring_count",
        _safe_aromatic_ring_count,
        "rdkit.Chem.rdMolDescriptors.CalcNumAromaticRings",
    ),
    ("fraction_csp3", _safe_fraction_csp3, "rdkit.Chem.rdMolDescriptors.CalcFractionCSP3"),
    ("heavy_atom_count", _safe_heavy_atom_count, "rdkit.Chem.Lipinski.HeavyAtomCount"),
    (
        "heteroatom_count",
        _safe_heteroatom_count,
        "rdkit.Chem.rdMolDescriptors.CalcNumHeteroatoms",
    ),
    ("molar_refractivity", _safe_molar_refractivity, "rdkit.Chem.Crippen.MolMR"),
    ("formal_charge", _safe_formal_charge, "rdkit.Chem.GetFormalCharge"),
    (
        "num_stereocenters",
        _safe_num_stereocenters,
        "rdkit.Chem.rdMolDescriptors.CalcNumAtomStereoCenters",
    ),
)

PHYSCHEM_DESCRIPTOR_NAMES: Tuple[str, ...] = tuple(
    spec[0] for spec in PHYSCHEM_DESCRIPTOR_SPECS
)
PHYSCHEM_RAW_DIM = len(PHYSCHEM_DESCRIPTOR_NAMES)

ELECTRONIC_DESCRIPTOR_NAMES: Tuple[str, ...] = (
    "gasteiger_min",
    "gasteiger_max",
    "gasteiger_mean",
    "gasteiger_std",
    "gasteiger_pos_sum",
    "gasteiger_neg_sum",
    "gasteiger_max_abs",
    "gasteiger_n_min",
    "gasteiger_n_max",
    "gasteiger_n_mean",
    "gasteiger_o_min",
    "gasteiger_o_max",
    "gasteiger_o_mean",
    "gasteiger_hal_min",
    "gasteiger_hal_max",
    "gasteiger_hal_mean",
)
ELECTRONIC_RAW_DIM = len(ELECTRONIC_DESCRIPTOR_NAMES)


def split_reaction_slots(
    rsmi: str, rmol_max_cnt: int, pmol_max_cnt: int
) -> Tuple[List[str], List[str]]:
    """Split reaction SMILES matching ``src/reaction_data.py`` padding order."""
    if not isinstance(rsmi, str) or ">>" not in rsmi:
        raise ValueError("Invalid reaction SMILES (missing '>>'): %r" % (rsmi,))
    normalized = rsmi.replace("~", "-")
    left, right = normalized.split(">>", 1)
    reactants = left.split(".") if left != "" else []
    products = right.split(".") if right != "" else []
    if len(reactants) > rmol_max_cnt:
        raise ValueError(
            "Reaction has %d reactant slots > rmol_max_cnt=%d: %r"
            % (len(reactants), rmol_max_cnt, rsmi)
        )
    if len(products) > pmol_max_cnt:
        raise ValueError(
            "Reaction has %d product slots > pmol_max_cnt=%d: %r"
            % (len(products), pmol_max_cnt, rsmi)
        )
    reactants.extend([""] * (rmol_max_cnt - len(reactants)))
    products.extend([""] * (pmol_max_cnt - len(products)))
    return reactants, products


@dataclass(frozen=True)
class ChemicalFeatureConfig:
    """Configuration controlling RDKit chemical feature extraction."""

    use_morgan: bool = False
    use_physchem: bool = False
    use_electronic: bool = False
    morgan_radius: int = DEFAULT_MORGAN_RADIUS
    morgan_dim: int = DEFAULT_MORGAN_DIM
    morgan_include_chirality: bool = DEFAULT_MORGAN_CHIRALITY
    physchem_include_mask: bool = True
    electronic_include_mask: bool = True
    zero_var_eps: float = DEFAULT_ZERO_VAR_EPS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "use_morgan": bool(self.use_morgan),
            "use_physchem": bool(self.use_physchem),
            "use_electronic": bool(self.use_electronic),
            "morgan_radius": int(self.morgan_radius),
            "morgan_dim": int(self.morgan_dim),
            "morgan_include_chirality": bool(self.morgan_include_chirality),
            "morgan_transform": "log1p",
            "physchem_descriptor_names": list(PHYSCHEM_DESCRIPTOR_NAMES),
            "physchem_descriptor_ordering": list(range(PHYSCHEM_RAW_DIM)),
            "physchem_raw_dim": PHYSCHEM_RAW_DIM,
            "physchem_include_mask": bool(self.physchem_include_mask),
            "electronic_descriptor_names": list(ELECTRONIC_DESCRIPTOR_NAMES),
            "electronic_descriptor_ordering": list(range(ELECTRONIC_RAW_DIM)),
            "electronic_raw_dim": ELECTRONIC_RAW_DIM,
            "electronic_include_mask": bool(self.electronic_include_mask),
            "halogen_atomic_nums": sorted(HALOGEN_ATOMIC_NUMS),
            "zero_var_eps": float(self.zero_var_eps),
        }

    def cache_key(self) -> str:
        payload = {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "morgan_radius": int(self.morgan_radius),
            "morgan_dim": int(self.morgan_dim),
            "morgan_include_chirality": bool(self.morgan_include_chirality),
            "physchem_descriptor_names": list(PHYSCHEM_DESCRIPTOR_NAMES),
            "electronic_descriptor_names": list(ELECTRONIC_DESCRIPTOR_NAMES),
            "halogen_atomic_nums": sorted(HALOGEN_ATOMIC_NUMS),
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return digest[:16]


@dataclass
class RawMoleculeFeatures:
    """Raw unscaled RDKit features for one molecule (invalid values are NaN)."""

    canonical_smiles: Optional[str]
    parse_ok: bool
    parse_reason: str
    morgan: Optional[np.ndarray]
    morgan_valid: bool
    morgan_reason: str
    physchem: Optional[np.ndarray]
    physchem_valid: Optional[np.ndarray]
    physchem_reasons: Tuple[str, ...]
    electronic: Optional[np.ndarray]
    electronic_valid: Optional[np.ndarray]
    electronic_reason: str
    has_n: bool
    has_o: bool
    has_halogen: bool


def _compute_morgan_log1p(
    mol: Chem.Mol,
    generator,
    fp_dim: int,
) -> Tuple[np.ndarray, bool, str]:
    """Compute log1p-transformed Morgan count fingerprint via RDKit generator API."""
    try:
        counts = generator.GetCountFingerprintAsNumPy(mol)
        arr = np.asarray(counts, dtype=np.float32)
        if arr.shape != (fp_dim,):
            return (
                np.zeros(fp_dim, dtype=np.float32),
                False,
                "unexpected_shape:%s" % (arr.shape,),
            )
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            return np.zeros(fp_dim, dtype=np.float32), False, "non_finite_or_negative_count"
        return np.log1p(arr).astype(np.float32), True, ""
    except Exception as exc:
        return (
            np.zeros(fp_dim, dtype=np.float32),
            False,
            "morgan_error:%s" % type(exc).__name__,
        )


def _compute_physchem_raw(mol: Chem.Mol) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:
    """Compute 14 physicochemical descriptors with NaN + False mask on any failure."""
    values = np.full(PHYSCHEM_RAW_DIM, np.nan, dtype=np.float32)
    valid = np.zeros(PHYSCHEM_RAW_DIM, dtype=bool)
    reasons: List[str] = []
    for idx, (name, fn, _src) in enumerate(PHYSCHEM_DESCRIPTOR_SPECS):
        try:
            raw_val = float(fn(mol))
        except Exception as exc:
            reasons.append("%s:%s" % (name, type(exc).__name__))
            continue
        if math.isfinite(raw_val):
            values[idx] = np.float32(raw_val)
            valid[idx] = True
        else:
            reasons.append("%s:non_finite" % name)
    return values, valid, tuple(reasons)


def _fill_group_charge_stats(
    values: np.ndarray,
    valid: np.ndarray,
    offset: int,
    subset_charges: List[float],
) -> bool:
    """Populate [min, max, mean] at offset if subset is non-empty, else leave NaN/False."""
    if not subset_charges:
        return False
    arr = np.asarray(subset_charges, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return False
    values[offset] = np.float32(np.min(arr))
    values[offset + 1] = np.float32(np.max(arr))
    values[offset + 2] = np.float32(np.mean(arr))
    valid[offset: offset + 3] = True
    return True


def _extract_gasteiger_charges(
    mol: Chem.Mol,
) -> Tuple[Optional[List[float]], Optional[List[int]], str]:
    """Compute Gasteiger charges on an explicit-H copy; reject any non-finite atom charge."""
    try:
        mol_copy = Chem.AddHs(Chem.Mol(mol))
    except Exception as exc:
        return None, None, "add_hs_error:%s" % type(exc).__name__

    if mol_copy.GetNumAtoms() == 0:
        return None, None, "empty_molecule"

    try:
        AllChem.ComputeGasteigerCharges(mol_copy, nIter=12, throwOnParamFailure=True)
    except Exception as exc:
        return None, None, "gasteiger_param_failure:%s" % type(exc).__name__

    charges: List[float] = []
    atomic_nums: List[int] = []
    bad_symbols: List[str] = []
    for atom in mol_copy.GetAtoms():
        if not atom.HasProp("_GasteigerCharge"):
            bad_symbols.append(atom.GetSymbol())
            continue
        try:
            q_val = float(atom.GetProp("_GasteigerCharge"))
        except (TypeError, ValueError):
            bad_symbols.append(atom.GetSymbol())
            continue
        if not math.isfinite(q_val):
            bad_symbols.append(atom.GetSymbol())
            continue
        charges.append(q_val)
        atomic_nums.append(int(atom.GetAtomicNum()))

    if bad_symbols:
        uniq = ",".join(sorted(set(bad_symbols)))
        return None, None, "non_finite_gasteiger_charge:%s" % uniq
    return charges, atomic_nums, ""


def _compute_electronic_raw(
    mol: Chem.Mol,
) -> Tuple[np.ndarray, np.ndarray, str, bool, bool, bool]:
    """Compute 16 Gasteiger partial-charge statistics with explicit validity masks."""
    values = np.full(ELECTRONIC_RAW_DIM, np.nan, dtype=np.float32)
    valid = np.zeros(ELECTRONIC_RAW_DIM, dtype=bool)
    charges, atomic_nums, reason = _extract_gasteiger_charges(mol)
    if charges is None or atomic_nums is None:
        return values, valid, reason, False, False, False

    arr = np.asarray(charges, dtype=np.float64)
    pos_sum = float(np.sum(arr[arr > 0.0]))
    neg_sum = float(np.sum(arr[arr < 0.0]))
    values[0] = np.float32(np.min(arr))
    values[1] = np.float32(np.max(arr))
    values[2] = np.float32(np.mean(arr))
    values[3] = np.float32(np.std(arr, ddof=0))
    values[4] = np.float32(pos_sum)
    values[5] = np.float32(neg_sum)
    values[6] = np.float32(np.max(np.abs(arr)))
    valid[0:7] = True

    if not np.all(np.isfinite(values[0:7])):
        values.fill(np.nan)
        valid.fill(False)
        return values, valid, "non_finite_global_stat", False, False, False

    n_charges = [q for q, z in zip(charges, atomic_nums) if z == 7]
    o_charges = [q for q, z in zip(charges, atomic_nums) if z == 8]
    hal_charges = [q for q, z in zip(charges, atomic_nums) if z in HALOGEN_ATOMIC_NUMS]

    has_n = _fill_group_charge_stats(values, valid, 7, n_charges)
    has_o = _fill_group_charge_stats(values, valid, 10, o_charges)
    has_hal = _fill_group_charge_stats(values, valid, 13, hal_charges)
    return values, valid, "", has_n, has_o, has_hal


class ChemicalFeatureCache:
    """In-memory (and optional disk-backed) cache of fixed RDKit features by canonical SMILES."""

    def __init__(
        self,
        config: Optional[ChemicalFeatureConfig] = None,
        cache_dir: Optional[str] = None,
    ) -> None:
        self.config = config or ChemicalFeatureConfig(
            use_morgan=True, use_physchem=True, use_electronic=True
        )
        self.cache_dir = cache_dir
        self._morgan_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=int(self.config.morgan_radius),
            fpSize=int(self.config.morgan_dim),
            includeChirality=bool(self.config.morgan_include_chirality),
        )
        self._raw_to_canonical: Dict[str, Optional[str]] = {}
        self._by_canonical: Dict[str, RawMoleculeFeatures] = {}
        self.hits = 0
        self.misses = 0

    def canonicalize(self, raw_smi: str) -> Optional[str]:
        """Return cached canonical SMILES (with ``~`` -> ``-``), or None if unparseable."""
        if raw_smi in self._raw_to_canonical:
            return self._raw_to_canonical[raw_smi]
        can_smi, _ = _canonical_and_mol(raw_smi)
        self._raw_to_canonical[raw_smi] = can_smi
        return can_smi

    def get(self, raw_smi: str) -> RawMoleculeFeatures:
        """Return raw RDKit features for ``raw_smi``, computing once per canonical SMILES."""
        can_smi = self._raw_to_canonical.get(raw_smi)
        if can_smi is not None and can_smi in self._by_canonical:
            self.hits += 1
            return self._by_canonical[can_smi]

        can_smi, mol = _canonical_and_mol(raw_smi)
        self._raw_to_canonical[raw_smi] = can_smi
        if can_smi is None or mol is None:
            self.misses += 1
            return RawMoleculeFeatures(
                canonical_smiles=None,
                parse_ok=False,
                parse_reason="invalid_smiles",
                morgan=np.zeros(int(self.config.morgan_dim), dtype=np.float32),
                morgan_valid=False,
                morgan_reason="invalid_smiles",
                physchem=np.full(PHYSCHEM_RAW_DIM, np.nan, dtype=np.float32),
                physchem_valid=np.zeros(PHYSCHEM_RAW_DIM, dtype=bool),
                physchem_reasons=("invalid_smiles",),
                electronic=np.full(ELECTRONIC_RAW_DIM, np.nan, dtype=np.float32),
                electronic_valid=np.zeros(ELECTRONIC_RAW_DIM, dtype=bool),
                electronic_reason="invalid_smiles",
                has_n=False,
                has_o=False,
                has_halogen=False,
            )

        if can_smi in self._by_canonical:
            self.hits += 1
            return self._by_canonical[can_smi]

        self.misses += 1
        morgan, m_ok, m_reason = _compute_morgan_log1p(
            mol, self._morgan_gen, int(self.config.morgan_dim)
        )
        physchem, p_valid, p_reasons = _compute_physchem_raw(mol)
        electronic, e_valid, e_reason, has_n, has_o, has_hal = _compute_electronic_raw(mol)
        entry = RawMoleculeFeatures(
            canonical_smiles=can_smi,
            parse_ok=True,
            parse_reason="",
            morgan=morgan,
            morgan_valid=m_ok,
            morgan_reason=m_reason,
            physchem=physchem,
            physchem_valid=p_valid,
            physchem_reasons=p_reasons,
            electronic=electronic,
            electronic_valid=e_valid,
            electronic_reason=e_reason,
            has_n=has_n,
            has_o=has_o,
            has_halogen=has_hal,
        )
        self._by_canonical[can_smi] = entry
        return entry

    def __len__(self) -> int:
        return len(self._by_canonical)

    def save_disk_cache(self, path: Optional[str] = None) -> str:
        """Persist raw canonical-molecule features to an NPZ file atomically."""
        target = path
        if target is None:
            if not self.cache_dir:
                raise ValueError("Specify path or initialize cache with cache_dir")
            target = os.path.join(
                self.cache_dir, "chemical_features_%s.npz" % self.config.cache_key()
            )
        can_list = sorted(self._by_canonical.keys())
        n_mols = len(can_list)
        morgan = np.zeros((n_mols, int(self.config.morgan_dim)), dtype=np.float32)
        morgan_valid = np.zeros(n_mols, dtype=bool)
        physchem = np.full((n_mols, PHYSCHEM_RAW_DIM), np.nan, dtype=np.float32)
        physchem_valid = np.zeros((n_mols, PHYSCHEM_RAW_DIM), dtype=bool)
        electronic = np.full((n_mols, ELECTRONIC_RAW_DIM), np.nan, dtype=np.float32)
        electronic_valid = np.zeros((n_mols, ELECTRONIC_RAW_DIM), dtype=bool)
        has_flags = np.zeros((n_mols, 3), dtype=bool)
        reasons_meta = []
        for idx, can in enumerate(can_list):
            item = self._by_canonical[can]
            morgan[idx] = item.morgan
            morgan_valid[idx] = item.morgan_valid
            physchem[idx] = item.physchem
            physchem_valid[idx] = item.physchem_valid
            electronic[idx] = item.electronic
            electronic_valid[idx] = item.electronic_valid
            has_flags[idx] = (item.has_n, item.has_o, item.has_halogen)
            reasons_meta.append(
                {
                    "morgan_reason": item.morgan_reason,
                    "physchem_reasons": list(item.physchem_reasons),
                    "electronic_reason": item.electronic_reason,
                }
            )
        meta_json = json.dumps(
            {
                "cache_key": self.config.cache_key(),
                "config": self.config.to_dict(),
                "canonical_smiles": can_list,
                "reasons": reasons_meta,
            }
        )
        with atomic_output_path(target) as tmp:
            with open(tmp, "wb") as handle:
                np.savez_compressed(
                    handle,
                    metadata_json=np.array([meta_json], dtype=object),
                    morgan=morgan,
                    morgan_valid=morgan_valid,
                    physchem=physchem,
                    physchem_valid=physchem_valid,
                    electronic=electronic,
                    electronic_valid=electronic_valid,
                    has_flags=has_flags,
                )
        return target

    def load_disk_cache(self, path: str) -> int:
        """Load raw features from disk if the feature-config hash matches."""
        with np.load(path, allow_pickle=True) as data:
            meta = json.loads(str(data["metadata_json"][0]))
            if meta.get("cache_key") != self.config.cache_key():
                raise ValueError(
                    "Chemical feature cache key mismatch: expected %s, got %s"
                    % (self.config.cache_key(), meta.get("cache_key"))
                )
            can_list = meta["canonical_smiles"]
            reasons_list = meta["reasons"]
            morgan = data["morgan"]
            morgan_valid = data["morgan_valid"]
            physchem = data["physchem"]
            physchem_valid = data["physchem_valid"]
            electronic = data["electronic"]
            electronic_valid = data["electronic_valid"]
            has_flags = data["has_flags"]
        loaded = 0
        for idx, can in enumerate(can_list):
            if can in self._by_canonical:
                continue
            r_meta = reasons_list[idx]
            self._by_canonical[can] = RawMoleculeFeatures(
                canonical_smiles=can,
                parse_ok=True,
                parse_reason="",
                morgan=np.asarray(morgan[idx], dtype=np.float32),
                morgan_valid=bool(morgan_valid[idx]),
                morgan_reason=str(r_meta.get("morgan_reason", "")),
                physchem=np.asarray(physchem[idx], dtype=np.float32),
                physchem_valid=np.asarray(physchem_valid[idx], dtype=bool),
                physchem_reasons=tuple(r_meta.get("physchem_reasons", ())),
                electronic=np.asarray(electronic[idx], dtype=np.float32),
                electronic_valid=np.asarray(electronic_valid[idx], dtype=bool),
                electronic_reason=str(r_meta.get("electronic_reason", "")),
                has_n=bool(has_flags[idx, 0]),
                has_o=bool(has_flags[idx, 1]),
                has_halogen=bool(has_flags[idx, 2]),
            )
            self._raw_to_canonical[can] = can
            loaded += 1
        return loaded


class DescriptorScaler:
    """Training-only z-score scaler with explicit validity masks and zero-variance handling."""

    def __init__(
        self,
        feature_group: str,
        descriptor_names: Sequence[str],
        zero_var_eps: float = DEFAULT_ZERO_VAR_EPS,
    ) -> None:
        self.feature_group = str(feature_group)
        self.descriptor_names = tuple(str(n) for n in descriptor_names)
        self.descriptor_ordering = tuple(range(len(self.descriptor_names)))
        self.zero_var_eps = float(zero_var_eps)
        self.means: Optional[np.ndarray] = None
        self.stds: Optional[np.ndarray] = None
        self.zero_variance_mask: Optional[np.ndarray] = None
        self.n_fit_molecules: int = 0
        self.n_valid_per_descriptor: Optional[np.ndarray] = None
        self.n_invalid_per_descriptor: Optional[np.ndarray] = None
        self.fitted: bool = False

    def fit(self, raw_values: np.ndarray, valid_mask: np.ndarray) -> "DescriptorScaler":
        """Fit mean and population std strictly on valid entries of unique training molecules."""
        arr = np.asarray(raw_values, dtype=np.float64)
        mask = np.asarray(valid_mask, dtype=bool)
        dim = len(self.descriptor_names)
        if arr.ndim != 2 or arr.shape[1] != dim:
            raise ValueError(
                "%s scaler expected shape [N, %d], got %s"
                % (self.feature_group, dim, arr.shape)
            )
        if mask.shape != arr.shape:
            raise ValueError(
                "%s valid_mask shape %s != raw_values shape %s"
                % (self.feature_group, mask.shape, arr.shape)
            )
        # Never trust a True mask bit on a non-finite entry.
        effective_mask = mask & np.isfinite(arr)
        means = np.zeros(dim, dtype=np.float64)
        stds = np.ones(dim, dtype=np.float64)
        zero_var = np.zeros(dim, dtype=bool)
        n_valid = effective_mask.sum(axis=0).astype(int)
        n_invalid = (arr.shape[0] - n_valid).astype(int)
        for j in range(dim):
            col = arr[effective_mask[:, j], j]
            if col.size == 0:
                means[j] = 0.0
                stds[j] = 1.0
                zero_var[j] = True
                continue
            mu = float(np.mean(col))
            sd = float(np.std(col, ddof=0))
            means[j] = mu
            if not math.isfinite(sd) or sd <= self.zero_var_eps:
                stds[j] = 1.0
                zero_var[j] = True
            else:
                stds[j] = sd
                zero_var[j] = False

        self.means = means
        self.stds = stds
        self.zero_variance_mask = zero_var
        self.n_fit_molecules = int(arr.shape[0])
        self.n_valid_per_descriptor = n_valid
        self.n_invalid_per_descriptor = n_invalid
        self.fitted = True
        return self

    def transform(
        self, raw_values: np.ndarray, valid_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Scale valid entries; keep invalid entries masked to False and set numeric slot to 0."""
        if not self.fitted or self.means is None or self.stds is None:
            raise RuntimeError("%s DescriptorScaler must be fitted before transform" % self.feature_group)
        arr = np.asarray(raw_values, dtype=np.float64)
        mask = np.asarray(valid_mask, dtype=bool)
        dim = len(self.descriptor_names)
        if arr.ndim != 2 or arr.shape[1] != dim:
            raise ValueError(
                "%s transform expected shape [N, %d], got %s"
                % (self.feature_group, dim, arr.shape)
            )
        if mask.shape != arr.shape:
            raise ValueError(
                "%s valid_mask shape %s != raw_values shape %s"
                % (self.feature_group, mask.shape, arr.shape)
            )
        effective_mask = mask & np.isfinite(arr)
        scaled = np.zeros(arr.shape, dtype=np.float32)
        for j in range(dim):
            ok = effective_mask[:, j]
            if np.any(ok):
                scaled[ok, j] = ((arr[ok, j] - self.means[j]) / self.stds[j]).astype(
                    np.float32
                )
        return scaled, effective_mask

    def to_dict(self) -> Dict[str, Any]:
        if not self.fitted or self.means is None or self.stds is None:
            raise RuntimeError("Cannot serialize unfitted %s DescriptorScaler" % self.feature_group)
        return {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "feature_group": self.feature_group,
            "descriptor_names": list(self.descriptor_names),
            "descriptor_ordering": list(self.descriptor_ordering),
            "means": [float(x) for x in self.means],
            "stds": [float(x) for x in self.stds],
            "zero_variance_mask": [bool(x) for x in self.zero_variance_mask],
            "zero_variance_descriptors": [
                name
                for name, flag in zip(self.descriptor_names, self.zero_variance_mask)
                if flag
            ],
            "zero_var_eps": self.zero_var_eps,
            "n_fit_molecules": int(self.n_fit_molecules),
            "n_valid_per_descriptor": [int(x) for x in self.n_valid_per_descriptor],
            "n_invalid_per_descriptor": [int(x) for x in self.n_invalid_per_descriptor],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "DescriptorScaler":
        names = list(payload["descriptor_names"])
        ordering = list(payload.get("descriptor_ordering", range(len(names))))
        if ordering != list(range(len(names))):
            raise ValueError(
                "Invalid descriptor_ordering in %s scaler: %s"
                % (payload.get("feature_group"), ordering)
            )
        scaler = cls(
            feature_group=str(payload["feature_group"]),
            descriptor_names=names,
            zero_var_eps=float(payload.get("zero_var_eps", DEFAULT_ZERO_VAR_EPS)),
        )
        means = np.asarray(payload["means"], dtype=np.float64)
        stds = np.asarray(payload["stds"], dtype=np.float64)
        zero_var = np.asarray(payload["zero_variance_mask"], dtype=bool)
        if not (means.shape == stds.shape == zero_var.shape == (len(names),)):
            raise ValueError("Scaler parameter shape mismatch for %s" % scaler.feature_group)
        if np.any(~np.isfinite(means)) or np.any(~np.isfinite(stds)) or np.any(stds <= 0.0):
            raise ValueError("Scaler contains non-finite mean/std or non-positive std")
        scaler.means = means
        scaler.stds = stds
        scaler.zero_variance_mask = zero_var
        scaler.n_fit_molecules = int(payload.get("n_fit_molecules", 0))
        scaler.n_valid_per_descriptor = np.asarray(
            payload.get("n_valid_per_descriptor", [0] * len(names)), dtype=int
        )
        scaler.n_invalid_per_descriptor = np.asarray(
            payload.get("n_invalid_per_descriptor", [0] * len(names)), dtype=int
        )
        scaler.fitted = True
        return scaler

    def verify_compatible(self, other_payload: Dict[str, Any]) -> None:
        """Raise ValueError if another scaler dict disagrees in group, names, or ordering."""
        if other_payload.get("feature_group") != self.feature_group:
            raise ValueError(
                "Scaler feature_group mismatch: %r vs %r"
                % (other_payload.get("feature_group"), self.feature_group)
            )
        if list(other_payload.get("descriptor_names", ())) != list(self.descriptor_names):
            raise ValueError(
                "Scaler descriptor_names mismatch for %s" % self.feature_group
            )
        if list(other_payload.get("descriptor_ordering", ())) != list(self.descriptor_ordering):
            raise ValueError(
                "Scaler descriptor_ordering mismatch for %s" % self.feature_group
            )


@dataclass
class MoleculeFeatureTable:
    """Compact lookup table of scaled features indexed by molecule ID (index 0 = PAD)."""

    canonical_smiles: List[str]
    morgan: Optional[np.ndarray]
    morgan_valid: Optional[np.ndarray]
    physchem: Optional[np.ndarray]
    physchem_valid: Optional[np.ndarray]
    electronic: Optional[np.ndarray]
    electronic_valid: Optional[np.ndarray]


def _collect_partition_slots(
    rsmi_list: Sequence[str],
    rmol_max_cnt: int,
    pmol_max_cnt: int,
    r_masks: Optional[np.ndarray],
    p_masks: Optional[np.ndarray],
    cache: ChemicalFeatureCache,
) -> Tuple[List[List[str]], List[List[str]], List[str], Dict[str, RawMoleculeFeatures], Counter]:
    """Split reactions into slots, validate masks, and extract cached unique molecules."""
    r_slots_all: List[List[str]] = []
    p_slots_all: List[List[str]] = []
    unique_keys: Dict[str, RawMoleculeFeatures] = {}
    slot_counts: Counter = Counter()

    for row_idx, rsmi in enumerate(rsmi_list):
        r_slots, p_slots = split_reaction_slots(rsmi, rmol_max_cnt, pmol_max_cnt)
        if r_masks is not None:
            _verify_slot_mask(r_slots, r_masks[row_idx], "reactant", row_idx, rsmi)
        if p_masks is not None:
            _verify_slot_mask(p_slots, p_masks[row_idx], "product", row_idx, rsmi)
        r_slots_all.append(r_slots)
        p_slots_all.append(p_slots)
        for smi in r_slots + p_slots:
            if smi == "":
                continue
            raw_feat = cache.get(smi)
            key = raw_feat.canonical_smiles if raw_feat.parse_ok else ("__INVALID__:%s" % smi)
            if key not in unique_keys:
                unique_keys[key] = raw_feat
            slot_counts[key] += 1

    ordered_keys = sorted(unique_keys.keys())
    return r_slots_all, p_slots_all, ordered_keys, unique_keys, slot_counts


def _verify_slot_mask(
    slots: Sequence[str],
    mask_row: Sequence[bool],
    side: str,
    row_idx: int,
    rsmi: str,
) -> None:
    """Assert exact alignment between parsed reaction slots and GraphDataset dummy masks."""
    if len(slots) != len(mask_row):
        raise ValueError(
            "Row %d %s slot count %d != mask length %d"
            % (row_idx, side, len(slots), len(mask_row))
        )
    for slot_idx, (smi, is_real) in enumerate(zip(slots, mask_row)):
        if (smi != "") != bool(is_real):
            raise ValueError(
                "Row %d %s slot %d misalignment: smi=%r vs mask=%s in %r"
                % (row_idx, side, slot_idx, smi, bool(is_real), rsmi)
            )


def _build_index_matrix(
    slots_all: Sequence[Sequence[str]],
    key_to_idx: Dict[str, int],
    cache: ChemicalFeatureCache,
    max_slots: int,
) -> np.ndarray:
    """Build ``[N, max_slots]`` int32 index matrix with 0 strictly reserved for PAD."""
    idx_mat = np.zeros((len(slots_all), max_slots), dtype=np.int32)
    for row_idx, slots in enumerate(slots_all):
        for slot_idx, smi in enumerate(slots):
            if smi == "":
                continue
            can = cache.canonicalize(smi)
            key = can if can is not None else ("__INVALID__:%s" % smi)
            idx_mat[row_idx, slot_idx] = key_to_idx[key]
    return idx_mat


def _build_descriptor_table(
    group_name: str,
    descriptor_names: Sequence[str],
    ordered_keys: Sequence[str],
    unique_keys: Dict[str, RawMoleculeFeatures],
    zero_var_eps: float,
    scaler: Optional[DescriptorScaler],
    fit_scalers: bool,
) -> Tuple[np.ndarray, np.ndarray, DescriptorScaler]:
    """Assemble, optionally fit, and scale a descriptor lookup table (row 0 = PAD)."""
    dim = len(descriptor_names)
    raw = np.full((len(ordered_keys), dim), np.nan, dtype=np.float32)
    valid = np.zeros((len(ordered_keys), dim), dtype=bool)
    attr_val = "physchem" if group_name == "physchem" else "electronic"
    attr_mask = "physchem_valid" if group_name == "physchem" else "electronic_valid"
    for idx, key in enumerate(ordered_keys):
        feat = unique_keys[key]
        raw[idx] = getattr(feat, attr_val)
        valid[idx] = getattr(feat, attr_mask)
    if fit_scalers:
        scaler = DescriptorScaler(
            group_name, descriptor_names, zero_var_eps=zero_var_eps
        ).fit(raw, valid)
    if scaler is None or not scaler.fitted:
        raise ValueError("%s_scaler must be fitted before transforming non-train split" % group_name)
    scaled, eff_valid = scaler.transform(raw, valid)
    tbl = np.zeros((len(ordered_keys) + 1, dim), dtype=np.float32)
    tbl_valid = np.zeros((len(ordered_keys) + 1, dim), dtype=bool)
    tbl[1:] = scaled
    tbl_valid[1:] = eff_valid
    return tbl, tbl_valid, scaler


def _build_morgan_table(
    ordered_keys: Sequence[str],
    unique_keys: Dict[str, RawMoleculeFeatures],
    morgan_dim: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble fixed Morgan fingerprint lookup table (row 0 = PAD)."""
    n_table = len(ordered_keys) + 1
    tbl = np.zeros((n_table, int(morgan_dim)), dtype=np.float32)
    tbl_valid = np.zeros(n_table, dtype=bool)
    for idx, key in enumerate(ordered_keys, start=1):
        feat = unique_keys[key]
        tbl[idx] = feat.morgan
        tbl_valid[idx] = feat.morgan_valid
    return tbl, tbl_valid


def _attach_descriptor_coverage(
    report: Dict[str, Any],
    group_name: str,
    total_mols: int,
    descriptor_names: Sequence[str],
    desc_valid_counts: np.ndarray,
    electronic_meta: Tuple[int, int, int, int],
    scaler: Optional[DescriptorScaler],
) -> None:
    """Attach per-descriptor validity counts, atom-type presence, and zero-var names."""
    report["descriptor_names"] = list(descriptor_names)
    report["per_descriptor_valid_count"] = [int(x) for x in desc_valid_counts]
    report["per_descriptor_invalid_count"] = [int(total_mols - x) for x in desc_valid_counts]
    report["per_descriptor_coverage"] = [
        float(x / total_mols) if total_mols > 0 else 0.0 for x in desc_valid_counts
    ]
    if group_name == "electronic":
        g_ok, n_n, n_o, n_hal = electronic_meta
        report["n_global_charge_valid"] = int(g_ok)
        report["n_with_nitrogen"] = int(n_n)
        report["n_with_oxygen"] = int(n_o)
        report["n_with_halogen"] = int(n_hal)
    if scaler is not None and scaler.fitted:
        report["zero_variance_descriptors"] = [
            name
            for name, flag in zip(scaler.descriptor_names, scaler.zero_variance_mask)
            if flag
        ]


def _ratio(num: int, den: int) -> float:
    return float(num / den) if den > 0 else 0.0


def _build_unsupported_entry(key: str, feat: RawMoleculeFeatures, reason: str, occ: int) -> Dict[str, Any]:
    raw_display = key.replace("__INVALID__:", "") if key.startswith("__INVALID__:") else key
    return {
        "canonical_smiles": feat.canonical_smiles,
        "raw_smiles": raw_display,
        "reason": reason,
        "occurrences": occ,
    }


def _build_group_coverage(
    group_name: str,
    ordered_keys: Sequence[str],
    unique_keys: Dict[str, RawMoleculeFeatures],
    slot_counts: Counter,
    descriptor_names: Optional[Sequence[str]] = None,
    scaler: Optional[DescriptorScaler] = None,
    max_unsupported_details: int = 500,
) -> Dict[str, Any]:
    """Summarize molecule and slot coverage plus unsupported molecules for one group."""
    total_mols = len(ordered_keys)
    total_slots = sum(slot_counts[k] for k in ordered_keys)
    supported_mols, supported_slots = 0, 0
    unsupported: List[Dict[str, Any]] = []
    g_ok, n_n, n_o, n_hal = 0, 0, 0, 0
    desc_valid = np.zeros(len(descriptor_names), dtype=int) if descriptor_names is not None else None

    for key in ordered_keys:
        feat = unique_keys[key]
        occ = int(slot_counts[key])
        ok, reason = _group_status(group_name, feat)
        if ok:
            supported_mols += 1
            supported_slots += occ
        elif len(unsupported) < max_unsupported_details:
            unsupported.append(_build_unsupported_entry(key, feat, reason, occ))
        if desc_valid is not None:
            desc_valid += (
                feat.physchem_valid if group_name == "physchem" else feat.electronic_valid
            ).astype(int)
        if group_name == "electronic":
            g_ok += int(bool(feat.electronic_valid[0]))
            n_n += int(feat.has_n)
            n_o += int(feat.has_o)
            n_hal += int(feat.has_halogen)

    report: Dict[str, Any] = {
        "feature_group": group_name,
        "n_unique_molecules": total_mols,
        "n_supported_molecules": supported_mols,
        "n_unsupported_molecules": total_mols - supported_mols,
        "molecule_coverage_ratio": _ratio(supported_mols, total_mols),
        "n_total_slots": int(total_slots),
        "n_supported_slots": int(supported_slots),
        "slot_coverage_ratio": _ratio(supported_slots, total_slots),
        "unsupported_molecules": unsupported,
        "unsupported_truncated": (total_mols - supported_mols) > len(unsupported),
    }
    if descriptor_names is not None and desc_valid is not None:
        _attach_descriptor_coverage(
            report, group_name, total_mols, descriptor_names, desc_valid, (g_ok, n_n, n_o, n_hal), scaler
        )
    return report


def _group_status(group_name: str, feat: RawMoleculeFeatures) -> Tuple[bool, str]:
    if not feat.parse_ok:
        return False, feat.parse_reason
    if group_name == "morgan":
        return feat.morgan_valid, feat.morgan_reason
    if group_name == "physchem":
        ok = bool(np.all(feat.physchem_valid))
        return ok, (";".join(feat.physchem_reasons) if not ok else "")
    if group_name == "electronic":
        ok = bool(np.all(feat.electronic_valid[0:7]))
        return ok, feat.electronic_reason
    raise ValueError("Unknown feature group: %r" % (group_name,))


def prepare_partition_features(
    rsmi_list: Sequence[str],
    rmol_max_cnt: int,
    pmol_max_cnt: int,
    config: ChemicalFeatureConfig,
    cache: ChemicalFeatureCache,
    r_masks: Optional[np.ndarray] = None,
    p_masks: Optional[np.ndarray] = None,
    physchem_scaler: Optional[DescriptorScaler] = None,
    electronic_scaler: Optional[DescriptorScaler] = None,
    fit_scalers: bool = False,
) -> Dict[str, Any]:
    """Extract, align, optionally fit scalers on, and scale chemical features for one partition.

    CRITICAL: Set ``fit_scalers=True`` ONLY on the optimization training partition.
    Pass the resulting scalers with ``fit_scalers=False`` for validation/test partitions.
    """
    r_slots_all, p_slots_all, ordered_keys, unique_keys, slot_counts = (
        _collect_partition_slots(
            rsmi_list, rmol_max_cnt, pmol_max_cnt, r_masks, p_masks, cache
        )
    )
    key_to_idx = {key: idx + 1 for idx, key in enumerate(ordered_keys)}
    r_mol_idx = _build_index_matrix(r_slots_all, key_to_idx, cache, rmol_max_cnt)
    p_mol_idx = _build_index_matrix(p_slots_all, key_to_idx, cache, pmol_max_cnt)

    morgan_tbl, morgan_valid_tbl = (None, None)
    if config.use_morgan:
        morgan_tbl, morgan_valid_tbl = _build_morgan_table(
            ordered_keys, unique_keys, int(config.morgan_dim)
        )

    physchem_tbl, physchem_valid_tbl = (None, None)
    if config.use_physchem:
        physchem_tbl, physchem_valid_tbl, physchem_scaler = _build_descriptor_table(
            "physchem",
            PHYSCHEM_DESCRIPTOR_NAMES,
            ordered_keys,
            unique_keys,
            config.zero_var_eps,
            physchem_scaler,
            fit_scalers,
        )

    electronic_tbl, electronic_valid_tbl = (None, None)
    if config.use_electronic:
        electronic_tbl, electronic_valid_tbl, electronic_scaler = _build_descriptor_table(
            "electronic",
            ELECTRONIC_DESCRIPTOR_NAMES,
            ordered_keys,
            unique_keys,
            config.zero_var_eps,
            electronic_scaler,
            fit_scalers,
        )

    coverage: Dict[str, Any] = {
        "n_reactions": len(rsmi_list),
        "n_unique_molecules": len(ordered_keys),
        "morgan": _build_group_coverage("morgan", ordered_keys, unique_keys, slot_counts),
        "physchem": _build_group_coverage(
            "physchem",
            ordered_keys,
            unique_keys,
            slot_counts,
            descriptor_names=PHYSCHEM_DESCRIPTOR_NAMES,
            scaler=physchem_scaler if config.use_physchem else None,
        ),
        "electronic": _build_group_coverage(
            "electronic",
            ordered_keys,
            unique_keys,
            slot_counts,
            descriptor_names=ELECTRONIC_DESCRIPTOR_NAMES,
            scaler=electronic_scaler if config.use_electronic else None,
        ),
    }
    table = MoleculeFeatureTable(
        canonical_smiles=["<PAD>"] + list(ordered_keys),
        morgan=morgan_tbl,
        morgan_valid=morgan_valid_tbl,
        physchem=physchem_tbl,
        physchem_valid=physchem_valid_tbl,
        electronic=electronic_tbl,
        electronic_valid=electronic_valid_tbl,
    )
    return {
        "table": table,
        "r_mol_idx": r_mol_idx,
        "p_mol_idx": p_mol_idx,
        "physchem_scaler": physchem_scaler,
        "electronic_scaler": electronic_scaler,
        "coverage": coverage,
    }


def gather_batch_chemical_features(
    table: MoleculeFeatureTable,
    r_mol_idx: np.ndarray,
    p_mol_idx: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Gather aligned per-slot feature arrays for one mini-batch (only enabled branches)."""
    out: Dict[str, np.ndarray] = {}
    if table.morgan is not None and table.morgan_valid is not None:
        out["r_morgan"] = table.morgan[r_mol_idx]
        out["r_morgan_valid"] = table.morgan_valid[r_mol_idx]
        out["p_morgan"] = table.morgan[p_mol_idx]
        out["p_morgan_valid"] = table.morgan_valid[p_mol_idx]
    if table.physchem is not None and table.physchem_valid is not None:
        out["r_physchem"] = table.physchem[r_mol_idx]
        out["r_physchem_valid"] = table.physchem_valid[r_mol_idx]
        out["p_physchem"] = table.physchem[p_mol_idx]
        out["p_physchem_valid"] = table.physchem_valid[p_mol_idx]
    if table.electronic is not None and table.electronic_valid is not None:
        out["r_electronic"] = table.electronic[r_mol_idx]
        out["r_electronic_valid"] = table.electronic_valid[r_mol_idx]
        out["p_electronic"] = table.electronic[p_mol_idx]
        out["p_electronic_valid"] = table.electronic_valid[p_mol_idx]
    return out
