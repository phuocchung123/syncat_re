"""Chemical role identification, role-pair indexing, and dataset role auditing.

Provides a unified, dataset-agnostic chemical role vocabulary supporting
Buchwald-Hartwig (BH), Suzuki-Miyaura (SM), and variable-component reactions
such as USPTO without relying on atom-to-atom mapping (AAM) or measured yields.
"""

from collections import Counter
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
import torch


class ChemicalRole(IntEnum):
    """Unified chemical role vocabulary shared across reaction datasets."""

    PAD = 0
    ELECTROPHILE = 1  # BH: ARYL_HALIDE; SM: aryl halide/triflate
    NUCLEOPHILE = 2  # BH: AMINE (4-methylaniline); SM: organoboron
    CATALYST = 3  # Pd catalyst / precatalyst
    LIGAND = 4  # Phosphine / ferrocenyl ligands
    BASE = 5  # Active organic/inorganic bases
    ADDITIVE = 6  # BH: isoxazole additives
    SOLVENT = 7  # Organic / aqueous solvents and stock carriers
    REAGENT = 8  # Spectator counterions, salts, general reagents
    PRODUCT = 9  # Product molecules (right of '>>')
    UNKNOWN = 10  # Explicit fallback when chemical role is uncertain


NUM_ROLES = len(ChemicalRole)
NUM_ACTIVE_ROLES = NUM_ROLES - 1  # Excludes PAD (0)
NUM_UNORDERED_ROLE_PAIRS = 1 + NUM_ACTIVE_ROLES * (NUM_ACTIVE_ROLES + 1) // 2

BH_EXPECTED_SLOT_ROLES: Tuple[ChemicalRole, ...] = (
    ChemicalRole.ELECTROPHILE,
    ChemicalRole.NUCLEOPHILE,
    ChemicalRole.CATALYST,
    ChemicalRole.LIGAND,
    ChemicalRole.BASE,
    ChemicalRole.ADDITIVE,
)

BH_ROLE_DISPLAY_NAMES: Dict[ChemicalRole, str] = {
    ChemicalRole.PAD: "PAD",
    ChemicalRole.ELECTROPHILE: "ARYL_HALIDE",
    ChemicalRole.NUCLEOPHILE: "AMINE",
    ChemicalRole.CATALYST: "CATALYST",
    ChemicalRole.LIGAND: "LIGAND",
    ChemicalRole.BASE: "BASE",
    ChemicalRole.ADDITIVE: "ADDITIVE",
    ChemicalRole.SOLVENT: "SOLVENT",
    ChemicalRole.REAGENT: "REAGENT",
    ChemicalRole.PRODUCT: "PRODUCT",
    ChemicalRole.UNKNOWN: "UNKNOWN",
}


# Compiled RDKit SMARTS patterns for deterministic, yield-blind classification.
_SMARTS_PD = Chem.MolFromSmarts("[#46]")
_SMARTS_TRANSITION_METAL = Chem.MolFromSmarts(
    "[#21,#22,#23,#24,#25,#26,#27,#28,#29,#30,#44,#45,#46,#47,#74,#75,#76,#77,#78,#79]"
)
_SMARTS_BORON = Chem.MolFromSmarts("[#5]")
_SMARTS_FE = Chem.MolFromSmarts("[#26]")
_SMARTS_PHOSPHINE = Chem.MolFromSmarts("[#15](-[#6])(-[#6])-[#6]")
_SMARTS_ISOXAZOLE_1 = Chem.MolFromSmarts("c1ccno1")
_SMARTS_ISOXAZOLE_2 = Chem.MolFromSmarts("c1cnoc1")
_SMARTS_PHOSPHAZENE_BASE = Chem.MolFromSmarts("[#15]=[#7]")
_SMARTS_GUANIDINE_AMIDINE = Chem.MolFromSmarts("[#7]=[#6](-[#7])-[#7]")
_SMARTS_ARYL_HALIDE = Chem.MolFromSmarts("[Cl,Br,I]c")
_SMARTS_ARYL_TRIFLATE = Chem.MolFromSmarts("cOS(=O)(=O)C(F)(F)F")
_SMARTS_PRIMARY_ARYL_AMINE = Chem.MolFromSmarts("[NH2;D1]c")

# Canonical SMILES sets for Suzuki-Miyaura active bases, solvents, and counterions.
_SM_ACTIVE_BASES = frozenset(
    {
        "CCN(CC)CC",
        "CC(C)(C)[O-]",
        "O=C([O-])O",
        "O=P([O-])([O-])[O-]",
        "[OH-]",
        "[F-]",
    }
)
_SM_CORE_SOLVENTS = frozenset({"C1CCOC1", "CC#N", "CN(C)C=O", "CO", "O"})
_SM_CARRIER_SOLVENTS = frozenset({"CCc1cccc(CC)c1"})
_SM_SPECTATOR_COUNTERIONS = frozenset({"[K+]", "[Na+]", "[Li+]", "[Cs+]", "Cl"})
_SM_BF3_SUBSTRUCT = Chem.MolFromSmarts("[B-](F)(F)F")

# Conservative generic solvents/bases/ions for variable-component reactions (e.g. USPTO).
_GENERIC_SOLVENTS = frozenset(
    {
        "O",
        "CO",
        "CCO",
        "CC(C)O",
        "C1CCOC1",
        "C1COCCO1",
        "CC#N",
        "CN(C)C=O",
        "CS(C)=O",
        "ClCCl",
        "ClC(Cl)Cl",
        "Cc1ccccc1",
        "c1ccccc1",
        "CC(=O)OCC",
        "CC(C)=O",
        "CCOCC",
        "CCCCCC",
        "CC(=O)O",
        "CN1CCCC1=O",
    }
)
_GENERIC_BASES = frozenset(
    {
        "CCN(CC)CC",
        "CCN(C(C)C)C(C)C",
        "Cc1ccccn1",
        "c1ccncc1",
        "[OH-]",
        "[F-]",
        "CC(C)(C)[O-]",
        "C[O-]",
        "CC[O-]",
        "O=C([O-])O",
        "O=C([O-])[O-]",
        "O=P([O-])([O-])[O-]",
        "CC(=O)[O-]",
    }
)
_GENERIC_COUNTERIONS = frozenset(
    {"[Li+]", "[Na+]", "[K+]", "[Cs+]", "[NH4+]", "[Cl-]", "[Br-]", "[I-]", "Cl", "Br"}
)


@lru_cache(maxsize=16384)
def canonicalize_smiles(smi: str) -> Optional[str]:
    """Normalize ``~`` to ``-`` (matching reaction_data.py) and return canonical SMILES."""
    if not isinstance(smi, str) or not smi.strip():
        return None
    mol = Chem.MolFromSmiles(smi.strip().replace("~", "-"))
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


@lru_cache(maxsize=16384)
def _parse_mol(smi: str):
    """Parse and cache an RDKit Mol object with ``~`` replaced by ``-``."""
    if not isinstance(smi, str) or not smi.strip():
        return None
    return Chem.MolFromSmiles(smi.strip().replace("~", "-"))


def role_display_name(role: int, dataset: str = "generic") -> str:
    """Return a human-readable role name (dataset-specific alias for BH)."""
    enum_role = ChemicalRole(int(role))
    if dataset.lower() == "bh":
        return BH_ROLE_DISPLAY_NAMES[enum_role]
    return enum_role.name


def role_pair_id(role_i: int, role_j: int) -> int:
    """Map an unordered pair of role IDs to a canonical index in ``[0, 55]``.

    Returns ``0`` if either role is ``ChemicalRole.PAD`` (0). Strictly symmetric:
    ``role_pair_id(r_i, r_j) == role_pair_id(r_j, r_i)``.
    """
    ri = int(role_i)
    rj = int(role_j)
    if not (0 <= ri < NUM_ROLES) or not (0 <= rj < NUM_ROLES):
        raise ValueError(
            "role IDs must lie in [0, %d), got (%d, %d)" % (NUM_ROLES, ri, rj)
        )
    if ri == 0 or rj == 0:
        return 0
    a, b = (ri, rj) if ri <= rj else (rj, ri)
    offset = (a - 1) * (2 * NUM_ACTIVE_ROLES - a + 2) // 2
    return 1 + offset + (b - a)


def compute_role_pair_ids(
    role_ids_i: torch.Tensor, role_ids_j: torch.Tensor
) -> torch.Tensor:
    """Vectorized symmetric role-pair ID lookup for integer role tensors."""
    a = torch.minimum(role_ids_i, role_ids_j)
    b = torch.maximum(role_ids_i, role_ids_j)
    valid = (a > 0) & (b > 0)
    a_safe = a.clamp(min=1)
    b_safe = b.clamp(min=1)
    offset = (a_safe - 1) * (2 * NUM_ACTIVE_ROLES - a_safe + 2) // 2
    pair_ids = 1 + offset + (b_safe - a_safe)
    return torch.where(valid, pair_ids, torch.zeros_like(pair_ids))


def decode_role_pair_id(pair_id: int) -> Tuple[ChemicalRole, ChemicalRole]:
    """Invert ``role_pair_id`` back into its ordered ``(role_a, role_b)`` tuple."""
    pid = int(pair_id)
    if not (0 <= pid < NUM_UNORDERED_ROLE_PAIRS):
        raise ValueError(
            "pair_id must lie in [0, %d), got %d" % (NUM_UNORDERED_ROLE_PAIRS, pid)
        )
    if pid == 0:
        return (ChemicalRole.PAD, ChemicalRole.PAD)
    for a in range(1, NUM_ROLES):
        for b in range(a, NUM_ROLES):
            if role_pair_id(a, b) == pid:
                return (ChemicalRole(a), ChemicalRole(b))
    raise ValueError("Could not decode pair_id %d" % pid)


def role_pair_name(pair_id: int, dataset: str = "generic") -> str:
    """Human-readable label for an unordered role pair (e.g. ``ARYL_HALIDE__ADDITIVE``)."""
    ra, rb = decode_role_pair_id(pair_id)
    return "%s__%s" % (role_display_name(ra, dataset), role_display_name(rb, dataset))


def all_role_pair_names(dataset: str = "generic") -> Dict[int, str]:
    """Mapping from every role-pair ID ``0..55`` to its display name."""
    return {
        pid: role_pair_name(pid, dataset=dataset)
        for pid in range(NUM_UNORDERED_ROLE_PAIRS)
    }


def export_role_vocabulary(dataset: str = "generic") -> dict:
    """Return a JSON-serializable snapshot of the unified role and pair vocabularies."""
    return {
        "schema_version": 1,
        "dataset_alias": dataset,
        "num_roles": NUM_ROLES,
        "num_unordered_role_pairs": NUM_UNORDERED_ROLE_PAIRS,
        "roles": {
            role.name: {
                "id": int(role),
                "display_name": role_display_name(role, dataset=dataset),
            }
            for role in ChemicalRole
        },
        "role_pairs": {
            str(pid): role_pair_name(pid, dataset=dataset)
            for pid in range(NUM_UNORDERED_ROLE_PAIRS)
        },
    }


def save_role_vocabulary(path: str, dataset: str = "generic") -> dict:
    """Serialize the role vocabulary to a JSON file and return the payload."""
    vocab = export_role_vocabulary(dataset=dataset)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(vocab, handle, indent=2)
    return vocab


def load_role_vocabulary(path: str) -> dict:
    """Load and validate a serialized role vocabulary JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        vocab = json.load(handle)
    if vocab.get("num_roles") != NUM_ROLES:
        raise ValueError(
            "Incompatible role vocabulary: expected num_roles=%d, got %r"
            % (NUM_ROLES, vocab.get("num_roles"))
        )
    if vocab.get("num_unordered_role_pairs") != NUM_UNORDERED_ROLE_PAIRS:
        raise ValueError(
            "Incompatible role-pair count: expected %d, got %r"
            % (NUM_UNORDERED_ROLE_PAIRS, vocab.get("num_unordered_role_pairs"))
        )
    return vocab


@dataclass(frozen=True)
class RoleAssignment:
    """Structured chemical-role assignment for a single reaction SMILES."""

    reactant_smiles: Tuple[str, ...]
    product_smiles: Tuple[str, ...]
    reactant_roles: Tuple[ChemicalRole, ...]
    product_roles: Tuple[ChemicalRole, ...]
    status: str
    unknown_count: int
    ambiguous_indices: Tuple[int, ...] = ()
    notes: Tuple[str, ...] = ()

    def padded_reactant_role_ids(self, max_slots: int) -> List[int]:
        """Pad reactant role IDs to ``max_slots`` using ``ChemicalRole.PAD`` (0)."""
        if len(self.reactant_roles) > max_slots:
            raise ValueError(
                "Reaction has %d reactants, exceeding max_slots=%d"
                % (len(self.reactant_roles), max_slots)
            )
        ids = [int(r) for r in self.reactant_roles]
        ids.extend([int(ChemicalRole.PAD)] * (max_slots - len(ids)))
        return ids

    def padded_product_role_ids(self, max_slots: int) -> List[int]:
        """Pad product role IDs to ``max_slots`` using ``ChemicalRole.PAD`` (0)."""
        if len(self.product_roles) > max_slots:
            raise ValueError(
                "Reaction has %d products, exceeding max_slots=%d"
                % (len(self.product_roles), max_slots)
            )
        ids = [int(r) for r in self.product_roles]
        ids.extend([int(ChemicalRole.PAD)] * (max_slots - len(ids)))
        return ids

    def validate_against_mask(
        self,
        r_dummy: Sequence[bool],
        p_dummy: Optional[Sequence[bool]] = None,
    ) -> None:
        """Verify exact alignment between assigned roles and dataset boolean masks."""
        r_ids = self.padded_reactant_role_ids(len(r_dummy))
        for idx, (is_real, rid) in enumerate(zip(r_dummy, r_ids)):
            if bool(is_real) and rid == int(ChemicalRole.PAD):
                raise ValueError(
                    "Reactant slot %d is marked real but has PAD role" % idx
                )
            if not bool(is_real) and rid != int(ChemicalRole.PAD):
                raise ValueError(
                    "Reactant slot %d is marked padded but has role %d" % (idx, rid)
                )
        if p_dummy is not None:
            p_ids = self.padded_product_role_ids(len(p_dummy))
            for idx, (is_real, pid) in enumerate(zip(p_dummy, p_ids)):
                if bool(is_real) and pid == int(ChemicalRole.PAD):
                    raise ValueError(
                        "Product slot %d is marked real but has PAD role" % idx
                    )
                if not bool(is_real) and pid != int(ChemicalRole.PAD):
                    raise ValueError(
                        "Product slot %d is marked padded but has role %d" % (idx, pid)
                    )


def split_reaction_smiles(rsmi: str) -> Tuple[List[str], List[str]]:
    """Split ``reactants>>products`` into non-empty dot-separated fragment lists."""
    if not isinstance(rsmi, str) or ">>" not in rsmi:
        raise ValueError("Invalid reaction SMILES (missing '>>'): %r" % (rsmi,))
    left, right = rsmi.split(">>", 1)
    reactants = [part for part in left.split(".") if part != ""]
    products = [part for part in right.split(".") if part != ""]
    return reactants, products


@lru_cache(maxsize=16384)
def _classify_bh_molecule(smi: str) -> Tuple[ChemicalRole, bool]:
    """Deterministic RDKit structural classifier for BH reactant components.

    Returns ``(role, parse_ok)``. Covers all 46 BH molecules with zero overlap
    and generalizes to unseen isoxazole additives and aryl halides.
    """
    mol = _parse_mol(smi)
    if mol is None:
        return ChemicalRole.UNKNOWN, False
    if mol.HasSubstructMatch(_SMARTS_PD):
        return ChemicalRole.CATALYST, True
    if mol.HasSubstructMatch(_SMARTS_ISOXAZOLE_1) or mol.HasSubstructMatch(
        _SMARTS_ISOXAZOLE_2
    ):
        return ChemicalRole.ADDITIVE, True
    if mol.HasSubstructMatch(_SMARTS_PHOSPHINE):
        return ChemicalRole.LIGAND, True
    if mol.HasSubstructMatch(_SMARTS_PHOSPHAZENE_BASE) or mol.HasSubstructMatch(
        _SMARTS_GUANIDINE_AMIDINE
    ):
        return ChemicalRole.BASE, True
    if mol.HasSubstructMatch(_SMARTS_ARYL_HALIDE):
        return ChemicalRole.ELECTROPHILE, True
    if mol.HasSubstructMatch(_SMARTS_PRIMARY_ARYL_AMINE):
        return ChemicalRole.NUCLEOPHILE, True
    return ChemicalRole.UNKNOWN, True


class BHRoleAssigner:
    """Verified Buchwald-Hartwig chemical role assigner.

    Cross-checks the 6-slot BH generator schema
    ``[ARYL_HALIDE, AMINE, CATALYST, LIGAND, BASE, ADDITIVE] >> [PRODUCT]``
    against deterministic RDKit structural rules. When ``allow_reordered=True``
    (default), reactions whose reactant slots were permuted or truncated are
    still assigned accurately by molecular structure rather than slot position.
    """

    dataset_name = "bh"

    def __init__(
        self,
        validate_structure: bool = True,
        allow_reordered: bool = True,
    ) -> None:
        self.validate_structure = bool(validate_structure)
        self.allow_reordered = bool(allow_reordered)

    def assign(self, rsmi: str) -> RoleAssignment:
        """Assign chemical roles to a single BH reaction SMILES."""
        try:
            reactants, products = split_reaction_smiles(rsmi)
        except ValueError as exc:
            return RoleAssignment(
                reactant_smiles=(),
                product_smiles=(),
                reactant_roles=(),
                product_roles=(),
                status="failed",
                unknown_count=0,
                notes=(str(exc),),
            )

        notes: List[str] = []
        r_roles: List[ChemicalRole] = []
        parse_failed = False

        for idx, smi in enumerate(reactants):
            struct_role, parse_ok = _classify_bh_molecule(smi)
            if not parse_ok:
                parse_failed = True
                notes.append("unparseable reactant at slot %d" % idx)
            if self.validate_structure:
                r_roles.append(struct_role)
            elif idx < len(BH_EXPECTED_SLOT_ROLES):
                r_roles.append(BH_EXPECTED_SLOT_ROLES[idx])
            else:
                r_roles.append(ChemicalRole.UNKNOWN)

        if (
            self.validate_structure
            and not self.allow_reordered
            and tuple(r_roles) != BH_EXPECTED_SLOT_ROLES
        ):
            notes.append("reactant roles do not match canonical 6-slot BH order")
            return RoleAssignment(
                reactant_smiles=tuple(reactants),
                product_smiles=tuple(products),
                reactant_roles=tuple(r_roles),
                product_roles=tuple(ChemicalRole.PRODUCT for _ in products),
                status="failed",
                unknown_count=sum(r == ChemicalRole.UNKNOWN for r in r_roles),
                notes=tuple(notes),
            )

        p_roles: List[ChemicalRole] = []
        for idx, smi in enumerate(products):
            if _parse_mol(smi) is None:
                parse_failed = True
                notes.append("unparseable product at slot %d" % idx)
                p_roles.append(ChemicalRole.UNKNOWN)
            else:
                p_roles.append(ChemicalRole.PRODUCT)

        unknown_count = sum(r == ChemicalRole.UNKNOWN for r in r_roles) + sum(
            r == ChemicalRole.UNKNOWN for r in p_roles
        )
        if parse_failed:
            status = "failed"
        elif unknown_count > 0:
            status = "partial_unknown"
        else:
            status = "ok"

        return RoleAssignment(
            reactant_smiles=tuple(reactants),
            product_smiles=tuple(products),
            reactant_roles=tuple(r_roles),
            product_roles=tuple(p_roles),
            status=status,
            unknown_count=unknown_count,
            notes=tuple(notes),
        )


@lru_cache(maxsize=16384)
def _classify_suzuki_molecule(
    smi: str, strict_local_only: bool = False
) -> Tuple[ChemicalRole, bool]:
    """Order-independent deterministic structural classifier for Suzuki-Miyaura."""
    mol = _parse_mol(smi)
    if mol is None:
        return ChemicalRole.UNKNOWN, False
    can = canonicalize_smiles(smi)
    if mol.HasSubstructMatch(_SMARTS_PD):
        return ChemicalRole.CATALYST, True
    if mol.HasSubstructMatch(_SMARTS_BORON):
        return ChemicalRole.NUCLEOPHILE, True
    if mol.HasSubstructMatch(_SMARTS_PHOSPHINE) or mol.HasSubstructMatch(_SMARTS_FE):
        return ChemicalRole.LIGAND, True
    if mol.HasSubstructMatch(_SMARTS_ARYL_HALIDE) or mol.HasSubstructMatch(
        _SMARTS_ARYL_TRIFLATE
    ):
        return ChemicalRole.ELECTROPHILE, True
    if can in _SM_ACTIVE_BASES:
        return ChemicalRole.BASE, True
    if can in _SM_CORE_SOLVENTS:
        return ChemicalRole.SOLVENT, True
    if can in _SM_CARRIER_SOLVENTS:
        return (
            ChemicalRole.UNKNOWN if strict_local_only else ChemicalRole.SOLVENT,
            True,
        )
    if can in _SM_SPECTATOR_COUNTERIONS:
        if strict_local_only and can == "Cl":
            return ChemicalRole.UNKNOWN, True
        return ChemicalRole.REAGENT, True
    return ChemicalRole.UNKNOWN, True


@lru_cache(maxsize=16384)
def _is_bf3_molecule(smi: str) -> bool:
    """Return True if molecule contains a trifluoroborate ``[B-](F)(F)F`` group."""
    mol = _parse_mol(smi)
    return mol is not None and mol.HasSubstructMatch(_SM_BF3_SUBSTRUCT)


class SuzukiRoleAssigner:
    """Order-independent Suzuki-Miyaura role assigner with origin-ambiguity audit.

    Suzuki raw TSV reaction strings sort reactant fragments alphabetically, so
    this assigner relies strictly on molecular structure and species identity.
    Spectator counterions (``[K+]``, ``[Na+]``, ``[Li+]``, ``[Cs+]``, ``Cl``)
    receive ``ChemicalRole.REAGENT`` under the default species-level policy,
    while ``ambiguous_indices`` always flags ``[K+]`` tokens in reactions where
    both a ``BF3K`` nucleophile and a potassium base co-occur (480 / 5,760 SM
    reactions, 1,440 tokens). Setting ``strict_local_only=True`` maps those
    ambiguous ``[K+]`` tokens, ``Cl``, and ``CCc1cccc(CC)c1`` to ``UNKNOWN``.
    """

    dataset_name = "suzuki"

    def __init__(self, strict_local_only: bool = False) -> None:
        self.strict_local_only = bool(strict_local_only)

    @staticmethod
    def _find_ambiguous_k_indices(reactants: Sequence[str]) -> Tuple[int, ...]:
        """Flag ``[K+]`` indices when both a BF3- nucleophile and multiple K+ occur."""
        has_bf3 = False
        k_indices: List[int] = []
        for idx, smi in enumerate(reactants):
            can = canonicalize_smiles(smi)
            if can is None:
                continue
            if can == "[K+]":
                k_indices.append(idx)
            elif _is_bf3_molecule(smi):
                has_bf3 = True
        if has_bf3 and len(k_indices) > 1:
            return tuple(k_indices)
        return ()

    def assign(self, rsmi: str) -> RoleAssignment:
        """Assign chemical roles to a single Suzuki-Miyaura reaction SMILES."""
        try:
            reactants, products = split_reaction_smiles(rsmi)
        except ValueError as exc:
            return RoleAssignment(
                reactant_smiles=(),
                product_smiles=(),
                reactant_roles=(),
                product_roles=(),
                status="failed",
                unknown_count=0,
                notes=(str(exc),),
            )

        ambiguous_indices = self._find_ambiguous_k_indices(reactants)
        ambiguous_set = set(ambiguous_indices)
        notes: List[str] = []
        r_roles: List[ChemicalRole] = []
        parse_failed = False

        for idx, smi in enumerate(reactants):
            role, parse_ok = _classify_suzuki_molecule(
                smi, strict_local_only=self.strict_local_only
            )
            if not parse_ok:
                parse_failed = True
                notes.append("unparseable reactant at slot %d" % idx)
            elif self.strict_local_only and idx in ambiguous_set:
                role = ChemicalRole.UNKNOWN
            r_roles.append(role)

        if ambiguous_indices:
            notes.append(
                "origin-ambiguous [K+] shared between BF3K nucleophile and K-base"
            )

        p_roles: List[ChemicalRole] = []
        for idx, smi in enumerate(products):
            if _parse_mol(smi) is None:
                parse_failed = True
                notes.append("unparseable product at slot %d" % idx)
                p_roles.append(ChemicalRole.UNKNOWN)
            else:
                p_roles.append(ChemicalRole.PRODUCT)

        unknown_count = sum(r == ChemicalRole.UNKNOWN for r in r_roles) + sum(
            r == ChemicalRole.UNKNOWN for r in p_roles
        )
        if parse_failed:
            status = "failed"
        elif unknown_count > 0:
            status = "partial_unknown"
        elif ambiguous_indices:
            status = "ambiguous_origin"
        else:
            status = "ok"

        return RoleAssignment(
            reactant_smiles=tuple(reactants),
            product_smiles=tuple(products),
            reactant_roles=tuple(r_roles),
            product_roles=tuple(p_roles),
            status=status,
            unknown_count=unknown_count,
            ambiguous_indices=ambiguous_indices,
            notes=tuple(notes),
        )


@lru_cache(maxsize=16384)
def _classify_generic_molecule(smi: str) -> Tuple[ChemicalRole, bool]:
    """Conservative structural classifier for generic/USPTO reactant fragments."""
    mol = _parse_mol(smi)
    if mol is None:
        return ChemicalRole.UNKNOWN, False
    can = canonicalize_smiles(smi)
    if mol.HasSubstructMatch(_SMARTS_TRANSITION_METAL):
        return ChemicalRole.CATALYST, True
    if mol.HasSubstructMatch(_SMARTS_PHOSPHINE):
        return ChemicalRole.LIGAND, True
    if can in _GENERIC_SOLVENTS:
        return ChemicalRole.SOLVENT, True
    if can in _GENERIC_BASES:
        return ChemicalRole.BASE, True
    if can in _GENERIC_COUNTERIONS:
        return ChemicalRole.REAGENT, True
    return ChemicalRole.UNKNOWN, True


class GenericRoleAssigner:
    """Variable-component role assigner for general / USPTO-style reactions.

    Supports arbitrary reactant and product counts, multiple molecules sharing
    a role, missing roles, and conservative ``UNKNOWN`` fallback whenever a
    molecule's reaction role cannot be established deterministically.
    """

    dataset_name = "generic"

    def assign(self, rsmi: str) -> RoleAssignment:
        """Assign conservative structural roles to a generic reaction SMILES."""
        try:
            reactants, products = split_reaction_smiles(rsmi)
        except ValueError as exc:
            return RoleAssignment(
                reactant_smiles=(),
                product_smiles=(),
                reactant_roles=(),
                product_roles=(),
                status="failed",
                unknown_count=0,
                notes=(str(exc),),
            )

        r_roles: List[ChemicalRole] = []
        notes: List[str] = []
        parse_failed = False

        for idx, smi in enumerate(reactants):
            role, parse_ok = _classify_generic_molecule(smi)
            if not parse_ok:
                parse_failed = True
                notes.append("unparseable reactant at slot %d" % idx)
            r_roles.append(role)

        p_roles: List[ChemicalRole] = []
        for idx, smi in enumerate(products):
            if _parse_mol(smi) is None:
                parse_failed = True
                notes.append("unparseable product at slot %d" % idx)
                p_roles.append(ChemicalRole.UNKNOWN)
            else:
                p_roles.append(ChemicalRole.PRODUCT)

        unknown_count = sum(r == ChemicalRole.UNKNOWN for r in r_roles) + sum(
            r == ChemicalRole.UNKNOWN for r in p_roles
        )
        if parse_failed:
            status = "failed"
        elif unknown_count > 0:
            status = "partial_unknown"
        else:
            status = "ok"

        return RoleAssignment(
            reactant_smiles=tuple(reactants),
            product_smiles=tuple(products),
            reactant_roles=tuple(r_roles),
            product_roles=tuple(p_roles),
            status=status,
            unknown_count=unknown_count,
            notes=tuple(notes),
        )


def build_role_assigner(dataset: str, **kwargs):
    """Factory returning the appropriate role assigner for ``dataset``."""
    key = str(dataset).strip().lower()
    if key in ("bh", "buchwald", "buchwald-hartwig", "buchwald_hartwig"):
        return BHRoleAssigner(**kwargs)
    if key in ("suzuki", "sm", "suzuki-miyaura", "suzuki_miyaura"):
        return SuzukiRoleAssigner(**kwargs)
    if key in ("uspto", "generic"):
        return GenericRoleAssigner(**kwargs)
    raise ValueError(
        "Unsupported dataset for role assignment: %r (expected bh, suzuki, uspto, or generic)"
        % (dataset,)
    )


def assign_batch_roles(
    rsmi_list: Sequence[str],
    assigner,
    rmol_max_cnt: int,
    pmol_max_cnt: int = 1,
) -> Tuple[np.ndarray, np.ndarray, List[RoleAssignment]]:
    """Assign and pad role ID matrices ``[N, rmol_max_cnt]`` and ``[N, pmol_max_cnt]``."""
    assignments = [assigner.assign(rsmi) for rsmi in rsmi_list]
    r_roles = np.zeros((len(assignments), rmol_max_cnt), dtype=np.int64)
    p_roles = np.zeros((len(assignments), pmol_max_cnt), dtype=np.int64)
    for idx, item in enumerate(assignments):
        if item.status == "failed" and not item.reactant_roles:
            continue
        r_roles[idx] = item.padded_reactant_role_ids(rmol_max_cnt)
        p_roles[idx] = item.padded_product_role_ids(pmol_max_cnt)
    return r_roles, p_roles, assignments


def collapse_roles_to_shared(
    role_ids: torch.Tensor,
    mask: torch.Tensor,
    shared_role: int = int(ChemicalRole.UNKNOWN),
) -> torch.Tensor:
    """Control C2: replace all real molecule roles with one shared role ID."""
    shared = torch.full_like(role_ids, int(shared_role))
    return torch.where(mask, shared, torch.zeros_like(role_ids))


def permute_roles_within_reactions(
    role_ids: np.ndarray,
    mask: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Control C3: fixed, yield-independent random permutation of real roles per reaction."""
    rng = np.random.default_rng(int(seed))
    permuted = np.zeros_like(role_ids)
    for row_idx in range(role_ids.shape[0]):
        real_idx = np.flatnonzero(mask[row_idx])
        if len(real_idx) > 0:
            shuffled_roles = rng.permutation(role_ids[row_idx, real_idx])
            permuted[row_idx, real_idx] = shuffled_roles
    return permuted


def extract_bh_additive_smiles(rsmi: str) -> str:
    """Extract canonical additive SMILES from a BH reaction (structure-verified)."""
    assigner = BHRoleAssigner(validate_structure=True, allow_reordered=True)
    result = assigner.assign(rsmi)
    add_indices = [
        i for i, r in enumerate(result.reactant_roles) if r == ChemicalRole.ADDITIVE
    ]
    if len(add_indices) != 1:
        raise ValueError(
            "Expected exactly 1 BH additive in reaction, found %d: %r"
            % (len(add_indices), rsmi)
        )
    can = canonicalize_smiles(result.reactant_smiles[add_indices[0]])
    if can is None:
        raise ValueError("Could not canonicalize BH additive in: %r" % (rsmi,))
    return can


def detect_ood_additive_overlap(
    train_rsmis: Sequence[str],
    test_rsmis: Sequence[str],
) -> dict:
    """Identify BH training rows whose canonical additive appears in the outer test set."""
    train_adds = [extract_bh_additive_smiles(r) for r in train_rsmis]
    test_adds = [extract_bh_additive_smiles(r) for r in test_rsmis]
    test_add_set = set(test_adds)
    overlap_additives = sorted(set(train_adds) & test_add_set)
    excluded_train_indices = [
        idx for idx, add in enumerate(train_adds) if add in test_add_set
    ]
    return {
        "n_train_original": len(train_rsmis),
        "n_test": len(test_rsmis),
        "n_train_unique_additives_original": len(set(train_adds)),
        "n_test_unique_additives": len(test_add_set),
        "overlapping_additives": overlap_additives,
        "excluded_train_indices": excluded_train_indices,
        "n_excluded_train_rows": len(excluded_train_indices),
        "n_train_clean": len(train_rsmis) - len(excluded_train_indices),
    }


def audit_dataset_roles(rsmi_list: Sequence[str], assigner) -> dict:
    """Audit role counts, unknowns, ambiguities, failures, and coverage across a dataset."""
    role_counts: Counter = Counter()
    unique_by_role: Dict[str, set] = {}
    status_counts: Counter = Counter()
    reactant_len_hist: Counter = Counter()
    total_reactant_tokens = 0
    total_product_tokens = 0
    unknown_reactant_tokens = 0
    unknown_product_tokens = 0
    ambiguous_tokens = 0
    ambiguous_reactions = 0
    failure_count = 0
    dataset_alias = getattr(assigner, "dataset_name", "generic")

    for rsmi in rsmi_list:
        res = assigner.assign(rsmi)
        status_counts[res.status] += 1
        if res.status == "failed":
            failure_count += 1
        reactant_len_hist[len(res.reactant_roles)] += 1
        if res.ambiguous_indices:
            ambiguous_reactions += 1
            ambiguous_tokens += len(res.ambiguous_indices)

        for smi, role in zip(res.reactant_smiles, res.reactant_roles):
            total_reactant_tokens += 1
            if role == ChemicalRole.UNKNOWN:
                unknown_reactant_tokens += 1
            label = role_display_name(role, dataset=dataset_alias)
            role_counts[label] += 1
            unique_by_role.setdefault(label, set()).add(canonicalize_smiles(smi) or smi)

        for smi, role in zip(res.product_smiles, res.product_roles):
            total_product_tokens += 1
            if role == ChemicalRole.UNKNOWN:
                unknown_product_tokens += 1
            label = role_display_name(role, dataset=dataset_alias)
            role_counts[label] += 1
            unique_by_role.setdefault(label, set()).add(canonicalize_smiles(smi) or smi)

    known_reactants = total_reactant_tokens - unknown_reactant_tokens
    reactant_coverage = (
        known_reactants / total_reactant_tokens if total_reactant_tokens > 0 else 0.0
    )
    return {
        "dataset": dataset_alias,
        "n_reactions": len(rsmi_list),
        "total_reactant_tokens": total_reactant_tokens,
        "total_product_tokens": total_product_tokens,
        "role_counts": dict(sorted(role_counts.items())),
        "unique_molecules_per_role": {
            k: len(v) for k, v in sorted(unique_by_role.items())
        },
        "status_counts": dict(sorted(status_counts.items())),
        "unknown_reactant_tokens": unknown_reactant_tokens,
        "unknown_product_tokens": unknown_product_tokens,
        "ambiguous_reactions": ambiguous_reactions,
        "ambiguous_tokens": ambiguous_tokens,
        "assignment_failures": failure_count,
        "reactant_known_coverage": reactant_coverage,
        "reactant_count_distribution": {
            str(k): v for k, v in sorted(reactant_len_hist.items())
        },
    }
