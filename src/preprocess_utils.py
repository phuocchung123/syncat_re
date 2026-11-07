import os
import numpy as np
from rdkit.Chem import Mol, Atom, Bond
from rdkit import RDConfig
from rdkit.Chem import ChemicalFeatures
from typing import Tuple, List, Dict


chem_feature_factory = ChemicalFeatures.BuildFeatureFactory(
    os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
)

charge_list = [1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6, 0]
degree_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0]
valence_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0]
hybridization_list = ["SP", "SP2", "SP3", "SP3D", "SP3D2", "S", "UNSPECIFIED"]
hydrogen_list = [1, 2, 3, 4, 5, 6, 0]
ringsize_list = [3, 4, 5, 6, 7, 8]

bond_list = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "SELF_LOOP"]


def _count_index(values: List[int], value: int) -> int:
    """
    Position of `value` in a count list (charge, degree, hydrogens, valence).

    A count outside the list uses the largest (or most negative) listed entry.
    `add_mol` folds those entries into its open-ended buckets (charge >= 2 or
    <= -2, degree >= 6, hydrogens >= 4, valence >= 6), so such an atom gets the
    features of the largest listed count instead of raising ValueError. Counts
    inside the list keep their position.
    """
    if value in values:
        return values.index(value)
    return values.index(max(values) if value > 0 else min(values))


def _hybridization_index(atom: Atom) -> int:
    """
    Position of the atom's hybridization. Types missing from the list (such as
    OTHER, or SP2D in newer RDKit versions) use UNSPECIFIED, which has no
    feature column, instead of raising ValueError.
    """
    name = str(atom.GetHybridization())
    if name not in hybridization_list:
        name = "UNSPECIFIED"
    return hybridization_list.index(name)


def _bond_type_index(bond: Bond) -> int:
    """
    Position of the bond type. Types missing from the list (such as DATIVE)
    are treated as SINGLE bonds instead of raising ValueError.
    """
    name = str(bond.GetBondType())
    if name not in bond_list:
        name = "SINGLE"
    return bond_list.index(name)


def _DA(mol: Mol) -> Tuple[List, List]:
    """
    Identifies donor and acceptor atoms within a molecule.

    Parameters
    ----------
    mol : Mol
        An RDKit molecule object.

    Returns
    -------
    tuple of lists
        A tuple containing two lists:
        - The first list contains indices of donor atoms.
        - The second list contains indices of acceptor atoms.
    """
    # Only these two families are used, so only they are searched: the same
    # atoms in the same order as filtering the full feature list, ~20x faster.
    D_list = [
        feat.GetAtomIds()[0]
        for feat in chem_feature_factory.GetFeaturesForMol(mol, includeOnly="Donor")
    ]
    A_list = [
        feat.GetAtomIds()[0]
        for feat in chem_feature_factory.GetFeaturesForMol(mol, includeOnly="Acceptor")
    ]

    return D_list, A_list


def _chirality(atom: Atom) -> List:
    """
    Determines the chirality of an atom.

    Parameters
    ----------
    atom : Atom
        An RDKit atom object.

    Returns
    -------
    list
        A list containing boolean values:
        - First element is True if the atom chirality is 'Tet_CW'.
        - Second element is True if the atom chirality is 'Tet_CCW'.
        - Both elements are False if the atom has no defined chirality.
    """
    if atom.HasProp("Chirality"):
        c_list = [
            (atom.GetProp("Chirality") == "Tet_CW"),
            (atom.GetProp("Chirality") == "Tet_CCW"),
        ]
    else:
        c_list = [0, 0]

    return c_list


def _stereochemistry(bond: Bond) -> List:
    """
    Determines the stereochemistry of a bond.

    Parameters
    ----------
    bond : Bond
        An RDKit bond object.

    Returns
    -------
    list
        A list containing boolean values:
        - First element is True if the bond stereochemistry is 'Bond_Cis'.
        - Second element is True if the bond stereochemistry is 'Bond_Trans'.
        - Both elements are False if the bond has no defined stereochemistry.
    """
    if bond.HasProp("Stereochemistry"):
        s_list = [
            (bond.GetProp("Stereochemistry") == "Bond_Cis"),
            (bond.GetProp("Stereochemistry") == "Bond_Trans"),
        ]
    else:
        s_list = [0, 0]

    return s_list


def add_mol(mol_dict, mol):
    """
    Extracts atomic and bond features from an RDKit molecule and appends them to the molecular dictionary.

    Parameters
    ----------
    mol_dict : dict
        A dictionary to store features with keys like 'n_node', 'n_edge', 'node_attr', etc.
    mol : Mol
        An RDKit molecule object.

    Returns
    -------
    dict
        The updated dictionary containing atom and bond features for the molecule.
    """
    n_node = mol.GetNumAtoms()
    n_edge = mol.GetNumBonds() * 2

    D_list, A_list = _DA(mol)
    atom_fea1 = np.eye(118, dtype=bool)[[a.GetAtomicNum() for a in mol.GetAtoms()]]
    atom_fea2 = np.eye(len(charge_list), dtype=bool)[
        [_count_index(charge_list, a.GetFormalCharge()) for a in mol.GetAtoms()]
    ][:, :-1]
    atom_fea3 = np.eye(len(degree_list), dtype=bool)[
        [_count_index(degree_list, a.GetDegree()) for a in mol.GetAtoms()]
    ][:, :-1]
    atom_fea4 = np.eye(len(hybridization_list), dtype=bool)[
        [_hybridization_index(a) for a in mol.GetAtoms()]
    ][:, :-2]
    atom_fea5 = np.eye(len(hydrogen_list), dtype=bool)[
        [
            _count_index(hydrogen_list, a.GetTotalNumHs(includeNeighbors=True))
            for a in mol.GetAtoms()
        ]
    ][:, :-1]
    atom_fea6 = np.eye(len(valence_list), dtype=bool)[
        [_count_index(valence_list, a.GetTotalValence()) for a in mol.GetAtoms()]
    ][:, :-1]
    atom_fea7 = np.array(
        [[(j in D_list), (j in A_list)] for j in range(mol.GetNumAtoms())],
        dtype=bool,
    )
    atom_fea8 = np.array([_chirality(a) for a in mol.GetAtoms()], dtype=bool)
    atom_fea9 = np.array(
        [[a.IsInRingSize(s) for s in ringsize_list] for a in mol.GetAtoms()],
        dtype=bool,
    )
    atom_fea10 = np.array(
        [[a.GetIsAromatic(), a.IsInRing()] for a in mol.GetAtoms()], dtype=bool
    )

    # formal charge compress (-2 ~ 2)
    atom_fea2[:, 1:6] = np.max(atom_fea2[:, 1:6], axis=1).reshape(-1, 1)
    atom_fea2[:, 7:12] = np.max(atom_fea2[:, 7:12], axis=1).reshape(-1, 1)
    atom_fea2 = np.delete(atom_fea2, [2, 3, 4, 5, 8, 9, 10, 11], axis=1)

    # degree compress (1 ~ 6)
    atom_fea3[:, 5:] = np.max(atom_fea3[:, 5:], axis=1).reshape(-1, 1)
    atom_fea3 = np.delete(atom_fea3, [6, 7, 8, 9], axis=1)

    # no. hydrogen compress (1 ~ 4)
    atom_fea5[:, 3:] = np.max(atom_fea5[:, 3:], axis=1).reshape(-1, 1)
    atom_fea5 = np.delete(atom_fea5, [4, 5], axis=1)

    # valence compress (1 ~ 6)
    atom_fea6[:, 5:] = np.max(atom_fea6[:, 5:], axis=1).reshape(-1, 1)
    atom_fea6 = np.delete(atom_fea6, [6, 7, 8, 9, 10, 11], axis=1)

    node_attr = np.hstack(
        [
            atom_fea1,
            atom_fea2,
            atom_fea3,
            atom_fea4,
            atom_fea5,
            atom_fea6,
            atom_fea7,
            atom_fea8,
            atom_fea9,
            atom_fea10,
        ]
    )
    mol_dict["n_node"].append(n_node)
    mol_dict["n_edge"].append(n_edge)
    mol_dict["node_attr"].append(node_attr)

    if n_edge > 0:
        bond_fea1 = np.eye(len(bond_list), dtype=bool)[
            [_bond_type_index(b) for b in mol.GetBonds()]
        ]
        bond_fea2 = np.array([_stereochemistry(b) for b in mol.GetBonds()], dtype=bool)
        bond_fea3 = np.array(
            [[b.IsInRing(), b.GetIsConjugated()] for b in mol.GetBonds()],
            dtype=bool,
        )

        edge_attr = np.hstack([bond_fea1, bond_fea2, bond_fea3])
        edge_attr = np.vstack([edge_attr, edge_attr])
        bond_loc = np.array(
            [[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()],
            dtype=int,
        )
        src = np.hstack([bond_loc[:, 0], bond_loc[:, 1]])
        dst = np.hstack([bond_loc[:, 1], bond_loc[:, 0]])

        mol_dict["edge_attr"].append(edge_attr)
        mol_dict["src"].append(src)
        mol_dict["dst"].append(dst)

    return mol_dict


def add_dummy(mol_dict: Dict[str, list]) -> Dict[str, list]:
    """
    Adds a dummy node to a molecular dictionary.

    Parameters
    ----------
    mol_dict : dict
        A dictionary with keys for 'n_node', 'n_edge', and 'node_attr', each being a list.

    Returns
    -------
    dict
        The modified dictionary with an added dummy node.
    """
    n_node = 1
    n_edge = 0
    # bool like real molecules: a float row would turn the whole slot's node
    # array into float64 when it is stacked (8x the memory on large datasets)
    node_attr = np.zeros((1, 155), dtype=bool)
    mol_dict["n_node"].append(n_node)
    mol_dict["n_edge"].append(n_edge)
    mol_dict["node_attr"].append(node_attr)

    return mol_dict


def dict_list_to_numpy(mol_dict: Dict[str, list]) -> Dict[str, np.ndarray]:
    """
    Converts lists in a molecular dictionary to NumPy arrays.

    Parameters
    ----------
    mol_dict : dict
        A dictionary where keys are 'n_node', 'n_edge', 'node_attr', 'edge_attr',
        'src', and 'dst'.

    Returns
    -------
    dict
        The dictionary with values converted to NumPy arrays suitable for
        machine learning tasks.
    """
    mol_dict["n_node"] = np.array(mol_dict["n_node"]).astype(int)
    mol_dict["n_edge"] = np.array(mol_dict["n_edge"]).astype(int)
    mol_dict["node_attr"] = np.vstack(mol_dict["node_attr"]).astype(bool)
    if np.sum(mol_dict["n_edge"]) > 0:
        mol_dict["edge_attr"] = np.vstack(mol_dict["edge_attr"]).astype(bool)
        mol_dict["src"] = np.hstack(mol_dict["src"]).astype(int)
        mol_dict["dst"] = np.hstack(mol_dict["dst"]).astype(int)
    else:
        mol_dict["edge_attr"] = np.empty((0, len(bond_list) + 4)).astype(bool)
        mol_dict["src"] = np.empty(0).astype(int)
        mol_dict["dst"] = np.empty(0).astype(int)

    return mol_dict
