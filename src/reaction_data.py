from concurrent.futures import ProcessPoolExecutor

import numpy as np
from rdkit import Chem
from artifact_io import atomic_output_path
from utils import setup_logging
from preprocess_utils import add_mol, add_dummy, dict_list_to_numpy


def mol_dict() -> dict:
    """
    Initializes a dictionary structure for storing molecule features.

    Returns
    -------
    dict
        A dictionary for molecular graph information.
    """
    return {
        "n_node": [],
        "n_edge": [],
        "dummy": [],
        "node_attr": [],
        "edge_attr": [],
        "src": [],
        "dst": [],
    }


def _molecule_features(smi: str) -> dict:
    """
    Features of one molecule, as a molecule dictionary holding that molecule
    only (see `add_mol`). Specified tetrahedral centres and double-bond
    stereochemistry are recorded before hydrogens are removed.
    """
    mol = Chem.MolFromSmiles(smi)
    for element in Chem.FindPotentialStereo(mol):
        if (
            str(element.type) == "Atom_Tetrahedral"
            and str(element.specified) == "Specified"
        ):
            mol.GetAtomWithIdx(element.centeredOn).SetProp(
                "Chirality", str(element.descriptor)
            )
        elif (
            str(element.type) == "Bond_Double"
            and str(element.specified) == "Specified"
        ):
            mol.GetBondWithIdx(element.centeredOn).SetProp(
                "Stereochemistry", str(element.descriptor)
            )
    return add_mol(mol_dict(), Chem.RemoveHs(mol))


def _fill_slots(slots: list, smiles_list: list, cache: dict) -> None:
    """
    Appends the molecules of one reaction side to its slots: a dummy graph for
    an empty entry, otherwise the (cached) features of the molecule.
    """
    for j, smi in enumerate(smiles_list):
        if smi == "":
            slots[j] = add_dummy(slots[j])
            slots[j]["dummy"].append(False)
            continue
        if smi not in cache:
            cache[smi] = _molecule_features(smi)
        features = cache[smi]
        slots[j]["dummy"].append(True)
        for key in ("n_node", "n_edge", "node_attr", "edge_attr", "src", "dst"):
            slots[j][key].extend(features[key])


def get_graph_data(
    rsmi_list,
    rmol_max_cnt,
    pmol_max_cnt,
    args=None,
    filename=None,
    y_list=None,
    verbose=True,
) -> None:
    """
    Processes reaction SMILES and target values, encodes reactant and product information,
    and saves as compressed numpy data files.

    Parameters
    ----------
    args : argparse.Namespace
        Argument namespace containing configuration parameters.
    rsmi_list : list
        List of reaction SMILES strings.
    y_list : list or np.ndarray or None
        List or array of target values (labels) for each reaction.
        y_list is None when prediction is performed
    filename : str
        Output filename for saving processed data. When None, the processed
        dictionaries are returned instead of being saved.
    rmol_max_cnt : int
        Maximum number of reactant molecules per reaction.
    pmol_max_cnt : int
        Maximum number of product molecules per reaction.
    verbose : bool, optional
        Print progress when `args` is None (default True); worker processes of
        `get_graph_data_parallel` turn it off.

    Returns
    -------
    None or tuple
        None when the data is saved to `filename`; otherwise
        (rmol_dict, pmol_dict, reaction_dict).
    """
    if args is not None:
        logger = setup_logging(log_filename=args.monitor_folder + "monitor.log")
    rmol_max_cnt = rmol_max_cnt
    pmol_max_cnt = pmol_max_cnt

    rmol_dict = [mol_dict() for _ in range(rmol_max_cnt)]
    pmol_dict = [mol_dict() for _ in range(pmol_max_cnt)]

    reaction_dict = {"y": [], "rsmi": []}
    if args is not None:
        logger.info("--- generating graph data for %s" % filename)
        logger.info(
            "--- n_reactions: %d, reactant_max_cnt: %d, product_max_cnt: %d"
            % (len(rsmi_list), rmol_max_cnt, pmol_max_cnt)
        )
    elif verbose:
        print("--- generating graph data for %s" % filename)
        print(
            "--- n_reactions: %d, reactant_max_cnt: %d, product_max_cnt: %d"
            % (len(rsmi_list), rmol_max_cnt, pmol_max_cnt)
        )

    # Each distinct molecule is featurized once: reagents and solvents repeat
    # across reactions, and the features depend on the SMILES string only.
    cache = {}
    for i in range(len(rsmi_list)):
        rsmi = rsmi_list[i].replace("~", "-")
        if y_list is not None:
            y = y_list[i]
        else:
            y = 0  # pseudo y for prediction

        [reactants_smi, products_smi] = rsmi.split(">>")

        # processing reactants
        reactants_smi_list = reactants_smi.split(".")
        for _ in range(rmol_max_cnt - len(reactants_smi_list)):
            reactants_smi_list.append("")
        _fill_slots(rmol_dict, reactants_smi_list, cache)

        # processing products
        products_smi_list = products_smi.split(".")
        for _ in range(pmol_max_cnt - len(products_smi_list)):
            products_smi_list.append("")
        _fill_slots(pmol_dict, products_smi_list, cache)

        # yield and reaction SMILES
        reaction_dict["y"].append(y)
        reaction_dict["rsmi"].append(rsmi)

        # monitoring
        if (i + 1) % 10000 == 0:
            if args is not None:
                logger.info("--- %d/%d processed" % (i + 1, len(rsmi_list)))
            elif verbose:
                print("--- %d/%d processed" % (i + 1, len(rsmi_list)))

    # datatype to numpy
    for j in range(rmol_max_cnt):
        rmol_dict[j] = dict_list_to_numpy(rmol_dict[j])
    for j in range(pmol_max_cnt):
        pmol_dict[j] = dict_list_to_numpy(pmol_dict[j])
    reaction_dict["y"] = np.array(reaction_dict["y"])
    # save file
    if y_list is not None and filename is not None:
        save_graph_data(filename, rmol_dict, pmol_dict, reaction_dict)
    else:
        return rmol_dict, pmol_dict, reaction_dict


def save_graph_data(filename, rmol_dict, pmol_dict, reaction_dict) -> None:
    """
    Writes prepared graph data to `filename` (.npz), replacing it only once the
    new file is complete, so an interrupted preparation never leaves a
    truncated npz behind.
    """
    with atomic_output_path(filename) as temporary_path:
        # A file handle keeps numpy from appending ".npz" to the temporary name.
        with open(temporary_path, "wb") as handle:
            np.savez_compressed(
                handle, rmol=rmol_dict, pmol=pmol_dict, reaction=reaction_dict
            )


def merge_mol_dicts(parts: list) -> dict:
    """
    Joins the per-slot molecule dictionaries of consecutive reaction chunks
    (as returned by `get_graph_data`) into one dictionary, in chunk order.
    Atom indices in src/dst are local to each molecule, so no offsets are needed.
    """
    return {
        "n_node": np.concatenate([part["n_node"] for part in parts]),
        "n_edge": np.concatenate([part["n_edge"] for part in parts]),
        "dummy": [flag for part in parts for flag in part["dummy"]],
        "node_attr": np.vstack([part["node_attr"] for part in parts]),
        "edge_attr": np.vstack([part["edge_attr"] for part in parts]),
        "src": np.concatenate([part["src"] for part in parts]),
        "dst": np.concatenate([part["dst"] for part in parts]),
    }


def _featurize_chunk(job):
    """Worker: featurizes one chunk of reactions and returns its dictionaries."""
    rsmi_list, y_list, rmol_max_cnt, pmol_max_cnt = job
    return get_graph_data(
        rsmi_list, rmol_max_cnt, pmol_max_cnt, y_list=y_list, verbose=False
    )


def get_graph_data_parallel(
    rsmi_list,
    rmol_max_cnt,
    pmol_max_cnt,
    args,
    filename,
    y_list,
    workers: int,
    chunk_size: int = None,
) -> None:
    """
    Same output as `get_graph_data(..., filename=filename, y_list=y_list)`, with
    the reactions featurized in `workers` processes.

    Reactions are split into chunks of `chunk_size` (default: about four
    chunks per worker, at least 2000 reactions, so each worker's molecule
    cache is reused often); the chunks are featurized independently and joined
    back in their original order, so the saved arrays are identical to the
    single-process result.
    """
    logger = setup_logging(log_filename=args.monitor_folder + "monitor.log")
    n = len(rsmi_list)
    logger.info(
        "--- generating graph data for %s with %d worker processes" % (filename, workers)
    )
    logger.info(
        "--- n_reactions: %d, reactant_max_cnt: %d, product_max_cnt: %d"
        % (n, rmol_max_cnt, pmol_max_cnt)
    )
    if not chunk_size:
        chunk_size = max(2000, -(-n // (4 * workers)))
    bounds = list(range(0, n, chunk_size)) + [n]
    jobs = [
        (rsmi_list[start:stop], y_list[start:stop], rmol_max_cnt, pmol_max_cnt)
        for start, stop in zip(bounds[:-1], bounds[1:])
    ]
    parts = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # map yields results in submission order, which keeps reaction order
        for done, part in enumerate(pool.map(_featurize_chunk, jobs), start=1):
            parts.append(part)
            if done % 10 == 0 or done == len(jobs):
                logger.info(
                    "--- %d/%d reactions processed"
                    % (min(done * chunk_size, n), n)
                )

    rmol_dict, pmol_dict = [], []
    for side, out, count in ((0, rmol_dict, rmol_max_cnt), (1, pmol_dict, pmol_max_cnt)):
        for j in range(count):
            out.append(merge_mol_dicts([part[side][j] for part in parts]))
            for part in parts:  # free each chunk's slot as soon as it is merged
                part[side][j] = None
    reaction_dict = {
        "y": np.concatenate([part[2]["y"] for part in parts]),
        "rsmi": [smi for part in parts for smi in part[2]["rsmi"]],
    }
    del parts
    save_graph_data(filename, rmol_dict, pmol_dict, reaction_dict)
