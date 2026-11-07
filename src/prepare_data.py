import json
import os
import numpy as np
import pandas as pd
from typing import Tuple
from rdkit import Chem
from artifact_io import atomic_output_path
from reaction_data import get_graph_data, get_graph_data_parallel
from utils import configure_warnings_and_logs, read_reaction_table, setup_logging
from sklearn.model_selection import train_test_split

configure_warnings_and_logs(ignore_warnings=True)


SPLIT_STRATEGIES = ("ordered", "shuffle")


def clean_reaction_data(
    data: pd.DataFrame, reaction_column: str, y_column: str
) -> Tuple[pd.DataFrame, int]:
    """
    Validates the reaction/target columns and removes unusable rows.

    A row is unusable when its reaction is missing or lacks ">>", or when its
    yield is missing, non-numeric, or non-finite.

    Parameters
    ----------
    data : pd.DataFrame
        Raw reaction table.
    reaction_column : str
        Name of the reaction SMILES column.
    y_column : str
        Name of the reaction-yield target column.

    Returns
    -------
    Tuple[pd.DataFrame, int]
        The cleaned table (yield column coerced to float) and the number of
        excluded rows.

    Raises
    ------
    ValueError
        If `reaction_column` or `y_column` is not present in the table.
    """
    missing = [c for c in (reaction_column, y_column) if c not in data.columns]
    if missing:
        raise ValueError(
            "Required column(s) %s not found; available columns: %s"
            % (missing, list(data.columns))
        )

    n_before = len(data)
    data = data.copy()
    data[y_column] = pd.to_numeric(data[y_column], errors="coerce")
    data = data[np.isfinite(data[y_column])]
    data = data.dropna(subset=[reaction_column])
    data = data[data[reaction_column].astype(str).str.contains(">>", na=False)]
    return data, n_before - len(data)


def filter_reaction_size(
    data: pd.DataFrame,
    reaction_column: str,
    max_reactants: int = None,
    max_products: int = None,
) -> Tuple[pd.DataFrame, int]:
    """
    Drops reactions with more molecules than the caps on either side of ">>".

    Molecules are counted as the "."-separated parts, exactly as the featurizer
    assigns them to slots. Pair tokens and relation-network pooling grow with
    the square and the fourth power of the slot count, so a cap keeps them
    affordable on datasets with a few very large reactions (USPTO lists up to
    58 molecules left of ">>"). A cap of None or 0 keeps every reaction.

    Returns
    -------
    Tuple[pd.DataFrame, int]
        The kept rows and the number of dropped rows.
    """
    sides = data[reaction_column].astype(str).str.split(">>")
    keep = np.ones(len(data), dtype=bool)
    if max_reactants:
        keep &= (sides.str[0].str.count(r"\.") + 1).to_numpy() <= max_reactants
    if max_products:
        keep &= (sides.str[1].str.count(r"\.") + 1).to_numpy() <= max_products
    return data[keep], int((~keep).sum())


def drop_unparsable_reactions(
    data: pd.DataFrame, reaction_column: str
) -> Tuple[pd.DataFrame, int]:
    """
    Drops reactions with a molecule that RDKit cannot parse; such a molecule
    would otherwise stop the featurizer.

    Returns
    -------
    Tuple[pd.DataFrame, int]
        The kept rows and the number of dropped rows.
    """
    parsable = {}
    keep = []
    for rxn in data[reaction_column].astype(str):
        ok = True
        for smi in rxn.replace("~", "-").replace(">>", ".").split("."):
            if smi == "":
                continue
            if smi not in parsable:
                parsable[smi] = Chem.MolFromSmiles(smi) is not None
            if not parsable[smi]:
                ok = False
                break
        keep.append(ok)
    keep = np.asarray(keep, dtype=bool)
    return data[keep], int((~keep).sum())


def _split_counts(data: pd.DataFrame, split_column: str) -> dict:
    """Rows per value of the split column, e.g. {"train": 158095, "test": 39524}."""
    if split_column not in data.columns:
        return {}
    return {str(k): int(v) for k, v in data[split_column].value_counts().items()}


def _write_prepare_summary(args, summary: dict) -> None:
    """Saves how many rows each filter removed next to the npz files."""
    path = os.path.join(args.Data_folder + args.npz_folder, "prepare_summary.json")
    with atomic_output_path(path) as temporary_path:
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)


def split_reaction_data(
    data: pd.DataFrame,
    test_ratio: float,
    valid_ratio: float,
    seed: int,
    strategy: str = "shuffle",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Deterministically splits a reaction table into train/valid/test subsets.

    The table is first divided into train1 (1 - `test_ratio`) and test
    (`test_ratio`); train1 is then divided into train (1 - `valid_ratio`) and
    valid (`valid_ratio`) with `sklearn.model_selection.train_test_split`.

    With `strategy="ordered"` the first division keeps the row order of the
    table (the last ceil(`test_ratio` * n) rows form the test set), which
    preserves the identity of pre-shuffled split files such as
    `random_split_<id>.tsv`. With `strategy="shuffle"` both divisions are
    shuffled with `seed`.

    Parameters
    ----------
    data : pd.DataFrame
        Cleaned reaction table.
    test_ratio : float
        Fraction of the full table used for the test set.
    valid_ratio : float
        Fraction of train1 used for the validation set.
    seed : int
        Random seed for the shuffled divisions.
    strategy : str, optional
        "ordered" or "shuffle" (default is "shuffle").

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        The train, valid and test subsets.
    """
    for name, ratio in (("test_ratio", test_ratio), ("valid_ratio", valid_ratio)):
        if not 0.0 < ratio < 1.0:
            raise ValueError("%s must be in (0, 1), got %s" % (name, ratio))
    if strategy not in SPLIT_STRATEGIES:
        raise ValueError(
            "Unknown split strategy %r; expected one of %s"
            % (strategy, SPLIT_STRATEGIES)
        )

    if strategy == "ordered":
        n_test = int(np.ceil(test_ratio * len(data)))
        data_pretrain = data.iloc[: len(data) - n_test]
        data_test = data.iloc[len(data) - n_test:]
    else:
        data_pretrain, data_test = train_test_split(
            data, test_size=test_ratio, random_state=seed
        )
    data_train, data_valid = train_test_split(
        data_pretrain, test_size=valid_ratio, random_state=seed
    )
    return data_train, data_valid, data_test


def prepare_data(args) -> None:
    """
    Prepare and split chemical reaction-yield data, then save reaction information to npz files.

    If `args.train_test_split` is True, the train/test split is taken from
    `args.split_column` (as in the `uspto_yields_*` datasets, whose "split"
    column holds "train"/"test"); the validation set is then carved out of the
    train rows with `args.valid_ratio`. Otherwise, a deterministic split is created with
    `split_reaction_data` using `args.seed`: `args.test_ratio` of the data forms
    the test set and `args.valid_ratio` of the remainder forms the validation
    set (0.3 and 0.1 by default, i.e. a 63/7/30 train/valid/test ratio).

    Rows with a missing/non-numeric reaction or yield value are dropped and the
    number of excluded rows is logged.

    Parameters
    ----------
    args : argparse.Namespace
        Argument namespace containing dataset and configuration parameters.

    Returns
    -------
    None
    """
    logger = setup_logging(log_filename=args.monitor_folder + "monitor.log")
    data = read_reaction_table(args.Data_folder + args.data_csv)

    n_before = len(data)
    split_column = getattr(args, "split_column", "split")
    split_before = _split_counts(data, split_column)
    data, n_excluded = clean_reaction_data(data, args.reaction_column, args.y_column)
    logger.info(
        "--- excluded %d/%d samples with missing/invalid reaction or yield values"
        % (n_excluded, n_before)
    )

    max_reactants = getattr(args, "max_reactants", None)
    max_products = getattr(args, "max_products", None)
    data, n_too_large = filter_reaction_size(
        data, args.reaction_column, max_reactants, max_products
    )
    if max_reactants or max_products:
        logger.info(
            "--- excluded %d samples with more than %s reactant-side or %s product "
            "molecules" % (n_too_large, max_reactants, max_products)
        )

    n_unparsable = 0
    if getattr(args, "drop_invalid_rows", False):
        data, n_unparsable = drop_unparsable_reactions(data, args.reaction_column)
        logger.info(
            "--- excluded %d samples with a molecule RDKit cannot parse" % n_unparsable
        )
    split_after = _split_counts(data, split_column)
    if args.train_test_split and split_before:
        logger.info(
            "--- rows kept per split column value: %s (of %s)"
            % (split_after, split_before)
        )

    if args.train_test_split:
        if args.split_column not in data.columns:
            raise ValueError(
                "--train_test_split needs the column %r; available columns: %s"
                % (args.split_column, list(data.columns))
            )
        data_pretrain = data[data[args.split_column] == "train"]
        data_test = data[data[args.split_column] == "test"]
        if data_pretrain.empty or data_test.empty:
            raise ValueError(
                "Column %r must hold 'train' and 'test' rows; found %s"
                % (args.split_column, data[args.split_column].value_counts().to_dict())
            )
        data_train, data_valid = train_test_split(
            data_pretrain,
            test_size=args.valid_ratio,
            random_state=args.seed,
        )
    else:
        data_train, data_valid, data_test = split_reaction_data(
            data,
            args.test_ratio,
            args.valid_ratio,
            args.seed,
            args.split_strategy or "shuffle",
        )

    rsmi_list = data[args.reaction_column].values
    rmol_max_cnt = np.max([smi.split(">>")[0].count(".") + 1 for smi in rsmi_list])
    pmol_max_cnt = np.max([smi.split(">>")[1].count(".") + 1 for smi in rsmi_list])

    # get_data_train
    rsmi_list_train = data_train[args.reaction_column].values
    y_list_train = data_train[args.y_column].values
    filename_train = args.Data_folder + args.npz_folder + "/" + "train.npz"

    # get_data_valid
    rsmi_list_valid = data_valid[args.reaction_column].values
    y_list_valid = data_valid[args.y_column].values
    filename_valid = args.Data_folder + args.npz_folder + "/" + "valid.npz"

    # get_data_test
    rsmi_list_test = data_test[args.reaction_column].values
    y_list_test = data_test[args.y_column].values
    filename_test = args.Data_folder + args.npz_folder + "/" + "test.npz"

    logger.info(
        "--- train/valid/test sizes: %d/%d/%d"
        % (len(data_train), len(data_valid), len(data_test))
    )
    _write_prepare_summary(
        args,
        {
            "data_csv": args.data_csv,
            "rows_in_file": n_before,
            "rows_per_split_column_value_in_file": split_before,
            "excluded_invalid_reaction_or_yield": n_excluded,
            "max_reactants": max_reactants,
            "max_products": max_products,
            "excluded_too_many_molecules": n_too_large,
            "excluded_unparsable": n_unparsable,
            "rows_per_split_column_value_kept": split_after,
            "n_train": len(data_train),
            "n_valid": len(data_valid),
            "n_test": len(data_test),
            "reactant_slots": int(rmol_max_cnt),
            "product_slots": int(pmol_max_cnt),
            "valid_ratio": args.valid_ratio,
            "seed": args.seed,
        },
    )

    workers = int(getattr(args, "prepare_workers", 1) or 1)
    for rsmis, ys, filename in (
        (rsmi_list_train, y_list_train, filename_train),
        (rsmi_list_valid, y_list_valid, filename_valid),
        (rsmi_list_test, y_list_test, filename_test),
    ):
        if workers > 1:
            get_graph_data_parallel(
                rsmis, rmol_max_cnt, pmol_max_cnt, args, filename, ys, workers
            )
        else:
            get_graph_data(rsmis, rmol_max_cnt, pmol_max_cnt, args, filename, ys)
