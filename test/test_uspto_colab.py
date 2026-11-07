"""USPTO-on-Colab support: robust featurization, size filters, parallel
preparation, resumable training state, run outputs and the Colab entry point."""

import argparse
import json
import logging
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
COLAB_DIR = str(ROOT / "colab")
if COLAB_DIR not in sys.path:
    sys.path.insert(0, COLAB_DIR)

import finetune as finetune_module  # noqa: E402
import preprocess_utils as pu  # noqa: E402
import run_uspto_g16_dmpnn as runner  # noqa: E402
from main_finetune import (  # noqa: E402
    build_parser,
    npz_folder_is_complete,
    save_run_outputs,
)
from prepare_data import (  # noqa: E402
    drop_unparsable_reactions,
    filter_reaction_size,
    prepare_data,
)
from reaction_data import get_graph_data, get_graph_data_parallel, mol_dict  # noqa: E402
from preprocess_utils import dict_list_to_numpy  # noqa: E402

USPTO_CSV = ROOT / "Data" / "raw" / "uspto_yields_above.csv.gz"


@pytest.fixture(scope="module")
def uspto_rows():
    """40 train + 12 test reactions of the real gram-scale file, at most 6 molecules each."""
    table = pd.read_csv(USPTO_CSV, compression="gzip", nrows=3000)
    small = table[table["rxn"].str.split(">>").str[0].str.count(r"\.") < 6]
    return pd.concat(
        [small[small["split"] == "train"].head(40), small[small["split"] == "test"].head(12)]
    ).reset_index(drop=True)


# ---------------------------------------------------------------- featurization
def test_count_index_keeps_listed_counts_and_folds_the_rest_into_open_buckets():
    for values in (pu.charge_list, pu.degree_list, pu.hydrogen_list, pu.valence_list):
        for value in values:
            assert pu._count_index(values, value) == values.index(value)
    assert pu._count_index(pu.charge_list, 7) == pu.charge_list.index(6)
    assert pu._count_index(pu.charge_list, -9) == pu.charge_list.index(-6)
    assert pu._count_index(pu.degree_list, 11) == pu.degree_list.index(10)
    assert pu._count_index(pu.hydrogen_list, 8) == pu.hydrogen_list.index(6)
    assert pu._count_index(pu.valence_list, 14) == pu.valence_list.index(12)


class _Stub:
    def __init__(self, name):
        self.name = name

    def GetHybridization(self):
        return self.name

    def GetBondType(self):
        return self.name


def test_unknown_hybridization_and_bond_types_fall_back_instead_of_raising():
    assert pu._hybridization_index(_Stub("SP2D")) == pu.hybridization_list.index("UNSPECIFIED")
    assert pu._hybridization_index(_Stub("SP3")) == pu.hybridization_list.index("SP3")
    assert pu._bond_type_index(_Stub("DATIVE")) == pu.bond_list.index("SINGLE")
    assert pu._bond_type_index(_Stub("AROMATIC")) == pu.bond_list.index("AROMATIC")
    # a real dative bond featurizes as a single bond
    features = pu.add_mol(mol_dict(), Chem.MolFromSmiles("N->[Pt]"))
    assert features["edge_attr"][0][0, pu.bond_list.index("SINGLE")]


def test_features_are_unchanged_for_molecules_the_old_lookups_accepted(uspto_rows, monkeypatch):
    smiles = sorted({s for rxn in uspto_rows["rxn"] for s in rxn.replace(">>", ".").split(".") if s})
    molecules = [Chem.RemoveHs(Chem.MolFromSmiles(s)) for s in smiles]
    new = [pu.add_mol(mol_dict(), m) for m in molecules]
    # the previous code: plain list.index, which raised on anything unlisted
    monkeypatch.setattr(pu, "_count_index", lambda values, value: values.index(value))
    monkeypatch.setattr(pu, "_hybridization_index",
                        lambda atom: pu.hybridization_list.index(str(atom.GetHybridization())))
    monkeypatch.setattr(pu, "_bond_type_index", lambda bond: pu.bond_list.index(str(bond.GetBondType())))
    old = [pu.add_mol(mol_dict(), m) for m in molecules]
    for a, b in zip(new, old):
        assert np.array_equal(a["node_attr"][0], b["node_attr"][0])
        if a["edge_attr"]:
            assert np.array_equal(a["edge_attr"][0], b["edge_attr"][0])


def test_donor_acceptor_search_matches_filtering_all_feature_families(uspto_rows):
    smiles = sorted({s for rxn in uspto_rows["rxn"] for s in rxn.replace(">>", ".").split(".") if s})
    for smi in smiles:
        mol = Chem.RemoveHs(Chem.MolFromSmiles(smi))
        donors, acceptors = [], []
        for feat in pu.chem_feature_factory.GetFeaturesForMol(mol):
            if feat.GetFamily() == "Donor":
                donors.append(feat.GetAtomIds()[0])
            if feat.GetFamily() == "Acceptor":
                acceptors.append(feat.GetAtomIds()[0])
        assert pu._DA(mol) == (donors, acceptors)


def test_dummy_rows_are_bool_so_slots_stay_bool():
    slot = pu.add_dummy(mol_dict())
    assert slot["node_attr"][0].dtype == bool
    slot = pu.add_mol(slot, Chem.MolFromSmiles("CCO"))
    slot["dummy"] = [False, True]
    assert dict_list_to_numpy(slot)["node_attr"].dtype == bool


# ---------------------------------------------------------------- filters
def test_filter_reaction_size_counts_molecules_like_the_featurizer():
    table = pd.DataFrame({"rxn": ["A.B>>C", "A.B.C.D>>E", "A>>B.C.D.E", "A.B.C>>D.E"]})
    kept, dropped = filter_reaction_size(table, "rxn", max_reactants=3, max_products=2)
    assert kept["rxn"].tolist() == ["A.B>>C", "A.B.C>>D.E"]
    assert dropped == 2
    unchanged, none_dropped = filter_reaction_size(table, "rxn")
    assert len(unchanged) == 4 and none_dropped == 0


def test_drop_unparsable_reactions():
    table = pd.DataFrame({"rxn": ["CCO.CC(=O)O>>CCOC(C)=O", "CN1[CH2+](C)OCC1(C)C.O>>C", "C~C>>CC"]})
    kept, dropped = drop_unparsable_reactions(table, "rxn")
    assert kept["rxn"].tolist() == ["CCO.CC(=O)O>>CCOC(C)=O", "C~C>>CC"]
    assert dropped == 1


# ---------------------------------------------------------------- preparation
def _load(path):
    return np.load(path, allow_pickle=True)


def test_parallel_featurization_writes_the_same_file(tmp_path, uspto_rows):
    rsmi = uspto_rows["rxn"].to_numpy()
    y = uspto_rows["yield"].to_numpy()
    slots_r = max(s.split(">>")[0].count(".") + 1 for s in rsmi)
    slots_p = max(s.split(">>")[1].count(".") + 1 for s in rsmi)
    args = argparse.Namespace(monitor_folder=str(tmp_path) + os.sep)
    get_graph_data(rsmi, slots_r, slots_p, args, str(tmp_path / "serial.npz"), y)
    get_graph_data_parallel(
        rsmi, slots_r, slots_p, args, str(tmp_path / "parallel.npz"), y, workers=2, chunk_size=7
    )
    logging.shutdown()
    a, b = _load(tmp_path / "serial.npz"), _load(tmp_path / "parallel.npz")
    for side in ("rmol", "pmol"):
        for x, z in zip(a[side], b[side]):
            for key in x:
                if isinstance(x[key], list):
                    assert x[key] == z[key]
                else:
                    assert np.array_equal(x[key], z[key]) and x[key].dtype == z[key].dtype
    ra, rb = a["reaction"].item(), b["reaction"].item()
    assert np.array_equal(ra["y"], rb["y"]) and list(ra["rsmi"]) == list(rb["rsmi"])


def _prepare_args(tmp_path, csv_name="uspto.csv.gz", **overrides):
    argv = [
        "--Data_folder", str(tmp_path / "data") + os.sep, "--data_csv", "raw/" + csv_name,
        "--npz_folder", "npz/small", "--train_test_split", "--split_column", "split",
        "--reaction_column", "rxn", "--y_column", "yield",
        "--monitor_folder", str(tmp_path / "monitor") + os.sep,
        "--max_reactants", "5", "--max_products", "1", "--drop_invalid_rows",
    ]
    args = build_parser().parse_args(argv)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


@pytest.fixture
def prepared(tmp_path, uspto_rows):
    rows = pd.concat([uspto_rows, pd.DataFrame([
        {"yield": 50.0, "split": "test", "rxn": "CN1[CH2+](C)OCC1(C)C.O>>C"},  # unparsable
        {"yield": 60.0, "split": "train", "rxn": "C.C.C.C.C.C.C>>CC"},  # too many reactants
    ])], ignore_index=True)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    rows.to_csv(tmp_path / "data" / "raw" / "uspto.csv.gz", index=False, compression="gzip")
    args = _prepare_args(tmp_path)
    prepare_data(args)
    logging.shutdown()
    return args


def test_prepare_data_applies_filters_and_writes_a_summary(prepared, uspto_rows):
    folder = prepared.Data_folder + prepared.npz_folder
    assert npz_folder_is_complete(folder)
    summary = json.loads(Path(folder, "prepare_summary.json").read_text())
    assert summary["excluded_unparsable"] == 1
    assert summary["excluded_too_many_molecules"] >= 1
    assert summary["reactant_slots"] <= 5 and summary["product_slots"] == 1
    assert summary["n_train"] + summary["n_valid"] + summary["n_test"] == sum(
        summary["rows_per_split_column_value_kept"].values()
    )
    os.remove(os.path.join(folder, "valid.npz"))
    assert not npz_folder_is_complete(folder)


# ---------------------------------------------------------------- resumable training
def _train_args(prepared, tmp_path, epochs):
    args = argparse.Namespace(**vars(prepared))
    args.model_path = str(tmp_path / "run") + os.sep
    args.model_name = "model.pt"
    args.monitor_folder = str(tmp_path / "run" / "monitor") + os.sep
    args.image_folder = str(tmp_path / "run" / "images") + os.sep
    for key, value in dict(
        encoder="dmpnn", reactant_tokens="comb", attention_on="none", reactant_pooling="rn",
        head="mlp", layer=1, emb_dim=8, dropout=0.1, epochs=epochs, batch_size=8,
        num_workers=0, shuffle_train=True, target_scaling="zscore", loss="mse",
        lr_scheduler="multistep", lr_milestones=[1, 2], weight_decay=1e-5,
        checkpoint_select="best_val", mc_dropout_passes=2, clip_predictions=True,
        save_last_state=True, gpus=None,
    ).items():
        setattr(args, key, value)
    os.makedirs(args.model_path, exist_ok=True)
    return args


def test_save_last_state_resumes_after_the_last_completed_epoch(prepared, tmp_path, monkeypatch):
    monkeypatch.setattr(finetune_module, "resolve_gpu_ids", lambda args: [])
    try:
        first = finetune_module.finetune(_train_args(prepared, tmp_path, 2), save_embedding=False)
        state_path = tmp_path / "run" / "model_last.pt"
        state = torch.load(state_path, weights_only=False)
        assert state["epochs_completed"] == 2
        assert state["optimizer_state_dict"]["param_groups"][0]["lr"] == pytest.approx(1e-5)

        second = finetune_module.finetune(_train_args(prepared, tmp_path, 3), save_embedding=False)
    finally:
        logging.shutdown()
    state = torch.load(state_path, weights_only=False)
    history = json.loads((tmp_path / "run" / "monitor" / "history.json").read_text())
    assert state["epochs_completed"] == 3
    assert history["epoch"] == [0, 1, 2]  # continued, not restarted
    assert len(second["test_rsmis"]) == second["n_test"] == len(second["test_preds"])
    assert first["n_train"] == second["n_train"]


def test_stopped_early_state_skips_training(prepared, tmp_path, monkeypatch):
    monkeypatch.setattr(finetune_module, "resolve_gpu_ids", lambda args: [])
    calls = []
    real_train = finetune_module.train
    try:
        finetune_module.finetune(_train_args(prepared, tmp_path, 1), save_embedding=False)
        state_path = tmp_path / "run" / "model_last.pt"
        state = torch.load(state_path, weights_only=False)
        state["stopped_early"] = True
        torch.save(state, state_path)
        monkeypatch.setattr(finetune_module, "train", lambda *a, **k: calls.append(1) or real_train(*a, **k))
        finetune_module.finetune(_train_args(prepared, tmp_path, 5), save_embedding=False)
    finally:
        logging.shutdown()
    assert calls == []


def test_save_run_outputs_writes_results_and_predictions(tmp_path):
    args = argparse.Namespace(monitor_folder=str(tmp_path) + os.sep, epochs=3)
    result = {
        "best_epoch": 1, "val_loss": 0.5, "val_metrics": {"r2": 0.1}, "test_metrics": {"r2": 0.2},
        "test_metrics_det": {"r2": 0.15}, "n_train": 10, "n_valid": 2, "n_test": 2,
        "train_runtime_sec": 1.0, "eval_runtime_sec": 0.5, "test_rsmis": ["A>>B", "C>>D"],
        "test_labels": [10.0, 20.0], "test_preds": [12.0, 18.0], "test_preds_det": [11.0, 19.0],
    }
    save_run_outputs(args, result)
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["test_metrics"] == {"r2": 0.2} and saved["settings"]["epochs"] == 3
    table = pd.read_csv(tmp_path / "test_predictions.csv")
    assert table.columns.tolist() == ["rsmi", "y_true", "y_pred", "y_pred_det"]
    assert table["rsmi"].tolist() == ["A>>B", "C>>D"]


# ---------------------------------------------------------------- Colab entry point
def _value(command, flag, count=1):
    start = command.index(flag) + 1
    return command[start:start + count] if count > 1 else command[start]


def test_runner_trains_g16_dmpnn_with_the_step1_recipe(tmp_path):
    args = runner.build_parser().parse_args(["--save-root", str(tmp_path), "--epochs", "30"])
    paths = runner.layout(args)
    command = runner.build_command(args, ROOT, paths)
    expected = {
        "--encoder": "dmpnn", "--reactant_tokens": "comb", "--attention_on": "none",
        "--reactant_pooling": "rn", "--head": "mlp", "--layer": "2", "--emb_dim": "384",
        "--target_scaling": "zscore", "--loss": "mse", "--lr_scheduler": "multistep",
        "--checkpoint_select": "best_val", "--weight_decay": "1e-5", "--max_reactants": "12",
        "--max_products": "3", "--valid_ratio": "0.1", "--y_column": "yield", "--epochs": "30",
        "--batch_size": "128", "--mc_dropout_passes": "30", "--npz_folder": "npz/uspto_above_r12_p3",
    }
    for flag, value in expected.items():
        assert _value(command, flag) == value
    assert _value(command, "--lr_milestones", 2) == ["24", "27"]
    for flag in ("--save_last_state", "--shuffle_train", "--clip_predictions", "--drop_invalid_rows",
                 "--train_test_split"):
        assert flag in command
    assert "--merge_valid_into_train" not in command and "--prepare_only" not in command
    assert _value(command, "--model_path").startswith(str(paths["run"]))

    prepare = runner.build_command(
        runner.build_parser().parse_args(["--save-root", str(tmp_path), "--stage", "prepare"]), ROOT, paths)
    assert "--prepare_only" in prepare and "--encoder" not in prepare


def test_runner_requires_drive_and_gpu_unless_allowed(tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    (drive / "MyDrive").mkdir(parents=True)
    monkeypatch.setattr(runner, "DRIVE_MOUNT", drive)
    monkeypatch.setattr(runner.os.path, "ismount", lambda path: Path(path) == drive)
    monkeypatch.setattr(runner, "gpu_available", lambda: False)

    outside = runner.build_parser().parse_args(["--save-root", str(tmp_path / "elsewhere")])
    with pytest.raises(ValueError, match="below the mounted"):
        runner.validate_runtime(outside, ROOT, runner.layout(outside))
    on_drive = runner.build_parser().parse_args(["--save-root", str(drive / "MyDrive" / "runs")])
    with pytest.raises(RuntimeError, match="No CUDA GPU"):
        runner.validate_runtime(on_drive, ROOT, runner.layout(on_drive))
    prepare_only = runner.build_parser().parse_args(
        ["--save-root", str(drive / "MyDrive" / "runs"), "--stage", "prepare"])
    runner.validate_runtime(prepare_only, ROOT, runner.layout(prepare_only))  # no GPU needed


def test_runner_refuses_to_mix_prepared_data_in_one_run(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "gpu_available", lambda: True)
    args = runner.build_parser().parse_args(
        ["--save-root", str(tmp_path), "--allow-local-save-root", "--max-reactants", "10"])
    paths = runner.layout(args)
    paths["run"].mkdir(parents=True)
    (paths["run"] / "run_config.json").write_text(json.dumps({"npz_folder": "npz/uspto_above_r12_p3"}))
    with pytest.raises(ValueError, match="new --run-name"):
        runner.validate_runtime(args, ROOT, paths)
