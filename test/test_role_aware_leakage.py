"""Strict leakage-prevention and backward-compatibility unit tests (Section 18)."""

import json
import os
import sys

import numpy as np
import pandas as pd
import torch

SRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
if TEST_DIR not in sys.path:
    sys.path.insert(0, TEST_DIR)

from model import model as LegacySynCatModel  # noqa: E402
from reaction_data import get_graph_data  # noqa: E402
from role_assignment import extract_bh_additive_smiles  # noqa: E402
from run_role_aware import (  # noqa: E402
    build_parser,
    fit_training_scaler,
    make_grouped_additive_folds,
    prepare_role_aware_datasets,
    run_experiment,
)
from test_role_aware_grid import _write_synthetic_bh_npz_folder  # noqa: E402


def test_training_only_target_normalization_and_ood_overlap_exclusion(tmp_path):
    npz_dir = str(tmp_path / "bh_ood_leak_check")
    _write_synthetic_bh_npz_folder(npz_dir, include_overlap=True)

    args = build_parser().parse_args(
        [
            "--dataset", "bh_ood",
            "--input", npz_dir,
            "--out", str(tmp_path / "out_cv"),
            "--split-name", "test4",
            "--fold", "0",
            "--n-folds", "3",
        ]
    )
    train_ds, val_ds, split_meta, _ = prepare_role_aware_datasets(args)

    # 1. Overlapping test additive row MUST be excluded from the outer training pool
    assert split_meta["ood_overlap_audit"]["n_excluded_train_rows"] == 1
    assert split_meta["n_outer_pool_clean"] == split_meta["n_outer_pool_original"] - 1

    # 2. Inner validation additives MUST be strictly disjoint from inner training additives
    train_adds = {extract_bh_additive_smiles(r) for r in train_ds.rsmi}
    val_adds = {extract_bh_additive_smiles(r) for r in val_ds.rsmi}
    assert train_adds.isdisjoint(val_adds)

    # 3. Target scaler matches ONLY train_ds.y, NOT val_ds.y or combined pool
    mean_tr, std_tr = fit_training_scaler(train_ds.y)
    assert np.isclose(mean_tr, float(np.mean(train_ds.y)))
    assert np.isclose(std_tr, float(np.std(train_ds.y)))
    combined_y = np.concatenate([train_ds.y, val_ds.y])
    assert not np.isclose(std_tr, float(np.std(combined_y)))

    # On fold 1, both mean and std strictly differ from the combined pool
    args.fold = 1
    train_f1, val_f1, _, _ = prepare_role_aware_datasets(args)
    mean_f1, std_f1 = fit_training_scaler(train_f1.y)
    assert not np.isclose(mean_f1, float(np.mean(np.concatenate([train_f1.y, val_f1.y]))))
    assert not np.isclose(std_f1, float(np.std(np.concatenate([train_f1.y, val_f1.y]))))


def test_independence_from_outer_test_yields(tmp_path):
    """Mutating outer test yields to extreme values must leave inner CV training,
    scaling, roles, weights, and inner validation predictions bit-for-bit identical."""
    dir_a = str(tmp_path / "split_a")
    dir_b = str(tmp_path / "split_b")
    _write_synthetic_bh_npz_folder(dir_a, include_overlap=True)
    _write_synthetic_bh_npz_folder(dir_b, include_overlap=True)

    # Corrupt ONLY test.npz yields in split_b by +10,000
    test_b_path = os.path.join(dir_b, "test.npz")
    with np.load(test_b_path, allow_pickle=True) as z:
        rmol = list(z["rmol"])
        pmol = list(z["pmol"])
        rxn = dict(z["reaction"].item())
        rxn["y"] = np.asarray(rxn["y"], dtype=float) + 10000.0
    np.savez_compressed(test_b_path, rmol=rmol, pmol=pmol, reaction=rxn)

    def _run_inner(inp, out):
        args = build_parser().parse_args(
            [
                "--dataset", "bh_ood",
                "--input", inp,
                "--out", out,
                "--split-name", "test3",
                "--fold", "1",
                "--hidden", "16",
                "--role-dim", "8",
                "--role-embedding", "film",
                "--interaction", "bilinear",
                "--interaction-rank", "8",
                "--role-pair-gating",
                "--epochs", "2",
                "--batch-size", "8",
                "--mc-passes", "0",
                "--device", "cpu",
                "--seed", "42",
            ]
        )
        return run_experiment(args)

    out_a = str(tmp_path / "run_a")
    out_b = str(tmp_path / "run_b")
    sum_a = _run_inner(dir_a, out_a)
    sum_b = _run_inner(dir_b, out_b)

    assert sum_a["r2_det"] == sum_b["r2_det"]
    preds_a = pd.read_csv(os.path.join(out_a, "predictions.csv"))
    preds_b = pd.read_csv(os.path.join(out_b, "predictions.csv"))
    np.testing.assert_array_equal(
        preds_a["predicted_yield_det"].to_numpy(),
        preds_b["predicted_yield_det"].to_numpy(),
    )
    with open(os.path.join(out_a, "config.json"), "r", encoding="utf-8") as ha:
        cfg_a = json.load(ha)
    with open(os.path.join(out_b, "config.json"), "r", encoding="utf-8") as hb:
        cfg_b = json.load(hb)
    assert cfg_a["training"]["target_scaler"] == cfg_b["training"]["target_scaler"]


def test_grouped_folds_are_deterministic_and_yield_blind(tmp_path):
    npz_dir = str(tmp_path / "bh_det")
    _write_synthetic_bh_npz_folder(npz_dir, include_overlap=False)
    z = np.load(os.path.join(npz_dir, "train.npz"), allow_pickle=True)
    rsmis = z["reaction"].item()["rsmi"]

    folds1, adds1 = make_grouped_additive_folds(rsmis, n_folds=3)
    folds2, adds2 = make_grouped_additive_folds(rsmis, n_folds=3)
    assert folds1 == folds2
    assert adds1 == adds2
    # Every additive stays strictly inside one fold
    all_sets = [set(v) for v in adds1.values()]
    assert len(all_sets[0] & all_sets[1]) == 0
    assert len(all_sets[0] & all_sets[2]) == 0
    assert len(all_sets[1] & all_sets[2]) == 0


def test_backward_compatibility_with_existing_syncat_model(tmp_path):
    """Existing SynCat G16 D-MPNN constructor, forward, and config remain untouched."""
    net = LegacySynCatModel(
        node_in_feats=155,
        edge_in_feats=9,
        num_layer=2,
        emb_dim=16,
        drop_ratio=0.0,
        attention_on="none",
        reactant_tokens="comb",
        reactant_pooling="rn",
        head="mlp",
        encoder="dmpnn",
    ).eval()
    rxns = ["CCO.CC(=O)O>>CCOC(=O)C", "CCC.O>>CCCO"]
    rmol_d, pmol_d, rxn_d = get_graph_data(rxns, 2, 1, y_list=[10.0, 20.0], verbose=False)
    from data import GraphDataset
    from torch.utils.data import DataLoader
    from utils import collate_reaction_graphs

    ds = GraphDataset(rmol=rmol_d, pmol=pmol_d, reaction=rxn_d)
    batch = next(iter(DataLoader(ds, batch_size=2, collate_fn=collate_reaction_graphs)))
    pred, vecs = net(list(batch[:2]), list(batch[2:3]), batch[-4], batch[-3], torch.device("cpu"))
    assert pred.shape == (2,)
    assert len(vecs) == 2 and len(vecs[0]) == 32
