"""Leakage-prevention tests for G16 Chemical Feature Fusion."""

import json
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
import torch
from torch.utils.data import DataLoader

SRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
if TEST_DIR not in sys.path:
    sys.path.insert(0, TEST_DIR)

from chemical_features import split_reaction_slots  # noqa: E402
from chemical_fusion_model import build_experiment_config  # noqa: E402
from role_assignment import extract_bh_additive_smiles  # noqa: E402
from run_chemical_fusion import (  # noqa: E402
    build_parser,
    make_collate_fn,
    prepare_chemical_fusion_datasets,
    run_experiment,
)
from run_role_aware import fit_training_scaler  # noqa: E402
from test_role_aware_grid import _write_synthetic_bh_npz_folder  # noqa: E402


def test_training_only_target_and_descriptor_scaling_and_ood_clean(tmp_path):
    npz_dir = str(tmp_path / "bh_ood_leak")
    _write_synthetic_bh_npz_folder(npz_dir, include_overlap=True)

    args = build_parser().parse_args(
        [
            "--experiment-id", "M7",
            "--dataset", "bh_ood",
            "--input", npz_dir,
            "--out", str(tmp_path / "out_f0"),
            "--split-name", "test3",
            "--fold", "0",
            "--n-folds", "3",
        ]
    )
    cfg = build_experiment_config("M7", emb_dim=16, morgan_hidden=8, physchem_hidden=8, electronic_hidden=8)
    pack_f0 = prepare_chemical_fusion_datasets(args, cfg)
    train_f0 = pack_f0["train_ds"]
    val_f0 = pack_f0["eval_ds"]
    meta_f0 = pack_f0["split_meta"]

    # Overlapping test additive removed and zero shared additives verified
    assert meta_f0["ood_overlap_audit"]["n_excluded_train_rows"] == 1
    assert meta_f0["zero_shared_additives_verified"] is True
    assert set(train_f0.indices).isdisjoint(set(val_f0.indices))

    tr_adds = {extract_bh_additive_smiles(r) for r in train_f0.rsmi}
    va_adds = {extract_bh_additive_smiles(r) for r in val_f0.rsmi}
    assert tr_adds.isdisjoint(va_adds)

    # Target scaler fit strictly on training rows
    y_mean, y_std = fit_training_scaler(train_f0.y)
    assert np.isclose(y_mean, float(np.mean(train_f0.y)))
    assert np.isclose(y_std, float(np.std(train_f0.y)))
    assert not np.isclose(y_std, float(np.std(np.concatenate([train_f0.y, val_f0.y]))))

    # Descriptor scalers fit strictly on training unique molecules, NOT reused across folds
    args.fold = 1
    pack_f1 = prepare_chemical_fusion_datasets(args, cfg)
    p0 = pack_f0["physchem_scaler"]
    p1 = pack_f1["physchem_scaler"]
    e0 = pack_f0["electronic_scaler"]
    e1 = pack_f1["electronic_scaler"]
    assert not np.allclose(p0.means, p1.means)
    assert not np.allclose(e0.means, e1.means)

    # Outer test additives are absent from training canonical molecules
    test_add = "Fc1cccc(F)c1-c1ccno1"
    test_can = Chem.MolToSmiles(Chem.MolFromSmiles(test_add), isomericSmiles=True)
    assert test_can not in set(train_f0.feature_table.canonical_smiles)
    assert test_can not in set(pack_f1["train_ds"].feature_table.canonical_smiles)


def test_no_outer_test_labels_used_during_inner_training(tmp_path):
    """Mutating outer test.npz yields by +10,000 leaves inner CV bit-for-bit identical."""
    dir_a = str(tmp_path / "split_a")
    dir_b = str(tmp_path / "split_b")
    _write_synthetic_bh_npz_folder(dir_a, include_overlap=True)
    _write_synthetic_bh_npz_folder(dir_b, include_overlap=True)

    test_b_path = os.path.join(dir_b, "test.npz")
    with np.load(test_b_path, allow_pickle=True) as z:
        rmol = list(z["rmol"])
        pmol = list(z["pmol"])
        rxn = dict(z["reaction"].item())
        rxn["y"] = np.asarray(rxn["y"], dtype=float) + 10000.0
    np.savez_compressed(test_b_path, rmol=rmol, pmol=pmol, reaction=rxn)

    def _run_inner(inp: str, out: str) -> dict:
        args = build_parser().parse_args(
            [
                "--experiment-id", "M7",
                "--dataset", "bh_ood",
                "--input", inp,
                "--out", out,
                "--split-name", "test4",
                "--fold", "1",
                "--hidden", "16",
                "--morgan-hidden", "8",
                "--physchem-hidden", "8",
                "--electronic-hidden", "8",
                "--epochs", "2",
                "--batch-size", "8",
                "--mc-passes", "0",
                "--device", "cpu",
                "--seed", "42",
                "--log-every", "1",
            ]
        )
        return run_experiment(args)

    out_a = str(tmp_path / "run_a")
    out_b = str(tmp_path / "run_b")
    sum_a = _run_inner(dir_a, out_a)
    sum_b = _run_inner(dir_b, out_b)
    assert sum_a["r2_det"] == sum_b["r2_det"]

    pa = pd.read_csv(os.path.join(out_a, "predictions.csv"))
    pb = pd.read_csv(os.path.join(out_b, "predictions.csv"))
    np.testing.assert_array_equal(
        pa["predicted_yield_det"].to_numpy(), pb["predicted_yield_det"].to_numpy()
    )
    with open(os.path.join(out_a, "config.json"), "r", encoding="utf-8") as ha:
        cfg_a = json.load(ha)
    with open(os.path.join(out_b, "config.json"), "r", encoding="utf-8") as hb:
        cfg_b = json.load(hb)
    assert cfg_a["training"]["target_scaler"] == cfg_b["training"]["target_scaler"]
    assert cfg_a["descriptor_scalers"] == cfg_b["descriptor_scalers"]


def test_no_scatter_or_slot_indexing_errors(tmp_path):
    """Every slot in a collated batch must match its exact SMILES Morgan fingerprint."""
    npz_dir = str(tmp_path / "bh_align")
    _write_synthetic_bh_npz_folder(npz_dir, include_overlap=False)
    args = build_parser().parse_args(
        [
            "--experiment-id", "M1",
            "--dataset", "bh_ood",
            "--input", npz_dir,
            "--out", str(tmp_path / "out_align"),
            "--split-name", "test3",
            "--fold", "0",
        ]
    )
    cfg = build_experiment_config("M1", emb_dim=16, morgan_hidden=8)
    pack = prepare_chemical_fusion_datasets(args, cfg)
    train_ds = pack["train_ds"]
    loader = DataLoader(
        train_ds,
        batch_size=4,
        shuffle=False,
        collate_fn=make_collate_fn(train_ds.feature_table),
    )
    batch = next(iter(loader))
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    r_morgan = batch["chem_features"]["r_morgan"].numpy()
    r_valid = batch["chem_features"]["r_morgan_valid"].numpy()
    r_mask = batch["r_mask"].numpy()

    for row_i, rsmi in enumerate(batch["rsmis"]):
        r_slots, _p_slots = split_reaction_slots(
            rsmi, train_ds.rmol_max_cnt, train_ds.pmol_max_cnt
        )
        for slot_j, smi in enumerate(r_slots):
            assert bool(r_mask[row_i, slot_j]) == (smi != "")
            if smi == "":
                assert not bool(r_valid[row_i, slot_j])
                assert np.all(r_morgan[row_i, slot_j] == 0.0)
                continue
            mol = Chem.MolFromSmiles(smi.replace("~", "-"))
            expected = np.log1p(gen.GetCountFingerprintAsNumPy(mol).astype(np.float32))
            assert bool(r_valid[row_i, slot_j])
            np.testing.assert_allclose(r_morgan[row_i, slot_j], expected, atol=1e-6)
    assert torch.isfinite(batch["chem_features"]["p_morgan"]).all()
