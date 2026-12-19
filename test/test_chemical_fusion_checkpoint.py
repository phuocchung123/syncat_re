"""Checkpoint serialization, resume reproducibility, and compatibility tests."""

import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

SRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
if TEST_DIR not in sys.path:
    sys.path.insert(0, TEST_DIR)

from chemical_fusion_model import (  # noqa: E402
    ChemicalFusionG16Model,
    build_experiment_config,
)
from model import model as LegacySynCatModel  # noqa: E402
from run_chemical_fusion import (  # noqa: E402
    build_parser,
    load_chemical_fusion_checkpoint,
    run_experiment,
)
from test_role_aware_grid import _write_synthetic_bh_npz_folder  # noqa: E402


def _base_args(npz_dir: str, out_dir: str, exp_id: str = "M7", epochs: int = 3):
    return build_parser().parse_args(
        [
            "--experiment-id", exp_id,
            "--dataset", "bh_ood",
            "--input", npz_dir,
            "--out", out_dir,
            "--split-name", "test3",
            "--fold", "0",
            "--hidden", "16",
            "--morgan-hidden", "8",
            "--physchem-hidden", "8",
            "--electronic-hidden", "8",
            "--epochs", str(epochs),
            "--batch-size", "8",
            "--mc-passes", "0",
            "--device", "cpu",
            "--seed", "42",
            "--log-every", "1",
            "--checkpoint-every", "1",
        ]
    )


def test_checkpoint_roundtrip_scalers_optimizer_scheduler_and_mismatch(tmp_path):
    npz_dir = str(tmp_path / "bh_ckpt")
    _write_synthetic_bh_npz_folder(npz_dir, include_overlap=False)
    out_dir = str(tmp_path / "run_m7")
    args = _base_args(npz_dir, out_dir, exp_id="M7", epochs=3)
    run_experiment(args)

    ckpt_path = os.path.join(out_dir, "model.pt")
    assert os.path.isfile(ckpt_path)
    net, ckpt, scalers = load_chemical_fusion_checkpoint(ckpt_path, device="cpu")
    assert "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"] is not None
    assert "scheduler_state_dict" in ckpt and ckpt["scheduler_type"] == "multistep"
    assert "feature_config" in ckpt and "descriptor_scalers" in ckpt
    assert scalers["physchem"] is not None and scalers["physchem"].fitted
    assert scalers["electronic"] is not None and scalers["electronic"].fitted
    assert len(scalers["physchem"].descriptor_names) == 14
    assert len(scalers["electronic"].descriptor_names) == 16

    # Reload rejects mismatched model configuration
    wrong_cfg = build_experiment_config(
        "M1", node_in_feats=155, edge_in_feats=9, emb_dim=16, morgan_hidden=8
    ).to_dict()
    with pytest.raises(RuntimeError, match="mismatch"):
        load_chemical_fusion_checkpoint(ckpt_path, device="cpu", expected_config=wrong_cfg)
    assert net.cfg.experiment_id == "M7"


def test_mid_run_resume_reproduces_uninterrupted_training(tmp_path):
    npz_dir = str(tmp_path / "bh_resume")
    _write_synthetic_bh_npz_folder(npz_dir, include_overlap=False)

    # Full 4-epoch uninterrupted run
    full_dir = str(tmp_path / "full_4ep")
    run_experiment(_base_args(npz_dir, full_dir, exp_id="M7", epochs=4))

    # Interrupted run: train 2 epochs first, copy last_state.pt into a 4-epoch resume run
    part_dir = str(tmp_path / "part_2ep")
    run_experiment(_base_args(npz_dir, part_dir, exp_id="M7", epochs=2))

    res_dir = str(tmp_path / "res_4ep")
    os.makedirs(res_dir, exist_ok=True)
    # Build matching 4-epoch fingerprint in saved last_state.pt to simulate interruption
    res_args = _base_args(npz_dir, res_dir, exp_id="M7", epochs=4)
    res_args.resume = True
    state_in = torch.load(
        os.path.join(part_dir, "last_state.pt"), map_location="cpu", weights_only=False
    )
    from run_chemical_fusion import _build_fingerprint_payload, build_model_config_from_args
    from run_role_aware import config_fingerprint

    mcfg = build_model_config_from_args(res_args, 155, 9)
    res_fp = config_fingerprint(
        _build_fingerprint_payload(res_args, mcfg, {"evaluation_stage": "inner_val_grouped", "fold": 0})
    )
    state_in["config_fingerprint"] = res_fp
    torch.save(state_in, os.path.join(res_dir, "last_state.pt"))

    run_experiment(res_args)
    p_full = pd.read_csv(os.path.join(full_dir, "predictions.csv"))
    p_res = pd.read_csv(os.path.join(res_dir, "predictions.csv"))
    np.testing.assert_allclose(
        p_full["predicted_yield_det"].to_numpy(),
        p_res["predicted_yield_det"].to_numpy(),
        atol=1e-5,
    )


def test_m0_compatibility_with_legacy_g16_checkpoint(tmp_path):
    legacy = LegacySynCatModel(
        node_in_feats=155,
        edge_in_feats=9,
        num_layer=2,
        emb_dim=16,
        drop_ratio=0.1,
        num_attention_layer=2,
        num_heads=16,
        reaction_combine="concat",
        attention_on="none",
        reactant_tokens="comb",
        reactant_pooling="rn",
        head="mlp",
        encoder="dmpnn",
    )
    ckpt_path = str(tmp_path / "legacy_g16.pt")
    torch.save(
        {
            "epoch": 5,
            "model_config": legacy.config,
            "model_state_dict": legacy.state_dict(),
            "target_scaler": {"mean": 0.0, "std": 1.0},
        },
        ckpt_path,
    )
    net, _ckpt, scalers = load_chemical_fusion_checkpoint(
        ckpt_path, device="cpu", allow_legacy_g16=True
    )
    assert isinstance(net, ChemicalFusionG16Model)
    assert net.fusion is None
    assert scalers["physchem"] is None and scalers["electronic"] is None

    # Loading a legacy checkpoint into a fusion-enabled model MUST fail loudly
    m1_cfg = build_experiment_config("M1", node_in_feats=155, edge_in_feats=9, emb_dim=16)
    with pytest.raises(RuntimeError, match="Legacy G16 checkpoint"):
        load_chemical_fusion_checkpoint(
            ckpt_path, device="cpu", expected_config=m1_cfg.to_dict(), allow_legacy_g16=True
        )
