"""Internal holdout isolation and best-epoch selection for yield regression."""

import argparse
import logging
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
TEST_DIR = os.path.dirname(__file__)
if TEST_DIR not in sys.path:
    sys.path.insert(0, TEST_DIR)

import finetune as finetune_module  # noqa: E402
import training as training_module  # noqa: E402
from main_finetune import build_parser  # noqa: E402
from model import model  # noqa: E402
from prepare_data import split_reaction_data  # noqa: E402
from recipe import target_scaler  # noqa: E402
from test_regression_smoke import (  # noqa: E402
    EDGE_DIM,
    NODE_DIM,
    _build_synthetic_dataset,
)
from utils import collate_reaction_graphs  # noqa: E402


def test_internal_validation_is_ten_percent_of_original_training_pool():
    table = pd.DataFrame({"rxn": ["row_%d" % i for i in range(100)]})
    train, valid, test = split_reaction_data(
        table, test_ratio=0.3, valid_ratio=0.1, seed=42, strategy="ordered"
    )

    assert (len(train), len(valid), len(test)) == (63, 7, 30)
    assert set(train.index).isdisjoint(valid.index)
    assert set(train.index).union(valid.index) == set(range(70))
    assert test.index.tolist() == list(range(70, 100))


def test_training_dataset_and_scaler_exclude_internal_validation(monkeypatch):
    train = _build_synthetic_dataset(np.arange(63.0))
    valid = _build_synthetic_dataset(np.full(7, 1000.0))
    paths_read = []

    def load_dataset(path):
        paths_read.append(path)
        return {"prepared/train.npz": train, "prepared/valid.npz": valid}[path]

    monkeypatch.setattr(finetune_module, "GraphDataset", load_dataset)
    args = argparse.Namespace(merge_valid_into_train=False, target_scaling="zscore")
    fitting_set = finetune_module._training_dataset(args, "prepared/")

    assert fitting_set is train
    assert paths_read == ["prepared/train.npz"]
    assert target_scaler(args, fitting_set) == pytest.approx(
        (float(np.mean(train.y)), float(np.std(train.y)))
    )


@pytest.mark.parametrize("encoder", ["gine", "dmpnn"])
def test_encoder_cli_builds_matching_model_and_loads_legacy_gine(encoder):
    args = build_parser().parse_args(
        ["--encoder", encoder, "--layer", "1", "--emb_dim", "8"]
    )
    net = finetune_module._build_model(args, NODE_DIM, EDGE_DIM)
    assert net.config["encoder"] == encoder
    assert args.checkpoint_select == "best_val"
    assert args.merge_valid_into_train is False
    assert args.valid_ratio == 0.1

    legacy_config = dict(net.config)
    legacy_config.pop("encoder")
    checkpoint = {
        "model_config": legacy_config,
        "model_state_dict": net.state_dict(),
    }
    if encoder == "gine":
        finetune_module._load_checkpoint_safely(net, checkpoint, logging.getLogger())
    else:
        with pytest.raises(RuntimeError, match="different architecture"):
            finetune_module._load_checkpoint_safely(net, checkpoint, logging.getLogger())


@pytest.mark.parametrize("encoder", ["gine", "dmpnn"])
def test_best_internal_validation_epoch_survives_worse_last_epoch(
    tmp_path, monkeypatch, encoder
):
    train_set = _build_synthetic_dataset(np.array([10.0, 20.0, 30.0, 40.0]))
    valid_set = _build_synthetic_dataset(np.array([100.0, 200.0]))
    test_set = _build_synthetic_dataset(np.array([300.0, 400.0]))

    def loader(dataset):
        return DataLoader(dataset, batch_size=2, collate_fn=collate_reaction_graphs)

    train_loader, valid_loader, test_loader = map(
        loader, (train_set, valid_set, test_set)
    )
    args = argparse.Namespace(
        monitor_folder=str(tmp_path / "monitor") + os.sep,
        image_folder=str(tmp_path / "images") + os.sep,
        target_scaling="zscore",
        checkpoint_select="best_val",
        merge_valid_into_train=False,
        loss="mse",
        lr_scheduler="none",
        patience=0,
    )
    os.makedirs(args.monitor_folder)
    os.makedirs(args.image_folder)
    net = model(NODE_DIM, EDGE_DIM, 1, 8, 0.0, encoder=encoder)
    epoch = -1
    metrics = {"mae": 1.0, "rmse": 1.0, "r2": 0.0, "pearson": 0.0}

    def fit_epoch(net, *unused_args, **unused_kwargs):
        nonlocal epoch
        epoch += 1
        # Distinct parameters per epoch make the selected weights observable.
        with torch.no_grad():
            net.regressor.bias.fill_(epoch + 1)
        return [10.0, 20.0], [11.0, 21.0], [1.0]

    def evaluate(args, net, data_loader, *unused_args):
        if data_loader is valid_loader:
            # Epoch 1 is best; epoch 2 is worse.
            return metrics, [3.0, 1.0, 2.0][epoch]
        assert data_loader is test_loader
        # The test set prefers the last epoch, but cannot choose the checkpoint.
        return metrics, [10.0, 5.0, 0.1][epoch]

    monkeypatch.setattr(training_module, "_train_epoch", fit_epoch)
    monkeypatch.setattr(training_module, "validation", evaluate)
    monkeypatch.setattr(training_module, "plot_training_history", lambda *args: None)
    checkpoint_path = str(tmp_path / "model.pt")
    try:
        history = training_module.train(
            args,
            net,
            train_loader,
            valid_loader,
            checkpoint_path,
            torch.device("cpu"),
            epochs=3,
            learning_rate=1e-3,
            weight_decay=0.0,
            test_loader=test_loader,
        )
    finally:
        logging.shutdown()

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["epoch"] == 1
    assert checkpoint["val_loss"] == 1.0
    assert checkpoint["model_state_dict"]["regressor.bias"].item() == 2.0
    assert net.regressor.bias.item() == 3.0
    assert history["val"]["loss"] == [3.0, 1.0, 2.0]
    assert checkpoint["target_scaler"] == pytest.approx(
        {"mean": 25.0, "std": float(np.std(train_set.y))}
    )
