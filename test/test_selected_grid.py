"""The shortlisted comparison runs each encoder independently and resumes safely."""

import json
import logging
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "src"))

import run_approach1_grid as grid  # noqa: E402


@pytest.fixture(autouse=True)
def close_logs():
    yield
    logging.shutdown()


def test_defaults_are_exactly_the_three_requested_cells_and_both_encoders():
    args = grid.build_grid_parser().parse_args([])
    cells = grid._select_cells(args.cells)
    assert [c["label"] for c in cells] == [
        "comb-reactants-mean-mlp",
        "ind-none-rn-mlp",
        "comb-none-rn-mlp",
    ]
    assert args.encoders == ["gine", "dmpnn"]
    assert not args.merge_valid_into_train
    assert args.checkpoint_select == "best_val"
    assert args.valid_ratio == 0.1
    # A quick check still exercises G16, which is outside the old light preset.
    assert grid._light_smoke_cells(cells) == cells


def test_grid_runs_all_six_models_and_resumes_each_independently(tmp_path, monkeypatch):
    argv = ["run_approach1_grid.py", "--output_dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        grid,
        "_resolve_eval_datasets",
        lambda *args: [("bh", "fullcv01_split70", "cv", "unused", "rxn", "Output")],
    )
    calls = []

    def fake_run(args, dataset, split, kind, cell, npz_dir, run_dir, device, logger):
        calls.append((args.encoder, cell["label"], run_dir))
        row = grid._new_row(args, dataset, split, kind, cell)
        row.update(status="success", test_r2=0.9 if args.encoder == "gine" else 0.8)
        return row

    monkeypatch.setattr(grid, "run_cell", fake_run)
    grid.main()
    assert len(calls) == 6
    assert len({path for _, _, path in calls}) == 6
    results_path = tmp_path / "approach1_per_split.csv"
    results = pd.read_csv(results_path)
    summary = pd.read_csv(tmp_path / "approach1_summary.csv")
    assert len(summary) == 6
    assert summary.groupby("encoder")["test_r2_mean"].first().to_dict() == {
        "gine": 0.9,
        "dmpnn": 0.8,
    }

    calls.clear()
    grid.main()
    assert calls == []

    # A previous last-epoch result must be retrained under the new protocol.
    results.loc[0, "checkpoint_select"] = "last"
    results.loc[0, "merge_valid_into_train"] = True
    results.to_csv(results_path, index=False)
    grid.main()
    assert len(calls) == 1
    assert calls[0][:2] == (results.loc[0, "encoder"], results.loc[0, "cell"])
    assert len(pd.read_csv(results_path)) == 6


def test_resume_preserves_single_milestone_as_text(tmp_path):
    args = grid.build_grid_parser().parse_args(["--lr_milestones", "1"])
    expected = grid._new_row(
        args, "bh", "split", "cv", grid._select_cells(args.cells)[0]
    )
    saved = dict(expected, status="success")
    path = tmp_path / "results.csv"
    pd.DataFrame([saved]).to_csv(path, index=False)
    [reloaded] = grid._load_existing_results(str(path))
    assert grid._successful_run(reloaded, expected)


@pytest.mark.parametrize("changed", [{"emb_dim": 16}, {"lr": 0.01}, {"smoke": True}])
def test_resume_retrains_when_architecture_optimizer_or_data_size_changes(changed):
    args = grid.build_grid_parser().parse_args([])
    expected = grid._new_row(
        args, "bh", "split", "cv", grid._select_cells(args.cells)[0]
    )
    saved = dict(expected, status="success", **changed)
    assert not grid._successful_run(saved, expected)


@pytest.mark.parametrize(
    "selection",
    [
        ["--bh_splits", "fullcv01_split70"],
        ["--test_ids"],
    ],
)
def test_cv_only_smoke_needs_no_bh_test_or_suzuki_files(
    tmp_path, monkeypatch, selection
):
    args = grid.build_grid_parser().parse_args(
        [
            "--Data_folder",
            str(tmp_path / "Data"),
            "--datasets",
            "bh",
            "--cells",
            "comb-none-rn-mlp",
            "--smoke",
            "--smoke_profile",
            "light",
            "--epochs",
            "1",
            *selection,
        ]
    )
    source = tmp_path / "Data" / "npz" / "bh" / "fullcv01_split70"
    source.mkdir(parents=True)
    for part in ("train", "valid", "test"):
        (source / (part + ".npz")).write_bytes(b"cv-only fixture")
    accessed = []

    def slice_existing(src, dst, count):
        # Reading any unrequested BH Test or Suzuki path fails this test.
        accessed.append(Path(src))
        Path(dst).write_bytes(Path(src).read_bytes())

    monkeypatch.setattr(grid, "_slice_npz", slice_existing)
    temporary_directory = grid.tempfile.TemporaryDirectory
    monkeypatch.setattr(
        grid.tempfile, "TemporaryDirectory", lambda: temporary_directory(dir=tmp_path)
    )
    temp, splits, cells = grid._configure_smoke(
        args, grid._select_cells(args.cells), logging.getLogger(__name__)
    )
    try:
        assert set(splits) == {"bh"}
        assert len(accessed) == 3 and all(path.parent == source for path in accessed)
        assert [
            (item[0], item[1], item[2])
            for item in grid._resolve_eval_datasets(args, splits)
        ] == [("bh", "fullcv01_split70", "cv")]
        assert [cell["label"] for cell in cells] == ["comb-none-rn-mlp"]
        assert args.epochs == 1
    finally:
        temp.cleanup()


def _resumable_cell(tmp_path):
    args = grid.build_grid_parser().parse_args(
        [
            "--save_last_state",
            "--target_scaling",
            "zscore",
            "--output_dir",
            str(tmp_path),
        ]
    )
    cell = grid._select_cells(["comb-none-rn-mlp"])[0]
    expected = grid._new_row(args, "bh", "fullcv01_split70", "cv", cell)
    run_dir = tmp_path / "run"
    grid._prepare_cell_artifacts(args, expected, str(run_dir))
    return args, cell, expected, run_dir


@pytest.mark.parametrize("progress", ["already_completed", "no_new_best"])
def test_cell_resume_preserves_selected_best_when_training_does_not_replace_it(
    tmp_path, monkeypatch, progress
):
    args, cell, expected, run_dir = _resumable_cell(tmp_path)
    checkpoint = run_dir / "model.pt"
    latest = run_dir / "model_last.pt"
    best_net = torch.nn.Linear(1, 1)
    torch.save(
        {
            "model_config": {},
            "model_state_dict": best_net.state_dict(),
            "target_scaler": {"mean": 35.0, "std": 29.0},
        },
        checkpoint,
    )
    best_bytes = checkpoint.read_bytes()
    latest.write_bytes(b"latest completed epoch")
    metrics = {"mae": 2.0, "rmse": 3.0, "r2": 0.5}

    def finish_without_replacing_best(run_opts, save_embedding):
        assert checkpoint.read_bytes() == best_bytes
        assert latest.read_bytes() == b"latest completed epoch"
        if progress == "no_new_best":
            latest.write_bytes(b"later epoch without validation improvement")
        return {
            "best_epoch": 1,
            "val_loss": 0.5,
            "n_valid": 1,
            "n_test": 1,
            "test_metrics": metrics,
            "train_runtime_sec": 0.1,
        }

    class TinyDataset:
        rmol_node_attr = [np.zeros((1, 1))]
        rmol_edge_attr = [np.zeros((1, 1))]

        def __len__(self):
            return 2

    monkeypatch.setattr(grid, "finetune", finish_without_replacing_best)
    monkeypatch.setattr(grid, "GraphDataset", lambda path: TinyDataset())
    monkeypatch.setattr(
        grid, "model", SimpleNamespace(from_config=lambda config: torch.nn.Linear(1, 1))
    )
    monkeypatch.setattr(grid, "validation", lambda *a, **k: metrics)
    monkeypatch.setattr(
        grid, "setup_logging", lambda **kwargs: logging.getLogger(__name__)
    )
    row = grid.run_cell(
        args,
        "bh",
        "fullcv01_split70",
        "cv",
        cell,
        str(tmp_path / "data"),
        str(run_dir),
        torch.device("cpu"),
        logging.getLogger(__name__),
    )
    assert row["status"] == "success", row["error"]
    assert checkpoint.read_bytes() == best_bytes
    assert json.loads((run_dir / "run_config.json").read_text()) == expected


@pytest.mark.parametrize(
    "reason", ["different_scaling", "explicit_rerun", "no_resume", "missing_best"]
)
def test_fresh_cell_clears_both_best_and_latest_state(tmp_path, reason):
    args, cell, expected, run_dir = _resumable_cell(tmp_path)
    checkpoint = run_dir / "model.pt"
    latest = run_dir / "model_last.pt"
    checkpoint.write_bytes(b"old selected checkpoint")
    latest.write_bytes(b"old latest state")
    if reason == "different_scaling":
        args.target_scaling = "none"
    elif reason == "explicit_rerun":
        args.rerun_successful = True
    elif reason == "no_resume":
        args.save_last_state = False
    else:
        checkpoint.unlink()
    expected = grid._new_row(args, "bh", "fullcv01_split70", "cv", cell)
    grid._prepare_cell_artifacts(args, expected, str(run_dir))
    assert not checkpoint.exists() and not latest.exists()
    assert json.loads((run_dir / "run_config.json").read_text()) == expected


def test_cell_records_artifact_setup_failure(tmp_path, monkeypatch):
    args = grid.build_grid_parser().parse_args(["--output_dir", str(tmp_path)])
    cell = grid._select_cells(["comb-none-rn-mlp"])[0]

    def denied(*args):
        raise PermissionError("cannot update the run configuration")

    monkeypatch.setattr(grid, "_prepare_cell_artifacts", denied)
    row = grid.run_cell(
        args,
        "bh",
        "fullcv01_split70",
        "cv",
        cell,
        str(tmp_path / "data"),
        str(tmp_path / "run"),
        torch.device("cpu"),
        logging.getLogger(__name__),
    )
    assert row["status"] == "failed"
    assert row["error"] == "PermissionError: cannot update the run configuration"
