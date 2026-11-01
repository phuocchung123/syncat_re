"""The shortlisted comparison runs each encoder independently and resumes safely."""

import logging
import os
import sys

import pandas as pd
import pytest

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
        grid, "_resolve_eval_datasets",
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
        "gine": 0.9, "dmpnn": 0.8,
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
    expected = grid._new_row(args, "bh", "split", "cv", grid._select_cells(args.cells)[0])
    saved = dict(expected, status="success")
    path = tmp_path / "results.csv"
    pd.DataFrame([saved]).to_csv(path, index=False)
    [reloaded] = grid._load_existing_results(str(path))
    assert grid._successful_run(reloaded, expected)


@pytest.mark.parametrize("changed", [{"emb_dim": 16}, {"lr": 0.01}, {"smoke": True}])
def test_resume_retrains_when_architecture_optimizer_or_data_size_changes(changed):
    args = grid.build_grid_parser().parse_args([])
    expected = grid._new_row(args, "bh", "split", "cv", grid._select_cells(args.cells)[0])
    saved = dict(expected, status="success", **changed)
    assert not grid._successful_run(saved, expected)
