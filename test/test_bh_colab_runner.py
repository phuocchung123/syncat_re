"""BH G16 comparisons keep the two target scales and ten CV splits independent."""

import csv
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

COLAB_DIR = Path(__file__).resolve().parents[1] / "colab"
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

import run_bh_g16_drive as runner  # noqa: E402
import run_approach1_grid as grid  # noqa: E402


def grid_args(command):
    return grid.build_grid_parser().parse_args(command[3:])


def result_rows(args, mode):
    counts = (64, 32, 32) if args.check else (2491, 277, 1187)
    rows = []
    for number, split in enumerate(runner.split_names(args), start=1):
        for encoder in args.encoders:
            # Deliberately distinct means expose accidental pooling of target modes.
            mae = number + (10 if mode == "normal" else 20) + (1 if encoder == "dmpnn" else 0)
            rows.append({
                "dataset": "bh", "split": split, "split_kind": "cv",
                "encoder": encoder, "cell": runner.CELL, "approach": "unlabeled",
                "reactant_tokens": "comb", "attention_on": "none",
                "reactant_pooling": "rn", "head": "mlp",
                "target_scaling": runner.TARGET_SCALINGS[mode],
                "n_train": counts[0], "n_valid": counts[1], "n_test": counts[2],
                "status": "success", "error": "", "test_mae": mae,
                "test_rmse": mae + 1, "test_r2": 0.8,
            })
    return rows


def write_results(output_dir, rows, checkpoints=True):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "approach1_per_split.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if checkpoints:
        for row in rows:
            path = output_dir / "runs" / row["encoder"] / "bh" / row["split"] / runner.CELL / "model.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"selected model fixture")


@pytest.fixture
def prepared_runtime(tmp_path, monkeypatch):
    project = tmp_path / "project"
    args = runner.build_parser().parse_args([])
    for relative in (*runner.REQUIRED_SOURCE, *runner.required_data(args)):
        path = project / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("source or data fixture", encoding="utf-8")
    drive = tmp_path / "drive"
    (drive / "MyDrive").mkdir(parents=True)
    monkeypatch.setattr(runner, "PROJECT_ROOT", project)
    monkeypatch.setattr(runner, "DRIVE_MOUNT", drive)
    monkeypatch.setattr(runner.os.path, "ismount", lambda path: Path(path) == drive)
    monkeypatch.setattr(runner, "gpu_available", lambda: True)
    monkeypatch.setattr(runner, "source_commit", lambda path: "fixture-commit")
    return project, drive


def test_default_commands_are_exactly_20_dmpnn_g16_trainings_on_bh_cv_only(tmp_path):
    args = runner.build_parser().parse_args([])
    experiments = []
    for mode in args.target_scalings:
        command = runner.build_command(args, tmp_path / "project", tmp_path / mode, mode)
        parsed = grid_args(command)
        datasets = grid._resolve_eval_datasets(parsed)
        cells = grid._select_cells(parsed.cells)
        assert [cell["label"] for cell in cells] == ["comb-none-rn-mlp"]
        assert parsed.encoders == ["dmpnn"]
        assert parsed.test_ids == [] and parsed.suzuki_splits == []
        assert len(datasets) == 10
        assert {item[:3] for item in datasets} == {
            ("bh", "fullcv%02d_split70" % number, "cv") for number in range(1, 11)
        }
        assert parsed.target_scaling == ("none" if mode == "normal" else "zscore")
        assert parsed.loss == "mse" and parsed.save_last_state
        assert parsed.num_workers == 2
        assert not parsed.merge_valid_into_train and parsed.checkpoint_select == "best_val"
        assert parsed.output_dir == str(tmp_path / mode)
        experiments.extend((mode, encoder, item[1]) for item in datasets for encoder in parsed.encoders)
    assert len(experiments) == len(set(experiments)) == 20


def test_launcher_rejects_gine():
    with pytest.raises(SystemExit):
        runner.build_parser().parse_args(["--encoders", "gine"])


def test_check_selects_only_two_dmpnn_tiny_trainings_on_cv01(tmp_path):
    args = runner.build_parser().parse_args(["--check"])
    assert runner.split_names(args) == ["fullcv01_split70"]
    for mode in args.target_scalings:
        parsed = grid_args(runner.build_command(args, tmp_path, tmp_path / mode, mode))
        assert parsed.smoke and parsed.smoke_profile == "light"
        assert parsed.epochs == 1 and parsed.mc_dropout_passes == 3
        assert len(grid._resolve_eval_datasets(parsed)) == 1
        assert parsed.test_ids == [] and parsed.suzuki_splits == []
        assert parsed.encoders == ["dmpnn"]
    assert len(args.target_scalings) * len(args.encoders) * len(runner.split_names(args)) == 2


@pytest.mark.parametrize("check", [False, True])
def test_dry_run_creates_nothing_and_requires_no_runtime(tmp_path, monkeypatch, capsys, check):
    destination = tmp_path / "never-created"
    for name in ("validate_runtime", "prepare_comparison", "run_training"):
        monkeypatch.setattr(runner, name, lambda *args: pytest.fail("dry run must not call runtime"))
    argv = ["--save-root", str(destination), "--dry-run"] + (["--check"] if check else [])
    assert runner.main(argv) == 0
    assert not destination.exists()
    output = capsys.readouterr().out
    assert ("2 trainings" if check else "20 trainings") in output
    assert "--target_scaling none" in output and "--target_scaling zscore" in output
    assert ("comparison_check" if check else "comparison") in output


@pytest.mark.parametrize("change", ["epochs", "workers", "modes", "source", "data"])
def test_resume_manifest_rejects_changed_settings_source_or_data(prepared_runtime, change):
    project, drive = prepared_runtime
    args = runner.build_parser().parse_args([])
    output = drive / "MyDrive/comparison"
    runner.prepare_comparison(args, output)
    manifest = output / "run_config.json"
    original = manifest.read_bytes()
    runner.prepare_comparison(args, output)
    assert manifest.read_bytes() == original
    if change == "epochs":
        args.epochs += 1
    elif change == "workers":
        args.num_workers += 1
    elif change == "modes":
        args.target_scalings = ["normal"]
    else:
        relative = runner.REQUIRED_SOURCE[0] if change == "source" else runner.required_data(args)[0]
        (project / relative).write_bytes(b"changed fixture")
    with pytest.raises(ValueError, match="new --run-name"):
        runner.prepare_comparison(args, output)
    assert manifest.read_bytes() == original


@pytest.mark.parametrize("damage", [
    "dataset", "cell", "encoder", "scaling", "duplicate", "missing", "failed", "counts", "checkpoint",
])
def test_result_validation_rejects_incomplete_or_wrong_experiments(tmp_path, damage):
    args = runner.build_parser().parse_args([])
    rows = result_rows(args, "normal")
    if damage == "dataset":
        rows[0]["dataset"] = "suzuki"
    elif damage == "cell":
        rows[0]["cell"] = "comb-reactants-rn-mlp"
    elif damage == "encoder":
        rows[0]["encoder"] = "gine"
    elif damage == "scaling":
        rows[0]["target_scaling"] = "zscore"
    elif damage == "duplicate":
        rows[-1] = dict(rows[0])
    elif damage == "missing":
        rows.pop()
    elif damage == "failed":
        rows[0].update(status="failed", error="CUDA out of memory")
    elif damage == "counts":
        rows[0]["n_train"] = 3955
    write_results(tmp_path, rows, checkpoints=damage != "checkpoint")
    with pytest.raises(RuntimeError):
        runner.validate_results(tmp_path, args, "normal")


def test_check_validation_accepts_the_actual_grid_smoke_counts(tmp_path):
    args = runner.build_parser().parse_args(["--check"])
    write_results(tmp_path, result_rows(args, "zscore"))
    rows = runner.validate_results(tmp_path, args, "zscore")
    assert len(rows) == 1
    assert {row["target_mode"] for row in rows} == {"zscore"}
    assert {tuple(row[key] for key in ("n_train", "n_valid", "n_test")) for row in rows} == {
        ("64", "32", "32")
    }


def test_full_comparison_summarizes_each_mode_and_encoder_and_reuses_paths(prepared_runtime, monkeypatch):
    project, drive = prepared_runtime
    root = drive / "MyDrive/results"
    args = runner.build_parser().parse_args([])
    calls = []

    def successful_child(command, cwd, output_dir):
        assert cwd == project
        mode = output_dir.name
        calls.append((mode, output_dir))
        write_results(output_dir, result_rows(args, mode))
        return 0

    monkeypatch.setattr(runner, "run_training", successful_child)
    argv = ["--save-root", str(root)]
    assert runner.main(argv) == 0
    output = root / "comparison"
    per_split = pd.read_csv(output / "bh_g16_per_split.csv")
    summary = pd.read_csv(output / "bh_g16_summary.csv")
    assert len(per_split) == 20
    assert len(summary) == 2
    assert summary["n_successful"].tolist() == [10, 10]
    assert summary.set_index(["target_mode", "encoder"])["test_mae_mean"].to_dict() == {
        ("normal", "dmpnn"): 16.5,
        ("zscore", "dmpnn"): 26.5,
    }
    assert set(summary["target_scaling"]) == {"none", "zscore"}
    assert len({path for _, path in calls}) == 2
    completion = json.loads((output / "completion.json").read_text())
    assert completion["status"] == "success" and completion["n_successful"] == 20

    # Reusing identical settings delegates to the same per-mode grids, whose own
    # resume logic skips successful cells; aggregation must still contain 20 rows.
    previous_calls = list(calls)
    assert runner.main(argv) == 0
    assert calls[2:] == previous_calls
    assert len(pd.read_csv(output / "bh_g16_per_split.csv")) == 20
    calls.clear()
    assert runner.main(argv + ["--epochs", "2"]) == 1
    assert calls == []
    assert json.loads((output / "completion.json").read_text())["status"] == "success"


def test_child_exit_zero_does_not_hide_a_failed_training(prepared_runtime, monkeypatch):
    _, drive = prepared_runtime
    root = drive / "MyDrive/results"
    args = runner.build_parser().parse_args([])
    calls = []

    def failed_child(command, cwd, output_dir):
        calls.append(output_dir.name)
        rows = result_rows(args, output_dir.name)
        rows[0].update(status="failed", error="CUDA out of memory")
        write_results(output_dir, rows)
        return 0

    monkeypatch.setattr(runner, "run_training", failed_child)
    assert runner.main(["--save-root", str(root)]) == 1
    assert calls == ["normal"]
    assert not (root / "comparison/completion.json").exists()


@pytest.mark.parametrize("missing", ["drive", "gpu", "data"])
def test_missing_prerequisite_creates_no_results_or_child(prepared_runtime, monkeypatch, missing):
    project, drive = prepared_runtime
    root = drive / "MyDrive/results"
    if missing == "drive":
        monkeypatch.setattr(runner.os.path, "ismount", lambda path: False)
    elif missing == "gpu":
        monkeypatch.setattr(runner, "gpu_available", lambda: False)
    else:
        (project / runner.required_data(runner.build_parser().parse_args([]))[0]).unlink()
    monkeypatch.setattr(runner, "run_training", lambda *args: pytest.fail("must not launch"))
    assert runner.main(["--save-root", str(root)]) == 1
    assert not root.exists()
