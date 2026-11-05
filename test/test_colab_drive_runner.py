"""The Drive entry point validates persistent storage before starting GPU work."""

import csv
import json
from pathlib import Path
import sys

import pytest

COLAB_DIR = Path(__file__).resolve().parents[1] / "colab"
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))
import run_g16_drive as runner  # noqa: E402


@pytest.fixture
def prepared_runtime(tmp_path, monkeypatch):
    project = tmp_path / "project"
    for relative in runner.REQUIRED_FILES:
        path = project / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("prepared fixture", encoding="utf-8")
    drive = tmp_path / "drive"
    (drive / "MyDrive").mkdir(parents=True)
    monkeypatch.setattr(runner, "PROJECT_ROOT", project)
    monkeypatch.setattr(runner, "DRIVE_MOUNT", drive)
    monkeypatch.setattr(runner.os.path, "ismount", lambda path: Path(path) == drive)
    monkeypatch.setattr(runner, "gpu_available", lambda: True)
    monkeypatch.setattr(runner, "source_commit", lambda path: "test-commit")
    return project, drive


def write_result(run_dir, status="success", **overrides):
    row = {"dataset": "suzuki", "split": "split_1", "encoder": "dmpnn",
           "cell": "comb-none-rn-mlp", "status": status, "error": "", "test_r2": "0.9"}
    row.update(overrides)
    with (run_dir / "approach1_per_split.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def test_command_selects_one_g16_and_preserves_validation_recipe(tmp_path):
    args = runner.build_parser().parse_args(["--epochs", "17", "--batch-size", "8", "--mc-passes", "3"])
    command = runner.build_command(args, tmp_path / "project", tmp_path / "run")
    expected = {
        "--datasets": "suzuki", "--split_ids": "1", "--cells": "comb-none-rn-mlp",
        "--encoders": "dmpnn", "--epochs": "17", "--batch_size": "8", "--mc_dropout_passes": "3",
        "--emb_dim": "384", "--layer": "2", "--dropout": "0.1", "--attention_layer": "2",
        "--num_heads": "16", "--reaction_combine": "concat", "--lr": "1e-3",
        "--weight_decay": "1e-5", "--seed": "42", "--device": "0", "--num_workers": "0",
        "--target_scaling": "zscore", "--loss": "mse", "--lr_scheduler": "multistep",
        "--lr_gamma": "0.1", "--valid_ratio": "0.1", "--checkpoint_select": "best_val",
        "--patience": "0",
    }
    for key, value in expected.items():
        assert command[command.index(key) + 1] == value
    start = command.index("--lr_milestones")
    assert command[start + 1:start + 3] == ["400", "450"]
    assert "--merge_valid_into_train" not in command
    assert "--shuffle_train" in command and "--clip_predictions" in command
    assert command[0] == sys.executable
    assert command[2] == str(tmp_path / "project/src/run_approach1_grid.py")


def test_unmounted_drive_creates_nothing_and_launches_nothing(prepared_runtime, monkeypatch):
    _, drive = prepared_runtime
    destination = drive / "MyDrive/results"
    monkeypatch.setattr(runner.os.path, "ismount", lambda path: False)
    monkeypatch.setattr(runner, "run_training", lambda *args: pytest.fail("must not launch"))
    monkeypatch.setattr(runner, "source_commit", lambda *args: pytest.fail("must not spawn Git"))
    assert runner.main(["--save-root", str(destination)]) == 1
    assert not destination.exists()


def test_missing_gpu_creates_nothing_and_launches_nothing(prepared_runtime, monkeypatch):
    _, drive = prepared_runtime
    destination = drive / "MyDrive/results"
    monkeypatch.setattr(runner, "gpu_available", lambda: False)
    monkeypatch.setattr(runner, "run_training", lambda *args: pytest.fail("must not launch"))
    assert runner.main(["--save-root", str(destination)]) == 1
    assert not destination.exists()


@pytest.mark.parametrize("traversal", [False, True])
def test_save_root_outside_drive_is_rejected_before_writing(prepared_runtime, tmp_path, monkeypatch, traversal):
    _, drive = prepared_runtime
    destination = drive / "MyDrive/../../outside" if traversal else tmp_path / "outside"
    monkeypatch.setattr(runner, "run_training", lambda *args: pytest.fail("must not launch"))
    monkeypatch.setattr(runner, "source_commit", lambda *args: pytest.fail("must not spawn Git"))
    assert runner.main(["--save-root", str(destination)]) == 1
    assert not (tmp_path / "outside").exists()


def test_dry_run_needs_no_runtime_and_creates_nothing(tmp_path, monkeypatch, capsys):
    destination = tmp_path / "not-created"
    monkeypatch.setattr(runner, "validate_runtime", lambda *args: pytest.fail("must not check runtime"))
    monkeypatch.setattr(runner, "run_training", lambda *args: pytest.fail("must not launch"))
    monkeypatch.setattr(runner, "source_commit", lambda *args: pytest.fail("must not spawn Git"))
    assert runner.main(["--save-root", str(destination), "--dry-run"]) == 0
    assert not destination.exists()
    assert "--encoders dmpnn" in capsys.readouterr().out


def test_shared_drive_run_writes_config_and_success_marker(prepared_runtime, monkeypatch):
    project, drive = prepared_runtime
    destination = drive / "Shareddrives/Team/SynCat_runs"
    calls = []

    def successful_child(command, cwd, run_dir):
        calls.append((command, cwd, run_dir))
        write_result(run_dir)
        return 0

    monkeypatch.setattr(runner, "run_training", successful_child)
    assert runner.main(["--save-root", str(destination), "--epochs", "2", "--mc-passes", "3"]) == 0
    [run_dir] = list(destination.iterdir())
    assert calls[0][1] == project and calls[0][2] == run_dir
    config = json.loads((run_dir / "run_config.json").read_text())
    assert config["source_commit"] == "test-commit"
    assert config["epochs"] == 2 and config["mc_dropout_passes"] == 3
    assert config["output_dir"] == str(run_dir)
    assert config["command"] == calls[0][0]
    assert json.loads((run_dir / "completion.json").read_text())["status"] == "success"


def test_failed_csv_is_failure_even_when_child_exits_zero(prepared_runtime, monkeypatch, capsys):
    _, drive = prepared_runtime
    destination = drive / "MyDrive/results"

    def failed_child(command, cwd, run_dir):
        write_result(run_dir, status="failed", error="CUDA out of memory")
        return 0

    monkeypatch.setattr(runner, "run_training", failed_child)
    assert runner.main(["--save-root", str(destination)]) == 1
    [run_dir] = list(destination.iterdir())
    assert not (run_dir / "completion.json").exists()
    assert "CUDA out of memory" in capsys.readouterr().err


def test_child_failure_code_is_propagated(prepared_runtime, monkeypatch):
    _, drive = prepared_runtime
    monkeypatch.setattr(runner, "run_training", lambda *args: 7)
    assert runner.main(["--save-root", str(drive / "MyDrive/results")]) == 7


def test_wrong_experiment_csv_is_rejected(tmp_path):
    write_result(tmp_path, encoder="gine")
    with pytest.raises(RuntimeError, match="exactly one"):
        runner.validate_result(tmp_path)


def test_missing_csv_is_rejected(tmp_path):
    with pytest.raises(RuntimeError, match="No results CSV"):
        runner.validate_result(tmp_path)


@pytest.mark.parametrize("existing_tqdm", [None, ""])
def test_interruption_terminates_child_and_preserves_environment(tmp_path, monkeypatch, existing_tqdm):
    class Child:
        wait_calls = 0
        terminated = False

        def wait(self, timeout=None):
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise KeyboardInterrupt
            return -15

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

    child = Child()
    if existing_tqdm is None:
        monkeypatch.delenv("TQDM_DISABLE", raising=False)
    else:
        monkeypatch.setenv("TQDM_DISABLE", existing_tqdm)
    monkeypatch.setenv("G16_TEST_EXISTING_FLAG", "preserved")
    captured = {}

    def launch(*args, **kwargs):
        captured.update(kwargs)
        return child

    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    with pytest.raises(KeyboardInterrupt):
        runner.run_training(["python", "training.py"], tmp_path, tmp_path)
    assert child.terminated and child.wait_calls == 2
    assert captured["env"]["G16_TEST_EXISTING_FLAG"] == "preserved"
    assert captured["env"]["TQDM_DISABLE"] == ("1" if existing_tqdm is None else existing_tqdm)
    assert runner.os.environ.get("TQDM_DISABLE") == existing_tqdm
