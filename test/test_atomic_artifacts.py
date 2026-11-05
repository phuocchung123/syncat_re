"""Previously saved training artifacts survive interrupted replacement writes."""

import json
from pathlib import Path
import sys

import pytest
import torch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import artifact_io  # noqa: E402
import training  # noqa: E402
import visualization  # noqa: E402


def make_net():
    net = torch.nn.Linear(2, 1)
    net.config = {"encoder": "dmpnn", "emb_dim": 2}
    return net


def save_checkpoint(path, net):
    training._save_checkpoint(path, net, 7, 0.125, None, "none", 0.5, 0.25)


@pytest.mark.parametrize("existing", [False, True])
def test_checkpoint_replacement_is_readable_and_preserves_schema(tmp_path, existing):
    path = tmp_path / "nested" / "model.pt"
    if existing:
        path.parent.mkdir()
        torch.save({"previous": True}, path)
    net = make_net()

    save_checkpoint(path, net)

    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert set(saved) == {
        "epoch", "model_state_dict", "model_config", "val_loss",
        "scheduler_state_dict", "scheduler_type", "target_scaler",
    }
    assert saved["epoch"] == 7
    assert saved["val_loss"] == 0.125
    assert saved["model_config"] == net.config
    assert saved["scheduler_state_dict"] is None
    assert saved["scheduler_type"] == "none"
    assert saved["target_scaler"] == {"mean": 0.5, "std": 0.25}
    for name, value in net.state_dict().items():
        assert torch.equal(saved["model_state_dict"][name], value)
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
def test_partial_checkpoint_write_preserves_previous_file(tmp_path, monkeypatch, failure):
    path = tmp_path / "model.pt"
    torch.save({"previous": torch.tensor([3.0])}, path)
    previous_bytes = path.read_bytes()

    def interrupted_save(contents, temporary_path):
        Path(temporary_path).write_bytes(b"incomplete checkpoint")
        raise failure("simulated interrupted write")

    monkeypatch.setattr(training.torch, "save", interrupted_save)
    with pytest.raises(failure):
        save_checkpoint(path, make_net())

    assert path.read_bytes() == previous_bytes
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert torch.equal(saved["previous"], torch.tensor([3.0]))
    assert list(tmp_path.iterdir()) == [path]


def test_history_replacement_is_readable_json(tmp_path):
    path = tmp_path / "monitor" / "history.json"
    visualization.save_history({"epoch": [0]}, path)
    history = {"epoch": [0, 1], "val": {"loss": [0.5, 0.25], "r2": [None, 0.8]}}

    visualization.save_history(history, path)

    assert json.loads(path.read_text(encoding="utf-8")) == history
    assert list(path.parent.iterdir()) == [path]


def test_partial_history_write_preserves_previous_json(tmp_path, monkeypatch):
    path = tmp_path / "history.json"
    previous = {"epoch": [0], "val": {"loss": [0.5]}}
    visualization.save_history(previous, path)
    previous_bytes = path.read_bytes()

    def interrupted_dump(contents, stream, **kwargs):
        stream.write('{"epoch": [0,')
        raise OSError("simulated interrupted JSON write")

    monkeypatch.setattr(visualization.json, "dump", interrupted_dump)
    with pytest.raises(OSError, match="interrupted JSON"):
        visualization.save_history({"epoch": [0, 1]}, path)

    assert path.read_bytes() == previous_bytes
    assert json.loads(path.read_text(encoding="utf-8")) == previous
    assert list(tmp_path.iterdir()) == [path]


def test_failed_replace_preserves_destination_and_cleans_temporary_file(tmp_path, monkeypatch):
    path = tmp_path / "artifact.txt"
    path.write_text("previous", encoding="utf-8")

    def failed_replace(source, destination):
        assert Path(source).parent == path.parent
        assert Path(source).read_text(encoding="utf-8") == "replacement"
        raise OSError("simulated rename failure")

    monkeypatch.setattr(artifact_io.os, "replace", failed_replace)
    with pytest.raises(OSError, match="rename failure"):
        with artifact_io.atomic_output_path(path) as temporary:
            Path(temporary).write_text("replacement", encoding="utf-8")

    assert path.read_text(encoding="utf-8") == "previous"
    assert list(tmp_path.iterdir()) == [path]
