"""Result merging keeps encoder experiments separate and supports old CSVs."""

import os
import sys

import pandas as pd
import pytest

SRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from merge_grid_results import merge  # noqa: E402


def _write_result(path, encoder=None):
    row = {
        "dataset": "suzuki",
        "split": "split_0",
        "cell": "comb-reactants-mean-mlp",
        "status": "success",
    }
    if encoder is not None:
        row["encoder"] = encoder
    pd.DataFrame([row]).to_csv(path, index=False)
    return str(path)


def test_same_configuration_with_different_encoders_can_be_merged(tmp_path):
    inputs = [
        _write_result(tmp_path / "gine.csv", "gine"),
        _write_result(tmp_path / "dmpnn.csv", "dmpnn"),
    ]

    result = merge(inputs)

    assert result["encoder"].tolist() == ["gine", "dmpnn"]
    assert len(result) == 2


def test_legacy_results_are_gine_and_can_merge_with_dmpnn(tmp_path):
    inputs = [
        _write_result(tmp_path / "legacy.csv"),
        _write_result(tmp_path / "dmpnn.csv", "dmpnn"),
    ]

    result = merge(inputs)

    assert result["encoder"].tolist() == ["gine", "dmpnn"]


def test_legacy_and_explicit_gine_results_are_duplicate_runs(tmp_path):
    inputs = [
        _write_result(tmp_path / "legacy.csv"),
        _write_result(tmp_path / "gine.csv", "gine"),
    ]

    with pytest.raises(ValueError, match="duplicated"):
        merge(inputs)


def test_duplicate_dmpnn_results_are_rejected(tmp_path):
    inputs = [
        _write_result(tmp_path / "first.csv", "dmpnn"),
        _write_result(tmp_path / "second.csv", "dmpnn"),
    ]

    with pytest.raises(ValueError, match="duplicated"):
        merge(inputs)


def test_missing_required_column_is_reported(tmp_path):
    path = tmp_path / "incomplete.csv"
    pd.DataFrame([{"dataset": "bh", "cell": "G10"}]).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing columns.*split"):
        merge([str(path)])
