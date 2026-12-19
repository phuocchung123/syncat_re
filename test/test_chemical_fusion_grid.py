"""Experiment runner, Stage A/B separation, final-test guard, and smoke tests."""

import json
import os
import sys

import pandas as pd
import pytest

SRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
if TEST_DIR not in sys.path:
    sys.path.insert(0, TEST_DIR)

from analyze_chemical_fusion import analyze_grid_directory  # noqa: E402
from run_chemical_fusion_grid import (  # noqa: E402
    apply_preset,
    build_grid_parser,
    resolve_experiment_ids,
    run_grid,
)
from test_role_aware_grid import _write_synthetic_bh_npz_folder  # noqa: E402


def test_stage_enumeration_presets_and_final_test_protection():
    assert resolve_experiment_ids(["stage_a"]) == ["M0", "M1", "M2", "M3"]
    assert resolve_experiment_ids(["stage_b"]) == ["M4", "M5", "M6", "M7"]
    assert resolve_experiment_ids(["all_stages"]) == [
        "M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"
    ]
    assert resolve_experiment_ids(["M0", "M2", "M0"]) == ["M0", "M2"]

    with pytest.raises(ValueError, match="Unknown experiment"):
        resolve_experiment_ids(["M99"])

    # Preset 5 refuses without explicit --final-test
    args_ft = build_grid_parser().parse_args(
        ["--preset", "final_test", "--experiments", "M0"]
    )
    with pytest.raises(ValueError, match="--final-test"):
        apply_preset(args_ft)

    # Preset 3 refuses without explicit approved experiments
    args_val = build_grid_parser().parse_args(["--preset", "validation"])
    with pytest.raises(ValueError, match="explicit"):
        apply_preset(args_val)

    # Stage A pilot stays strictly inside M0-M3
    args_pilot = build_grid_parser().parse_args(["--preset", "pilot"])
    apply_preset(args_pilot)
    assert args_pilot.experiments == ["M0", "M1", "M2", "M3"]
    assert args_pilot.final_test is False


def test_grid_resume_paired_aggregation_failure_reporting_and_analysis(tmp_path):
    data_root = tmp_path / "Data"
    _write_synthetic_bh_npz_folder(str(data_root / "npz" / "bh" / "test3"), include_overlap=True)

    out_dir = tmp_path / "grid_stage_a"
    args = build_grid_parser().parse_args(
        [
            "--experiments", "stage_a",
            "--datasets", "bh_ood",
            "--bh-test-ids", "3",
            "--data-folder", str(data_root),
            "--out", str(out_dir),
            "--folds", "0",
            "--seeds", "42", "43",
            "--hidden", "16",
            "--morgan-hidden", "8",
            "--physchem-hidden", "8",
            "--electronic-hidden", "8",
            "--epochs", "2",
            "--batch-size", "8",
            "--mc-passes", "2",
            "--device", "cpu",
            "--log-every", "1",
            "--checkpoint-every", "1",
            "--audit-coverage",
        ]
    )
    tables = run_grid(args)
    assert len(tables["per_split"]) == 8  # 4 configs x 2 seeds
    assert (tables["per_split"]["status"] == "success").all()

    expected_csvs = (
        "chemical_fusion_per_split.csv",
        "chemical_fusion_summary.csv",
        "chemical_fusion_paired_differences.csv",
        "chemical_fusion_per_additive.csv",
        "chemical_feature_coverage.csv",
        "chemical_fusion_coefficients.csv",
        "chemical_fusion_efficiency.csv",
    )
    for fname in expected_csvs:
        assert os.path.isfile(str(out_dir / fname)), f"Missing {fname}"
    assert os.path.isfile(str(out_dir / "config.json"))
    assert os.path.isfile(str(out_dir / "environment.json"))

    assert len(tables["paired"]) == 4  # M0-M3 paired vs M0
    assert (tables["paired"]["n_paired_seeds"] == 2).all()

    # Refusing to mix outer_test and inner_val outputs in same directory
    args_mix = build_grid_parser().parse_args(
        [
            "--experiments", "M0",
            "--datasets", "bh_ood",
            "--bh-test-ids", "3",
            "--data-folder", str(data_root),
            "--out", str(out_dir),
            "--final-test",
            "--hidden", "16",
            "--epochs", "1",
            "--device", "cpu",
        ]
    )
    with pytest.raises(RuntimeError, match="Refusing to mix"):
        run_grid(args_mix)

    # Resume skips completed runs cleanly
    args.resume = True
    tables_res = run_grid(args)
    assert (tables_res["per_split"]["status"] == "success").all()
    assert len(tables_res["per_split"]) == 8

    # Failed-run reporting when input directory is missing
    fail_out = tmp_path / "grid_fail"
    args_fail = build_grid_parser().parse_args(
        [
            "--experiments", "M0",
            "--datasets", "bh_ood",
            "--bh-test-ids", "9",
            "--data-folder", str(data_root),
            "--out", str(fail_out),
            "--folds", "0",
            "--seeds", "42",
            "--epochs", "1",
            "--device", "cpu",
        ]
    )
    fail_tables = run_grid(args_fail)
    assert len(fail_tables["per_split"]) == 1
    assert fail_tables["per_split"].iloc[0]["status"] == "failed"
    assert fail_tables["per_split"].iloc[0]["error"] != ""

    # Analysis script produces markdown summary and plots
    analysis_out = tmp_path / "analysis"
    artifacts = analyze_grid_directory(str(out_dir), str(analysis_out))
    assert os.path.isfile(artifacts["summary_report"])
    assert os.path.isfile(artifacts["r2_comparison"])
    assert os.path.isfile(artifacts["paired_diff"])


def test_real_data_smoke_targets_when_available(tmp_path):
    """Optional real-data smoke test on BH FullCV01, SM split_1, BH OOD Test 3 & 4."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_root = os.path.join(repo_root, "Data")
    required = [
        os.path.join(data_root, "npz", "bh", "fullcv01_split70", "train.npz"),
        os.path.join(data_root, "processed", "suzuki", "npz", "split_1", "train.npz"),
        os.path.join(data_root, "npz", "bh", "test3", "train.npz"),
        os.path.join(data_root, "npz", "bh", "test4", "train.npz"),
    ]
    if not all(os.path.isfile(p) for p in required):
        pytest.skip("Prepared real-data NPZ files not present in this environment")
    if os.environ.get("RUN_CHEMICAL_FUSION_REAL_SMOKE") != "1":
        pytest.skip("Set RUN_CHEMICAL_FUSION_REAL_SMOKE=1 to run real-data smoke test")

    out_dir = str(tmp_path / "real_smoke")
    args = build_grid_parser().parse_args(
        [
            "--preset", "correctness",
            "--experiments", "M0", "M7",
            "--datasets", "bh", "suzuki", "bh_ood",
            "--bh-cv-ids", "1",
            "--suzuki-split-ids", "1",
            "--bh-test-ids", "3", "4",
            "--data-folder", data_root,
            "--out", out_dir,
            "--device", "auto",
            "--audit-coverage",
        ]
    )
    tables = run_grid(args)
    assert len(tables["per_split"]) == 8
    assert (tables["per_split"]["status"] == "success").all()
    df = pd.read_csv(os.path.join(out_dir, "chemical_fusion_per_split.csv"))
    assert bool(df["smoke"].all())
    # Confirm BH OOD metadata recorded clean overlap removal
    with open(
        os.path.join(out_dir, "runs", "M7", "bh_ood", "test3", "fold0", "seed42", "split_metadata.json"),
        "r",
        encoding="utf-8",
    ) as handle:
        meta = json.load(handle)
    assert meta["zero_shared_additives_verified"] is True
