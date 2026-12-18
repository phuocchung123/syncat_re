"""Unit tests for Role-Aware single runner, grid orchestrator, resume, and analysis."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

SRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from analyze_role_aware import analyze_grid_directory  # noqa: E402
from reaction_data import get_graph_data  # noqa: E402
from run_role_aware import build_parser, run_experiment  # noqa: E402
from run_role_aware_grid import (  # noqa: E402
    build_experiment_catalog,
    build_grid_parser,
    resolve_experiment_ids,
    run_grid,
)


SYNTHETIC_BH_ADDITIVES = [
    "CCOC(=O)c1cc(C)no1",
    "CCOC(=O)c1cc(C)on1",
    "c1ccc(-c2ccno2)cc1",
    "c1ccc(-c2cnoc2)cc1",
    "Cc1ccno1",
    "Cc1ccon1",
]
SYNTHETIC_BH_HALIDES = [
    "Brc1cccnc1",
    "Clc1cccnc1",
    "Ic1cccnc1",
]
SYNTHETIC_BH_FIXED = (
    "Cc1ccc(N)cc1."
    "O=S(=O)(O[Pd]1c2ccccc2-c2ccccc2N-1)C(F)(F)F."
    "CC(C)c1cc(C(C)C)c(-c2ccccc2P(C(C)(C)C)C(C)(C)C)c(C(C)C)c1."
    "CN(C)C(=NC(C)(C)C)N(C)C"
)
SYNTHETIC_BH_PROD = "Cc1ccc(Nc2cccnc2)cc1"


def _write_synthetic_bh_npz_folder(folder: str, include_overlap: bool = False) -> None:
    os.makedirs(folder, exist_ok=True)
    # 6 distinct additives x 3 halides = 18 train reactions
    train_rsmis, train_y = [], []
    for a_idx, add in enumerate(SYNTHETIC_BH_ADDITIVES):
        for h_idx, hal in enumerate(SYNTHETIC_BH_HALIDES):
            train_rsmis.append(f"{hal}.{SYNTHETIC_BH_FIXED}.{add}>>{SYNTHETIC_BH_PROD}")
            train_y.append(float(10 + 10 * a_idx + 3 * h_idx))

    test_add = "Fc1cccc(F)c1-c1ccno1"
    test_rsmis = [
        f"{hal}.{SYNTHETIC_BH_FIXED}.{test_add}>>{SYNTHETIC_BH_PROD}"
        for hal in SYNTHETIC_BH_HALIDES
    ] * 2
    test_y = [20.0, 50.0, 80.0, 25.0, 55.0, 85.0]

    if include_overlap:
        train_rsmis.append(test_rsmis[0])
        train_y.append(99.0)

    get_graph_data(
        train_rsmis, 6, 1, filename=os.path.join(folder, "train.npz"), y_list=train_y, verbose=False
    )
    get_graph_data(
        test_rsmis, 6, 1, filename=os.path.join(folder, "test.npz"), y_list=test_y, verbose=False
    )


def test_single_runner_artifacts_reproducibility_and_resume_compatibility(tmp_path):
    npz_dir = str(tmp_path / "bh_test3")
    _write_synthetic_bh_npz_folder(npz_dir, include_overlap=True)

    run1_dir = str(tmp_path / "run1")
    args = build_parser().parse_args(
        [
            "--dataset", "bh_ood",
            "--input", npz_dir,
            "--out", run1_dir,
            "--experiment-id", "E7_shared",
            "--split-name", "test3",
            "--hidden", "16",
            "--role-dim", "8",
            "--role-embedding", "film",
            "--interaction", "bilinear",
            "--bilinear-mode", "shared",
            "--interaction-rank", "8",
            "--role-pair-gating",
            "--epochs", "2",
            "--batch-size", "8",
            "--mc-passes", "2",
            "--device", "cpu",
            "--fold", "0",
            "--seed", "42",
            "--save-diagnostics",
        ]
    )
    summary1 = run_experiment(args)
    assert summary1["status"] == "success"

    # Every required Section 17 artifact must exist
    for fname in (
        "config.json",
        "split_metadata.json",
        "role_statistics.json",
        "model.pt",
        "loss.csv",
        "predictions.csv",
        "interaction_statistics.csv",
        "summary.json",
        "console.log",
    ):
        assert os.path.isfile(os.path.join(run1_dir, fname)), f"Missing {fname}"

    preds1 = pd.read_csv(os.path.join(run1_dir, "predictions.csv"))
    for col in (
        "reaction_id",
        "reaction_smiles",
        "true_yield",
        "predicted_yield",
        "predicted_yield_det",
        "absolute_error",
        "dataset",
        "split",
        "fold",
        "seed",
        "experiment_id",
        "role_assignment_status",
        "number_of_valid_pairs",
    ):
        assert col in preds1.columns

    # Exact fixed-seed reproducibility on deterministic predictions
    run2_dir = str(tmp_path / "run2")
    args2 = build_parser().parse_args(
        [
            "--dataset", "bh_ood",
            "--input", npz_dir,
            "--out", run2_dir,
            "--experiment-id", "E7_shared",
            "--split-name", "test3",
            "--hidden", "16",
            "--role-dim", "8",
            "--role-embedding", "film",
            "--interaction", "bilinear",
            "--bilinear-mode", "shared",
            "--interaction-rank", "8",
            "--role-pair-gating",
            "--epochs", "2",
            "--batch-size", "8",
            "--mc-passes", "2",
            "--device", "cpu",
            "--fold", "0",
            "--seed", "42",
            "--save-diagnostics",
        ]
    )
    run_experiment(args2)
    preds2 = pd.read_csv(os.path.join(run2_dir, "predictions.csv"))
    np.testing.assert_allclose(
        preds1["predicted_yield_det"].to_numpy(),
        preds2["predicted_yield_det"].to_numpy(),
        atol=1e-5,
    )

    # Resume skips matching completed run, and rejects mismatched config loudly
    args.resume = True
    summary_resumed = run_experiment(args)
    assert summary_resumed["config_fingerprint"] == summary1["config_fingerprint"]

    args.interaction_rank = 16
    with pytest.raises(RuntimeError, match="Resume mismatch"):
        run_experiment(args)


def test_grid_runner_aggregation_and_analysis_figures(tmp_path):
    data_root = tmp_path / "Data"
    bh_test3 = data_root / "npz" / "bh" / "test3"
    _write_synthetic_bh_npz_folder(str(bh_test3), include_overlap=True)

    catalog = build_experiment_catalog()
    assert resolve_experiment_ids(["stage_a"], catalog) == ["E0", "E1", "E2", "E3", "E4"]

    grid_out = tmp_path / "grid_out"
    grid_args = build_grid_parser().parse_args(
        [
            "--experiments", "E0", "E4", "E7_shared",
            "--datasets", "bh_ood",
            "--bh-test-ids", "3",
            "--data-folder", str(data_root),
            "--out", str(grid_out),
            "--folds", "0",
            "--seeds", "42", "43",
            "--hidden", "16",
            "--role-dim", "8",
            "--selected-rank", "8",
            "--epochs", "2",
            "--batch-size", "8",
            "--mc-passes", "2",
            "--device", "cpu",
            "--save-diagnostics",
        ]
    )
    tables = run_grid(grid_args)
    assert (tables["per_split"]["status"] == "success").all()
    assert len(tables["per_split"]) == 6  # 3 experiments x 2 seeds

    for csv_name in (
        "role_aware_per_split.csv",
        "role_aware_summary.csv",
        "role_aware_ablation.csv",
        "role_aware_per_additive.csv",
        "role_aware_paired_differences.csv",
        "role_aware_interaction_summary.csv",
    ):
        assert os.path.isfile(os.path.join(str(grid_out), csv_name))

    assert len(tables["paired"]) == 3  # E0, E4, E7_shared paired against E0
    with open(
        os.path.join(
            str(grid_out),
            "runs", "E7_shared", "bh_ood", "test3", "fold0", "seed42", "split_metadata.json",
        ),
        "r",
        encoding="utf-8",
    ) as handle:
        meta = json.load(handle)
    assert meta["ood_overlap_audit"]["n_excluded_train_rows"] == 1

    # Verify analyze_role_aware produces figures & markdown summary cleanly
    analysis_out = tmp_path / "analysis_out"
    artifacts = analyze_grid_directory(str(grid_out), str(analysis_out))
    assert os.path.isfile(artifacts["summary_report"])
    assert os.path.isfile(artifacts["r2_comparison"])
    assert os.path.isfile(artifacts["paired_diff"])
    assert os.path.isfile(artifacts["pair_gate_heatmap"])
