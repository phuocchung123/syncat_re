"""Unit and integration tests for R02-Extended cross-fold diagnostics."""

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

from analyze_r02_extended import (  # noqa: E402
    _build_train_context_lookup,
    _compute_additive_blind_baselines,
    analyze_r02_extended,
    compute_three_way_bias_decomposition,
    extract_local_isoxazole_features,
)
from run_r02_extended import (  # noqa: E402
    _build_single_run_args,
    _copy_no_pt_file_set,
    build_experiment_matrix,
    build_parser,
    validate_run_directory,
)

# Valid RDKit BH-style synthetic SMILES: bracketed [Pd] catalyst and guanidine bases.
_AMINE = "Cc1ccc(N)cc1"
_CAT = "[Pd]"
_LIGS = ["CP(C)C", "CCP(CC)CC"]
_BASES = ["CN=C(N(C)C)N(C)C", "CCN=C(N(C)C)N(C)C"]
_HALIDES = ["Clc1ccccc1", "Brc1ccc(C(F)(F)F)cc1"]
_TRAIN_ADDS = ["CCOC(=O)c1cc(C)no1", "CCOC(=O)c1cc(OC)no1", "c1ccc(-c2ccno2)cc1"]
_VAL_ADDS_F0 = ["Cc1ccno1", "COC(=O)c1ccno1"]
_VAL_ADDS_F1 = ["c1ccc2nocc2c1", "CCOC(=O)c1cnoc1"]
_SHARED_ADD = "Cc1ccno1"


def _make_rsmi(hal: str, lig: str, base: str, add: str) -> str:
    return "%s.%s.%s.%s.%s.%s>>Cc1ccc(Nc2ccccc2)cc1" % (hal, _AMINE, _CAT, lig, base, add)


def _write_synthetic_extended_workspace(tmp_path):
    runs_root = tmp_path / "runs"
    ref_dir = tmp_path / "refs"
    ref_dir.mkdir(parents=True)

    fold_specs = [
        ("test3", 0, _VAL_ADDS_F0, _TRAIN_ADDS),
        ("test4", 2, [_SHARED_ADD, _VAL_ADDS_F1[1]], _TRAIN_ADDS),
    ]
    rid_counter = 0
    for sp, fld, val_adds, tr_adds in fold_specs:
        tr_rsmis, tr_ys = [], []
        for a_i, add in enumerate(tr_adds):
            for h_i, hal in enumerate(_HALIDES):
                for l_i, lig in enumerate(_LIGS):
                    for b_i, base in enumerate(_BASES):
                        tr_rsmis.append(_make_rsmi(hal, lig, base, add))
                        tr_ys.append(30.0 + 5.0 * a_i + 15.0 * h_i + 3.0 * l_i + 2.0 * b_i)
        val_rows = []
        ev_rids = []
        for a_i, add in enumerate(val_adds):
            for h_i, hal in enumerate(_HALIDES):
                for l_i, lig in enumerate(_LIGS):
                    for b_i, base in enumerate(_BASES):
                        yt = (10.0 if a_i == 0 else 42.0) + 18.0 * h_i + 2.0 * l_i + 1.0 * b_i
                        val_rows.append((rid_counter, _make_rsmi(hal, lig, base, add), yt, a_i, h_i))
                        ev_rids.append(rid_counter)
                        rid_counter += 1

        ref_payload = {
            "dataset": "bh_ood",
            "split_name": sp,
            "fold": fld,
            "n_eval_rows": len(ev_rids),
            "eval_reaction_ids": ev_rids,
            "train_reaction_smiles": tr_rsmis,
            "train_yields": tr_ys,
            "train_unique_additives": sorted(set(tr_adds)),
            "train_yield_stats": {
                "overall_mean": float(np.mean(tr_ys)),
                "add_mean_min": 32.0,
                "add_mean_max": 48.0,
                "add_mean_median": 40.0,
                "per_additive": {
                    add: {"n": 8, "mean": 32.0 + 8.0 * idx} for idx, add in enumerate(tr_adds)
                },
            },
        }
        with open(ref_dir / ("ref_%s_fold%d.json" % (sp, fld)), "w", encoding="utf-8") as fh:
            json.dump(ref_payload, fh)

        for s_idx, seed in enumerate((42, 43)):
            rdir = runs_root / "M0" / "bh_ood" / sp / ("fold%d" % fld) / ("seed%d" % seed)
            rdir.mkdir(parents=True)
            recs = []
            for r_id, rsmi, yt, a_i, h_i in val_rows:
                bias = (18.0 if a_i == 0 else -4.0) + (5.0 * h_i if a_i == 0 else 0.0) + s_idx * 0.5
                ym = yt + bias
                recs.append(
                    {
                        "reaction_id": r_id,
                        "reaction_smiles": rsmi,
                        "true_yield": yt,
                        "predicted_yield": ym,
                        "predicted_yield_det": ym + 0.1,
                        "dataset": "bh_ood",
                        "split": sp,
                        "evaluation_stage": "inner_val_grouped",
                        "fold": fld,
                        "seed": seed,
                        "experiment_id": "M0",
                    }
                )
            pd.DataFrame(recs).to_csv(rdir / "predictions.csv", index=False)
            with open(rdir / "summary.json", "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "status": "success",
                        "experiment_id": "M0",
                        "dataset": "bh_ood",
                        "split": sp,
                        "fold": fld,
                        "seed": seed,
                        "trainable_parameters": 1453057,
                        "difference_loss_weight": 0.0,
                        "use_morgan": False,
                        "use_physchem": False,
                        "use_electronic": False,
                        "train_r2_last": 0.99,
                        "train_runtime_sec": 2.0,
                        "peak_gpu_memory_mb": 100.0,
                    },
                    fh,
                )
            with open(rdir / "split_metadata.json", "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "final_test": False,
                        "evaluation_stage": "inner_val_grouped",
                        "zero_shared_additives_verified": True,
                    },
                    fh,
                )
    return str(runs_root), str(ref_dir)


def test_experiment_matrix_has_exact_18_unique_runs():
    matrix = build_experiment_matrix((42, 43, 44))
    assert len(matrix) == 18
    keys = {(r["split"], r["fold"], r["seed"]) for r in matrix}
    assert len(keys) == 18
    assert sum(1 for r in matrix if r["phase"] == "reuse_r02") == 3
    assert sum(1 for r in matrix if r["phase"] == "phase_c") == 3
    assert sum(1 for r in matrix if r["phase"] == "phase_d") == 12
    assert {(r["split"], r["fold"]) for r in matrix if r["phase"] == "phase_c"} == {("test4", 2)}


def test_three_way_bias_decomposition_exact_identity():
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    # Group A errors: +12, +8 (mean +10); Group B errors: -4, 0 (mean -2); global mean +4
    y_pred = np.array([22.0, 28.0, 26.0, 40.0])
    adds = ["A", "A", "B", "B"]
    d = compute_three_way_bias_decomposition(y_true, y_pred, adds)
    assert d["global_mean_bias"] == pytest.approx(4.0)
    assert d["sse_global_bias"] == pytest.approx(64.0)
    assert d["sse_additive_deviation"] == pytest.approx(144.0)
    assert d["sse_bias"] == pytest.approx(208.0)
    assert d["sse_remaining"] == pytest.approx(16.0)
    assert d["sse_total"] == pytest.approx(224.0)
    assert d["sse_total"] == pytest.approx(d["sse_global_bias"] + d["sse_additive_deviation"] + d["sse_remaining"])


def test_additive_blind_baseline_ignores_val_yields():
    rsmi_tr = _make_rsmi(_HALIDES[0], _LIGS[0], _BASES[0], _TRAIN_ADDS[0])
    ref = {"train_reaction_smiles": [rsmi_tr], "train_yields": [55.0]}
    lk = _build_train_context_lookup(ref)
    df1 = pd.DataFrame(
        {
            "split": ["test3"], "fold": [0], "seed": [42],
            "context_key": [list(lk["ctx_mean"].keys())[0]],
            "true_yield": [1.0], "predicted_yield": [20.0], "predicted_yield_det": [20.0],
        }
    )
    df2 = df1.copy()
    df2["true_yield"] = [99.0]
    b1 = _compute_additive_blind_baselines(df1, {("test3", 0): lk})
    b2 = _compute_additive_blind_baselines(df2, {("test3", 0): lk})
    c1 = b1[(b1["baseline_name"] == "context_mean") & (b1["row_type"] == "per_seed")]["baseline_mae"].iloc[0]
    c2 = b2[(b2["baseline_name"] == "context_mean") & (b2["row_type"] == "per_seed")]["baseline_mae"].iloc[0]
    assert c1 == pytest.approx(54.0)
    assert c2 == pytest.approx(44.0)


def test_local_isoxazole_features_distinguish_motifs():
    f_ester = extract_local_isoxazole_features("CCOC(=O)c1cnoc1")
    f_me_ester = extract_local_isoxazole_features("CCOC(=O)c1cc(C)no1")
    f_fused = extract_local_isoxazole_features("c1ccc2nocc2c1")
    assert f_ester["has_ester_group"] == 1
    assert f_me_ester["isox_n_substituted_carbons"] > f_ester["isox_n_substituted_carbons"]
    assert f_fused["is_fused_benzisoxazole"] == 1
    assert f_ester["is_fused_benzisoxazole"] == 0


def test_validate_run_directory_rejects_bad_metadata(tmp_path):
    runs_root, ref_dir = _write_synthetic_extended_workspace(tmp_path)
    good = os.path.join(runs_root, "M0", "bh_ood", "test3", "fold0", "seed42")
    with open(os.path.join(ref_dir, "ref_test3_fold0.json"), "r", encoding="utf-8") as fh:
        ref = json.load(fh)
    ok, msg, _ = validate_run_directory(good, "test3", 0, 42, expected_ref=ref)
    assert ok and msg == "verified"

    bad_ok, bad_msg, _ = validate_run_directory(good, "test3", 0, 99, expected_ref=ref)
    assert not bad_ok and "seed" in bad_msg

    with open(os.path.join(good, "split_metadata.json"), "w", encoding="utf-8") as fh:
        json.dump({"final_test": True, "evaluation_stage": "outer_test"}, fh)
    lk_ok, lk_msg, _ = validate_run_directory(good, "test3", 0, 42, expected_ref=ref)
    assert not lk_ok and "final_test" in lk_msg


def test_runner_args_never_enable_final_test(tmp_path):
    args = build_parser().parse_args(["--data-root", str(tmp_path), "--out", str(tmp_path / "out"), "--smoke"])
    single = _build_single_run_args(args, "test4", 2, 42, str(tmp_path / "r"))
    assert single.final_test is False
    assert single.experiment_id == "M0"
    assert single.difference_loss_weight == 0.0


def test_end_to_end_r02_extended_outputs_all_artifacts(tmp_path):
    runs_root, ref_dir = _write_synthetic_extended_workspace(tmp_path)
    out_dir = str(tmp_path / "analysis")
    summary = analyze_r02_extended(runs_root, ref_dir, out_dir, strict_expected=4)
    assert summary["n_runs"] == 4
    assert summary["n_folds_covered"] == 2
    assert summary["cross_pool_stats"]["n_shared_additives"] == 1
    for csv_name in summary["csv_files"]:
        assert os.path.isfile(os.path.join(out_dir, csv_name)), csv_name
    assert len(summary["figures"]) == 12
    for paths in summary["figures"].values():
        assert os.path.isfile(paths["png"]) and os.path.getsize(paths["png"]) > 0
        assert os.path.isfile(paths["pdf"]) and os.path.getsize(paths["pdf"]) > 0
    for rkey in ("markdown", "pdf", "ai_handoff"):
        rpath = summary["reports"][rkey]
        assert os.path.isfile(rpath) and os.path.getsize(rpath) > 0


def test_drive_sync_excludes_pt_checkpoints(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    (src / "sub").mkdir(parents=True)
    (src / "summary.json").write_text("{}", encoding="utf-8")
    (src / "sub" / "predictions.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (src / "sub" / "last_state.pt").write_bytes(b"weights")
    copied = _copy_no_pt_file_set(str(src), str(dst))
    assert copied == 2
    assert (dst / "summary.json").is_file()
    assert (dst / "sub" / "predictions.csv").is_file()
    assert not (dst / "sub" / "last_state.pt").exists()
