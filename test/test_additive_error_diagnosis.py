"""Unit and integration tests for R02 multi-seed additive error decomposition."""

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

from analyze_additive_errors import (  # noqa: E402
    analyze_r02_runs,
    classify_halide_family,
    compute_exact_bias_decomposition,
    compute_molecular_similarity_table,
    compute_unbalanced_two_way_decomposition,
    parse_bh_roles_for_reactions,
)
from run_r02_diagnosis import _build_single_seed_args, build_parser  # noqa: E402

# Minimal valid BH-style reaction fragments matching BHRoleAssigner SMARTS rules:
# aryl halide, primary aryl amine, Pd catalyst, phosphine ligand, guanidine base, isoxazole additive.
# Guanidine bases are used here so P(-C)(-C)-C never triggers the phosphine rule before phosphazene.
_AMINE = "Cc1ccc(N)cc1"
_CAT = "Pd"
_LIGS = ["CP(C)C", "CCP(CC)CC"]
_BASES = ["CN=C(N(C)C)N(C)C", "CCN=C(N(C)C)N(C)C"]
_HALIDES = ["Clc1ccccc1", "Brc1ccc(C(F)(F)F)cc1"]
_VAL_ADDS = ["Cc1ccno1", "COC(=O)c1ccno1", "c1ccc2nocc2c1"]
_TRAIN_ADDS = ["CCOC(=O)c1cc(C)no1", "CCOC(=O)c1cc(OC)no1", "c1ccc(-c2ccno2)cc1"]


def _make_rsmi(hal: str, lig: str, base: str, add: str) -> str:
    return "%s.%s.%s.%s.%s.%s>>Cc1ccc(Nc2ccccc2)cc1" % (hal, _AMINE, _CAT, lig, base, add)


def _write_synthetic_runs(tmp_path) -> str:
    runs_dir = tmp_path / "runs"
    rows_base = []
    rid = 0
    # Deliberately omit one (additive, ligand) pair to test unbalanced missing-cell handling.
    for a_idx, add in enumerate(_VAL_ADDS):
        for h_idx, hal in enumerate(_HALIDES):
            for l_idx, lig in enumerate(_LIGS):
                for b_idx, base in enumerate(_BASES):
                    if a_idx == 2 and l_idx == 1 and b_idx == 1:
                        continue
                    y_true = 20.0 + 15.0 * a_idx + 10.0 * h_idx + 5.0 * l_idx + 3.0 * b_idx
                    rows_base.append((rid, _make_rsmi(hal, lig, base, add), y_true, a_idx, h_idx))
                    rid += 1

    for s_idx, seed in enumerate((42, 43, 44)):
        sdir = runs_dir / "M0" / "bh_ood" / "test3" / "fold0" / ("seed%d" % seed)
        sdir.mkdir(parents=True)
        recs = []
        for rid_val, rsmi, y_true, a_idx, h_idx in rows_base:
            bias = (12.0 if a_idx == 1 else (-6.0 if a_idx == 2 else 1.5)) + (s_idx - 1) * 1.2
            inter = 4.0 if (a_idx == 1 and h_idx == 1) else 0.0
            y_mc = y_true + bias + inter + 0.3 * ((rid_val % 3) - 1)
            y_det = y_mc + 0.25
            recs.append(
                {
                    "reaction_id": rid_val,
                    "reaction_smiles": rsmi,
                    "true_yield": y_true,
                    "predicted_yield": y_mc,
                    "predicted_yield_det": y_det,
                    "dataset": "bh_ood",
                    "split": "test3",
                    "evaluation_stage": "inner_val_grouped",
                    "fold": 0,
                    "seed": seed,
                    "experiment_id": "M0",
                    "n_real_reactants": 6,
                    "n_real_products": 1,
                }
            )
        pd.DataFrame(recs).to_csv(sdir / "predictions.csv", index=False)
        with open(sdir / "summary.json", "w", encoding="utf-8") as handle:
            json.dump(
                {"train_r2_last": 0.99, "train_runtime_sec": 1.5, "peak_gpu_memory_mb": 100.0},
                handle,
            )
    return str(runs_dir)


def test_halide_family_ignores_aliphatic_cf3():
    assert classify_halide_family("FC(F)(F)c1ccc(Cl)cc1") == "Cl"
    assert classify_halide_family("Brc1ccc(C(F)(F)F)cc1") == "Br"
    assert classify_halide_family("Ic1ccccc1") == "I"


def test_signed_error_convention_and_exact_bias_decomposition():
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    # Additive A errors: +10, +10 (pure bias); Additive B errors: -4, +4 (zero bias)
    y_pred = np.array([20.0, 30.0, 26.0, 44.0])
    adds = ["A", "A", "B", "B"]
    decomp = compute_exact_bias_decomposition(y_true, y_pred, adds)

    assert decomp["per_additive_bias"]["A"] == pytest.approx(10.0)
    assert decomp["per_additive_bias"]["B"] == pytest.approx(0.0)
    assert decomp["sse_total"] == pytest.approx(232.0)
    assert decomp["sse_bias"] == pytest.approx(200.0)
    assert decomp["sse_remaining"] == pytest.approx(32.0)
    assert decomp["sse_total"] == pytest.approx(decomp["sse_bias"] + decomp["sse_remaining"])
    assert decomp["bias_fraction"] == pytest.approx(200.0 / 232.0)


def test_unbalanced_two_way_decomposition_exact_identity():
    rng = np.random.default_rng(7)
    factor_a = ["a0", "a0", "a0", "a0", "a1", "a1", "a1", "a2", "a2", "a2"]
    factor_b = ["b0", "b0", "b1", "b2", "b0", "b1", "b1", "b0", "b2", "b2"]
    errors = rng.normal(loc=2.0, scale=5.0, size=len(factor_a))
    res = compute_unbalanced_two_way_decomposition(errors, factor_a, factor_b)

    recon = (
        res["ss_add_only"]
        + res["ss_partner_given_add"]
        + res["ss_interaction_given_ab"]
        + res["ss_within_cell"]
    )
    assert res["ss_total_centered"] == pytest.approx(recon, rel=1e-9, abs=1e-9)
    assert res["n_possible_cells"] == 9
    assert res["n_observed_cells"] == 7
    assert res["n_missing_cells"] == 2
    assert res["ss_interaction_given_ab"] >= 0.0


def test_bh_role_parsing_extracts_all_roles():
    rsmi = _make_rsmi(_HALIDES[1], _LIGS[0], _BASES[0], _VAL_ADDS[0])
    df = parse_bh_roles_for_reactions([rsmi])
    assert len(df) == 1
    assert df.loc[0, "halide_family"] == "Br"
    assert df.loc[0, "additive_smiles"] != df.loc[0, "aryl_halide_smiles"]
    assert df.loc[0, "ligand_smiles"] != df.loc[0, "base_smiles"]


def test_similarity_rejects_train_val_additive_overlap():
    empty_metrics = pd.DataFrame(
        columns=["additive_smiles", "pred_mode", "mean_signed_error", "mae", "rmse", "sse_share"]
    )
    with pytest.raises(ValueError, match="overlap"):
        compute_molecular_similarity_table(
            val_additives=[_VAL_ADDS[0]],
            train_additives=[_TRAIN_ADDS[0], _VAL_ADDS[0]],
            add_metrics_df=empty_metrics,
        )


def test_end_to_end_r02_outputs_all_csvs_and_figures(tmp_path):
    runs_dir = _write_synthetic_runs(tmp_path)
    out_dir = str(tmp_path / "analysis")
    summary = analyze_r02_runs(runs_dir, out_dir, _TRAIN_ADDS)

    expected_csvs = [
        "predictions_per_reaction.csv",
        "metrics_per_seed.csv",
        "metrics_per_additive.csv",
        "error_decomposition.csv",
        "additive_halide_interactions.csv",
        "additive_ligand_interactions.csv",
        "additive_base_interactions.csv",
        "molecular_similarity.csv",
        "seed_stability.csv",
        "ensemble_comparison.csv",
    ]
    for fname in expected_csvs:
        assert os.path.isfile(os.path.join(out_dir, fname)), fname

    assert len(summary["figures"]) == 10
    for fig_path in summary["figures"].values():
        assert os.path.isfile(fig_path) and os.path.getsize(fig_path) > 0

    pred_df = pd.read_csv(os.path.join(out_dir, "predictions_per_reaction.csv"))
    assert np.allclose(
        pred_df["signed_error"], pred_df["predicted_yield"] - pred_df["true_yield"]
    )
    assert np.allclose(
        pred_df["signed_error_det"], pred_df["predicted_yield_det"] - pred_df["true_yield"]
    )

    decomp_df = pd.read_csv(os.path.join(out_dir, "error_decomposition.csv"))
    per_seed = decomp_df[decomp_df["row_type"] == "per_seed"]
    assert len(per_seed) == 6  # 3 seeds x 2 pred modes
    assert bool(per_seed["diagnostic_only"].all())
    assert np.allclose(
        per_seed["sse_total"], per_seed["sse_bias"] + per_seed["sse_remaining"]
    )

    ens_df = pd.read_csv(os.path.join(out_dir, "ensemble_comparison.csv"))
    assert set(ens_df["pred_mode"]) == {"mc_clipped", "det_unclipped"}
    assert len(ens_df[ens_df["row_type"] == "ensemble_equal_weight"]) == 2


def test_r02_launcher_never_enables_final_test(tmp_path):
    args = build_parser().parse_args(
        ["--input", str(tmp_path), "--out", str(tmp_path / "out"), "--smoke"]
    )
    single = _build_single_seed_args(args, 42, str(tmp_path / "out" / "seed42"))
    assert single.final_test is False
    assert single.experiment_id == "M0"
    assert single.dataset == "bh_ood"
