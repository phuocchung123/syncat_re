"""Tests for R05 matched additive difference loss, pairing, parity, and checkpointing."""

import copy
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
import torch

SRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
if TEST_DIR not in sys.path:
    sys.path.insert(0, TEST_DIR)

from analyze_r05 import analyze_r05_experiment  # noqa: E402
from chemical_fusion_model import ChemicalFusionG16Model, build_experiment_config  # noqa: E402
from matched_difference_loss import (  # noqa: E402
    audit_batch_pair_coverage,
    build_bh_matched_pair_index,
    compute_matched_difference_loss,
    compute_matched_pair_metrics,
    find_batch_matched_pairs,
)
from run_chemical_fusion import (  # noqa: E402
    _build_fingerprint_payload,
    build_model_config_from_args,
    build_parser,
    run_experiment,
)
from run_role_aware import config_fingerprint  # noqa: E402
from test_role_aware_grid import _write_synthetic_bh_npz_folder  # noqa: E402

# Guanidine bases avoid matching _SMARTS_PHOSPHINE before _SMARTS_PHOSPHAZENE_BASE.
_HAL1 = "Clc1ccccc1"
_HAL2 = "Brc1ccccc1"
_AMINE = "Cc1ccc(N)cc1"
_CAT = "[Pd]"
_LIG = "CP(C)C"
_BASE = "CN=C(N(C)C)N(C)C"
_PROD1 = "Cc1ccc(Nc2ccccc2)cc1"
_PROD2 = "Cc1cccc(Nc2ccccc2)c1"
_ADD1 = "Cc1ccno1"
_ADD2 = "COC(=O)c1ccno1"
_ADD3 = "c1ccc2nocc2c1"


def _rsmi(hal=_HAL1, amine=_AMINE, cat=_CAT, lig=_LIG, base=_BASE, add=_ADD1, prod=_PROD1):
    return "%s.%s.%s.%s.%s.%s>>%s" % (hal, amine, cat, lig, base, add, prod)


def _base_cf_args(npz_dir: str, out_dir: str, diff_w: float = 0.0, epochs: int = 2):
    return build_parser().parse_args(
        [
            "--experiment-id", "M0",
            "--dataset", "bh_ood",
            "--input", npz_dir,
            "--out", out_dir,
            "--split-name", "test3",
            "--fold", "0",
            "--hidden", "16",
            "--depth", "2",
            "--dropout", "0.1",
            "--epochs", str(epochs),
            "--batch-size", "16",
            "--mc-passes", "0",
            "--device", "cpu",
            "--seed", "42",
            "--difference-loss-weight", str(diff_w),
            "--log-every", "1",
            "--checkpoint-every", "1",
        ]
    )


def test_01_04_matched_pair_identification_and_exclusions():
    rsmis = [
        _rsmi(add=_ADD1),          # 0: ctx0, add1
        _rsmi(add=_ADD2),          # 1: ctx0, add2  -> pairs with 0
        _rsmi(add=_ADD1),          # 2: ctx0, add1  -> duplicate add with 0 (excluded!), pairs with 1
        _rsmi(hal=_HAL2, add=_ADD2),  # 3: different halide -> excluded from ctx0
        _rsmi(prod=_PROD2, add=_ADD2),  # 4: different product -> excluded from ctx0
    ]
    idx = build_bh_matched_pair_index(rsmis, [0, 1, 2, 3, 4])
    pairs = idx.enumerate_all_pairs()
    assert idx.n_contexts == 3
    assert pairs == [(0, 1), (1, 2)]
    assert idx.total_possible_pairs == 2

    ctx_t, add_t = idx.build_lookup_tensors(torch.device("cpu"))
    ii, jj = find_batch_matched_pairs(ctx_t, add_t)
    found = sorted(zip(ii.tolist(), jj.tolist()))
    assert found == [(0, 1), (1, 2)]


def test_05_06_toy_loss_value_perfect_preds_and_within_context_identity():
    ctx = torch.tensor([0, 0, 0, 1], dtype=torch.long)
    add = torch.tensor([0, 1, 2, 0], dtype=torch.long)
    z = torch.tensor([0.0, 2.0, 4.0, 1.0], dtype=torch.float32)

    # Perfect predictions give exact zero difference loss
    zero_loss, n_p, _, _ = compute_matched_difference_loss(z.clone(), z, ctx, add)
    assert n_p == 3
    assert zero_loss.item() == pytest.approx(0.0, abs=1e-12)

    # Manual calculation: p - z = r = [1, 0, -1, 5]
    # Pairs: (0,1): (1-0)^2=1, (0,2): (1-(-1))^2=4, (1,2): (0-(-1))^2=1 -> mean = 6/3 = 2.0
    p = z + torch.tensor([1.0, 0.0, -1.0, 5.0], dtype=torch.float32)
    loss, n_p, _, _ = compute_matched_difference_loss(p, z, ctx, add)
    assert n_p == 3
    assert loss.item() == pytest.approx(2.0, rel=1e-6)

    # Exact identity: sum_{i<j in c} (r_i - r_j)^2 == m_c * sum_{i in c} (r_i - r_bar_c)^2
    r_c = (p[:3] - z[:3]).numpy()
    lhs = float(loss.item()) * 3.0
    rhs = 3.0 * float(np.sum((r_c - np.mean(r_c)) ** 2))
    assert lhs == pytest.approx(rhs, rel=1e-6)


def test_07_zero_matched_pairs_batch():
    ctx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    add = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    p = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    z = torch.tensor([0.0, 1.0, 2.0, 3.0])
    loss, n_p, ii, jj = compute_matched_difference_loss(p, z, ctx, add)
    assert n_p == 0 and ii.numel() == 0 and jj.numel() == 0
    assert loss.item() == 0.0


def test_08_09_finite_gradients_both_members_and_order_invariance():
    ctx = torch.tensor([0, 0, 1], dtype=torch.long)
    add = torch.tensor([0, 1, 0], dtype=torch.long)
    z = torch.tensor([0.0, 2.0, -1.0], dtype=torch.float32)
    p = torch.tensor([0.5, 1.0, 0.2], dtype=torch.float32, requires_grad=True)
    loss, n_p, _, _ = compute_matched_difference_loss(p, z, ctx, add)
    assert n_p == 1
    loss.backward()
    assert torch.isfinite(p.grad).all()
    assert p.grad[0].item() != 0.0
    assert p.grad[1].item() != 0.0
    assert p.grad[0].item() == pytest.approx(-p.grad[1].item(), rel=1e-6)
    assert p.grad[2].item() == 0.0

    # Permuted order gives identical loss
    perm = torch.tensor([2, 1, 0], dtype=torch.long)
    loss_p, n_p2, _, _ = compute_matched_difference_loss(p.detach()[perm], z[perm], ctx[perm], add[perm])
    assert n_p2 == 1
    assert loss_p.item() == pytest.approx(loss.item(), rel=1e-6)


def test_10_target_standardization_scaling():
    # Scaling both pred and target by 1/std scales MSE diff loss by 1/std^2.
    ctx = torch.tensor([0, 0], dtype=torch.long)
    add = torch.tensor([0, 1], dtype=torch.long)
    y_true = torch.tensor([10.0, 50.0])
    y_pred = torch.tensor([20.0, 40.0])
    std = 20.0
    l_raw, _, _, _ = compute_matched_difference_loss(y_pred, y_true, ctx, add)
    l_std, _, _, _ = compute_matched_difference_loss(
        (y_pred - 30.0) / std, (y_true - 30.0) / std, ctx, add
    )
    assert l_std.item() == pytest.approx(l_raw.item() / (std ** 2), rel=1e-6)


def test_11_no_train_val_pair_leakage():
    train_idx = build_bh_matched_pair_index([_rsmi(add=_ADD1), _rsmi(add=_ADD2)], [0, 1])
    ctx_tbl, _ = train_idx.build_lookup_tensors(torch.device("cpu"))
    assert ctx_tbl[0].item() >= 0 and ctx_tbl[1].item() >= 0
    val_idx = build_bh_matched_pair_index([_rsmi(add=_ADD3)], [2], min_reaction_id_capacity=2)
    assert val_idx.total_possible_pairs == 0
    # Expanding capacity keeps val row 2 marked as -1 in train lookup table
    train_idx_pad = build_bh_matched_pair_index(
        [_rsmi(add=_ADD1), _rsmi(add=_ADD2)], [0, 1], min_reaction_id_capacity=2
    )
    ctx_pad, _ = train_idx_pad.build_lookup_tensors(torch.device("cpu"))
    assert ctx_pad[2].item() == -1


def test_12_unchanged_model_parameter_count():
    cfg = build_experiment_config("M0", node_in_feats=155, edge_in_feats=9, emb_dim=384, num_layer=2)
    net = ChemicalFusionG16Model(cfg)
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 1453057


def test_13_14_15_parity_matched_init_and_checkpoint_mismatch(tmp_path):
    npz_dir = str(tmp_path / "bh_r05")
    _write_synthetic_bh_npz_folder(npz_dir, include_overlap=False)

    d_m0_a = str(tmp_path / "m0_a")
    d_m0_b = str(tmp_path / "m0_b")
    d_r05 = str(tmp_path / "r05")
    run_experiment(_base_cf_args(npz_dir, d_m0_a, diff_w=0.0, epochs=2))
    run_experiment(_base_cf_args(npz_dir, d_m0_b, diff_w=0.0, epochs=2))
    run_experiment(_base_cf_args(npz_dir, d_r05, diff_w=0.25, epochs=2))

    pa = pd.read_csv(os.path.join(d_m0_a, "predictions.csv"))
    pb = pd.read_csv(os.path.join(d_m0_b, "predictions.csv"))
    np.testing.assert_allclose(pa["predicted_yield_det"], pb["predicted_yield_det"], atol=1e-6)

    # Fingerprints MUST differ so M0 checkpoints can never resume as R05 (or vice versa).
    mcfg = build_model_config_from_args(_base_cf_args(npz_dir, d_m0_a, diff_w=0.0), 155, 9)
    fp_m0 = config_fingerprint(
        _build_fingerprint_payload(
            _base_cf_args(npz_dir, d_m0_a, diff_w=0.0),
            mcfg,
            {"evaluation_stage": "inner_val_grouped", "fold": 0},
        )
    )
    fp_r05 = config_fingerprint(
        _build_fingerprint_payload(
            _base_cf_args(npz_dir, d_r05, diff_w=0.25),
            mcfg,
            {"evaluation_stage": "inner_val_grouped", "fold": 0},
        )
    )
    assert fp_m0 != fp_r05

    # Cross-resume attempt must fail loudly
    bad_args = _base_cf_args(npz_dir, d_m0_a, diff_w=0.25, epochs=2)
    bad_args.resume = True
    with pytest.raises(RuntimeError, match="mismatch"):
        run_experiment(bad_args)

    # Analysis pipeline produces all CSVs and 9 figures
    exp_root = tmp_path / "exp_fake"
    for arm, src_d in (("M0", d_m0_a), ("R05", d_r05)):
        dst_d = exp_root / "runs" / arm / "bh_ood" / "test3" / "fold0" / "seed42"
        dst_d.mkdir(parents=True)
        for fn in ("predictions.csv", "summary.json", "training_history.csv"):
            shutil.copy2(os.path.join(src_d, fn), dst_d / fn)
    out_ana = str(tmp_path / "exp_analysis")
    res = analyze_r05_experiment(str(exp_root), out_ana)
    assert len(res["csv_files"]) == 7
    assert len(res["figures"]) == 9
    for fig_p in res["figures"].values():
        assert os.path.isfile(fig_p) and os.path.getsize(fig_p) > 0


def test_16_matched_pair_metrics_and_coverage_audit():
    rsmis = [_rsmi(add=_ADD1), _rsmi(add=_ADD2), _rsmi(add=_ADD3)]
    metrics = compute_matched_pair_metrics([0, 1, 2], rsmis, [10.0, 30.0, 10.0], [15.0, 25.0, 15.0])
    assert metrics["n_matched_pairs"] == 3
    assert metrics["n_actual_ties"] == 1  # (0, 2): 10 vs 10
    assert metrics["n_non_tied_pairs"] == 2
    assert metrics["correct_ordering_acc"] == pytest.approx(1.0)
    assert metrics["actual_mean_abs_diff"] == pytest.approx((20.0 + 0.0 + 20.0) / 3.0)
    assert metrics["pred_mean_abs_diff"] == pytest.approx((10.0 + 0.0 + 10.0) / 3.0)

    idx = build_bh_matched_pair_index(copy.deepcopy(rsmis), [0, 1, 2])
    cov = audit_batch_pair_coverage(idx, seed=42, batch_size=3, n_epochs=2)
    assert cov["total_possible_pairs"] == 3
    assert cov["mean_pairs_per_epoch"] == pytest.approx(3.0)
    assert cov["pct_zero_pair_batches"] == 0.0
