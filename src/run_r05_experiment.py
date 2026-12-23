"""Paired pilot runner for R05 — G16 with matched additive difference supervision.

Runs exactly two matched arms on BH OOD Test 3 grouped inner fold 0:
  - M0:  D-MPNN + G16, standard MSE (difference_loss_weight = 0.0)
  - R05: identical D-MPNN + G16, MSE + lambda * L_diff (default lambda = 0.25)

Both arms share identical initialization seeds, training partitions, mini-batch
shuffling order, Step 1 training recipe, and inference procedure. Outer test
is strictly locked (final_test=False). Pre-flight matched-pair coverage is
audited before launching training.
"""

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

from analyze_r05 import analyze_r05_experiment
from matched_difference_loss import (
    audit_batch_pair_coverage,
    build_bh_matched_pair_index,
)
from run_chemical_fusion import (
    _collect_environment_info,
    _select_split_indices,
    build_parser as build_cf_parser,
    run_experiment,
)
from run_role_aware import (
    _atomic_json_dump,
    _load_outer_pool_and_test,
    _resolve_device,
    get_git_provenance,
)

DEFAULT_SEEDS = (42, 43, 44)
DEFAULT_R05_WEIGHT = 0.25


def _build_arm_args(
    args, arm: str, diff_weight: float, seed: int, run_dir: str
) -> argparse.Namespace:
    argv = [
        "--experiment-id", "M0",
        "--dataset", "bh_ood",
        "--input", args.input,
        "--out", run_dir,
        "--split-name", args.split_name,
        "--preset", "r05_" + arm.lower(),
        "--encoder", "dmpnn",
        "--hidden", str(int(args.hidden)),
        "--depth", str(int(args.depth)),
        "--dropout", str(float(args.dropout)),
        "--epochs", str(int(args.epochs)),
        "--batch-size", str(int(args.batch_size)),
        "--lr", str(float(args.lr)),
        "--weight-decay", str(float(args.weight_decay)),
        "--lr-milestones", *[str(int(m)) for m in args.lr_milestones],
        "--lr-gamma", str(float(args.lr_gamma)),
        "--seed", str(int(seed)),
        "--device", args.device,
        "--fold", str(int(args.fold)),
        "--n-folds", str(int(args.n_folds)),
        "--cv-seed", str(int(args.cv_seed)),
        "--mc-passes", str(int(args.mc_passes)),
        "--difference-loss-weight", str(float(diff_weight)),
        "--checkpoint-every", str(int(args.checkpoint_every)),
        "--log-every", str(int(args.log_every)),
    ]
    if args.resume:
        argv.append("--resume")
    if args.smoke:
        argv.extend(
            [
                "--smoke",
                "--smoke-train-rows", str(int(args.smoke_train_rows)),
                "--smoke-test-rows", str(int(args.smoke_test_rows)),
            ]
        )
    # --final-test is intentionally never forwarded (outer test remains locked).
    parsed = build_cf_parser().parse_args(argv)
    if parsed.final_test:
        raise RuntimeError("R05 launcher refuses final_test=True")
    return parsed


def _apply_smoke_overrides(args) -> None:
    if args.smoke:
        args.epochs = min(int(args.epochs), 2)
        args.batch_size = min(int(args.batch_size), 32)
        args.hidden = min(int(args.hidden), 32)
        args.mc_passes = min(int(args.mc_passes), 2)
        args.log_every = 1
        args.checkpoint_every = 1


def _audit_split_and_pair_coverage(args) -> Dict[str, Any]:
    ref_args = _build_arm_args(args, "R05", float(args.r05_weight), int(args.seeds[0]), "_ref")
    pool, test_ds = _load_outer_pool_and_test(ref_args.input)
    split_info = _select_split_indices(ref_args, pool, test_ds, is_bh_ood=True)
    tr_idx = split_info["train_indices"]
    ev_idx = split_info["eval_indices"]
    ev_base = split_info["eval_base"]

    train_pair_idx = build_bh_matched_pair_index(
        [pool.rsmi[i] for i in tr_idx], tr_idx, min_reaction_id_capacity=len(pool) - 1
    )
    eval_pair_idx = build_bh_matched_pair_index(
        [ev_base.rsmi[i] for i in ev_idx], ev_idx, min_reaction_id_capacity=len(pool) - 1
    )
    sim_epochs = min(int(args.epochs), 500)
    by_seed = {
        str(int(s)): audit_batch_pair_coverage(
            train_pair_idx,
            seed=int(s),
            batch_size=int(args.batch_size),
            n_epochs=sim_epochs,
        )
        for s in args.seeds
    }
    return {
        "dataset": "bh_ood",
        "split_name": args.split_name,
        "fold": int(args.fold),
        "cv_seed": int(args.cv_seed),
        "final_test": False,
        "smoke": bool(args.smoke),
        "n_train": len(tr_idx),
        "n_eval": len(ev_idx),
        "ood_overlap_audit": split_info["overlap_info"],
        "fold_additives": {
            str(k): v for k, v in (split_info["fold_additives"] or {}).items()
        },
        "train_possible_pairs": train_pair_idx.total_possible_pairs,
        "train_n_contexts": train_pair_idx.n_contexts,
        "train_n_additives": train_pair_idx.n_additives,
        "eval_possible_pairs": eval_pair_idx.total_possible_pairs,
        "eval_n_contexts": eval_pair_idx.n_contexts,
        "eval_n_additives": eval_pair_idx.n_additives,
        "coverage_by_seed": by_seed,
    }


def run_r05_experiment(args) -> Dict[str, Any]:
    """Execute pre-flight pair audit, paired M0 vs R05 runs, and complete analysis."""
    _apply_smoke_overrides(args)
    out_dir = os.path.abspath(args.out)
    runs_root = os.path.join(out_dir, "runs")
    analysis_dir = os.path.join(out_dir, "analysis")
    os.makedirs(runs_root, exist_ok=True)
    os.makedirs(analysis_dir, exist_ok=True)

    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    provenance = get_git_provenance(repo_dir)
    device = _resolve_device(args.device)
    _atomic_json_dump(
        os.path.join(out_dir, "environment.json"), _collect_environment_info(device, provenance)
    )

    audit = _audit_split_and_pair_coverage(args)
    _atomic_json_dump(os.path.join(out_dir, "r05_pair_coverage_audit.json"), audit)
    if audit["train_possible_pairs"] == 0:
        raise RuntimeError("No matched training pairs found in split; aborting R05.")

    arms = [("M0", 0.0), ("R05", float(args.r05_weight))]
    _atomic_json_dump(
        os.path.join(out_dir, "config.json"),
        {
            "task": "r05_matched_difference_supervision",
            "arms": [{"arm": a, "difference_loss_weight": w} for a, w in arms],
            "dataset": "bh_ood",
            "split_name": args.split_name,
            "evaluation_stage": "inner_val_grouped",
            "final_test": False,
            "fold": int(args.fold),
            "n_folds": int(args.n_folds),
            "cv_seed": int(args.cv_seed),
            "seeds": [int(s) for s in args.seeds],
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "hidden": int(args.hidden),
            "depth": int(args.depth),
            "dropout": float(args.dropout),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "lr_milestones": [int(m) for m in args.lr_milestones],
            "lr_gamma": float(args.lr_gamma),
            "mc_passes": int(args.mc_passes),
            "clip_predictions": True,
            "smoke": bool(args.smoke),
            "resume": bool(args.resume),
            "cli_command": " ".join(sys.argv),
            "provenance": provenance,
        },
    )

    summaries: List[Dict[str, Any]] = []
    if not args.analysis_only:
        for arm, diff_w in arms:
            for seed in args.seeds:
                run_dir = os.path.join(
                    runs_root, arm, "bh_ood", args.split_name,
                    "fold%d" % int(args.fold), "seed%d" % int(seed),
                )
                arm_args = _build_arm_args(args, arm, diff_w, int(seed), run_dir)
                summaries.append(run_experiment(arm_args))

    analysis = analyze_r05_experiment(out_dir, analysis_dir)
    return {"out_dir": out_dir, "audit": audit, "runs": summaries, "analysis": analysis}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run paired M0 vs R05 pilot on BH OOD Test 3 fold 0."
    )
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument(
        "--out", type=str, default="./logs/chemical_fusion/r05_matched_difference"
    )
    parser.add_argument("--split-name", type=str, default="test3")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=3)
    parser.add_argument("--cv-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--r05-weight", type=float, default=DEFAULT_R05_WEIGHT)
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--lr-milestones", type=int, nargs="+", default=[400, 450])
    parser.add_argument("--lr-gamma", type=float, default=0.1)
    parser.add_argument("--mc-passes", type=int, default=30)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-train-rows", type=int, default=240)
    parser.add_argument("--smoke-test-rows", type=int, default=64)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    res = run_r05_experiment(args)
    print(
        "R05 experiment complete -> %s (CSVs=%d, figs=%d)"
        % (res["out_dir"], len(res["analysis"]["csv_files"]), len(res["analysis"]["figures"]))
    )


if __name__ == "__main__":
    main()
