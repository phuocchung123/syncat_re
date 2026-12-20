"""Stage B-F launcher for R02 multi-seed BH additive error decomposition.

Runs ONLY the matched M0 (D-MPNN + G16) baseline on BH OOD Test 3 fold 0
(seeds 42, 43, 44 by default) with Step 1 settings unchanged, outer test
strictly locked (final_test=False), completed-run detection / resume enabled,
top-level environment.json provenance, and automatic Stages C-F analysis.

Outputs are written under a new directory (default:
logs/chemical_fusion/g16_additive_error_diagnosis/) and never overwrite
historical experiment archives.
"""

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

from analyze_additive_errors import analyze_r02_runs, load_training_additives
from role_assignment import extract_bh_additive_smiles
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


def _build_single_seed_args(args, seed: int, run_dir: str) -> argparse.Namespace:
    argv = [
        "--experiment-id", "M0",
        "--dataset", "bh_ood",
        "--input", args.input,
        "--out", run_dir,
        "--split-name", args.split_name,
        "--preset", "r02_diagnosis",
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
    # --final-test is intentionally NEVER forwarded here (outer test stays locked).
    parsed = build_cf_parser().parse_args(argv)
    if parsed.final_test:
        raise RuntimeError("R02 diagnostic launcher refuses final_test=True")
    return parsed


def build_training_reference(args) -> Dict[str, Any]:
    """Export canonical unique training-pool additives for Stage E similarity only.

    Uses the exact same overlap-cleaning and grouped-CV index selection as
    ``run_chemical_fusion._select_split_indices`` so zero validation or outer
    test additives enter the similarity reference.
    """
    ref_args = _build_single_seed_args(args, int(args.seeds[0]), os.path.join(args.out, "_ref"))
    pool, test_ds = _load_outer_pool_and_test(ref_args.input)
    split_info = _select_split_indices(ref_args, pool, test_ds, is_bh_ood=True)
    train_rsmis = [pool.rsmi[i] for i in split_info["train_indices"]]
    eval_rsmis = [split_info["eval_base"].rsmi[i] for i in split_info["eval_indices"]]
    train_adds = sorted({extract_bh_additive_smiles(r) for r in train_rsmis})
    eval_adds = sorted({extract_bh_additive_smiles(r) for r in eval_rsmis})
    shared = sorted(set(train_adds) & set(eval_adds))
    if shared:
        raise RuntimeError(
            "Leakage error: train and validation additives overlap in R02 split: %s"
            % (shared,)
        )
    overlap_info = split_info["overlap_info"] or {}
    return {
        "dataset": "bh_ood",
        "split_name": args.split_name,
        "evaluation_stage": split_info["eval_kind"],
        "final_test": False,
        "fold": int(args.fold),
        "n_folds": int(args.n_folds),
        "cv_seed": int(args.cv_seed),
        "smoke": bool(args.smoke),
        "n_train_rows": len(train_rsmis),
        "n_eval_rows": len(eval_rsmis),
        "n_train_unique_additives": len(train_adds),
        "n_eval_unique_additives": len(eval_adds),
        "train_unique_additives": train_adds,
        "eval_unique_additives": eval_adds,
        "fold_additives": {
            str(k): v for k, v in (split_info["fold_additives"] or {}).items()
        },
        "ood_overlap_audit": overlap_info,
        "zero_shared_additives_verified": True,
    }


def _apply_smoke_overrides(args) -> None:
    if args.smoke:
        args.epochs = min(int(args.epochs), 2)
        args.batch_size = min(int(args.batch_size), 16)
        args.hidden = min(int(args.hidden), 32)
        args.mc_passes = min(int(args.mc_passes), 2)
        args.log_every = 1
        args.checkpoint_every = 1


def run_r02_diagnosis(args) -> Dict[str, Any]:
    """Execute R02 Stage B training (if needed) and Stages C-F analysis."""
    _apply_smoke_overrides(args)
    out_dir = os.path.abspath(args.out)
    runs_root = os.path.join(out_dir, "runs")
    analysis_dir = os.path.join(out_dir, "analysis")
    os.makedirs(runs_root, exist_ok=True)
    os.makedirs(analysis_dir, exist_ok=True)

    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    provenance = get_git_provenance(repo_dir)
    device = _resolve_device(args.device)
    env_info = _collect_environment_info(device, provenance)
    _atomic_json_dump(os.path.join(out_dir, "environment.json"), env_info)

    config_payload = {
        "task": "r02_additive_error_diagnosis",
        "experiment_id": "M0",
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
        "note": (
            "SMOKE TEST ONLY — unsuitable for scientific comparison."
            if args.smoke
            else "Matched M0 Step 1 recipe (default CUDA behavior unchanged)."
        ),
    }
    _atomic_json_dump(os.path.join(out_dir, "config.json"), config_payload)

    ref_path = os.path.join(out_dir, "training_reference.json")
    if not (args.analysis_only and os.path.isfile(ref_path)):
        ref_payload = build_training_reference(args)
        _atomic_json_dump(ref_path, ref_payload)
    train_adds = load_training_additives(ref_path)

    run_summaries: List[Dict[str, Any]] = []
    if not args.analysis_only:
        for seed in args.seeds:
            run_dir = os.path.join(
                runs_root, "M0", "bh_ood", args.split_name, "fold%d" % int(args.fold), "seed%d" % int(seed)
            )
            seed_args = _build_single_seed_args(args, int(seed), run_dir)
            summary = run_experiment(seed_args)
            run_summaries.append(summary)

    analysis_summary = analyze_r02_runs(runs_root, analysis_dir, train_adds)
    return {
        "out_dir": out_dir,
        "runs": run_summaries,
        "analysis": analysis_summary,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run R02 multi-seed M0 diagnostic (BH OOD Test 3 fold 0) and Stages C-F analysis."
    )
    parser.add_argument("--input", type=str, required=True, help="Path to BH OOD test3 npz directory.")
    parser.add_argument(
        "--out",
        type=str,
        default="./logs/chemical_fusion/g16_additive_error_diagnosis",
        help="New output directory for diagnostic artifacts.",
    )
    parser.add_argument("--split-name", type=str, default="test3")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=3)
    parser.add_argument("--cv-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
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
    parser.add_argument("--smoke-train-rows", type=int, default=120)
    parser.add_argument("--smoke-test-rows", type=int, default=32)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    result = run_r02_diagnosis(args)
    print(
        "R02 diagnosis complete -> %s (%d CSVs, %d figures)"
        % (
            result["out_dir"],
            len(result["analysis"]["csv_files"]),
            len(result["analysis"]["figures"]),
        )
    )


if __name__ == "__main__":
    main()
