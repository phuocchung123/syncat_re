"""Orchestrator and manifest manager for R02-Extended cross-fold diagnostics.

Executes the 18-run M0 (D-MPNN + G16, Step 1 recipe) diagnostic matrix across
BH OOD Test 3 (folds 0, 1, 2) and Test 4 (folds 0, 1, 2), seeds 42, 43, 44:
- Reuses the 3 validated R02 Test 3 fold 0 runs (never re-trained unnecessarily).
- Phase C priority pilot: Test 4 inner fold 2, seeds 42, 43, 44 (3 new runs).
- Phase D remaining: Test 3 folds 1-2 & Test 4 folds 0-1, seeds 42-44 (12 new runs).

Outer test sets remain strictly locked (``final_test=False``). No training code
is duplicated: every new run delegates to ``run_chemical_fusion.run_experiment``.
"""

import argparse
import json
import os
import shutil
import sys
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from role_assignment import canonicalize_smiles, extract_bh_additive_smiles
from run_chemical_fusion import (
    _collect_environment_info,
    _select_split_indices,
    build_parser as build_cf_parser,
    run_experiment,
)
from run_role_aware import (
    _atomic_csv_dump,
    _atomic_json_dump,
    _load_outer_pool_and_test,
    _resolve_device,
    get_git_provenance,
)

DEFAULT_SEEDS: Tuple[int, ...] = (42, 43, 44)
DEFAULT_SPLITS: Tuple[str, ...] = ("test3", "test4")
REUSE_SPECS: Tuple[Tuple[str, int], ...] = (("test3", 0),)
PHASE_C_SPECS: Tuple[Tuple[str, int], ...] = (("test4", 2),)
PHASE_D_SPECS: Tuple[Tuple[str, int], ...] = (
    ("test3", 1),
    ("test3", 2),
    ("test4", 0),
    ("test4", 1),
)
ALLOWED_REUSE_EXTS: Tuple[str, ...] = (".csv", ".json", ".log")
ALLOWED_SYNC_EXTS: Tuple[str, ...] = (".csv", ".json", ".log", ".md", ".png", ".pdf")


def _copy_no_pt_file_set(
    src_dir: str, dst_dir: str, exts: Tuple[str, ...] = ALLOWED_SYNC_EXTS
) -> int:
    """Copy non-.pt artifact files from src_dir to dst_dir (preserving relative dirs)."""
    if not src_dir or not os.path.isdir(src_dir):
        return 0
    copied = 0
    for root, _, files in os.walk(src_dir):
        rel = os.path.relpath(root, src_dir)
        target_root = dst_dir if rel == "." else os.path.join(dst_dir, rel)
        for fname in sorted(files):
            if os.path.splitext(fname)[1].lower() not in exts:
                continue
            src_p = os.path.join(root, fname)
            dst_p = os.path.join(target_root, fname)
            os.makedirs(target_root, exist_ok=True)
            if (
                not os.path.isfile(dst_p)
                or os.path.getsize(dst_p) != os.path.getsize(src_p)
                or os.path.getmtime(src_p) > os.path.getmtime(dst_p)
            ):
                shutil.copy2(src_p, dst_p)
                copied += 1
    return copied


def _sync_progress_to_drive(out_dir: str, drive_sync_dir: Optional[str], run_rel: str = "") -> None:
    """Incrementally mirror metadata and a completed run (zero .pt files) to Drive."""
    if not drive_sync_dir:
        return
    os.makedirs(drive_sync_dir, exist_ok=True)
    for fname in ("config.json", "environment.json", "progress_manifest.csv", "progress_manifest.json"):
        src_p = os.path.join(out_dir, fname)
        if os.path.isfile(src_p):
            shutil.copy2(src_p, os.path.join(drive_sync_dir, fname))
    _copy_no_pt_file_set(
        os.path.join(out_dir, "training_references"),
        os.path.join(drive_sync_dir, "training_references"),
    )
    if run_rel:
        _copy_no_pt_file_set(
            os.path.join(out_dir, run_rel),
            os.path.join(drive_sync_dir, run_rel),
            exts=ALLOWED_REUSE_EXTS,
        )


def build_experiment_matrix(seeds: Sequence[int] = DEFAULT_SEEDS) -> List[Dict[str, Any]]:
    """Return the exact canonical 18-run R02-Extended matrix (for 3 seeds)."""
    rows: List[Dict[str, Any]] = []
    phase_defs = (
        ("reuse_r02", REUSE_SPECS, "reused_r02"),
        ("phase_c", PHASE_C_SPECS, "new_r02_extended"),
        ("phase_d", PHASE_D_SPECS, "new_r02_extended"),
    )
    for phase, specs, origin in phase_defs:
        for split_name, fold in specs:
            for seed in seeds:
                rows.append(
                    {
                        "dataset": "bh_ood",
                        "split": split_name,
                        "fold": int(fold),
                        "seed": int(seed),
                        "phase": phase,
                        "source_origin": origin,
                    }
                )
    return rows


def _select_specs_for_phase(phase: str) -> List[Tuple[str, int]]:
    if phase == "phase_c":
        return list(PHASE_C_SPECS)
    if phase == "phase_d":
        return list(PHASE_D_SPECS)
    if phase == "all":
        return list(PHASE_C_SPECS) + list(PHASE_D_SPECS)
    if phase in ("audit_only", "analyze_only"):
        return []
    raise ValueError("Unsupported --phase: %r" % (phase,))


def _run_subdir(runs_root: str, split_name: str, fold: int, seed: int) -> str:
    return os.path.join(
        runs_root, "M0", "bh_ood", split_name, "fold%d" % int(fold), "seed%d" % int(seed)
    )


def _manifest_key(split_name: str, fold: int, seed: int) -> Tuple[str, int, int]:
    return (str(split_name), int(fold), int(seed))


def _apply_smoke_overrides(args) -> None:
    if args.smoke:
        args.epochs = min(int(args.epochs), 2)
        args.batch_size = min(int(args.batch_size), 16)
        args.hidden = min(int(args.hidden), 32)
        args.mc_passes = min(int(args.mc_passes), 2)
        args.log_every = 1
        args.checkpoint_every = 1


def _build_single_run_args(
    args, split_name: str, fold: int, seed: int, run_dir: str
) -> argparse.Namespace:
    input_dir = os.path.join(args.data_root, split_name)
    argv = [
        "--experiment-id", "M0",
        "--dataset", "bh_ood",
        "--input", input_dir,
        "--out", run_dir,
        "--split-name", split_name,
        "--preset", "r02_extended",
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
        "--fold", str(int(fold)),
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
    parsed = build_cf_parser().parse_args(argv)
    if parsed.final_test:
        raise RuntimeError("R02-Extended refuses final_test=True")
    return parsed


def _compute_train_yield_stats(
    train_rsmis: Sequence[str], train_yields: Sequence[float]
) -> Dict[str, Any]:
    """Summarize yield distribution strictly on optimization training rows."""
    ys = np.asarray(train_yields, dtype=np.float64)
    df = pd.DataFrame(
        {
            "additive": [extract_bh_additive_smiles(r) for r in train_rsmis],
            "y": ys,
        }
    )
    per_add: Dict[str, Dict[str, float]] = {}
    add_means: List[float] = []
    for add, grp in df.groupby("additive", sort=True):
        vals = grp["y"].to_numpy(dtype=np.float64)
        mu = float(np.mean(vals))
        add_means.append(mu)
        per_add[str(add)] = {
            "n": int(vals.size),
            "mean": mu,
            "std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return {
        "n_train_rows": int(ys.size),
        "overall_mean": float(np.mean(ys)),
        "overall_std": float(np.std(ys, ddof=1)) if ys.size > 1 else 0.0,
        "overall_min": float(np.min(ys)),
        "overall_max": float(np.max(ys)),
        "overall_median": float(np.median(ys)),
        "overall_q10": float(np.quantile(ys, 0.10)),
        "overall_q90": float(np.quantile(ys, 0.90)),
        "add_mean_min": float(min(add_means)) if add_means else float("nan"),
        "add_mean_max": float(max(add_means)) if add_means else float("nan"),
        "add_mean_median": float(np.median(add_means)) if add_means else float("nan"),
        "add_mean_std": (
            float(np.std(add_means, ddof=1)) if len(add_means) > 1 else 0.0
        ),
        "per_additive": per_add,
    }


def _export_fold_reference(
    args, split_name: str, fold: int, ref_dir: str
) -> Dict[str, Any]:
    """Export clean train-only reference JSON for one (split, fold)."""
    dummy_out = os.path.join(ref_dir, "_tmp")
    ref_args = _build_single_run_args(args, split_name, fold, int(args.seeds[0]), dummy_out)
    pool, test_ds = _load_outer_pool_and_test(ref_args.input)
    split_info = _select_split_indices(ref_args, pool, test_ds, is_bh_ood=True)
    tr_idx = list(split_info["train_indices"])
    ev_idx = list(split_info["eval_indices"])
    tr_rsmis = [pool.rsmi[i] for i in tr_idx]
    ev_rsmis = [split_info["eval_base"].rsmi[i] for i in ev_idx]
    tr_yields = [float(pool.y[i]) for i in tr_idx]

    tr_adds = sorted({extract_bh_additive_smiles(r) for r in tr_rsmis})
    ev_adds = sorted({extract_bh_additive_smiles(r) for r in ev_rsmis})
    shared = sorted(set(tr_adds) & set(ev_adds))
    if shared:
        raise RuntimeError(
            "Leakage error: train/val additive overlap in %s fold %d: %s"
            % (split_name, fold, shared)
        )
    if set(tr_idx) & set(ev_idx):
        raise RuntimeError(
            "Leakage error: train/val row overlap in %s fold %d" % (split_name, fold)
        )

    payload: Dict[str, Any] = {
        "dataset": "bh_ood",
        "split_name": split_name,
        "evaluation_stage": split_info["eval_kind"],
        "final_test": False,
        "fold": int(fold),
        "n_folds": int(args.n_folds),
        "cv_seed": int(args.cv_seed),
        "smoke": bool(args.smoke),
        "n_train_rows": len(tr_idx),
        "n_eval_rows": len(ev_idx),
        "train_reaction_ids": [int(i) for i in tr_idx],
        "eval_reaction_ids": [int(i) for i in ev_idx],
        "train_reaction_smiles": tr_rsmis,
        "train_yields": tr_yields,
        "n_train_unique_additives": len(tr_adds),
        "n_eval_unique_additives": len(ev_adds),
        "train_unique_additives": tr_adds,
        "eval_unique_additives": ev_adds,
        "train_yield_stats": _compute_train_yield_stats(tr_rsmis, tr_yields),
        "fold_additives": {
            str(k): v for k, v in (split_info["fold_additives"] or {}).items()
        },
        "ood_overlap_audit": split_info["overlap_info"] or {},
        "zero_shared_additives_verified": True,
    }
    out_path = os.path.join(ref_dir, "ref_%s_fold%d.json" % (split_name, int(fold)))
    _atomic_json_dump(out_path, payload)
    return payload


def _validate_against_ref(
    pred_df: pd.DataFrame, expected_ref: Dict[str, Any]
) -> Tuple[bool, str]:
    if len(pred_df) != int(expected_ref["n_eval_rows"]):
        return (
            False,
            "n_eval %d != expected %d" % (len(pred_df), int(expected_ref["n_eval_rows"])),
        )
    obs_rids = sorted(int(r) for r in pred_df["reaction_id"].tolist())
    exp_rids = sorted(int(r) for r in expected_ref["eval_reaction_ids"])
    if obs_rids != exp_rids:
        return False, "eval reaction_id set mismatch vs clean reference"
    obs_adds = {
        canonicalize_smiles(extract_bh_additive_smiles(r)) or ""
        for r in pred_df["reaction_smiles"]
    }
    tr_adds = {canonicalize_smiles(s) or s for s in expected_ref["train_unique_additives"]}
    if obs_adds & tr_adds:
        return False, "train/val additive overlap detected in predictions"
    return True, "verified"


def _check_finite_pred_cols(pred_df: pd.DataFrame) -> Tuple[bool, str]:
    req_cols = {"reaction_id", "reaction_smiles", "true_yield", "predicted_yield"}
    if not req_cols.issubset(pred_df.columns):
        return False, "predictions.csv missing columns"
    for col in ("true_yield", "predicted_yield", "predicted_yield_det"):
        if col in pred_df.columns:
            vals = pred_df[col].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                return False, "non-finite values in %s" % col
    return True, "ok"


def validate_run_directory(
    run_dir: str,
    expected_split: str,
    expected_fold: int,
    expected_seed: int,
    expected_ref: Optional[Dict[str, Any]] = None,
    expected_params: int = 1453057,
    check_params: bool = True,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Verify completed run artifacts, leakage guards, and finite predictions."""
    pred_path = os.path.join(run_dir, "predictions.csv")
    sum_path = os.path.join(run_dir, "summary.json")
    split_path = os.path.join(run_dir, "split_metadata.json")
    for p in (pred_path, sum_path, split_path):
        if not os.path.isfile(p):
            return False, "missing required file: %s" % os.path.basename(p), {}

    with open(sum_path, "r", encoding="utf-8") as handle:
        summary = json.load(handle)
    with open(split_path, "r", encoding="utf-8") as handle:
        split_meta = json.load(handle)

    fusion_any = any(bool(summary.get(k, False)) for k in ("use_morgan", "use_physchem", "use_electronic"))
    checks = [
        (summary.get("status") == "success", "status != success"),
        (summary.get("experiment_id") == "M0", "experiment_id != M0"),
        (summary.get("dataset") == "bh_ood", "dataset != bh_ood"),
        (str(summary.get("split")) == str(expected_split), "split mismatch"),
        (int(summary.get("fold", -1)) == int(expected_fold), "fold mismatch"),
        (int(summary.get("seed", -1)) == int(expected_seed), "seed mismatch"),
        (not bool(split_meta.get("final_test", True)), "final_test is not False"),
        (split_meta.get("evaluation_stage") == "inner_val_grouped", "evaluation_stage != inner_val_grouped"),
        (bool(split_meta.get("zero_shared_additives_verified", False)), "zero_shared_additives_verified is False"),
        (float(summary.get("difference_loss_weight") or 0.0) == 0.0, "difference_loss_weight != 0.0"),
        (not fusion_any, "chemical fusion branch enabled"),
    ]
    if check_params:
        checks.append(
            (int(summary.get("trainable_parameters", -1)) == int(expected_params), "param count mismatch")
        )
    for ok, msg in checks:
        if not ok:
            return False, msg, summary

    pred_df = pd.read_csv(pred_path)
    ok_fin, msg_fin = _check_finite_pred_cols(pred_df)
    if not ok_fin:
        return False, msg_fin, summary
    if expected_ref is not None:
        ok_ref, msg_ref = _validate_against_ref(pred_df, expected_ref)
        if not ok_ref:
            return False, msg_ref, summary
    return True, "verified", summary


def _read_last_epoch(run_dir: str) -> int:
    hist_path = os.path.join(run_dir, "training_history.csv")
    if not os.path.isfile(hist_path):
        return 0
    try:
        df = pd.read_csv(hist_path, usecols=["epoch"])
        if df.empty:
            return 0
        return int(df["epoch"].max()) + 1
    except Exception:
        return 0


def _stage_reused_dir(src_dir: str, dst_dir: str) -> None:
    os.makedirs(dst_dir, exist_ok=True)
    for fname in sorted(os.listdir(src_dir)):
        src_p = os.path.join(src_dir, fname)
        if not os.path.isfile(src_p):
            continue
        if os.path.splitext(fname)[1].lower() not in ALLOWED_REUSE_EXTS:
            continue
        dst_p = os.path.join(dst_dir, fname)
        if not os.path.isfile(dst_p):
            shutil.copy2(src_p, dst_p)


def _init_manifest(
    matrix: Sequence[Dict[str, Any]],
    total_epochs: int,
    runs_root: str,
    provenance: Dict[str, Any],
) -> Dict[Tuple[str, int, int], Dict[str, Any]]:
    manifest: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    for row in matrix:
        key = _manifest_key(row["split"], row["fold"], row["seed"])
        rdir = _run_subdir(runs_root, row["split"], row["fold"], row["seed"])
        manifest[key] = {
            "dataset": row["dataset"],
            "split": row["split"],
            "fold": int(row["fold"]),
            "seed": int(row["seed"]),
            "phase": row["phase"],
            "source_origin": row["source_origin"],
            "config_fingerprint": "",
            "git_commit": provenance.get("git_commit", ""),
            "code_sha256": provenance.get("code_sha256", ""),
            "status": "pending",
            "current_epoch": 0,
            "total_epochs": int(total_epochs),
            "runtime_sec": float("nan"),
            "peak_gpu_memory_mb": float("nan"),
            "checkpoint_location": os.path.join(rdir, "last_state.pt"),
            "result_location": rdir,
            "error_message": "",
            "verification_status": "pending",
        }
    return manifest


def _save_manifest(out_dir: str, manifest: Dict[Tuple[str, int, int], Dict[str, Any]]) -> None:
    rows = [manifest[k] for k in sorted(manifest.keys())]
    _atomic_csv_dump(os.path.join(out_dir, "progress_manifest.csv"), pd.DataFrame(rows))
    _atomic_json_dump(
        os.path.join(out_dir, "progress_manifest.json"),
        {"runs": rows, "n_total": len(rows)},
    )


def _update_manifest_from_summary(
    entry: Dict[str, Any],
    status: str,
    ver_status: str,
    summary: Dict[str, Any],
    total_epochs: int,
    err_msg: str = "",
) -> None:
    entry["status"] = status
    entry["verification_status"] = ver_status
    entry["error_message"] = err_msg
    if summary:
        entry["config_fingerprint"] = str(summary.get("config_fingerprint", ""))
        if summary.get("git_commit"):
            entry["git_commit"] = str(summary.get("git_commit"))
        if summary.get("code_sha256"):
            entry["code_sha256"] = str(summary.get("code_sha256"))
        rt = summary.get("train_runtime_sec")
        entry["runtime_sec"] = float(rt) if rt is not None else float("nan")
        mem = summary.get("peak_gpu_memory_mb")
        entry["peak_gpu_memory_mb"] = float(mem) if mem is not None else float("nan")
        if status in ("completed_verified", "reused_verified"):
            entry["current_epoch"] = int(total_epochs)


def _sync_reused_r02_runs(
    args,
    runs_root: str,
    refs: Dict[Tuple[str, int], Dict[str, Any]],
    manifest: Dict[Tuple[str, int, int], Dict[str, Any]],
) -> None:
    reuse_dir = getattr(args, "reuse_r02_dir", None)
    for split_name, fold in REUSE_SPECS:
        ref = refs.get((split_name, fold))
        for seed in args.seeds:
            key = _manifest_key(split_name, fold, seed)
            entry = manifest[key]
            dst_dir = _run_subdir(runs_root, split_name, fold, seed)
            if not os.path.isfile(os.path.join(dst_dir, "predictions.csv")) and reuse_dir:
                cand_src = _run_subdir(os.path.join(reuse_dir, "runs"), split_name, fold, seed)
                if os.path.isdir(cand_src):
                    _stage_reused_dir(cand_src, dst_dir)
            if os.path.isfile(os.path.join(dst_dir, "predictions.csv")):
                ok, msg, summary = validate_run_directory(
                    dst_dir, split_name, fold, int(seed),
                    expected_ref=None if args.smoke else ref,
                    check_params=not args.smoke,
                )
                status = "reused_verified" if ok else "failed"
                _update_manifest_from_summary(
                    entry, status, msg, summary, int(args.epochs), "" if ok else msg
                )
            else:
                entry["status"] = "missing_reuse"
                entry["verification_status"] = "not found (provide --reuse-r02-dir)"


def _sync_existing_new_runs(
    args,
    runs_root: str,
    refs: Dict[Tuple[str, int], Dict[str, Any]],
    manifest: Dict[Tuple[str, int, int], Dict[str, Any]],
) -> None:
    drive_dir = getattr(args, "drive_sync_dir", None)
    for split_name, fold in list(PHASE_C_SPECS) + list(PHASE_D_SPECS):
        ref = refs.get((split_name, fold))
        for seed in args.seeds:
            key = _manifest_key(split_name, fold, seed)
            entry = manifest[key]
            rdir = _run_subdir(runs_root, split_name, fold, seed)
            if drive_dir and not os.path.isfile(os.path.join(rdir, "summary.json")):
                drv_rdir = _run_subdir(os.path.join(drive_dir, "runs"), split_name, fold, seed)
                if os.path.isfile(os.path.join(drv_rdir, "summary.json")):
                    _copy_no_pt_file_set(drv_rdir, rdir, exts=ALLOWED_REUSE_EXTS)
            if os.path.isfile(os.path.join(rdir, "summary.json")):
                ok, msg, summary = validate_run_directory(
                    rdir, split_name, fold, int(seed),
                    expected_ref=ref, check_params=not args.smoke,
                )
                if ok:
                    _update_manifest_from_summary(
                        entry, "completed_verified", msg, summary, int(args.epochs)
                    )
                    continue
            ep_done = _read_last_epoch(rdir)
            if ep_done > 0:
                entry["current_epoch"] = ep_done
                entry["status"] = "partial_interrupted"


def _execute_scheduled_runs(
    args,
    out_dir: str,
    runs_root: str,
    refs: Dict[Tuple[str, int], Dict[str, Any]],
    manifest: Dict[Tuple[str, int, int], Dict[str, Any]],
) -> List[Dict[str, Any]]:
    scheduled = _select_specs_for_phase(args.phase)
    summaries: List[Dict[str, Any]] = []
    for split_name, fold in scheduled:
        ref = refs[(split_name, fold)]
        for seed in args.seeds:
            key = _manifest_key(split_name, fold, seed)
            entry = manifest[key]
            if args.resume and entry["status"] == "completed_verified":
                print(
                    "[SKIP completed] %s fold%d seed%d" % (split_name, fold, int(seed)),
                    flush=True,
                )
                continue
            rdir = _run_subdir(runs_root, split_name, fold, seed)
            entry["status"] = "running"
            entry["error_message"] = ""
            _save_manifest(out_dir, manifest)
            print(
                "[RUN %s] %s fold%d seed%d -> %s"
                % (entry["phase"], split_name, fold, int(seed), rdir),
                flush=True,
            )
            try:
                run_args = _build_single_run_args(args, split_name, fold, int(seed), rdir)
                summary = run_experiment(run_args)
                ok, msg, verified_sum = validate_run_directory(
                    rdir, split_name, fold, int(seed),
                    expected_ref=ref, check_params=not args.smoke,
                )
                status = "completed_verified" if ok else "failed"
                _update_manifest_from_summary(
                    entry, status, msg, verified_sum or summary,
                    int(args.epochs), "" if ok else msg,
                )
                _save_manifest(out_dir, manifest)
                _sync_progress_to_drive(
                    out_dir,
                    getattr(args, "drive_sync_dir", None),
                    run_rel=os.path.relpath(rdir, out_dir),
                )
                if not ok:
                    raise RuntimeError(
                        "Post-run verification failed for %s fold%d seed%d: %s"
                        % (split_name, fold, int(seed), msg)
                    )
                summaries.append(verified_sum or summary)
            except Exception as exc:
                entry["status"] = "failed"
                entry["verification_status"] = "failed"
                entry["error_message"] = "%s: %s" % (type(exc).__name__, exc)
                entry["current_epoch"] = _read_last_epoch(rdir)
                _save_manifest(out_dir, manifest)
                traceback.print_exc()
                raise
    return summaries


def run_r02_extended(args) -> Dict[str, Any]:
    """Execute R02-Extended reference audit, training phases, and optional analysis."""
    _apply_smoke_overrides(args)
    out_dir = os.path.abspath(args.out)
    runs_root = os.path.join(out_dir, "runs")
    ref_dir = os.path.join(out_dir, "training_references")
    ana_dir = os.path.join(out_dir, "analysis")
    os.makedirs(runs_root, exist_ok=True)
    os.makedirs(ref_dir, exist_ok=True)

    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    provenance = get_git_provenance(repo_dir)
    device = _resolve_device(args.device)
    _atomic_json_dump(
        os.path.join(out_dir, "environment.json"),
        _collect_environment_info(device, provenance),
    )

    cfg_payload = {
        "task": "r02_extended_crossfold",
        "experiment_id": "M0",
        "dataset": "bh_ood",
        "splits": list(DEFAULT_SPLITS),
        "n_folds": int(args.n_folds),
        "cv_seed": int(args.cv_seed),
        "seeds": [int(s) for s in args.seeds],
        "final_test": False,
        "phase": args.phase,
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
        "reuse_r02_dir": getattr(args, "reuse_r02_dir", None),
        "cli_command": " ".join(sys.argv),
        "provenance": provenance,
    }
    _atomic_json_dump(os.path.join(out_dir, "config.json"), cfg_payload)

    refs: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for split_name in DEFAULT_SPLITS:
        for fold in range(int(args.n_folds)):
            rpath = os.path.join(ref_dir, "ref_%s_fold%d.json" % (split_name, fold))
            if args.phase == "analyze_only" and os.path.isfile(rpath):
                with open(rpath, "r", encoding="utf-8") as handle:
                    refs[(split_name, fold)] = json.load(handle)
            else:
                refs[(split_name, fold)] = _export_fold_reference(
                    args, split_name, fold, ref_dir
                )

    matrix = build_experiment_matrix(args.seeds)
    manifest = _init_manifest(matrix, int(args.epochs), runs_root, provenance)
    _sync_reused_r02_runs(args, runs_root, refs, manifest)
    _sync_existing_new_runs(args, runs_root, refs, manifest)
    _save_manifest(out_dir, manifest)
    _sync_progress_to_drive(out_dir, getattr(args, "drive_sync_dir", None))

    new_summaries = _execute_scheduled_runs(args, out_dir, runs_root, refs, manifest)
    analysis_summary = None
    if args.run_analysis or args.phase == "analyze_only":
        from analyze_r02_extended import analyze_r02_extended

        analysis_summary = analyze_r02_extended(
            runs_root=runs_root,
            ref_dir=ref_dir,
            out_dir=ana_dir,
            manifest_path=os.path.join(out_dir, "progress_manifest.csv"),
            strict_expected=int(args.strict_expected),
            smoke=bool(args.smoke),
        )
        if getattr(args, "drive_sync_dir", None):
            _copy_no_pt_file_set(ana_dir, os.path.join(args.drive_sync_dir, "analysis"))
            _sync_progress_to_drive(out_dir, args.drive_sync_dir)
    return {
        "out_dir": out_dir,
        "manifest_rows": len(manifest),
        "new_runs_completed": len(new_summaries),
        "analysis": analysis_summary,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run R02-Extended 18-run M0 cross-fold diagnostic (BH OOD test3 & test4)."
    )
    parser.add_argument("--data-root", type=str, default="Data/npz/bh")
    parser.add_argument(
        "--out", type=str, default="./logs/chemical_fusion/r02_extended_crossfold"
    )
    parser.add_argument(
        "--reuse-r02-dir",
        type=str,
        default=None,
        help="Optional path to existing R02 g16_additive_error_diagnosis directory.",
    )
    parser.add_argument(
        "--drive-sync-dir",
        type=str,
        default=None,
        help="Optional persistent dir (e.g. Google Drive) synced after every run (zero .pt).",
    )
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["all", "phase_c", "phase_d", "audit_only", "analyze_only"],
    )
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
    parser.add_argument("--run-analysis", action="store_true")
    parser.add_argument("--strict-expected", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-train-rows", type=int, default=120)
    parser.add_argument("--smoke-test-rows", type=int, default=32)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    res = run_r02_extended(args)
    print(
        "R02-Extended phase=%s done | manifest=%d | new_runs=%d -> %s"
        % (args.phase, res["manifest_rows"], res["new_runs_completed"], res["out_dir"])
    )


if __name__ == "__main__":
    main()
