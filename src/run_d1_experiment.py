"""Frozen 36-fit runner for D1 ([C3_H, C4_H, C5_H] isoxazole H residual) vs M0.

Matrix: 6 outer splits x 2 requested arms (M0, D1) x 3 paired seeds (42, 43, 44) = 36 fits:
  - bh/fullcv01_split70       (pooled 2,768, exclude 0, fit 2,768, test 1,187)
  - suzuki/split_1            (pooled 4,032, exclude 0, fit 4,032, test 1,728) [bypass -> M0]
  - bh_ood/test1              (pooled 3,058, exclude 1, fit 3,057, test   897)
  - bh_ood/test2              (pooled 3,056, exclude 1, fit 3,055, test   899)
  - bh_ood/test3              (pooled 3,059, exclude 1, fit 3,058, test   896)
  - bh_ood/test4              (pooled 3,056, exclude 1, fit 3,055, test   899)

Final outer-test evaluation is DISABLED by default and requires explicit ``--final-test``.
Smoke tests always run training-side subsets with ``final_test=False`` in ``smoke/``.
When ``--out`` points to Google Drive, every fit, audit, smoke, and analysis artifact is
written directly to Drive (zero ``.pt`` weights in exports/ZIPs). Resumable ``last_state.pt``
is written under ``<out>/_resume_state/`` and deleted ONLY after the completed fit's CSV/JSON
outputs pass independent read-back verification on Drive.
"""

import argparse
import hashlib
import json
import os
import sys
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import numpy as np
import pandas as pd

from d1_isoxazole_hydrogens import (
    D1_DESCRIPTOR_NAMES,
    D1IsoxazoleHExtractor,
    d1_schema_hash,
    extract_d1_for_dataset,
    resolve_d1_routing,
    scan_dataset_has_isoxazole,
)
from role_assignment import (
    BHRoleAssigner,
    SuzukiRoleAssigner,
    audit_dataset_roles,
    detect_ood_additive_overlap,
)
from run_chemical_fusion import (
    _collect_environment_info,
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
DEFAULT_ARMS: Tuple[str, ...] = ("M0", "D1")
REQUIRED_SPLITS: Tuple[Dict[str, Any], ...] = (
    {"dataset": "bh", "split": "fullcv01_split70", "rel_dir": "npz/bh/fullcv01_split70",
     "pooled": 2768, "exclude": 0, "fit": 2768, "test": 1187},
    {"dataset": "suzuki", "split": "split_1", "rel_dir": "processed/suzuki/npz/split_1",
     "pooled": 4032, "exclude": 0, "fit": 4032, "test": 1728},
    {"dataset": "bh_ood", "split": "test1", "rel_dir": "npz/bh/test1",
     "pooled": 3058, "exclude": 1, "fit": 3057, "test": 897},
    {"dataset": "bh_ood", "split": "test2", "rel_dir": "npz/bh/test2",
     "pooled": 3056, "exclude": 1, "fit": 3055, "test": 899},
    {"dataset": "bh_ood", "split": "test3", "rel_dir": "npz/bh/test3",
     "pooled": 3059, "exclude": 1, "fit": 3058, "test": 896},
    {"dataset": "bh_ood", "split": "test4", "rel_dir": "npz/bh/test4",
     "pooled": 3056, "exclude": 1, "fit": 3055, "test": 899},
)
REQUIRED_FIT_FILES: Tuple[str, ...] = (
    "summary.json",
    "config.json",
    "environment.json",
    "split_metadata.json",
    "predictions.csv",
    "training_history.csv",
    "console.log",
)
SKIP_MANIFEST_EXTS = frozenset({".pt", ".pth", ".tmp", ".zip"})


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_d1_matrix(
    data_folder: str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    arms: Sequence[str] = DEFAULT_ARMS,
    bh_cv_ids: Sequence[int] = (1,),
    suzuki_split_ids: Sequence[int] = (1,),
    bh_test_ids: Sequence[int] = (1, 2, 3, 4),
) -> List[Dict[str, Any]]:
    """Expand and validate the exact frozen 36-fit D1 matrix."""
    if list(bh_cv_ids) != [1] or list(suzuki_split_ids) != [1] or list(bh_test_ids) != [1, 2, 3, 4]:
        raise ValueError(
            "D1 frozen matrix requires bh_cv_ids=[1], suzuki_split_ids=[1], bh_test_ids=[1,2,3,4]; "
            "got bh=%s suzuki=%s ood=%s" % (list(bh_cv_ids), list(suzuki_split_ids), list(bh_test_ids))
        )
    if list(seeds) != list(DEFAULT_SEEDS):
        raise ValueError("D1 frozen matrix requires seeds=[42, 43, 44], got %s" % (list(seeds),))
    if list(arms) != list(DEFAULT_ARMS):
        raise ValueError("D1 frozen matrix requires arms=['M0', 'D1'], got %s" % (list(arms),))

    data_root = os.path.abspath(data_folder)
    rows: List[Dict[str, Any]] = []
    # Order per Section 5: on each split run M0 then D1 for seed 42, then 43, then 44.
    for spec in REQUIRED_SPLITS:
        input_dir = os.path.join(data_root, *spec["rel_dir"].split("/"))
        for seed in seeds:
            for req_arm in arms:
                routing = resolve_d1_routing(spec["dataset"], req_arm == "D1")
                rows.append(
                    {
                        "dataset": spec["dataset"],
                        "split": spec["split"],
                        "input_dir": input_dir,
                        "requested_arm": req_arm,
                        "effective_arm": routing["effective_arm"],
                        "d1_active": bool(routing["d1_active"]),
                        "seed": int(seed),
                        "expected_pooled": int(spec["pooled"]),
                        "expected_exclude": int(spec["exclude"]),
                        "expected_fit": int(spec["fit"]),
                        "expected_test": int(spec["test"]),
                    }
                )
    if len(rows) != 36:
        raise RuntimeError("Expected 36 matrix cells, got %d" % len(rows))
    return rows


def _npz_sample_id_check(input_dir: str) -> Dict[str, Any]:
    """Check disjoint sample_ids across train/valid/test when present in NPZ files."""
    seen: Dict[str, set] = {}
    for fn in ("train.npz", "valid.npz", "test.npz"):
        fp = os.path.join(input_dir, fn)
        if not os.path.isfile(fp):
            continue
        with np.load(fp, allow_pickle=True) as z:
            if "sample_ids" in z.files:
                seen[fn] = set(int(x) for x in np.asarray(z["sample_ids"]).tolist())
    if not seen:
        return {"has_sample_ids": False, "disjoint": None}
    pool_ids = seen.get("train.npz", set()) | seen.get("valid.npz", set())
    tr_va_overlap = len(seen.get("train.npz", set()) & seen.get("valid.npz", set()))
    pool_te_overlap = len(pool_ids & seen.get("test.npz", set()))
    return {
        "has_sample_ids": True,
        "train_valid_overlap": tr_va_overlap,
        "pool_test_overlap": pool_te_overlap,
        "disjoint": (tr_va_overlap == 0 and pool_te_overlap == 0),
    }


def _hash_split_inputs(input_dir: str) -> Dict[str, str]:
    hashes: Dict[str, str] = {}
    for fn in ("train.npz", "valid.npz", "test.npz"):
        fp = os.path.join(input_dir, fn)
        if os.path.isfile(fp):
            hashes[fn] = sha256_file(fp)
    return hashes


def _audit_one_split(spec: Dict[str, Any], data_root: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    input_dir = os.path.join(data_root, *spec["rel_dir"].split("/"))
    pool, test_ds = _load_outer_pool_and_test(input_dir)
    n_pooled = len(pool)
    n_test = len(test_ds)
    if n_pooled != spec["pooled"] or n_test != spec["test"]:
        raise RuntimeError(
            "Count mismatch for %s/%s: pooled=%d (exp %d), test=%d (exp %d)"
            % (spec["dataset"], spec["split"], n_pooled, spec["pooled"], n_test, spec["test"])
        )

    is_ood = spec["dataset"] == "bh_ood"
    overlap_info = None
    pool_indices = list(range(n_pooled))
    if is_ood:
        overlap_info = detect_ood_additive_overlap(pool.rsmi, test_ds.rsmi)
        excl = set(overlap_info["excluded_train_indices"])
        if len(excl) != spec["exclude"]:
            raise RuntimeError(
                "Exclusion mismatch for %s: found %d (exp %d)"
                % (spec["split"], len(excl), spec["exclude"])
            )
        pool_indices = [i for i in pool_indices if i not in excl]
    if len(pool_indices) != spec["fit"]:
        raise RuntimeError("Fit count mismatch for %s: %d != %d" % (spec["split"], len(pool_indices), spec["fit"]))

    id_check = _npz_sample_id_check(input_dir)
    if id_check["disjoint"] is False:
        raise RuntimeError("Sample ID overlap detected in %s: %s" % (spec["split"], id_check))

    desc_rows: List[Dict[str, Any]] = []
    d1_audit: Dict[str, Any]
    role_audit: Dict[str, Any]
    if spec["dataset"] in ("bh", "bh_ood"):
        ext = D1IsoxazoleHExtractor()
        tr_d1 = extract_d1_for_dataset(pool, pool_indices, extractor=ext, verify_graph_h=True)
        # Note: strictly yield-blind structure audit only; test yields are never read here.
        te_d1 = extract_d1_for_dataset(test_ds, list(range(n_test)), extractor=ext, verify_graph_h=True)
        tr_pats = {r["pattern_str"] for r in tr_d1["additive_rows"]}
        for part_name, dpack in (("train_fit", tr_d1), ("outer_test_structure_only", te_d1)):
            for r in dpack["additive_rows"]:
                row_out = {
                    "dataset": spec["dataset"], "split": spec["split"], "partition": part_name,
                    "pattern_seen_in_train": bool(r["pattern_str"] in tr_pats) if part_name != "train_fit" else True,
                }
                row_out.update(r)
                desc_rows.append(row_out)
        d1_audit = {
            "d1_active": True,
            "train_coverage_ratio": tr_d1["coverage_ratio"],
            "test_coverage_ratio": te_d1["coverage_ratio"],
            "train_unique_additives": tr_d1["n_unique_additives"],
            "test_unique_additives": te_d1["n_unique_additives"],
            "train_graph_h_verified_unique": tr_d1["n_graph_h_verified_unique"],
            "test_graph_h_verified_unique": te_d1["n_graph_h_verified_unique"],
            "train_patterns": sorted(tr_pats),
            "test_patterns_unseen_in_train": sorted(
                {r["pattern_str"] for r in te_d1["additive_rows"]} - tr_pats
            ),
        }
        bh_assigner = BHRoleAssigner(validate_structure=True, allow_reordered=True)
        role_audit = {
            "train_fit": audit_dataset_roles([pool.rsmi[i] for i in pool_indices], bh_assigner),
            "outer_test_structure_only": audit_dataset_roles(list(test_ds.rsmi), bh_assigner),
        }
    else:
        tr_scan = scan_dataset_has_isoxazole([pool.rsmi[i] for i in pool_indices])
        te_scan = scan_dataset_has_isoxazole(list(test_ds.rsmi))
        if tr_scan["has_isoxazole"] or te_scan["has_isoxazole"]:
            raise RuntimeError("Unexpected isoxazole in Suzuki split_1")
        d1_audit = {
            "d1_active": False,
            "bypass_reason": "suzuki_no_isoxazole_additive_fallback_to_m0",
            "train_scan": tr_scan,
            "test_scan": te_scan,
        }
        sm_assigner = SuzukiRoleAssigner()
        role_audit = {
            "train_fit": audit_dataset_roles([pool.rsmi[i] for i in pool_indices], sm_assigner),
            "outer_test_structure_only": audit_dataset_roles(list(test_ds.rsmi), sm_assigner),
        }

    # Check exact reaction-string disjointness across BH random too.
    rsmi_overlap = len(set(pool.rsmi[i] for i in pool_indices) & set(test_ds.rsmi))
    summary = {
        "dataset": spec["dataset"],
        "split": spec["split"],
        "input_dir": input_dir,
        "input_hashes": _hash_split_inputs(input_dir),
        "n_pooled": n_pooled,
        "n_excluded": spec["exclude"],
        "n_fit": len(pool_indices),
        "n_test": n_test,
        "sample_id_check": id_check,
        "train_test_exact_rsmi_overlap": rsmi_overlap,
        "ood_overlap_audit": overlap_info,
        "d1_audit": d1_audit,
        "role_audit": role_audit,
    }
    return summary, desc_rows


def run_preflight_audit(args, out_dir: str, provenance: Dict[str, Any]) -> Dict[str, Any]:
    """Audit all six splits, input hashes, exclusions, D1 descriptors, and Suzuki bypass."""
    audit_dir = os.path.join(out_dir, "audit")
    os.makedirs(audit_dir, exist_ok=True)
    data_root = os.path.abspath(args.data_folder)
    split_audits: List[Dict[str, Any]] = []
    all_desc_rows: List[Dict[str, Any]] = []
    for spec in REQUIRED_SPLITS:
        sa, drows = _audit_one_split(spec, data_root)
        split_audits.append(sa)
        all_desc_rows.extend(drows)

    frozen_manifest = {
        "experiment": "d1_isoxazole_hydrogens",
        "arms": list(DEFAULT_ARMS),
        "descriptor_order": list(D1_DESCRIPTOR_NAMES),
        "d1_schema_hash": d1_schema_hash(),
        "seeds": list(DEFAULT_SEEDS),
        "matrix_size": 36,
        "recipe": {
            "encoder": "dmpnn",
            "hidden": int(args.hidden),
            "depth": int(args.depth),
            "dropout": float(args.dropout),
            "batch_size": int(args.batch_size),
            "epochs": int(args.epochs),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "lr_milestones": [int(m) for m in args.lr_milestones],
            "lr_gamma": float(args.lr_gamma),
            "checkpoint_select": "last",
            "mc_passes": int(args.mc_passes),
            "clip_predictions": True,
        },
        "provenance": provenance,
        "splits": split_audits,
    }
    manifest_bytes = json.dumps(frozen_manifest, sort_keys=True, default=str).encode("utf-8")
    frozen_manifest["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    _atomic_json_dump(os.path.join(audit_dir, "split_and_d1_audit.json"), frozen_manifest)
    _atomic_csv_dump(os.path.join(audit_dir, "d1_descriptor_table.csv"), pd.DataFrame(all_desc_rows))
    return frozen_manifest


def _build_arm_args(
    args,
    dataset: str,
    split_name: str,
    input_dir: str,
    req_arm: str,
    seed: int,
    run_dir: str,
    resume_state_path: str,
    final_test: bool,
    smoke: bool,
) -> argparse.Namespace:
    argv = [
        "--experiment-id", "M0",
        "--dataset", dataset,
        "--input", input_dir,
        "--out", run_dir,
        "--split-name", split_name,
        "--preset", "d1_final" if final_test else "d1_smoke",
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
        "--device", str(args.device),
        "--fold", "0",
        "--n-folds", "3",
        "--cv-seed", "42",
        "--mc-passes", str(int(args.mc_passes)),
        "--checkpoint-every", str(int(args.checkpoint_every)),
        "--log-every", str(int(args.log_every)),
        "--d1-requested-arm", req_arm,
        "--last-state-path", resume_state_path,
        "--skip-save-final-model",
    ]
    if req_arm == "D1":
        argv.append("--d1-isoxazole-h")
    if final_test:
        argv.append("--final-test")
    if args.resume:
        argv.append("--resume")
    if smoke:
        argv.extend([
            "--smoke",
            "--smoke-train-rows", str(int(args.smoke_train_rows)),
            "--smoke-test-rows", str(int(args.smoke_test_rows)),
        ])
    parsed = build_cf_parser().parse_args(argv)
    if smoke:
        parsed.epochs = min(parsed.epochs, 2)
        parsed.batch_size = min(parsed.batch_size, 32)
        parsed.hidden = min(parsed.hidden, 32)
        parsed.mc_passes = min(parsed.mc_passes, 2)
        parsed.checkpoint_every = 1
        parsed.log_every = 1
    return parsed


def verify_completed_fit_outputs(
    run_dir: str, expected_epochs: int, expected_eval_rows: Optional[int] = None
) -> Dict[str, Any]:
    """Read back and validate every required artifact on disk/Drive before deleting resume state."""
    for fn in REQUIRED_FIT_FILES:
        fp = os.path.join(run_dir, fn)
        if not os.path.isfile(fp) or os.path.getsize(fp) == 0:
            raise RuntimeError("Missing or empty required fit output: %s" % fp)

    with open(os.path.join(run_dir, "summary.json"), "r", encoding="utf-8") as handle:
        summary = json.load(handle)
    if summary.get("status") != "success":
        raise RuntimeError("Fit summary status != success in %s: %s" % (run_dir, summary.get("status")))

    hist = pd.read_csv(os.path.join(run_dir, "training_history.csv"))
    if len(hist) != int(expected_epochs):
        raise RuntimeError(
            "Incomplete training_history.csv in %s: %d != %d epochs" % (run_dir, len(hist), expected_epochs)
        )

    preds = pd.read_csv(os.path.join(run_dir, "predictions.csv"))
    if expected_eval_rows is not None and len(preds) != int(expected_eval_rows):
        raise RuntimeError(
            "Prediction row count mismatch in %s: %d != %d" % (run_dir, len(preds), expected_eval_rows)
        )
    for col in ("true_yield", "predicted_yield", "predicted_yield_det"):
        vals = preds[col].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise RuntimeError("Non-finite values in %s column %s" % (run_dir, col))
    return summary


def _safe_remove_resume_state(resume_path: str) -> None:
    if os.path.isfile(resume_path):
        os.unlink(resume_path)
    parent = os.path.dirname(resume_path)
    if os.path.isdir(parent) and not os.listdir(parent):
        try:
            os.rmdir(parent)
        except OSError:
            pass


def _verify_pair_alignment(m0_sum: Dict[str, Any], d1_sum: Dict[str, Any], split: str, seed: int) -> Dict[str, Any]:
    """Verify paired M0 vs D1 shared init weights hash, batch order hash, and param counts."""
    init_match = (
        bool(m0_sum.get("shared_weights_hash"))
        and m0_sum.get("shared_weights_hash") == d1_sum.get("shared_weights_hash")
    )
    order_match = (
        bool(m0_sum.get("first_epoch_row_order_hash"))
        and m0_sum.get("first_epoch_row_order_hash") == d1_sum.get("first_epoch_row_order_hash")
    )
    d1_active = bool(d1_sum.get("d1_active", False))
    d1_params = int(d1_sum.get("d1_param_count", 0))
    grad_ok = (
        (d1_sum.get("d1_proj_grad_norm_ep0") is not None and float(d1_sum["d1_proj_grad_norm_ep0"]) > 0.0)
        if d1_active
        else (d1_params == 0)
    )
    updated_ok = bool(d1_sum.get("d1_proj_updated", False)) if d1_active else (d1_params == 0)
    res = {
        "split": split,
        "seed": int(seed),
        "shared_weights_hash_match": init_match,
        "first_epoch_row_order_match": order_match,
        "d1_active": d1_active,
        "d1_param_count": d1_params,
        "m0_trainable_params": int(m0_sum.get("trainable_parameters", 0)),
        "d1_trainable_params": int(d1_sum.get("trainable_parameters", 0)),
        "d1_proj_grad_norm_ep0": d1_sum.get("d1_proj_grad_norm_ep0"),
        "d1_proj_weight_norm_last": d1_sum.get("d1_proj_weight_norm_last"),
        "d1_grad_ok": grad_ok,
        "d1_updated_ok": updated_ok,
    }
    if not (init_match and order_match):
        raise RuntimeError("Pair init/order mismatch on %s seed %d: %s" % (split, seed, res))
    if d1_active and not (grad_ok and updated_ok):
        raise RuntimeError("D1 projection did not receive nonzero grad/update on %s seed %d: %s" % (split, seed, res))
    return res


def run_smoke_phase(args, out_dir: str) -> Dict[str, Any]:
    """Run 2-epoch training-side smoke tests (final_test=False) across BH random, Suzuki, BH OOD."""
    smoke_dir = os.path.join(out_dir, "smoke")
    os.makedirs(smoke_dir, exist_ok=True)
    data_root = os.path.abspath(args.data_folder)
    smoke_specs = (
        ("bh", "fullcv01_split70", "npz/bh/fullcv01_split70"),
        ("suzuki", "split_1", "processed/suzuki/npz/split_1"),
        ("bh_ood", "test3", "npz/bh/test3"),
    )
    pair_checks: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []
    for ds, sname, rel in smoke_specs:
        inp = os.path.join(data_root, *rel.split("/"))
        by_arm: Dict[str, Dict[str, Any]] = {}
        for req_arm in DEFAULT_ARMS:
            rdir = os.path.join(smoke_dir, ds, sname, req_arm, "seed42")
            lsp = os.path.join(out_dir, "_resume_state", "smoke", ds, sname, req_arm, "seed42", "last_state.pt")
            sargs = _build_arm_args(
                args, ds, sname, inp, req_arm, 42, rdir, lsp, final_test=False, smoke=True
            )
            run_experiment(sargs)
            verified = verify_completed_fit_outputs(rdir, expected_epochs=min(int(args.epochs), 2))
            _safe_remove_resume_state(lsp)
            by_arm[req_arm] = verified
            summaries.append(verified)
        pair_checks.append(_verify_pair_alignment(by_arm["M0"], by_arm["D1"], sname, 42))

    report = {"final_test": False, "n_runs": len(summaries), "pair_checks": pair_checks, "summaries": summaries}
    _atomic_json_dump(os.path.join(smoke_dir, "smoke_report.json"), report)
    return report


def _update_progress_manifest(out_dir: str, rows: List[Dict[str, Any]], pair_checks: List[Dict[str, Any]]) -> None:
    _atomic_csv_dump(os.path.join(out_dir, "progress_manifest.csv"), pd.DataFrame(rows))
    n_ok = sum(1 for r in rows if r.get("status") == "success")
    n_fail = sum(1 for r in rows if r.get("status") == "failed")
    _atomic_json_dump(
        os.path.join(out_dir, "progress_manifest.json"),
        {
            "total_expected": 36,
            "completed_success": n_ok,
            "failed": n_fail,
            "remaining": 36 - n_ok - n_fail,
            "pair_checks": pair_checks,
            "rows": rows,
        },
    )


def run_final_phase(args, out_dir: str) -> Dict[str, Any]:
    """Run all 36 frozen outer-test fits writing directly to ``out_dir`` (Drive)."""
    if not args.final_test:
        raise RuntimeError(
            "Outer-test evaluation is disabled by default; pass --final-test explicitly for the frozen 36-fit matrix."
        )
    matrix = resolve_d1_matrix(
        args.data_folder,
        seeds=args.seeds,
        arms=args.arms,
        bh_cv_ids=args.bh_cv_ids,
        suzuki_split_ids=args.suzuki_split_ids,
        bh_test_ids=args.bh_test_ids,
    )
    outer_root = os.path.join(out_dir, "outer_test")
    resume_root = os.path.join(out_dir, "_resume_state")
    os.makedirs(outer_root, exist_ok=True)
    os.makedirs(resume_root, exist_ok=True)

    progress_rows: List[Dict[str, Any]] = []
    pair_checks: List[Dict[str, Any]] = []
    pair_cache: Dict[Tuple[str, str, int], Dict[str, Any]] = {}

    for idx, cell in enumerate(matrix, start=1):
        ds, sp, req_arm, seed = cell["dataset"], cell["split"], cell["requested_arm"], int(cell["seed"])
        run_dir = os.path.join(outer_root, ds, sp, req_arm, "seed%d" % seed)
        lsp = os.path.join(resume_root, ds, sp, req_arm, "seed%d" % seed, "last_state.pt")
        fargs = _build_arm_args(
            args, ds, sp, cell["input_dir"], req_arm, seed, run_dir, lsp, final_test=True, smoke=False
        )
        try:
            run_experiment(fargs)
            verified = verify_completed_fit_outputs(
                run_dir, expected_epochs=int(args.epochs), expected_eval_rows=int(cell["expected_test"])
            )
            _safe_remove_resume_state(lsp)
            if req_arm == "M0":
                pair_cache[(ds, sp, seed, "M0")] = verified
            else:
                pair_cache[(ds, sp, seed, "D1")] = verified
                if (ds, sp, seed, "M0") in pair_cache:
                    pc = _verify_pair_alignment(pair_cache[(ds, sp, seed, "M0")], verified, sp, seed)
                    pair_checks.append(pc)
            row = dict(cell)
            row.update({
                "status": "success",
                "error": "",
                "r2": verified.get("r2"),
                "r2_det": verified.get("r2_det"),
                "mae": verified.get("mae"),
                "rmse": verified.get("rmse"),
                "trainable_parameters": verified.get("trainable_parameters"),
                "d1_param_count": verified.get("d1_param_count"),
                "train_runtime_sec": verified.get("train_runtime_sec"),
                "peak_gpu_memory_mb": verified.get("peak_gpu_memory_mb"),
                "shared_weights_hash": verified.get("shared_weights_hash"),
                "first_epoch_row_order_hash": verified.get("first_epoch_row_order_hash"),
                "run_dir": run_dir,
            })
            progress_rows.append(row)
            print("[%02d/36] DONE %s/%s %s seed=%d R2=%s" % (
                idx, ds, sp, req_arm, seed,
                "n/a" if verified.get("r2") is None else "%.4f" % verified["r2"],
            ), flush=True)
        except Exception as exc:
            os.makedirs(run_dir, exist_ok=True)
            with open(os.path.join(run_dir, "error.log"), "w", encoding="utf-8") as handle:
                handle.write(traceback.format_exc())
            row = dict(cell)
            row.update({"status": "failed", "error": "%s: %s" % (type(exc).__name__, exc), "run_dir": run_dir})
            progress_rows.append(row)
            print("[%02d/36] FAIL %s/%s %s seed=%d: %s" % (idx, ds, sp, req_arm, seed, exc), flush=True)
        _update_progress_manifest(out_dir, progress_rows, pair_checks)

    return {"completed_success": sum(1 for r in progress_rows if r["status"] == "success"), "rows": progress_rows}


def build_file_manifest_and_zip(out_dir: str, zip_name: str) -> Dict[str, Any]:
    """Write SHA-256 manifest and verified ZIP excluding ``_resume_state/`` and all ``.pt`` files."""
    manifest_rows: List[Dict[str, Any]] = []
    zip_path = os.path.join(out_dir, zip_name)
    file_paths: List[Tuple[str, str]] = []
    for root, dirs, files in os.walk(out_dir):
        dirs[:] = sorted(d for d in dirs if d != "_resume_state")
        for fn in sorted(files):
            ext = os.path.splitext(fn)[1].lower()
            if ext in SKIP_MANIFEST_EXTS or fn in ("file_manifest.csv", "file_manifest.json"):
                continue
            fp = os.path.join(root, fn)
            rel = os.path.relpath(fp, out_dir).replace("\\", "/")
            file_paths.append((fp, rel))
            manifest_rows.append({"rel_path": rel, "size_bytes": int(os.path.getsize(fp)), "sha256": sha256_file(fp)})

    _atomic_csv_dump(os.path.join(out_dir, "file_manifest.csv"), pd.DataFrame(manifest_rows))
    _atomic_json_dump(
        os.path.join(out_dir, "file_manifest.json"),
        {"n_files": len(manifest_rows), "files": manifest_rows},
    )
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp, rel in file_paths:
            zf.write(fp, arcname=rel)
        for mname in ("file_manifest.csv", "file_manifest.json"):
            zf.write(os.path.join(out_dir, mname), arcname=mname)

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError("ZIP integrity check failed on member: %s" % bad)
        pt_members = [n for n in zf.namelist() if os.path.splitext(n)[1].lower() in (".pt", ".pth")]
        if pt_members:
            raise RuntimeError("Forbidden weight files found in ZIP: %s" % pt_members)
    return {
        "n_files": len(manifest_rows),
        "zip_path": zip_path,
        "zip_size_bytes": int(os.path.getsize(zip_path)),
        "zip_sha256": sha256_file(zip_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run frozen 36-fit D1 isoxazole H benchmark vs M0.")
    parser.add_argument("--data-folder", type=str, default="./Data")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--phase", type=str, default="audit",
                        choices=["audit", "smoke", "final", "all", "analyze"])
    parser.add_argument("--bh-cv-ids", type=int, nargs="+", default=[1])
    parser.add_argument("--suzuki-split-ids", type=int, nargs="+", default=[1])
    parser.add_argument("--bh-test-ids", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--arms", type=str, nargs="+", default=list(DEFAULT_ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--final-test", action="store_true")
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
    parser.add_argument("--smoke-train-rows", type=int, default=64)
    parser.add_argument("--smoke-test-rows", type=int, default=32)
    parser.add_argument("--zip-name", type=str, default="d1_isoxazole_hydrogens.zip")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    provenance = get_git_provenance(repo_dir)
    device = _resolve_device(args.device)
    _atomic_json_dump(os.path.join(out_dir, "environment.json"), _collect_environment_info(device, provenance))
    _atomic_json_dump(
        os.path.join(out_dir, "runner_config.json"),
        {"cli_command": " ".join(sys.argv), "args": vars(args), "provenance": provenance},
    )

    if args.phase in ("audit", "all"):
        run_preflight_audit(args, out_dir, provenance)
    if args.phase in ("smoke", "all"):
        run_smoke_phase(args, out_dir)
    if args.phase in ("final", "all"):
        run_final_phase(args, out_dir)
    if args.phase in ("analyze", "all"):
        from analyze_d1 import analyze_d1_experiment

        analyze_d1_experiment(out_dir)
        build_file_manifest_and_zip(out_dir, args.zip_name)


if __name__ == "__main__":
    main()
