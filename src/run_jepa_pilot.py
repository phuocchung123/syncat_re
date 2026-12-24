"""Entry point for the SynCat additive-response study and conditional JEPA pilot.

Supports four explicit stages (NO force-pass flag exists):
  - ``feasibility``: Lock BH Test 3 fold 0, run deterministic CPU Stage 1 probe,
                     save split/probe evidence, recompute and verify gate.
  - ``smoke``:       Validate Stage 1 PASS from saved evidence, fit frozen J1
                     targets on the complete 11x180 optimization table, run a
                     2-epoch CPU smoke test of M0 and J1 in a separate dir.
  - ``pilot``:       Validate Stage 1 PASS from saved evidence, fit/save frozen
                     J1 target encoder, run 6 paired CUDA fits (M0 then J1 for
                     seeds 42, 43, 44), sync non-weight artifacts after every fit.
  - ``analyze``:     Verify and recompute all metrics from saved predictions,
                     generate plots/tables, build SHA-256 manifest and ZIP
                     (excluding weights), and verify Drive copies if enabled.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from analyze_additive_errors import _atomic_csv_dump, _atomic_json_dump  # noqa: E402
from analyze_jepa_pilot import analyze_jepa_pilot  # noqa: E402
from jepa_auxiliary import (  # noqa: E402
    JEPA_LOSS_WEIGHT,
    JEPA_VAR_EPS,
    JEPA_VAR_FLOOR,
    JEPA_VAR_WEIGHT,
    fit_frozen_jepa_targets,
    load_frozen_jepa_targets,
)
from jepa_feasibility import (  # noqa: E402
    CV_FOLD,
    CV_N_FOLDS,
    CV_SEED,
    PROTOCOL_VERSION,
    compute_protocol_hash,
    evaluate_stage1_gate_from_saved_files,
    lock_and_audit_bh_test3_split,
    run_stage1_feasibility,
)
from run_chemical_fusion import (  # noqa: E402
    _collect_environment_info,
    build_parser as build_cf_parser,
    run_experiment,
)
from run_role_aware import _resolve_device, get_git_provenance  # noqa: E402

PILOT_SEEDS: Tuple[int, ...] = (42, 43, 44)
WEIGHT_EXTS = frozenset({".pt", ".pth", ".ckpt", ".safetensors"})
ALLOWED_EXPORT_EXTS = frozenset({".csv", ".json", ".log", ".md", ".png", ".pdf", ".txt", ".npz", ".ipynb"})
DEFAULT_ZIP_NAME = "jepa_additive_response_artifacts.zip"


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _should_export(path: str, exclude_zip_name: Optional[str] = None) -> bool:
    name = os.path.basename(path)
    ext = os.path.splitext(name)[1].lower()
    if ext in WEIGHT_EXTS:
        return False
    if exclude_zip_name and name == exclude_zip_name:
        return False
    if name.endswith(".zip"):
        return False
    return ext in ALLOWED_EXPORT_EXTS


def sync_dir_no_weights(src_dir: str, dst_dir: Optional[str]) -> int:
    """Copy non-weight artifacts from ``src_dir`` to ``dst_dir`` preserving layout."""
    if not dst_dir or not os.path.isdir(src_dir):
        return 0
    os.makedirs(dst_dir, exist_ok=True)
    copied = 0
    for root, _, files in os.walk(src_dir):
        rel = os.path.relpath(root, src_dir)
        target_root = dst_dir if rel == "." else os.path.join(dst_dir, rel)
        for fname in sorted(files):
            src_p = os.path.join(root, fname)
            if not _should_export(src_p):
                continue
            dst_p = os.path.join(target_root, fname)
            os.makedirs(target_root, exist_ok=True)
            if (
                not os.path.isfile(dst_p)
                or os.path.getsize(dst_p) != os.path.getsize(src_p)
                or _file_sha256(dst_p) != _file_sha256(src_p)
            ):
                shutil.copy2(src_p, dst_p)
                copied += 1
    return copied


def _collect_manifest_entries(out_abs: str, zip_name: str) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for root, _, files in os.walk(out_abs):
        for fname in sorted(files):
            full_p = os.path.join(root, fname)
            rel_p = os.path.relpath(full_p, out_abs).replace("\\", "/")
            if rel_p in ("artifact_manifest.json", "artifact_manifest.csv"):
                continue
            if not _should_export(full_p, exclude_zip_name=zip_name):
                continue
            entries.append(
                {
                    "relative_path": rel_p,
                    "size_bytes": int(os.path.getsize(full_p)),
                    "sha256": _file_sha256(full_p),
                }
            )
    entries.sort(key=lambda r: r["relative_path"])
    return entries


def _write_and_verify_zip(
    out_abs: str,
    entries: List[Dict[str, Any]],
    manifest_path: str,
    manifest_csv_path: str,
    zip_name: str,
) -> str:
    zip_path = os.path.join(out_abs, zip_name)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in entries:
            zf.write(os.path.join(out_abs, item["relative_path"]), arcname=item["relative_path"])
        zf.write(manifest_path, arcname="artifact_manifest.json")
        zf.write(manifest_csv_path, arcname="artifact_manifest.csv")
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError("ZIP integrity test failed on member: %s" % bad)
        names = zf.namelist()
        bad_weights = [n for n in names if os.path.splitext(n)[1].lower() in WEIGHT_EXTS]
        if bad_weights:
            raise RuntimeError("Weight files unexpectedly present in ZIP: %s" % bad_weights)
        if zip_name in names:
            raise RuntimeError("ZIP unexpectedly contains itself: %s" % zip_name)
    return zip_path


def _verify_drive_copy(
    out_abs: str,
    drive_sync_dir: str,
    entries: List[Dict[str, Any]],
    zip_path: str,
    zip_name: str,
) -> List[str]:
    sync_dir_no_weights(out_abs, drive_sync_dir)
    drive_zip = os.path.join(drive_sync_dir, zip_name)
    shutil.copy2(zip_path, drive_zip)
    mismatches: List[str] = []
    for item in entries:
        drv_p = os.path.join(drive_sync_dir, item["relative_path"])
        if not os.path.isfile(drv_p):
            mismatches.append("missing:%s" % item["relative_path"])
        elif os.path.getsize(drv_p) != item["size_bytes"]:
            mismatches.append("size:%s" % item["relative_path"])
        elif _file_sha256(drv_p) != item["sha256"]:
            mismatches.append("sha256:%s" % item["relative_path"])
    if _file_sha256(drive_zip) != _file_sha256(zip_path):
        mismatches.append("sha256:%s" % zip_name)
    if mismatches:
        raise RuntimeError("Drive copy verification failed: %s" % mismatches[:10])
    return mismatches


def build_manifest_and_zip(
    out_dir: str,
    drive_sync_dir: Optional[str] = None,
    zip_name: str = DEFAULT_ZIP_NAME,
    extra_files: Optional[Sequence[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """Build SHA-256 manifest, integrity-tested ZIP (no weights/self), and verify Drive."""
    out_abs = os.path.abspath(out_dir)
    for src_p, rel_dst in extra_files or ():
        if os.path.isfile(src_p) and _should_export(src_p):
            dst_p = os.path.join(out_abs, rel_dst)
            os.makedirs(os.path.dirname(dst_p), exist_ok=True)
            shutil.copy2(src_p, dst_p)

    manifest_path = os.path.join(out_abs, "artifact_manifest.json")
    manifest_csv_path = os.path.join(out_abs, "artifact_manifest.csv")
    entries = _collect_manifest_entries(out_abs, zip_name)
    manifest = {
        "n_files": len(entries),
        "weights_excluded": True,
        "zip_name": zip_name,
        "files": entries,
    }
    _atomic_json_dump(manifest_path, manifest)
    _atomic_csv_dump(manifest_csv_path, pd.DataFrame(entries))
    zip_path = _write_and_verify_zip(out_abs, entries, manifest_path, manifest_csv_path, zip_name)

    drive_verified = False
    mismatches: List[str] = []
    if drive_sync_dir:
        mismatches = _verify_drive_copy(out_abs, drive_sync_dir, entries, zip_path, zip_name)
        drive_verified = True

    return {
        "manifest_path": manifest_path,
        "zip_path": zip_path,
        "zip_sha256": _file_sha256(zip_path),
        "zip_size_bytes": int(os.path.getsize(zip_path)),
        "n_files": len(entries),
        "drive_verified": drive_verified,
        "mismatches": mismatches,
    }


def _require_stage1_pass(out_dir: str, expected_commit: Optional[str]) -> Dict[str, Any]:
    s1_dir = os.path.join(os.path.abspath(out_dir), "stage1")
    split_audit_path = os.path.join(os.path.abspath(out_dir), "split", "split_audit.json")
    passed, reasons, recomp = evaluate_stage1_gate_from_saved_files(
        s1_dir,
        split_audit_path=split_audit_path,
        expected_commit=expected_commit,
        expected_protocol_hash=compute_protocol_hash(),
    )
    if not passed:
        raise RuntimeError(
            "Stage 1 PASS gate NOT satisfied; refusing Stage 2 execution. Reasons: %s"
            % (reasons,)
        )
    with open(os.path.join(s1_dir, "gate.json"), "r", encoding="utf-8") as fh:
        gate = json.load(fh)
    return {"gate": gate, "recomputed": recomp, "stage1_dir": s1_dir, "split_audit_path": split_audit_path}


def _build_pilot_arm_args(
    args,
    arm: str,
    seed: int,
    run_dir: str,
    target_dir: str,
    gate_dir: str,
    expected_commit: str,
    smoke: bool = False,
) -> argparse.Namespace:
    jepa_w = float(JEPA_LOSS_WEIGHT) if arm == "J1" else 0.0
    argv = [
        "--experiment-id", "M0",
        "--dataset", "bh_ood",
        "--input", args.input,
        "--out", run_dir,
        "--split-name", "test3",
        "--preset", "jepa_" + arm.lower(),
        "--encoder", "dmpnn",
        "--hidden", str(int(args.smoke_hidden if smoke else args.hidden)),
        "--depth", str(int(args.depth)),
        "--dropout", str(float(args.dropout)),
        "--epochs", str(int(2 if smoke else args.epochs)),
        "--batch-size", str(int(args.batch_size)),
        "--lr", str(float(args.lr)),
        "--weight-decay", str(float(args.weight_decay)),
        "--lr-milestones", *[str(int(m)) for m in args.lr_milestones],
        "--lr-gamma", str(float(args.lr_gamma)),
        "--seed", str(int(seed)),
        "--device", "cpu" if smoke else args.device,
        "--fold", str(CV_FOLD),
        "--n-folds", str(CV_N_FOLDS),
        "--cv-seed", str(CV_SEED),
        "--mc-passes", str(int(2 if smoke else args.mc_passes)),
        "--difference-loss-weight", "0.0",
        "--jepa-aux-weight", str(jepa_w),
        "--jepa-var-weight", str(JEPA_VAR_WEIGHT),
        "--jepa-var-floor", str(JEPA_VAR_FLOOR),
        "--jepa-var-eps", str(JEPA_VAR_EPS),
        "--jepa-arm-label", arm,
        "--jepa-expected-commit", expected_commit,
        "--checkpoint-every", str(1 if smoke else int(args.checkpoint_every)),
        "--log-every", str(1 if smoke else int(args.log_every)),
    ]
    if arm == "J1":
        argv.extend(["--jepa-target-dir", target_dir, "--jepa-gate-path", gate_dir])
    if args.resume and not smoke:
        argv.append("--resume")
    parsed = build_cf_parser().parse_args(argv)
    if parsed.final_test:
        raise RuntimeError("JEPA pilot refuses final_test=True")
    return parsed


def _prepare_and_verify_target_encoder(args, target_dir: str, gate_info: Dict[str, Any]) -> Any:
    lock = lock_and_audit_bh_test3_split(
        args.input, n_folds=CV_N_FOLDS, fold=CV_FOLD, cv_seed=CV_SEED, final_test=False
    )
    if lock.split_audit["split_hash"] != gate_info["gate"]["split_hash"]:
        raise RuntimeError("Split hash drift detected between Stage 1 and Stage 2")
    if lock.split_audit["data_fingerprint"] != gate_info["gate"]["data_fingerprint"]:
        raise RuntimeError("Data fingerprint drift detected between Stage 1 and Stage 2")

    meta_p = os.path.join(target_dir, "target_encoder.json")
    if os.path.isfile(meta_p) and args.resume:
        enc = load_frozen_jepa_targets(target_dir)
        return enc
    enc = fit_frozen_jepa_targets(lock.grid, n_components=3)
    enc.save(target_dir)
    # Round-trip verify saved transform hash immediately.
    load_frozen_jepa_targets(target_dir)
    return enc


def _verify_pair_parity_immediate(m0_sum: Dict[str, Any], j1_sum: Dict[str, Any], seed: int) -> None:
    if not m0_sum.get("shared_init_hash") or m0_sum.get("shared_init_hash") != j1_sum.get("shared_init_hash"):
        raise RuntimeError("Shared init hash mismatch for seed %d" % seed)
    if (
        not m0_sum.get("first_epoch_row_order_hash")
        or m0_sum.get("first_epoch_row_order_hash") != j1_sum.get("first_epoch_row_order_hash")
    ):
        raise RuntimeError("First-epoch row order hash mismatch for seed %d" % seed)
    grad_norm = j1_sum.get("jepa_aux_encoder_grad_norm_ep0")
    if grad_norm is None or not math.isfinite(float(grad_norm)) or float(grad_norm) <= 0.0:
        raise RuntimeError("J1 seed %d failed encoder gradient flow check: %r" % (seed, grad_norm))


def _update_progress_manifest(out_dir: str, entries: List[Dict[str, Any]]) -> None:
    _atomic_json_dump(os.path.join(out_dir, "progress_manifest.json"), {"runs": entries})
    _atomic_csv_dump(os.path.join(out_dir, "progress_manifest.csv"), pd.DataFrame(entries))


def _stage_feasibility(args) -> Dict[str, Any]:
    res = run_stage1_feasibility(args.input, args.out)
    sync_dir_no_weights(args.out, args.drive_sync_dir)
    print(
        "Stage 1 complete | S=%.6f | wins=%d/%d | p=%.4f | PASSED=%s"
        % (
            res["gate"]["skill"],
            res["gate"]["n_wins"],
            res["gate"]["n_additives"],
            res["gate"]["p_value"],
            res["gate"]["passed"],
        ),
        flush=True,
    )
    return res


def _stage_smoke(args) -> Dict[str, Any]:
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    prov = get_git_provenance(repo_dir)
    exp_commit = args.expected_commit or prov["git_commit"]
    gate_info = _require_stage1_pass(args.out, exp_commit)

    smoke_dir = os.path.abspath(args.smoke_out or (os.path.abspath(args.out) + "_smoke"))
    if smoke_dir == os.path.abspath(args.out):
        raise ValueError("--smoke-out must be separate from --out")
    target_dir = os.path.join(smoke_dir, "target_encoder")
    os.makedirs(target_dir, exist_ok=True)
    enc = _prepare_and_verify_target_encoder(args, target_dir, gate_info)

    sums: Dict[str, Dict[str, Any]] = {}
    for arm in ("M0", "J1"):
        rdir = os.path.join(smoke_dir, "runs", arm, "seed42")
        arm_args = _build_pilot_arm_args(
            args, arm, 42, rdir, target_dir, gate_info["stage1_dir"], exp_commit, smoke=True
        )
        sums[arm] = run_experiment(arm_args)

    _verify_pair_parity_immediate(sums["M0"], sums["J1"], 42)
    payload = {
        "status": "passed",
        "smoke_dir": smoke_dir,
        "n_fit_reactions": len(enc.fit_reaction_ids),
        "target_transform_hash": enc.transform_hash,
        "shared_init_hash": sums["M0"]["shared_init_hash"],
        "first_epoch_row_order_hash": sums["M0"]["first_epoch_row_order_hash"],
        "j1_encoder_grad_norm_ep0": sums["J1"]["jepa_aux_encoder_grad_norm_ep0"],
        "m0_train_loss_last": sums["M0"].get("train_mse_last"),
        "j1_train_mse_last": sums["J1"].get("train_mse_last"),
        "j1_train_jepa_mse_emb_last": sums["J1"].get("train_jepa_mse_emb_last"),
        "j1_train_jepa_var_loss_last": sums["J1"].get("train_jepa_var_loss_last"),
    }
    _atomic_json_dump(os.path.join(smoke_dir, "smoke_verification.json"), payload)
    # Mirror smoke summary into main out/smoke_summary/ (kept outside runs/ so analysis excludes it).
    sync_dir_no_weights(
        smoke_dir, os.path.join(args.drive_sync_dir, "smoke_excluded_from_analysis") if args.drive_sync_dir else None
    )
    print("Stage 2 CPU smoke PASSED | grad_norm_ep0=%.6e" % sums["J1"]["jepa_aux_encoder_grad_norm_ep0"], flush=True)
    return payload


def _stage_pilot(args) -> Dict[str, Any]:
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    prov = get_git_provenance(repo_dir)
    exp_commit = args.expected_commit or prov["git_commit"]
    gate_info = _require_stage1_pass(args.out, exp_commit)

    device = _resolve_device(args.device)
    _atomic_json_dump(
        os.path.join(args.out, "environment.json"), _collect_environment_info(device, prov)
    )
    target_dir = os.path.join(os.path.abspath(args.out), "stage2", "target_encoder")
    enc = _prepare_and_verify_target_encoder(args, target_dir, gate_info)

    runs_root = os.path.join(os.path.abspath(args.out), "stage2", "runs")
    os.makedirs(runs_root, exist_ok=True)
    manifest_rows: List[Dict[str, Any]] = []
    pair_summaries: Dict[Tuple[str, int], Dict[str, Any]] = {}

    for seed in args.seeds:
        for arm in ("M0", "J1"):
            rdir = os.path.join(runs_root, arm, "bh_ood", "test3", "fold0", "seed%d" % int(seed))
            arm_args = _build_pilot_arm_args(
                args, arm, int(seed), rdir, target_dir, gate_info["stage1_dir"], exp_commit, smoke=False
            )
            print("[PILOT] Starting %s seed %d -> %s" % (arm, int(seed), rdir), flush=True)
            summary = run_experiment(arm_args)
            pair_summaries[(arm, int(seed))] = summary
            manifest_rows.append(
                {
                    "arm": arm,
                    "seed": int(seed),
                    "status": summary["status"],
                    "r2_mc_clipped": summary["r2"],
                    "r2_det_unclipped": summary["r2_det"],
                    "mae_mc_clipped": summary["mae"],
                    "rmse_mc_clipped": summary["rmse"],
                    "train_runtime_sec": summary["train_runtime_sec"],
                    "peak_gpu_memory_mb": summary["peak_gpu_memory_mb"],
                    "shared_init_hash": summary["shared_init_hash"],
                    "first_epoch_row_order_hash": summary["first_epoch_row_order_hash"],
                    "jepa_aux_encoder_grad_norm_ep0": summary.get("jepa_aux_encoder_grad_norm_ep0"),
                    "config_fingerprint": summary["config_fingerprint"],
                }
            )
            _update_progress_manifest(args.out, manifest_rows)
            # Live Drive sync immediately after EVERY completed fit (zero .pt/.pth).
            sync_dir_no_weights(args.out, args.drive_sync_dir)
            print(
                "[PILOT] Completed %s seed %d | MC-30 R2=%.4f | det R2=%.4f | time=%.1fs"
                % (arm, int(seed), summary["r2"], summary["r2_det"], summary["train_runtime_sec"]),
                flush=True,
            )
        _verify_pair_parity_immediate(
            pair_summaries[("M0", int(seed))], pair_summaries[("J1", int(seed))], int(seed)
        )
        print("[PILOT] Pair parity verified for seed %d" % int(seed), flush=True)

    return {
        "protocol_version": PROTOCOL_VERSION,
        "target_transform_hash": enc.transform_hash,
        "n_completed": len(manifest_rows),
        "manifest": manifest_rows,
    }


def _stage_analyze(args) -> Dict[str, Any]:
    out_abs = os.path.abspath(args.out)
    gate_path = os.path.join(out_abs, "stage1", "gate.json")
    with open(gate_path, "r", encoding="utf-8") as fh:
        gate = json.load(fh)
    result: Dict[str, Any] = {"stage1_passed": bool(gate.get("passed", False))}
    if bool(gate.get("passed", False)) and os.path.isdir(os.path.join(out_abs, "stage2", "runs")):
        ana_dir = os.path.join(out_abs, "stage2", "analysis")
        result["pilot_analysis"] = analyze_jepa_pilot(
            runs_root=os.path.join(out_abs, "stage2", "runs"),
            out_dir=ana_dir,
            split_audit_path=os.path.join(out_abs, "split", "split_audit.json"),
            expected_seeds=args.seeds,
            expected_epochs=int(args.epochs),
        )
    bundle = build_manifest_and_zip(out_abs, drive_sync_dir=args.drive_sync_dir)
    result["archive"] = bundle
    print("Archive ready: %d files | zip=%s | drive_verified=%s" % (
        bundle["n_files"], bundle["zip_path"], bundle["drive_verified"]
    ), flush=True)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SynCat additive-response Stage 1 feasibility study and conditional JEPA pilot."
    )
    parser.add_argument("--stage", type=str, required=True, choices=["feasibility", "smoke", "pilot", "analyze"])
    parser.add_argument("--input", type=str, default="Data/npz/bh/test3")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--smoke-out", type=str, default=None)
    parser.add_argument("--drive-sync-dir", type=str, default=None)
    parser.add_argument("--expected-commit", type=str, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(PILOT_SEEDS))
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--smoke-hidden", type=int, default=64)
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
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.stage == "feasibility":
        _stage_feasibility(args)
    elif args.stage == "smoke":
        _stage_smoke(args)
    elif args.stage == "pilot":
        _stage_pilot(args)
    elif args.stage == "analyze":
        _stage_analyze(args)


if __name__ == "__main__":
    main()
