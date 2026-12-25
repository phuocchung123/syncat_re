"""R10 controlled LOAO comparison: Morgan vs Ring-Local Isoxazole vs Combined.

Reuses the locked BH OOD Test 3 fold-0 split and Stage 1 LOAO protocol from
``src/jepa_feasibility.py`` (1,980 optimization rows, 11 optimization additives,
15-dim response profiles, ridge alpha=1.0, float64, 999 shared whole-additive
permutations with default_rng(42), inner-val and outer-test yields sealed).

Runs both CPU NumPy reference and optional GPU PyTorch CUDA float64 batched
permutation scoring, verifying exact numerical equivalence (max_abs_diff <= 1e-10).
No atom mapping, no neural training, no JEPA Stage 2 launch, no tuning.
"""

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from analyze_additive_errors import _atomic_csv_dump, _atomic_json_dump
from jepa_feasibility import (
    CV_FOLD,
    CV_N_FOLDS,
    CV_SEED,
    N_PERMUTATIONS,
    PASS_MAX_P,
    PASS_MIN_SKILL,
    PASS_MIN_WINS,
    PERM_SEED,
    RIDGE_ALPHA,
    build_loao_response_folds,
    compute_descriptive_ligand_split_check,
    compute_protocol_hash as compute_jepa_protocol_hash,
    extract_additive_morgan_features,
    fit_predict_ridge_dual,
    lock_and_audit_bh_test3_split,
)
from ring_local_features import (
    RING_LOCAL_DESCRIPTOR_NAMES,
    RING_LOCAL_DIM,
    descriptor_schema_hash,
    extract_ring_local_matrix,
)
from run_jepa_pilot import sync_dir_no_weights
from run_role_aware import get_git_provenance

R10_PROTOCOL_VERSION = "r10-ring-local-features-v1"
BASE_JEPA_COMMIT = "a3eb5d3821bf8a6e370e104d074a959806f2602a"
ARMS: Tuple[str, ...] = ("A_morgan", "B_ring_local", "C_morgan_plus_ring_local")
EQUIV_TOL = 1e-10
ZERO_STD_EPS = 1e-12
# Canonical regioisomer pairs (structural audit uses SMILES only; no val/test yields!).
DIBENZYL_PAIR = (
    "c1ccc(CN(Cc2ccccc2)c2ccno2)cc1",
    "c1ccc(CN(Cc2ccccc2)c2ccon2)cc1",
)
BENZISOXAZOLE_STRUCTURAL_PAIR = (
    "c1ccc2oncc2c1",
    "c1ccc2nocc2c1",
)
ESTER_STRUCTURAL_PAIR = (
    "CCOC(=O)c1cnoc1",
    "CCOC(=O)c1cc(C)on1",
)

R10_PROTOCOL_SPEC: Dict[str, Any] = {
    "protocol_version": R10_PROTOCOL_VERSION,
    "base_jepa_commit": BASE_JEPA_COMMIT,
    "base_jepa_protocol_hash": compute_jepa_protocol_hash(),
    "descriptor_schema_hash": descriptor_schema_hash(),
    "n_ring_local_descriptors": RING_LOCAL_DIM,
    "dataset": "Data/npz/bh/test3",
    "n_folds": CV_N_FOLDS,
    "fold": CV_FOLD,
    "cv_seed": CV_SEED,
    "final_test": False,
    "arms": list(ARMS),
    "morgan_scaling": "unscaled_log1p_exact_stage1",
    "ring_local_scaling": "inside_fold_zscore_ddof0_const_zero",
    "zero_std_eps": ZERO_STD_EPS,
    "ridge_alpha": RIDGE_ALPHA,
    "ridge_fit_intercept": True,
    "dtype": "float64",
    "n_permutations": N_PERMUTATIONS,
    "perm_seed": PERM_SEED,
    "gpu_cpu_equiv_tol": EQUIV_TOL,
    "reference_gate_rule_descriptive_only": {
        "skill_strictly_gt": PASS_MIN_SKILL,
        "wins_ge": PASS_MIN_WINS,
        "p_le": PASS_MAX_P,
    },
}


def compute_r10_protocol_hash() -> str:
    raw = json.dumps(R10_PROTOCOL_SPEC, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_json(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _get_system_ram_info() -> Dict[str, Any]:
    """Read total and available host RAM cleanly on Linux (Colab) or Windows."""
    meminfo = "/proc/meminfo"
    if os.path.isfile(meminfo):
        kv: Dict[str, int] = {}
        with open(meminfo, "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    kv[parts[0][:-1]] = int(parts[1]) * 1024
        tot = kv.get("MemTotal", 0)
        avail = kv.get("MemAvailable", kv.get("MemFree", 0))
        return {
            "source": "/proc/meminfo",
            "total_ram_bytes": int(tot),
            "available_ram_bytes": int(avail),
            "total_ram_gib": round(tot / (1024 ** 3), 2),
            "available_ram_gib": round(avail / (1024 ** 3), 2),
        }
    if os.name == "nt":
        class _MemStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = _MemStatus()
        st.dwLength = ctypes.sizeof(_MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return {
            "source": "GlobalMemoryStatusEx",
            "total_ram_bytes": int(st.ullTotalPhys),
            "available_ram_bytes": int(st.ullAvailPhys),
            "total_ram_gib": round(st.ullTotalPhys / (1024 ** 3), 2),
            "available_ram_gib": round(st.ullAvailPhys / (1024 ** 3), 2),
        }
    return {"source": "unknown", "total_ram_bytes": 0, "available_ram_bytes": 0,
            "total_ram_gib": 0.0, "available_ram_gib": 0.0}


def collect_r10_environment(device: torch.device, provenance: Dict[str, Any]) -> Dict[str, Any]:
    """Collect versions, GPU VRAM, nvidia-smi output, and host system RAM."""
    info: Dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "requested_device": str(device),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cpu_count": os.cpu_count(),
        "host_ram": _get_system_ram_info(),
        "git_commit": provenance.get("git_commit"),
        "git_dirty": provenance.get("git_dirty"),
        "code_sha256": provenance.get("code_sha256"),
    }
    for mod in ("rdkit", "scipy", "matplotlib"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = "unknown"
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        info["gpu_name"] = torch.cuda.get_device_name(device)
        info["gpu_vram_bytes"] = int(props.total_memory)
        info["gpu_vram_gib"] = round(float(props.total_memory) / (1024 ** 3), 2)
    try:
        nv = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
        info["nvidia_smi_rc"] = int(nv.returncode)
        info["nvidia_smi"] = nv.stdout + ("\n" + nv.stderr if nv.stderr else "")
    except Exception as exc:
        info["nvidia_smi_rc"] = -1
        info["nvidia_smi"] = "unavailable: %s" % exc
    return info


def fit_transform_ring_fold(
    X_ring_tr: np.ndarray, X_ring_te: np.ndarray, zero_std_eps: float = ZERO_STD_EPS
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Z-score ring-local descriptors strictly on training fold rows ``T``."""
    mu = X_ring_tr.mean(axis=0)
    sd = X_ring_tr.std(axis=0, ddof=0)
    active = sd > float(zero_std_eps)
    tr_s = np.zeros_like(X_ring_tr, dtype=np.float64)
    te_s = np.zeros_like(X_ring_te, dtype=np.float64)
    if np.any(active):
        tr_s[:, active] = (X_ring_tr[:, active] - mu[active]) / sd[active]
        te_s[:, active] = (X_ring_te[:, active] - mu[active]) / sd[active]
    return tr_s, te_s, mu, sd, active


def _assemble_fold_arm_features(
    arm: str,
    X_m_tr: np.ndarray,
    X_m_te: np.ndarray,
    X_r_tr: np.ndarray,
    X_r_te: np.ndarray,
    zero_std_eps: float = ZERO_STD_EPS,
) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, Any]]]:
    if arm == "A_morgan":
        return X_m_tr, X_m_te, None
    r_tr_s, r_te_s, mu, sd, active = fit_transform_ring_fold(X_r_tr, X_r_te, zero_std_eps=zero_std_eps)
    meta = {
        "n_active_ring_cols": int(np.sum(active)),
        "n_constant_ring_cols": int(np.sum(~active)),
        "scaler_mean_sha256": _sha256_json([float(v) for v in mu.tolist()]),
        "scaler_std_sha256": _sha256_json([float(v) for v in sd.tolist()]),
        "ring_scaled_mean_row_norm_sq": float(np.mean(np.sum(r_tr_s ** 2, axis=1))),
        "morgan_mean_row_norm_sq": float(np.mean(np.sum(X_m_tr ** 2, axis=1))),
    }
    if arm == "B_ring_local":
        return r_tr_s, r_te_s, meta
    if arm == "C_morgan_plus_ring_local":
        return np.hstack([X_m_tr, r_tr_s]), np.hstack([X_m_te, r_te_s]), meta
    raise ValueError("Unknown arm: %r" % (arm,))


def score_arm_loao_cpu(
    arm: str,
    X_morgan: np.ndarray,
    X_ring: np.ndarray,
    p_train_folds: Sequence[np.ndarray],
    p_true_oof: np.ndarray,
    alpha: float = RIDGE_ALPHA,
    record_audit: bool = False,
) -> Tuple[np.ndarray, float, float, float, List[Dict[str, Any]]]:
    """Run CPU NumPy reference LOAO ridge with strict inside-fold feature scaling."""
    n_add, n_hal = p_true_oof.shape
    preds = np.zeros((n_add, n_hal), dtype=np.float64)
    fold_audits: List[Dict[str, Any]] = []
    for k in range(n_add):
        t_idx = [j for j in range(n_add) if j != k]
        X_tr, X_te, scale_meta = _assemble_fold_arm_features(
            arm, X_morgan[t_idx], X_morgan[k: k + 1], X_ring[t_idx], X_ring[k: k + 1]
        )
        preds[k] = fit_predict_ridge_dual(X_tr, p_train_folds[k], X_te, alpha=alpha)[0]
        if record_audit:
            fold_audits.append(
                {
                    "arm": arm,
                    "fold": k,
                    "train_indices": t_idx,
                    "n_features": int(X_tr.shape[1]),
                    "scale_meta": scale_meta,
                }
            )
    sse_probe = float(np.sum((preds - p_true_oof) ** 2))
    sse_zero = float(np.sum(p_true_oof ** 2))
    if not (math.isfinite(sse_probe) and math.isfinite(sse_zero)) or sse_zero <= 0.0:
        raise ValueError("Invalid SSE for %s: probe=%r zero=%r" % (arm, sse_probe, sse_zero))
    return preds, float(1.0 - sse_probe / sse_zero), sse_probe, sse_zero, fold_audits


def run_permutations_cpu(
    arm: str,
    X_morgan: np.ndarray,
    X_ring: np.ndarray,
    p_train_folds: Sequence[np.ndarray],
    p_true_oof: np.ndarray,
    perms: np.ndarray,
    alpha: float = RIDGE_ALPHA,
) -> Tuple[np.ndarray, float]:
    """Run all whole-additive permutations on CPU using inside-fold scaling."""
    t0 = time.perf_counter()
    scores = np.zeros(perms.shape[0], dtype=np.float64)
    for pid in range(perms.shape[0]):
        perm = perms[pid]
        _, s_perm, _, _, _ = score_arm_loao_cpu(
            arm, X_morgan[perm], X_ring[perm], p_train_folds, p_true_oof, alpha=alpha
        )
        scores[pid] = s_perm
    return scores, time.perf_counter() - t0


def _batched_zscore_ring(
    r_tr: torch.Tensor, r_te: torch.Tensor, zero_std_eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized inside-fold z-score across ``[B, n_tr, D]`` and ``[B, 1, D]``."""
    mu = r_tr.mean(dim=1, keepdim=True)
    sd = r_tr.std(dim=1, unbiased=False, keepdim=True)
    active = sd > float(zero_std_eps)
    safe_sd = torch.where(active, sd, torch.ones_like(sd))
    r_tr_s = torch.where(active, (r_tr - mu) / safe_sd, torch.zeros_like(r_tr))
    r_te_s = torch.where(active, (r_te - mu) / safe_sd, torch.zeros_like(r_te))
    return r_tr_s, r_te_s


def _batched_ridge_dual_torch(
    X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, alpha: float
) -> torch.Tensor:
    """Exact float64 batched dual ridge solve: ``X_tr [B, n, d], Y_tr [B, n, p], X_te [B, 1, d]``."""
    x_bar = X_tr.mean(dim=1, keepdim=True)
    y_bar = Y_tr.mean(dim=1, keepdim=True)
    Xc = X_tr - x_bar
    Yc = Y_tr - y_bar
    gram = torch.bmm(Xc, Xc.transpose(1, 2))
    eye = torch.eye(Xc.shape[1], dtype=Xc.dtype, device=Xc.device).unsqueeze(0)
    gram = gram + float(alpha) * eye
    dual_coef = torch.linalg.solve(gram, Yc)
    k_te = torch.bmm(X_te - x_bar, Xc.transpose(1, 2))
    return (y_bar + torch.bmm(k_te, dual_coef)).squeeze(1)


def run_permutations_torch_batched(
    arm: str,
    X_morgan: np.ndarray,
    X_ring: np.ndarray,
    p_train_folds: Sequence[np.ndarray],
    p_true_oof: np.ndarray,
    perms: np.ndarray,
    device: torch.device,
    alpha: float = RIDGE_ALPHA,
    zero_std_eps: float = ZERO_STD_EPS,
) -> Tuple[np.ndarray, float]:
    """Run all LOAO folds x permutations batched in float64 on ``device`` (CUDA or CPU)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    n_perm, n_add = perms.shape
    Xm_t = torch.as_tensor(X_morgan, dtype=torch.float64, device=device)
    Xr_t = torch.as_tensor(X_ring, dtype=torch.float64, device=device)
    perms_t = torch.as_tensor(perms, dtype=torch.long, device=device)
    pt_stack = torch.as_tensor(np.stack(p_train_folds, axis=0), dtype=torch.float64, device=device)
    ptrue_t = torch.as_tensor(p_true_oof, dtype=torch.float64, device=device)
    sse_zero = float(torch.sum(ptrue_t ** 2).item())

    sse_perm = torch.zeros(n_perm, dtype=torch.float64, device=device)
    for k in range(n_add):
        t_idx = [j for j in range(n_add) if j != k]
        tr_pos = perms_t[:, t_idx]          # [P, n_add-1]
        te_pos = perms_t[:, k: k + 1]       # [P, 1]
        if arm == "A_morgan":
            X_tr = Xm_t[tr_pos]
            X_te = Xm_t[te_pos]
        elif arm == "B_ring_local":
            X_tr, X_te = _batched_zscore_ring(Xr_t[tr_pos], Xr_t[te_pos], zero_std_eps)
        elif arm == "C_morgan_plus_ring_local":
            r_tr_s, r_te_s = _batched_zscore_ring(Xr_t[tr_pos], Xr_t[te_pos], zero_std_eps)
            X_tr = torch.cat([Xm_t[tr_pos], r_tr_s], dim=-1)
            X_te = torch.cat([Xm_t[te_pos], r_te_s], dim=-1)
        else:
            raise ValueError("Unknown arm: %r" % (arm,))
        Y_tr = pt_stack[k].unsqueeze(0).expand(n_perm, -1, -1)
        pred_k = _batched_ridge_dual_torch(X_tr, Y_tr, X_te, alpha=alpha)
        err_k = pred_k - ptrue_t[k].unsqueeze(0)
        sse_perm = sse_perm + torch.sum(err_k ** 2, dim=1)

    skills = (1.0 - sse_perm / sse_zero).detach().cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return skills, time.perf_counter() - t0


def _build_arm_oof_and_per_add(
    arm: str,
    additives: Sequence[str],
    halides: Sequence[str],
    oof_true: np.ndarray,
    oof_pred: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    oof_rows, add_rows = [], []
    n_add, n_hal = oof_true.shape
    for k in range(n_add):
        ep = oof_pred[k] - oof_true[k]
        ez = -oof_true[k]
        sse_p = float(np.sum(ep ** 2))
        sse_z = float(np.sum(ez ** 2))
        add_rows.append(
            {
                "arm": arm,
                "additive_smiles": additives[k],
                "n_halides": n_hal,
                "rmse_probe": float(np.sqrt(np.mean(ep ** 2))),
                "rmse_zero": float(np.sqrt(np.mean(ez ** 2))),
                "mae_probe": float(np.mean(np.abs(ep))),
                "mae_zero": float(np.mean(np.abs(ez))),
                "sse_probe": sse_p,
                "sse_zero": sse_z,
                "skill_additive": float(1.0 - sse_p / sse_z),
                "win": bool(sse_p < sse_z),
                "is_dibenzyl_regioisomer": additives[k] in DIBENZYL_PAIR,
            }
        )
        for h in range(n_hal):
            oof_rows.append(
                {
                    "arm": arm,
                    "fold": k,
                    "additive_smiles": additives[k],
                    "aryl_halide_smiles": halides[h],
                    "y_true_profile": float(oof_true[k, h]),
                    "y_pred_probe": float(oof_pred[k, h]),
                    "y_pred_zero": 0.0,
                    "err_probe": float(ep[h]),
                    "sq_err_probe": float(ep[h] ** 2),
                    "sq_err_zero": float(ez[h] ** 2),
                }
            )
    return pd.DataFrame(oof_rows), pd.DataFrame(add_rows)


def _compute_structural_pair_audit(
    pair_label: str, smi_a: str, smi_b: str
) -> Dict[str, Any]:
    """Compare Morgan and ring-local vectors for a regioisomer pair (structure ONLY)."""
    xm, _ = extract_additive_morgan_features([smi_a, smi_b])
    xr, _, _ = extract_ring_local_matrix([smi_a, smi_b])
    diff_r = xr[0] - xr[1]
    nz = [
        {
            "descriptor": RING_LOCAL_DESCRIPTOR_NAMES[j],
            "val_a": float(xr[0, j]),
            "val_b": float(xr[1, j]),
            "diff_a_minus_b": float(diff_r[j]),
        }
        for j in range(RING_LOCAL_DIM)
        if abs(float(diff_r[j])) > 1e-12
    ]
    cos_m = float(np.dot(xm[0], xm[1]) / (np.linalg.norm(xm[0]) * np.linalg.norm(xm[1]) + 1e-12))
    cos_r_raw = float(np.dot(xr[0], xr[1]) / (np.linalg.norm(xr[0]) * np.linalg.norm(xr[1]) + 1e-12))
    return {
        "pair_label": pair_label,
        "smiles_a": smi_a,
        "smiles_b": smi_b,
        "morgan_l2_dist": float(np.linalg.norm(xm[0] - xm[1])),
        "morgan_cosine_sim": cos_m,
        "ring_local_raw_l2_dist": float(np.linalg.norm(diff_r)),
        "ring_local_raw_cosine_sim": cos_r_raw,
        "n_differing_ring_local_descriptors": len(nz),
        "top_differing_descriptors": sorted(nz, key=lambda d: abs(d["diff_a_minus_b"]), reverse=True)[:15],
    }


def run_r10_experiment(
    input_dir: str,
    out_dir: str,
    device_str: str = "auto",
    drive_sync_dir: Optional[str] = None,
    n_permutations: int = N_PERMUTATIONS,
    perm_seed: int = PERM_SEED,
    alpha: float = RIDGE_ALPHA,
    require_l4_high_ram: bool = False,
    min_ram_gib: float = 40.0,
    check_expected_counts: bool = True,
    allow_non_test3_for_test: bool = False,
) -> Dict[str, Any]:
    """Execute full R10 three-arm controlled comparison, GPU/CPU equivalence check, and sync."""
    out_abs = os.path.abspath(out_dir)
    for sub in ("split", "descriptors", "results", "audit"):
        os.makedirs(os.path.join(out_abs, sub), exist_ok=True)

    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    provenance = get_git_provenance(repo_dir)
    dev_txt = str(device_str).strip().lower()
    if dev_txt == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(dev_txt)
    env = collect_r10_environment(device, provenance)
    if require_l4_high_ram:
        if device.type != "cuda" or "L4" not in str(env.get("gpu_name", "")).upper():
            raise RuntimeError("Required NVIDIA L4 GPU not found: %r" % (env.get("gpu_name"),))
        tot_ram = float(env["host_ram"].get("total_ram_gib", 0.0))
        if tot_ram < float(min_ram_gib):
            raise RuntimeError("Required High-RAM (>=%.1f GiB) not met: %.2f GiB" % (min_ram_gib, tot_ram))
    _atomic_json_dump(os.path.join(out_abs, "environment.json"), env)
    if env.get("nvidia_smi"):
        with open(os.path.join(out_abs, "nvidia_smi.txt"), "w", encoding="utf-8") as fh:
            fh.write(env["nvidia_smi"])

    protocol_hash = compute_r10_protocol_hash()
    cfg_payload = dict(R10_PROTOCOL_SPEC)
    cfg_payload.update(
        {
            "protocol_hash": protocol_hash,
            "git_commit": provenance["git_commit"],
            "git_dirty": provenance["git_dirty"],
            "code_sha256": provenance["code_sha256"],
            "device": str(device),
            "n_permutations_run": int(n_permutations),
            "perm_seed_run": int(perm_seed),
            "alpha_run": float(alpha),
            "input_dir": os.path.abspath(input_dir),
            "cli_command": " ".join(sys.argv),
        }
    )
    _atomic_json_dump(os.path.join(out_abs, "config.json"), cfg_payload)

    # Phase 1: Lock split before touching yields (reusing Stage 1 lock verbatim).
    lock = lock_and_audit_bh_test3_split(
        input_dir, check_expected_counts=check_expected_counts, allow_non_test3_for_test=allow_non_test3_for_test
    )
    _atomic_json_dump(os.path.join(out_abs, "split", "split_audit.json"), lock.split_audit)
    _atomic_csv_dump(os.path.join(out_abs, "split", "split_ids.csv"), pd.DataFrame(lock.role_rows))
    desc_df = compute_descriptive_ligand_split_check(lock.grid)
    _atomic_csv_dump(os.path.join(out_abs, "results", "descriptive_ligand_split.csv"), desc_df)
    sync_dir_no_weights(out_abs, drive_sync_dir)

    # Phase 2: Extract CPU RDKit features & save descriptor matrices + coverage.
    X_morgan, morgan_hash = extract_additive_morgan_features(lock.grid.additives)
    X_ring, ring_cov, ring_hash = extract_ring_local_matrix(lock.grid.additives)
    ring_df = pd.DataFrame(X_ring, columns=list(RING_LOCAL_DESCRIPTOR_NAMES))
    ring_df.insert(0, "additive_smiles", lock.grid.additives)
    _atomic_csv_dump(os.path.join(out_abs, "descriptors", "ring_local_matrix_opt11.csv"), ring_df)
    _atomic_csv_dump(
        os.path.join(out_abs, "descriptors", "morgan_log1p_opt11.csv"),
        pd.concat(
            [pd.DataFrame({"additive_smiles": lock.grid.additives}), pd.DataFrame(X_morgan)], axis=1
        ),
    )
    np.savez_compressed(
        os.path.join(out_abs, "descriptors", "opt11_feature_matrices.npz"),
        additives=np.asarray(lock.grid.additives, dtype="U256"),
        X_morgan=X_morgan,
        X_ring=X_ring,
        ring_names=np.asarray(RING_LOCAL_DESCRIPTOR_NAMES, dtype="U64"),
    )
    ring_cov["morgan_features_sha256"] = morgan_hash
    ring_cov["ring_local_features_sha256"] = ring_hash
    _atomic_json_dump(os.path.join(out_abs, "descriptors", "descriptor_coverage.json"), ring_cov)
    regio_struct = [
        _compute_structural_pair_audit("dibenzylamino_opt_pair", DIBENZYL_PAIR[0], DIBENZYL_PAIR[1]),
        _compute_structural_pair_audit("benzisoxazole_structural", BENZISOXAZOLE_STRUCTURAL_PAIR[0],
                                       BENZISOXAZOLE_STRUCTURAL_PAIR[1]),
        _compute_structural_pair_audit("ester_structural", ESTER_STRUCTURAL_PAIR[0], ESTER_STRUCTURAL_PAIR[1]),
    ]
    _atomic_json_dump(os.path.join(out_abs, "descriptors", "regioisomer_structural_audit.json"), regio_struct)
    sync_dir_no_weights(out_abs, drive_sync_dir)

    # Phase 3: Shared LOAO targets + shared 999 whole-additive permutations.
    p_train_folds, p_true_oof, _ = build_loao_response_folds(lock.grid)
    rng = np.random.default_rng(int(perm_seed))
    perms = np.stack([rng.permutation(len(lock.grid.additives)) for _ in range(int(n_permutations))], axis=0)

    oof_frames, add_frames, perm_frames, fold_audits_all = [], [], [], []
    pooled_rows, equiv_records = [], []
    for arm in ARMS:
        oof_pred, obs_skill, sse_p, sse_z, fold_aud = score_arm_loao_cpu(
            arm, X_morgan, X_ring, p_train_folds, p_true_oof, alpha=alpha, record_audit=True
        )
        fold_audits_all.extend(fold_aud)
        o_df, a_df = _build_arm_oof_and_per_add(arm, lock.grid.additives, lock.grid.halides, p_true_oof, oof_pred)
        oof_frames.append(o_df)
        add_frames.append(a_df)

        cpu_perm, cpu_sec = run_permutations_cpu(
            arm, X_morgan, X_ring, p_train_folds, p_true_oof, perms, alpha=alpha
        )
        batched_perm, batched_sec = run_permutations_torch_batched(
            arm, X_morgan, X_ring, p_train_folds, p_true_oof, perms, device=device, alpha=alpha
        )
        max_diff = float(np.max(np.abs(cpu_perm - batched_perm)))
        mean_diff = float(np.mean(np.abs(cpu_perm - batched_perm)))
        n_ge_cpu = int(np.sum(cpu_perm >= obs_skill))
        n_ge_batched = int(np.sum(batched_perm >= obs_skill))
        p_cpu = float((1 + n_ge_cpu) / (int(n_permutations) + 1))
        p_batched = float((1 + n_ge_batched) / (int(n_permutations) + 1))
        equiv_ok = bool(max_diff <= EQUIV_TOL and n_ge_cpu == n_ge_batched)
        equiv_records.append(
            {
                "arm": arm,
                "device": str(device),
                "dtype": "float64",
                "n_permutations": int(n_permutations),
                "cpu_sec": cpu_sec,
                "torch_batched_sec": batched_sec,
                "max_abs_diff": max_diff,
                "mean_abs_diff": mean_diff,
                "n_perm_ge_cpu": n_ge_cpu,
                "n_perm_ge_torch": n_ge_batched,
                "p_cpu": p_cpu,
                "p_torch": p_batched,
                "equivalent_le_1e10": equiv_ok,
            }
        )
        if not equiv_ok:
            raise RuntimeError("CPU vs PyTorch %s equivalence failed for %s: max_diff=%.3e" % (device, arm, max_diff))

        for pid in range(int(n_permutations)):
            perm_frames.append(
                {
                    "arm": arm,
                    "perm_id": pid,
                    "skill_perm_cpu": float(cpu_perm[pid]),
                    "skill_perm_torch": float(batched_perm[pid]),
                    "ge_observed": bool(cpu_perm[pid] >= obs_skill),
                }
            )
        n_wins = int(a_df["win"].sum())
        pooled_rows.append(
            {
                "arm": arm,
                "n_additives": len(lock.grid.additives),
                "n_oof_cells": int(o_df.shape[0]),
                "skill": obs_skill,
                "sse_probe": sse_p,
                "sse_zero": sse_z,
                "pooled_rmse_probe": float(np.sqrt(np.mean((oof_pred - p_true_oof) ** 2))),
                "pooled_rmse_zero": float(np.sqrt(np.mean(p_true_oof ** 2))),
                "pooled_mae_probe": float(np.mean(np.abs(oof_pred - p_true_oof))),
                "pooled_mae_zero": float(np.mean(np.abs(p_true_oof))),
                "n_wins": n_wins,
                "n_perm_ge": n_ge_cpu,
                "n_permutations": int(n_permutations),
                "p_value": p_cpu,
                "meets_ref_s_gt_0": bool(obs_skill > PASS_MIN_SKILL),
                "meets_ref_wins_ge_6": bool(n_wins >= PASS_MIN_WINS),
                "meets_ref_p_le_010": bool(p_cpu <= PASS_MAX_P),
                "meets_all_ref_criteria": bool(
                    obs_skill > PASS_MIN_SKILL and n_wins >= PASS_MIN_WINS and p_cpu <= PASS_MAX_P
                ),
            }
        )
        print(
            "[R10] %s | S=%.6f | RMSE=%.4f | MAE=%.4f | wins=%d/%d | p=%.4f | equiv_diff=%.2e"
            % (arm, obs_skill, pooled_rows[-1]["pooled_rmse_probe"], pooled_rows[-1]["pooled_mae_probe"],
               n_wins, len(lock.grid.additives), p_cpu, max_diff),
            flush=True,
        )

    _atomic_csv_dump(
        os.path.join(out_abs, "results", "oof_predictions_all_arms.csv"),
        pd.concat(oof_frames, ignore_index=True),
    )
    _atomic_csv_dump(
        os.path.join(out_abs, "results", "per_additive_metrics_all_arms.csv"),
        pd.concat(add_frames, ignore_index=True),
    )
    _atomic_csv_dump(os.path.join(out_abs, "results", "permutation_scores_all_arms.csv"), pd.DataFrame(perm_frames))
    _atomic_csv_dump(os.path.join(out_abs, "results", "pooled_metrics_all_arms.csv"), pd.DataFrame(pooled_rows))
    _atomic_json_dump(os.path.join(out_abs, "audit", "loao_fold_scaling_audit.json"), fold_audits_all)
    _atomic_json_dump(os.path.join(out_abs, "audit", "gpu_cpu_equivalence.json"), equiv_records)
    _atomic_csv_dump(
        os.path.join(out_abs, "audit", "permutation_indices.csv"),
        pd.DataFrame({
            "perm_id": np.arange(int(n_permutations)),
            "perm_indices": ["|".join(map(str, p.tolist())) for p in perms],
        }),
    )
    sync_dir_no_weights(out_abs, drive_sync_dir)
    return {
        "out_dir": out_abs,
        "protocol_hash": protocol_hash,
        "pooled_metrics": pooled_rows,
        "equivalence": equiv_records,
        "split_audit": lock.split_audit,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run R10 controlled ring-local vs Morgan LOAO study.")
    parser.add_argument("--input", type=str, default="Data/npz/bh/test3")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--drive-sync-dir", type=str, default=None)
    parser.add_argument("--n-permutations", type=int, default=N_PERMUTATIONS)
    parser.add_argument("--perm-seed", type=int, default=PERM_SEED)
    parser.add_argument("--alpha", type=float, default=RIDGE_ALPHA)
    parser.add_argument("--require-l4-high-ram", action="store_true")
    parser.add_argument("--min-ram-gib", type=float, default=40.0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    run_r10_experiment(
        input_dir=args.input,
        out_dir=args.out,
        device_str=args.device,
        drive_sync_dir=args.drive_sync_dir,
        n_permutations=args.n_permutations,
        perm_seed=args.perm_seed,
        alpha=args.alpha,
        require_l4_high_ram=args.require_l4_high_ram,
        min_ram_gib=args.min_ram_gib,
    )


if __name__ == "__main__":
    main()
