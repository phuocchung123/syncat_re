"""Colab Pro L4 (no drive.mount) runner for syncat_re branch diff_yield.

Runs:
  - setup: verify NVIDIA L4 GPU, sparse-clone branch diff_yield from GitHub, install deps
  - stage1: pytest test/test_diff_yield.py + 2-epoch GPU smoke checks (BH CV1 & Suzuki split 1)
  - stage2: full 500-epoch GPU runs (inner folds 0-2 + --final-test for BH CV1 & Suzuki split 1)
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

REPO_URL = "https://github.com/phuocchung123/syncat_re.git"
BRANCH = "diff_yield"
PROJECT_DIR = Path("/content/syncat_re")
BH_REL = "Data/raw/BH/FullCV_01.csv"
SUZUKI_REL = "Data/raw/suzuki/random_split_1.tsv"

SAVE_ROOT = Path("/content/SynCat_runs/diff_yield_bh_cv01_suzuki_split1")
STAGE1_DIR = SAVE_ROOT / "stage1_smoke"
STAGE2_DIR = SAVE_ROOT / "stage2_full"

SEED = 42
HIDDEN = 128
BATCH_SIZE = 128
EPOCHS = 500
MC_PASSES = 30


def stage_setup() -> None:
    import torch

    assert torch.cuda.is_available(), "No CUDA GPU detected. Select L4 GPU + High-RAM."
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 ** 3)
    print(f"PyTorch: {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | RAM: {ram_gb:.1f} GB | CPU cores: {os.cpu_count()}")
    assert "L4" in gpu_name.upper(), f"Expected NVIDIA L4 runtime, got: {gpu_name}"
    subprocess.run(["nvidia-smi"], check=True)

    git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    if PROJECT_DIR.exists():
        shutil.rmtree(PROJECT_DIR)
    subprocess.run(
        [
            "git", "clone", "--depth", "1", "--single-branch", "--branch", BRANCH,
            "--filter=blob:none", "--sparse", REPO_URL, str(PROJECT_DIR),
        ],
        check=True,
        env=git_env,
    )
    subprocess.run(
        [
            "git", "-C", str(PROJECT_DIR), "sparse-checkout", "set",
            "src", "test", "Data/raw/BH", "Data/raw/suzuki",
        ],
        check=True,
    )
    git_commit = subprocess.check_output(["git", "-C", str(PROJECT_DIR), "rev-parse", "HEAD"], text=True).strip()
    git_branch = subprocess.check_output(
        ["git", "-C", str(PROJECT_DIR), "branch", "--show-current"], text=True
    ).strip()
    print(f"Repository: {PROJECT_DIR} | Branch: {git_branch} | Commit: {git_commit}")

    required = [
        PROJECT_DIR / "src/diff_yield.py",
        PROJECT_DIR / "src/run_diff_yield.py",
        PROJECT_DIR / "test/test_diff_yield.py",
        PROJECT_DIR / BH_REL,
        PROJECT_DIR / SUZUKI_REL,
    ]
    missing = [str(p) for p in required if not p.is_file()]
    assert not missing, f"Missing required files: {missing}"

    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "torch-geometric>=2.6,<3", "rdkit", "numpy", "pandas",
            "scikit-learn", "scipy", "pytest",
        ],
        check=True,
    )
    import pytest
    import rdkit
    import torch_geometric

    assert torch.cuda.is_available(), "CUDA unavailable after pip install"
    env_info = {
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "ram_gb": round(ram_gb, 2),
        "cpu_cores": os.cpu_count(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "torch_geometric": torch_geometric.__version__,
        "rdkit": rdkit.__version__,
        "pytest": pytest.__version__,
        "git_branch": git_branch,
        "git_commit": git_commit,
    }
    Path("/content/env_info.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")
    print("SETUP_OK", git_branch, git_commit, gpu_name)


def _flatten_report(name: str, report: dict) -> dict:
    row = {
        "run_name": name,
        "dataset": report["dataset"],
        "source": report["source"],
        "stage": report["stage"],
        "fold": report["fold"],
        "seed": report["seed"],
        "hidden": report["config"]["hidden"],
        "epochs": report["epochs"],
        "batch_size": report["batch_size"],
        "mc_passes": report["mc_passes"],
        "n_train": report["n_train"],
        "n_query": report["n_query"],
        "n_excluded": len(report["excluded_indices"]),
        "n_train_pairs": report["n_train_pairs"],
        "n_fallback": report["n_fallback"],
        "seconds": round(float(report["seconds"]), 3),
        "peak_gpu_mb": (
            round(float(report["peak_gpu_bytes"]) / (1024 ** 2), 2)
            if report.get("peak_gpu_bytes") is not None
            else None
        ),
        "git_commit": report.get("git_commit"),
    }
    for head in ("pred", "pred_det", "direct_det", "mean_only"):
        for metric in ("r2", "mae", "rmse", "pearson"):
            row[f"{head}_{metric}"] = report["scores"][head].get(metric)
    return row


def _run_diff_job(
    input_rel: str,
    run_dir: Path,
    mode_args: list,
    epochs: int,
    mc_passes: int,
    env_info: dict,
) -> dict:
    import torch

    assert torch.cuda.is_available(), "No CUDA GPU available."
    summary_path = run_dir / "summary.json"
    ckpt_path = run_dir / "model.pt"
    if summary_path.is_file() and ckpt_path.is_file():
        print("Reusing completed run:", run_dir.name, flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))
    if run_dir.exists():
        raise RuntimeError(f"Incomplete run directory already exists: {run_dir}")
    run_dir.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-u", "-W", "ignore::FutureWarning",
        str(PROJECT_DIR / "src/run_diff_yield.py"),
        str(PROJECT_DIR / input_rel),
        "--out", str(run_dir),
        *mode_args,
        "--epochs", str(epochs),
        "--batch-size", str(BATCH_SIZE),
        "--hidden", str(HIDDEN),
        "--seed", str(SEED),
        "--mc-passes", str(mc_passes),
        "--device", "cuda",
    ]
    tmp_log = run_dir.parent / f".{run_dir.name}_console.log"
    launched_at = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    print("Launching:", run_dir.name, "|", shlex.join(mode_args), f"epochs={epochs}", flush=True)
    with tmp_log.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(cmd, cwd=str(PROJECT_DIR), stdout=log_file, stderr=subprocess.STDOUT, env=env)
        returncode = proc.wait()
    wall_sec = round(time.monotonic() - t0, 3)
    if returncode != 0:
        tail_txt = tmp_log.read_text(encoding="utf-8", errors="replace")[-2000:]
        Path(f"/content/{run_dir.name}_error.txt").write_text(tail_txt, encoding="utf-8")
        raise RuntimeError(f"{run_dir.name} failed (code {returncode}):\n{tail_txt}")

    required = [run_dir / f for f in ("summary.json", "predictions.csv", "loss.csv", "model.pt")]
    missing = [str(p) for p in required if not p.is_file()]
    assert not missing, f"Missing artifacts in {run_dir}: {missing}"
    shutil.move(str(tmp_log), str(run_dir / "console.log"))
    meta = {
        "launched_at_utc": launched_at,
        "wall_seconds": wall_sec,
        "git_branch": env_info["git_branch"],
        "git_commit": env_info["git_commit"],
        "gpu": env_info["gpu"],
        "ram_gb": env_info["ram_gb"],
        "torch_version": env_info["torch"],
        "command": shlex.join(cmd),
    }
    (run_dir / "colab_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    report = json.loads(summary_path.read_text(encoding="utf-8"))
    print(
        f"  DONE {run_dir.name}: stage={report['stage']} fold={report['fold']} "
        f"n_train={report['n_train']} n_query={report['n_query']} "
        f"pred_r2={report['scores']['pred']['r2']:.4f} det_r2={report['scores']['pred_det']['r2']:.4f} "
        f"direct_r2={report['scores']['direct_det']['r2']:.4f} "
        f"peak_mb={(report['peak_gpu_bytes'] or 0) / (1024 ** 2):.1f} time={report['seconds']:.1f}s",
        flush=True,
    )
    return report


def stage_smoke() -> None:
    import pandas as pd

    env_info = json.loads(Path("/content/env_info.json").read_text(encoding="utf-8"))
    STAGE1_DIR.mkdir(parents=True, exist_ok=True)
    pytest_res = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "test/test_diff_yield.py"],
        cwd=str(PROJECT_DIR), capture_output=True, text=True,
    )
    (STAGE1_DIR / "pytest_diff_yield.log").write_text(
        pytest_res.stdout + "\n" + pytest_res.stderr, encoding="utf-8"
    )
    print(pytest_res.stdout.strip())
    assert pytest_res.returncode == 0, f"pytest failed:\n{pytest_res.stdout}\n{pytest_res.stderr}"

    smoke_bh = _run_diff_job(BH_REL, STAGE1_DIR / "bh_fullcv01_fold0_smoke", ["--fold", "0"], 2, 3, env_info)
    assert smoke_bh["n_train"] + smoke_bh["n_query"] == 2768, smoke_bh
    assert smoke_bh["excluded_indices"] == [], smoke_bh

    smoke_sm = _run_diff_job(SUZUKI_REL, STAGE1_DIR / "suzuki_split1_fold0_smoke", ["--fold", "0"], 2, 3, env_info)
    assert smoke_sm["n_train"] + smoke_sm["n_query"] == 4032, smoke_sm
    assert smoke_sm["excluded_indices"] == [], smoke_sm

    df = pd.DataFrame([
        _flatten_report("bh_fullcv01_fold0_smoke", smoke_bh),
        _flatten_report("suzuki_split1_fold0_smoke", smoke_sm),
    ])
    df.to_csv(STAGE1_DIR / "stage1_summary.csv", index=False)
    shutil.copy2("/content/env_info.json", STAGE1_DIR / "env_info.json")
    zip1 = shutil.make_archive("/content/diff_yield_stage1_smoke", "zip", root_dir=SAVE_ROOT, base_dir=STAGE1_DIR.name)
    print("Archived Stage 1:", zip1)
    print(df[["run_name", "n_train", "n_query", "n_train_pairs", "n_fallback", "seconds", "peak_gpu_mb"]].to_string(index=False))
    print("STAGE1_OK")


def stage_full() -> None:
    import pandas as pd

    env_info = json.loads(Path("/content/env_info.json").read_text(encoding="utf-8"))
    STAGE2_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("bh_fullcv01_fold0_seed42", BH_REL, ["--fold", "0"], 2768, None),
        ("bh_fullcv01_fold1_seed42", BH_REL, ["--fold", "1"], 2768, None),
        ("bh_fullcv01_fold2_seed42", BH_REL, ["--fold", "2"], 2768, None),
        ("bh_fullcv01_final_test_seed42", BH_REL, ["--final-test"], 2768, 1187),
        ("suzuki_split1_fold0_seed42", SUZUKI_REL, ["--fold", "0"], 4032, None),
        ("suzuki_split1_fold1_seed42", SUZUKI_REL, ["--fold", "1"], 4032, None),
        ("suzuki_split1_fold2_seed42", SUZUKI_REL, ["--fold", "2"], 4032, None),
        ("suzuki_split1_final_test_seed42", SUZUKI_REL, ["--final-test"], 4032, 1728),
    ]
    rows = []
    for name, rel_path, mode_args, expected_pool, expected_test in jobs:
        rep = _run_diff_job(rel_path, STAGE2_DIR / name, mode_args, EPOCHS, MC_PASSES, env_info)
        assert rep["excluded_indices"] == [], f"Unexpected excluded rows in {name}"
        if expected_test is None:
            assert rep["n_train"] + rep["n_query"] == expected_pool, f"Pool mismatch in {name}"
        else:
            assert rep["n_train"] == expected_pool and rep["n_query"] == expected_test, f"Test mismatch in {name}"
        rows.append(_flatten_report(name, rep))

    df = pd.DataFrame(rows)
    df.to_csv(STAGE2_DIR / "diff_yield_results.csv", index=False)

    agg = {}
    for ds in ("bh", "suzuki"):
        cv = df[(df["dataset"] == ds) & (df["stage"] == "validation")]
        ft = df[(df["dataset"] == ds) & (df["stage"] == "test")].iloc[0]
        agg[ds] = {
            "inner_3fold_pred_r2_mean": float(cv["pred_r2"].mean()),
            "inner_3fold_pred_r2_sd": float(cv["pred_r2"].std(ddof=1)),
            "inner_3fold_pred_mae_mean": float(cv["pred_mae"].mean()),
            "inner_3fold_pred_rmse_mean": float(cv["pred_rmse"].mean()),
            "inner_3fold_pred_det_r2_mean": float(cv["pred_det_r2"].mean()),
            "inner_3fold_direct_det_r2_mean": float(cv["direct_det_r2"].mean()),
            "inner_3fold_mean_only_r2_mean": float(cv["mean_only_r2"].mean()),
            "final_test": {
                k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                for k, v in ft.items()
            },
        }
    (STAGE2_DIR / "diff_yield_summary.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    shutil.copy2("/content/env_info.json", STAGE2_DIR / "env_info.json")
    zip2 = shutil.make_archive("/content/diff_yield_stage2_full", "zip", root_dir=SAVE_ROOT, base_dir=STAGE2_DIR.name)
    print("Archived Stage 2:", zip2)
    cols = [
        "run_name", "stage", "n_train", "n_query",
        "pred_r2", "pred_mae", "pred_rmse", "pred_det_r2", "direct_det_r2", "mean_only_r2",
        "seconds", "peak_gpu_mb",
    ]
    print(df[cols].to_string(index=False))
    print("\nInner 3-fold CV summary (mean +/- sample SD):")
    for ds in ("bh", "suzuki"):
        a = agg[ds]
        print(
            f"  {ds}: pred_r2={a['inner_3fold_pred_r2_mean']:.4f} +/- {a['inner_3fold_pred_r2_sd']:.4f} "
            f"| det_r2={a['inner_3fold_pred_det_r2_mean']:.4f} "
            f"| direct_r2={a['inner_3fold_direct_det_r2_mean']:.4f} "
            f"| mean_only_r2={a['inner_3fold_mean_only_r2_mean']:.4f}"
        )
    print("STAGE2_OK")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "setup":
        stage_setup()
    elif action == "stage1":
        stage_smoke()
    elif action == "stage2":
        stage_full()
    else:
        raise SystemExit(f"Unknown action: {action}")
