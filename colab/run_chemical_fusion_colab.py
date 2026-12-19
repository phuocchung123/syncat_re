"""Reusable Colab Pro helper functions for G16 Chemical Feature Fusion notebooks.

Supports both Google Drive persistence and standalone ``/content/`` execution
with ZIP export. Contains no hardcoded credentials or tokens. Never executed
locally; intended for remote Google Colab Pro / GPU server runtimes.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple
import zipfile

DEFAULT_REPO_URL = "https://github.com/phuocchung123/syncat_re.git"
DEFAULT_BRANCH = "g16-chemical-fusion"
FLAKE8_ARGS = [
    "-m",
    "flake8",
    ".",
    "--count",
    "--max-complexity=13",
    "--max-line-length=120",
    "--exclude=./Docs,./syncat_improvement,./logs,./Data",
    "--per-file-ignores=__init__.py:F401, reaction_data.py:C901",
    "--statistics",
]


def inspect_hardware() -> Dict[str, object]:
    """Report CPU, RAM, PyTorch, CUDA, and GPU availability."""
    import torch

    info: Dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "cpu_cores": os.cpu_count(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": None,
        "vram_gb": None,
    }
    try:
        ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 ** 3)
        info["ram_gb"] = round(float(ram_gb), 2)
    except (AttributeError, ValueError, OSError):
        info["ram_gb"] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["vram_gb"] = round(float(props.total_memory) / (1024 ** 3), 2)
        subprocess.run(["nvidia-smi"], check=False)
    print(json.dumps(info, indent=2))
    return info


def maybe_mount_drive(use_google_drive: bool, mount_point: str = "/content/drive") -> Optional[Path]:
    """Mount Google Drive only when explicitly enabled."""
    if not use_google_drive:
        print("Google Drive disabled; using local /content/ workspace.")
        return None
    from google.colab import drive  # type: ignore

    drive.mount(mount_point)
    return Path(mount_point) / "MyDrive"


def load_repository(
    project_dir: Path,
    branch: str = DEFAULT_BRANCH,
    repo_url: str = DEFAULT_REPO_URL,
    repo_zip_path: Optional[str] = None,
) -> Path:
    """Clone the requested branch or extract an uploaded repository ZIP."""
    project_dir = Path(project_dir)
    if repo_zip_path:
        zip_path = Path(repo_zip_path)
        if not zip_path.is_file():
            raise FileNotFoundError("Repository ZIP not found: %s" % zip_path)
        if project_dir.exists():
            shutil.rmtree(project_dir)
        project_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(project_dir)
        # Handle single top-level wrapper folder inside ZIP
        children = [p for p in project_dir.iterdir() if not p.name.startswith(".")]
        if len(children) == 1 and children[0].is_dir() and (children[0] / "src").is_dir():
            return children[0]
        return project_dir

    if (project_dir / ".git").is_dir():
        cur_branch = subprocess.check_output(
            ["git", "-C", str(project_dir), "branch", "--show-current"], text=True
        ).strip()
        if cur_branch != branch:
            raise RuntimeError(
                "Existing checkout %s is on branch %r, expected %r"
                % (project_dir, cur_branch, branch)
            )
        return project_dir

    if project_dir.exists():
        shutil.rmtree(project_dir)
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    subprocess.run(
        ["git", "clone", "--depth", "1", "--single-branch", "--branch", branch, repo_url, str(project_dir)],
        check=True,
        env=env,
    )
    return project_dir


def install_dependencies(project_dir: Path) -> None:
    """Keep Colab's preinstalled CUDA PyTorch; install missing dependencies only."""
    del project_dir
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "torch-geometric>=2.6,<3",
            "rdkit",
            "tqdm",
            "pytest",
            "flake8",
        ],
        check=True,
    )


def report_dependency_versions() -> Dict[str, str]:
    """Collect and print installed versions of key ML and cheminformatics libraries."""
    versions: Dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in ("torch", "torch_geometric", "rdkit", "numpy", "pandas", "sklearn", "scipy",
                "matplotlib", "pytest", "flake8"):
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception as exc:
            versions[pkg] = "MISSING (%s)" % type(exc).__name__
    print(json.dumps(versions, indent=2))
    return versions


def verify_git_and_sources(project_dir: Path) -> Dict[str, object]:
    """Verify branch, commit hash, and presence of required chemical-fusion source files."""
    required = [
        "src/chemical_features.py",
        "src/chemical_fusion.py",
        "src/chemical_fusion_model.py",
        "src/run_chemical_fusion.py",
        "src/run_chemical_fusion_grid.py",
        "src/analyze_chemical_fusion.py",
        "test/test_chemical_features.py",
        "test/test_chemical_fusion.py",
        "test/test_chemical_fusion_model.py",
        "test/test_chemical_fusion_leakage.py",
        "test/test_chemical_fusion_grid.py",
        "test/test_chemical_fusion_checkpoint.py",
    ]
    missing = [rel for rel in required if not (Path(project_dir) / rel).is_file()]
    if missing:
        raise FileNotFoundError("Missing required files: %s" % missing)
    branch, commit = "zip_or_no_git", "unknown"
    if (Path(project_dir) / ".git").is_dir():
        branch = subprocess.check_output(
            ["git", "-C", str(project_dir), "branch", "--show-current"], text=True
        ).strip()
        commit = subprocess.check_output(
            ["git", "-C", str(project_dir), "rev-parse", "HEAD"], text=True
        ).strip()
    info = {"branch": branch, "commit": commit, "verified_files": len(required)}
    print(json.dumps(info, indent=2))
    return info


def check_dataset_availability(
    data_folder: Path,
    datasets: Sequence[str],
    bh_cv_ids: Sequence[int],
    suzuki_split_ids: Sequence[int],
    bh_test_ids: Sequence[int],
) -> Tuple[List[str], List[str]]:
    """Return ``(present_splits, missing_splits)`` for requested prepared NPZ directories."""
    root = Path(data_folder)
    present: List[str] = []
    missing: List[str] = []
    expected: List[Tuple[str, Path]] = []
    if "bh" in datasets:
        for cid in bh_cv_ids:
            name = "bh/fullcv%02d_split70" % int(cid)
            expected.append((name, root / "npz" / "bh" / ("fullcv%02d_split70" % int(cid))))
    if "suzuki" in datasets:
        for sid in suzuki_split_ids:
            name = "suzuki/split_%d" % int(sid)
            expected.append((name, root / "processed" / "suzuki" / "npz" / ("split_%d" % int(sid))))
    if "bh_ood" in datasets:
        for tid in bh_test_ids:
            name = "bh_ood/test%d" % int(tid)
            expected.append((name, root / "npz" / "bh" / ("test%d" % int(tid))))

    for name, folder in expected:
        if (folder / "train.npz").is_file() and (folder / "test.npz").is_file():
            present.append(name)
        else:
            missing.append(name)
    print("Present datasets:", present)
    print("Missing datasets:", missing)
    return present, missing


def run_cmd(cmd: Sequence[str], cwd: Path, check: bool = True) -> int:
    """Print and execute a subprocess command inside ``cwd``."""
    print("$", " ".join(shlex.quote(str(c)) for c in cmd), flush=True)
    proc = subprocess.run([str(c) for c in cmd], cwd=str(cwd), check=False)
    if check and proc.returncode != 0:
        raise RuntimeError("Command failed with exit code %d: %s" % (proc.returncode, cmd))
    return int(proc.returncode)


def run_feature_coverage_audit(
    project_dir: Path,
    data_folder: Path,
    datasets: Sequence[str],
    bh_cv_ids: Sequence[int],
    suzuki_split_ids: Sequence[int],
    bh_test_ids: Sequence[int],
    out_json: Path,
    cache_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Build canonical RDKit feature cache and audit molecule/slot coverage across splits."""
    src_dir = str(Path(project_dir) / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    import numpy as np
    from chemical_features import (
        ChemicalFeatureCache,
        ChemicalFeatureConfig,
        prepare_partition_features,
    )
    from data import GraphDataset

    cfg = ChemicalFeatureConfig(use_morgan=True, use_physchem=True, use_electronic=True)
    cache = ChemicalFeatureCache(cfg, cache_dir=str(cache_dir) if cache_dir else None)
    root = Path(data_folder)
    targets: List[Tuple[str, Path]] = []
    if "bh" in datasets:
        for cid in bh_cv_ids:
            sname = "fullcv%02d_split70" % int(cid)
            targets.append(("bh_fullcv%02d" % int(cid), root / "npz" / "bh" / sname))
    if "suzuki" in datasets:
        for sid in suzuki_split_ids:
            sname = "split_%d" % int(sid)
            targets.append((
                "suzuki_" + sname, root / "processed" / "suzuki" / "npz" / sname
            ))
    if "bh_ood" in datasets:
        for tid in bh_test_ids:
            sname = "test%d" % int(tid)
            targets.append(("bh_ood_" + sname, root / "npz" / "bh" / sname))

    report: Dict[str, object] = {}
    for name, folder in targets:
        tr_ds = GraphDataset(str(folder / "train.npz"))
        r_masks = np.column_stack(tr_ds.r_dummy).astype(bool)
        p_masks = np.column_stack(tr_ds.p_dummy).astype(bool)
        pack = prepare_partition_features(
            tr_ds.rsmi, tr_ds.rmol_max_cnt, tr_ds.pmol_max_cnt,
            cfg, cache, r_masks=r_masks, p_masks=p_masks, fit_scalers=True,
        )
        cov = pack["coverage"]
        report[name] = {
            "n_reactions_train": cov["n_reactions"],
            "n_unique_molecules_train": cov["n_unique_molecules"],
            "morgan_mol_cov": cov["morgan"]["molecule_coverage_ratio"],
            "physchem_mol_cov": cov["physchem"]["molecule_coverage_ratio"],
            "electronic_mol_cov": cov["electronic"]["molecule_coverage_ratio"],
            "electronic_unsupported": cov["electronic"]["unsupported_molecules"],
            "physchem_zero_var": cov["physchem"].get("zero_variance_descriptors", []),
            "electronic_zero_var": cov["electronic"].get("zero_variance_descriptors", []),
        }
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cache.save_disk_cache()
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def archive_results(results_dir: Path, zip_path: Path) -> Path:
    """Create a ZIP archive containing checkpoints, CSVs, configs, and analysis figures."""
    results_dir = Path(results_dir)
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    base = str(zip_path.with_suffix(""))
    created = Path(shutil.make_archive(base, "zip", root_dir=str(results_dir)))
    print("Archived results to:", created)
    return created
