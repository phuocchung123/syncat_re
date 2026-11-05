"""Run G16/D-MPNN on Suzuki split_1 with artifacts saved to mounted Drive."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DRIVE_MOUNT = Path("/content/drive")
REQUIRED_FILES = (
    "src/run_approach1_grid.py", "src/model.py", "src/dmpnn.py",
    "Data/processed/suzuki/npz/split_1/train.npz",
    "Data/processed/suzuki/npz/split_1/valid.npz",
    "Data/processed/suzuki/npz/split_1/test.npz",
    "Data/processed/suzuki/npz/split_1/split_metadata.json",
)
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from artifact_io import atomic_output_path  # noqa: E402


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or a positive integer")
    return number


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=positive_int, default=500)
    parser.add_argument("--batch-size", type=positive_int, default=16)
    parser.add_argument("--mc-passes", type=nonnegative_int, default=30)
    parser.add_argument("--save-root", type=Path, default=Path("/content/drive/MyDrive/SynCat_runs"),
                        help="result parent directory below the mounted /content/drive")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the command without requiring GPU/Drive or creating files")
    return parser


def gpu_available():
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("PyTorch is unavailable; select a Colab GPU runtime first.") from error
    return torch.cuda.is_available()


def validate_runtime(project_root, save_root):
    """Validate every prerequisite before creating any result directories."""
    missing = [str(project_root / relative) for relative in REQUIRED_FILES
               if not (project_root / relative).is_file()]
    if missing:
        raise FileNotFoundError("Missing source/split_1 files: " + ", ".join(missing))
    if not os.path.ismount(DRIVE_MOUNT) or not (DRIVE_MOUNT / "MyDrive").is_dir():
        raise RuntimeError("Google Drive is not mounted at /content/drive. Mount Drive before launching.")
    mounted_root = DRIVE_MOUNT.resolve()
    resolved_root = save_root.expanduser().resolve()
    if resolved_root == mounted_root or not resolved_root.is_relative_to(mounted_root):
        raise ValueError("--save-root must resolve to a directory below the mounted /content/drive.")
    if not gpu_available():
        raise RuntimeError("No CUDA GPU is available. Select a Colab GPU server before launching.")
    return resolved_root


def build_command(args, project_root, run_dir):
    """Delegate training to the existing grid runner with one explicit experiment."""
    return [
        sys.executable, "-u", str(project_root / "src/run_approach1_grid.py"),
        "--Data_folder", str(project_root / "Data") + os.sep,
        "--datasets", "suzuki", "--split_ids", "1",
        "--cells", "comb-none-rn-mlp", "--encoders", "dmpnn",
        "--output_dir", str(run_dir),
        "--epochs", str(args.epochs), "--patience", "0", "--batch_size", str(args.batch_size),
        "--emb_dim", "384", "--layer", "2", "--dropout", "0.1",
        "--attention_layer", "2", "--num_heads", "16", "--reaction_combine", "concat",
        "--lr", "1e-3", "--weight_decay", "1e-5", "--seed", "42",
        "--device", "0", "--num_workers", "0",
        "--shuffle_train", "--target_scaling", "zscore", "--loss", "mse",
        "--lr_scheduler", "multistep", "--lr_milestones", "400", "450", "--lr_gamma", "0.1",
        "--valid_ratio", "0.1", "--checkpoint_select", "best_val",
        "--mc_dropout_passes", str(args.mc_passes), "--clip_predictions",
    ]


def source_commit(project_root):
    try:
        result = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def write_json(path, contents):
    with atomic_output_path(path) as temporary:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(contents, handle, indent=2)


def run_training(command, project_root, run_dir):
    """Run one child, and ensure interruption does not leave training orphaned."""
    environment = os.environ.copy()
    environment.setdefault("TQDM_DISABLE", "1")
    with (run_dir / "console.log").open("w", encoding="utf-8") as console:
        child = subprocess.Popen(
            command, cwd=project_root, stdout=console, stderr=subprocess.STDOUT, env=environment,
        )
        try:
            return child.wait()
        except KeyboardInterrupt:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            raise


def validate_result(run_dir):
    path = run_dir / "approach1_per_split.csv"
    if not path.is_file():
        raise RuntimeError(f"No results CSV: inspect {run_dir / 'console.log'} and {run_dir / 'grid.log'}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1 or tuple(rows[0].get(key) for key in ("dataset", "split", "encoder", "cell")) != (
        "suzuki", "split_1", "dmpnn", "comb-none-rn-mlp"
    ):
        raise RuntimeError(f"Expected exactly one G16/dmpnn/Suzuki split_1 result; inspect {path}")
    if rows[0].get("status") != "success":
        raise RuntimeError("Training failed: " + (rows[0].get("error") or "inspect grid.log"))
    return rows[0]


def main(argv=None):
    args = build_parser().parse_args(argv)
    now = datetime.now(timezone.utc)
    run_name = f"G16_dmpnn_split1_{now.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:12]}"
    if args.dry_run:
        run_dir = args.save_root.expanduser().resolve() / run_name
        print("Dry run; no files created and no process launched.")
        print("Output:", run_dir)
        print(shlex.join(build_command(args, PROJECT_ROOT, run_dir)))
        return 0

    try:
        save_root = validate_runtime(PROJECT_ROOT, args.save_root)
        run_dir = save_root / run_name
        run_dir.mkdir(parents=True, exist_ok=False)
        command = build_command(args, PROJECT_ROOT, run_dir)
        config = {
            "created_at_utc": now.isoformat(), "source_commit": source_commit(PROJECT_ROOT),
            "dataset": "suzuki", "split": "split_1", "encoder": "dmpnn", "report_id": "G16",
            "cell": "comb-none-rn-mlp", "checkpoint_select": "best_val", "merge_valid_into_train": False,
            "epochs": args.epochs, "batch_size": args.batch_size, "mc_dropout_passes": args.mc_passes,
            "project_root": str(PROJECT_ROOT), "output_dir": str(run_dir), "command": command,
        }
        write_json(run_dir / "run_config.json", config)
        monitor = run_dir / "runs/dmpnn/suzuki/split_1/comb-none-rn-mlp/monitor/monitor.log"
        print("Output:", run_dir, flush=True)
        print("Monitor:", monitor, flush=True)
        print("View progress in a second terminal:", shlex.join(["tail", "-F", str(monitor)]), flush=True)
        print("Command:", shlex.join(command), flush=True)
        started = time.monotonic()
        returncode = run_training(command, PROJECT_ROOT, run_dir)
        if returncode:
            print(f"Training exited with code {returncode}; inspect {run_dir / 'console.log'}", file=sys.stderr)
            return returncode if returncode > 0 else 128 - returncode
        row = validate_result(run_dir)
        write_json(run_dir / "completion.json", {
            "status": "success", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.monotonic() - started, "result": row,
        })
        print("SUCCESS: G16 / D-MPNN / Suzuki split_1", flush=True)
        print("Results saved:", run_dir, flush=True)
        return 0
    except KeyboardInterrupt:
        print("Training interrupted. Completed saved artifacts remain in the Drive run directory.", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
