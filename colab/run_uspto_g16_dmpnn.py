"""Train G16 (comb-none-rn-mlp) with the D-MPNN encoder on the USPTO gram-scale
yield data (uspto_yields_above) with the step 1 recipe, on a Colab GPU.

Prepared data and results are written below one save root (by default on the
mounted Google Drive), under fixed names, so that running the same command
again after a disconnect resumes the run instead of starting over:

    <save-root>/data/raw/uspto_yields_above.csv.gz   copied from the repository
    <save-root>/data/npz/uspto_above_r<R>_p<P>/      train/valid/test.npz
    <save-root>/runs/<run-name>/                     model.pt (selected epoch),
        model_last.pt (latest epoch), monitor/ (monitor.log, history.json,
        results.json, test_predictions.csv), images/, console.log
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DRIVE_MOUNT = Path("/content/drive")
RAW_CSV = "uspto_yields_above.csv.gz"
REQUIRED_FILES = (
    "src/main_finetune.py", "src/model.py", "src/dmpnn.py", "src/prepare_data.py",
    "Data/raw/" + RAW_CSV,
)
CELL = {"reactant_tokens": "comb", "attention_on": "none", "reactant_pooling": "rn", "head": "mlp"}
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
    cpus = os.cpu_count() or 1
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["prepare", "train"], default="train",
                        help="'prepare' only featurizes the data; 'train' (default) prepares it "
                        "when missing, then trains, evaluates and saves the results")
    parser.add_argument("--save-root", type=Path, default=DRIVE_MOUNT / "MyDrive/SynCat_runs/uspto_above",
                        help="parent folder of data/ and runs/ (default: on the mounted Drive)")
    parser.add_argument("--run-name", default="G16_dmpnn",
                        help="run folder name; the same name resumes the same run, so use a new "
                        "name for different settings")
    parser.add_argument("--epochs", type=positive_int, default=30)
    parser.add_argument("--lr-milestones", type=positive_int, nargs=2, default=None,
                        help="epochs where the learning rate is multiplied by 0.1 "
                        "(default: 80%% and 90%% of --epochs, as 400/450 of 500 in step 1)")
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--mc-passes", type=nonnegative_int, default=30)
    parser.add_argument("--max-reactants", type=positive_int, default=12,
                        help="drop reactions with more molecules left of '>>' (12 keeps 98%%)")
    parser.add_argument("--max-products", type=positive_int, default=3)
    parser.add_argument("--num-workers", type=nonnegative_int,
                        default=cpus if cpus <= 2 else min(8, cpus - 1),
                        help="DataLoader worker processes; building batches on the CPU is often "
                        "the bottleneck, so more CPUs train faster")
    parser.add_argument("--prepare-workers", type=positive_int, default=cpus,
                        help="processes that featurize the reactions")
    parser.add_argument("--tf32", action="store_true",
                        help="TensorFloat-32 matmuls on A100/L4 (faster, slightly less precise)")
    parser.add_argument("--rerun", action="store_true",
                        help="train/evaluate again even if this run already finished")
    parser.add_argument("--allow-local-save-root", action="store_true",
                        help="allow a --save-root outside the mounted Drive (lost when the runtime ends)")
    parser.add_argument("--allow-cpu", action="store_true", help="allow training without a GPU (tests only)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the command without checking the runtime or creating files")
    return parser


def milestones(args):
    if args.lr_milestones:
        return list(args.lr_milestones)
    return [max(1, round(0.8 * args.epochs)), max(1, round(0.9 * args.epochs))]


def layout(args):
    root = args.save_root.expanduser().resolve()
    npz_name = "uspto_above_r%d_p%d" % (args.max_reactants, args.max_products)
    return {
        "root": root,
        "data": root / "data",
        "npz_folder": "npz/" + npz_name,
        "npz_dir": root / "data/npz" / npz_name,
        "run": root / "runs" / args.run_name,
        "prepare_logs": root / "data/prepare_logs",
    }


def build_command(args, project_root, paths):
    """One main_finetune.py run: prepares the data when missing, then trains G16/D-MPNN."""
    monitor = paths["prepare_logs"] if args.stage == "prepare" else paths["run"] / "monitor"
    command = [
        sys.executable, "-u", str(project_root / "src/main_finetune.py"),
        "--Data_folder", str(paths["data"]) + os.sep,
        "--data_csv", "raw/" + RAW_CSV, "--npz_folder", paths["npz_folder"],
        "--train_test_split", "--split_column", "split",
        "--reaction_column", "rxn", "--y_column", "yield",
        "--valid_ratio", "0.1", "--seed", "42",
        "--max_reactants", str(args.max_reactants), "--max_products", str(args.max_products),
        "--drop_invalid_rows", "--prepare_workers", str(args.prepare_workers),
        "--monitor_folder", str(monitor) + os.sep,
    ]
    if args.stage == "prepare":
        return command + ["--prepare_only"]
    command += [
        "--model_path", str(paths["run"]) + os.sep, "--model_name", "model.pt",
        "--image_folder", str(paths["run"] / "images") + os.sep,
        "--encoder", "dmpnn",
        "--reactant_tokens", CELL["reactant_tokens"], "--attention_on", CELL["attention_on"],
        "--reactant_pooling", CELL["reactant_pooling"], "--head", CELL["head"],
        "--layer", "2", "--emb_dim", "384", "--dropout", "0.1", "--reaction_combine", "concat",
        "--epochs", str(args.epochs), "--patience", "0", "--batch_size", str(args.batch_size),
        "--lr", "1e-3", "--weight_decay", "1e-5",
        "--shuffle_train", "--target_scaling", "zscore", "--loss", "mse",
        "--lr_scheduler", "multistep", "--lr_milestones", *map(str, milestones(args)), "--lr_gamma", "0.1",
        "--checkpoint_select", "best_val",
        "--mc_dropout_passes", str(args.mc_passes), "--clip_predictions",
        "--save_last_state", "--num_workers", str(args.num_workers), "--device", "0",
    ]
    if args.tf32:
        command.append("--allow_tf32")
    return command


def gpu_available():
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("PyTorch is unavailable; select a Colab GPU runtime first.") from error
    return torch.cuda.is_available()


def validate_runtime(args, project_root, paths):
    """Checks every prerequisite before any file is created."""
    missing = [str(project_root / relative) for relative in REQUIRED_FILES
               if not (project_root / relative).is_file()]
    if missing:
        raise FileNotFoundError("Missing source/data files: " + ", ".join(missing))
    if not args.allow_local_save_root:
        if not os.path.ismount(DRIVE_MOUNT) or not (DRIVE_MOUNT / "MyDrive").is_dir():
            raise RuntimeError("Google Drive is not mounted at /content/drive. Mount Drive first, "
                               "or pass --allow-local-save-root to save below /content (lost on disconnect).")
        mounted = DRIVE_MOUNT.resolve()
        if paths["root"] == mounted or not paths["root"].is_relative_to(mounted):
            raise ValueError("--save-root must be a folder below the mounted /content/drive.")
    if args.stage == "train" and not args.allow_cpu and not gpu_available():
        raise RuntimeError("No CUDA GPU is available. Select a Colab GPU runtime first.")
    config_path = paths["run"] / "run_config.json"
    if args.stage == "train" and config_path.is_file():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous.get("npz_folder") != paths["npz_folder"]:
            raise ValueError("Run %r was started on %s; use a new --run-name for %s."
                             % (args.run_name, previous.get("npz_folder"), paths["npz_folder"]))


def copy_raw_data(project_root, paths):
    """Puts the raw table next to the prepared data (once)."""
    target = paths["data"] / "raw" / RAW_CSV
    if not target.is_file():
        with atomic_output_path(target) as temporary:
            shutil.copyfile(project_root / "Data/raw" / RAW_CSV, temporary)
    return target


def write_json(path, contents):
    with atomic_output_path(path) as temporary:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(contents, handle, indent=2)


def source_commit(project_root):
    try:
        result = subprocess.run(["git", "-C", str(project_root), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True, timeout=5)
        return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def run_child(command, project_root, console_path):
    """Runs main_finetune.py; Ctrl+C stops it too, so no training is left running."""
    environment = os.environ.copy()
    environment.setdefault("TQDM_DISABLE", "1")
    console_path.parent.mkdir(parents=True, exist_ok=True)
    with console_path.open("a", encoding="utf-8") as console:
        console.write("\n=== %s %s\n" % (datetime.now(timezone.utc).isoformat(), shlex.join(command)))
        console.flush()
        child = subprocess.Popen(command, cwd=project_root, stdout=console,
                                 stderr=subprocess.STDOUT, env=environment)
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


def summarize(results):
    """Short text of the headline and deterministic test metrics."""
    lines = []
    for label, key in (("test (MC dropout + clip)", "test_metrics"), ("test (single pass)", "test_metrics_det")):
        metrics = results.get(key) or {}
        if metrics:
            r2 = metrics.get("r2")
            lines.append("%-26s R2 %.4f | MAE %.2f | RMSE %.2f" % (
                label, float("nan") if r2 is None else r2, metrics["mae"], metrics["rmse"]))
    lines.append("train/valid/test reactions: %s/%s/%s, selected epoch %s" % (
        results.get("n_train"), results.get("n_valid"), results.get("n_test"), results.get("best_epoch")))
    return "\n".join(lines)


def main(argv=None):
    args = build_parser().parse_args(argv)
    paths = layout(args)
    command = build_command(args, PROJECT_ROOT, paths)
    if args.dry_run:
        print("Dry run; no files created and no process launched.")
        print("Data:", paths["npz_dir"])
        if args.stage == "train":
            print("Run:", paths["run"])
        print(shlex.join(command))
        return 0

    try:
        validate_runtime(args, PROJECT_ROOT, paths)
        completion = paths["run"] / "completion.json"
        if args.stage == "train" and completion.is_file() and not args.rerun:
            print("This run already finished (pass --rerun to train/evaluate again):")
            print(summarize(json.loads(completion.read_text(encoding="utf-8"))["results"]))
            return 0
        copy_raw_data(PROJECT_ROOT, paths)
        log_dir = paths["prepare_logs"] if args.stage == "prepare" else paths["run"]
        log_dir.mkdir(parents=True, exist_ok=True)
        if args.stage == "train":
            write_json(paths["run"] / "run_config.json", {
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_commit": source_commit(PROJECT_ROOT),
                "dataset": "uspto_yields_above", "report_id": "G16", "encoder": "dmpnn",
                "cell": "comb-none-rn-mlp", "npz_folder": paths["npz_folder"],
                "max_reactants": args.max_reactants, "max_products": args.max_products,
                "epochs": args.epochs, "lr_milestones": milestones(args), "batch_size": args.batch_size,
                "mc_dropout_passes": args.mc_passes, "tf32": args.tf32, "command": command,
            })
            monitor = paths["run"] / "monitor/monitor.log"
        else:
            monitor = paths["prepare_logs"] / "monitor.log"
        print("Data:", paths["npz_dir"], flush=True)
        print("Log:", monitor, flush=True)
        print("Follow progress in a second terminal:", shlex.join(["tail", "-F", str(monitor)]), flush=True)
        started = time.monotonic()
        returncode = run_child(command, PROJECT_ROOT, log_dir / "console.log")
        if returncode:
            print("main_finetune.py exited with code %d; inspect %s and %s"
                  % (returncode, log_dir / "console.log", monitor), file=sys.stderr)
            return returncode if returncode > 0 else 128 - returncode
        if args.stage == "prepare":
            summary = paths["npz_dir"] / "prepare_summary.json"
            print("Prepared:", paths["npz_dir"], flush=True)
            if summary.is_file():
                print(summary.read_text(encoding="utf-8"), flush=True)
            return 0
        results_path = paths["run"] / "monitor/results.json"
        if not results_path.is_file():
            raise RuntimeError("No results.json; inspect %s" % monitor)
        results = json.loads(results_path.read_text(encoding="utf-8"))
        write_json(completion, {
            "status": "success", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds_this_launch": time.monotonic() - started,
            "results": {key: value for key, value in results.items() if key != "settings"},
        })
        print("SUCCESS: G16 / D-MPNN / USPTO gram scale", flush=True)
        print(summarize(results), flush=True)
        print("Results saved:", paths["run"], flush=True)
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Run the same command again to resume from the last completed epoch.",
              file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
