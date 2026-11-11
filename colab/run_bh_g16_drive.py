"""Compare normal and z-score targets for G16/D-MPNN on 10 BH CV splits."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys

from run_g16_drive import (
    gpu_available,
    nonnegative_int,
    positive_int,
    run_training,
    source_commit,
    write_json,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DRIVE_MOUNT = Path("/content/drive")
CELL = "comb-none-rn-mlp"
TARGET_SCALINGS = {"normal": "none", "zscore": "zscore"}
REQUIRED_SOURCE = (
    "src/run_approach1_grid.py", "src/finetune.py", "src/training.py",
    "src/recipe.py", "src/model.py", "src/gin.py", "src/dmpnn.py",
    "colab/run_bh_g16_drive.py", "colab/run_g16_drive.py",
)


def run_name(value):
    if value in ("", ".", "..") or "/" in value or "\\" in value:
        raise argparse.ArgumentTypeError("must be a single folder name")
    return value


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-root", type=Path,
                        default=DRIVE_MOUNT / "MyDrive/SynCat_runs/BH_G16_targets")
    parser.add_argument("--run-name", type=run_name, default="comparison",
                        help="reuse the same name/settings to resume; change it for a new experiment")
    parser.add_argument("--epochs", type=positive_int, default=500)
    parser.add_argument("--batch-size", type=positive_int, default=16)
    parser.add_argument("--num-workers", type=nonnegative_int, default=2,
                        help="DataLoader workers for regular training (default: 2)")
    parser.add_argument("--mc-passes", type=nonnegative_int, default=30)
    parser.add_argument("--encoders", choices=["dmpnn"], nargs="+",
                        default=["dmpnn"], help="this comparison uses D-MPNN only")
    parser.add_argument("--target-scalings", choices=list(TARGET_SCALINGS), nargs="+",
                        default=list(TARGET_SCALINGS),
                        help="normal = original 0-100 yields; zscore = training-only standardization")
    parser.add_argument("--check", action="store_true",
                        help="two tiny one-epoch trainings on CV01, saved under <run-name>_check")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the experiment plan without creating files or requiring GPU/Drive")
    return parser


def split_names(args):
    return ["fullcv%02d_split70" % i for i in (range(1, 2) if args.check else range(1, 11))]


def required_data(args):
    return ["Data/npz/bh/%s/%s.npz" % (split, part)
            for split in split_names(args) for part in ("train", "valid", "test")]


def build_command(args, project_root, output_dir, target_mode):
    """Keep each scaling mode in its own grid so checkpoints and summaries cannot mix."""
    command = [
        sys.executable, "-u", str(project_root / "src/run_approach1_grid.py"),
        "--Data_folder", str(project_root / "Data") + os.sep,
        "--datasets", "bh", "--bh_splits", *split_names(args),
        "--test_ids", "--suzuki_splits",
        "--cells", CELL, "--encoders", *args.encoders,
        "--output_dir", str(output_dir),
        "--epochs", str(1 if args.check else args.epochs), "--patience", "0",
        "--batch_size", str(args.batch_size),
        "--emb_dim", "384", "--layer", "2", "--dropout", "0.1",
        "--attention_layer", "2", "--num_heads", "16", "--reaction_combine", "concat",
        "--lr", "1e-3", "--weight_decay", "1e-5", "--seed", "42",
        "--device", "0", "--num_workers", str(args.num_workers), "--shuffle_train",
        "--target_scaling", TARGET_SCALINGS[target_mode], "--loss", "mse",
        "--lr_scheduler", "multistep", "--lr_milestones", "400", "450", "--lr_gamma", "0.1",
        "--valid_ratio", "0.1", "--checkpoint_select", "best_val", "--save_last_state",
        "--mc_dropout_passes", str(min(args.mc_passes, 3) if args.check else args.mc_passes),
        "--clip_predictions",
    ]
    if args.check:
        command += ["--smoke", "--smoke_profile", "light"]
    return command


def validate_runtime(args):
    missing = [relative for relative in (*REQUIRED_SOURCE, *required_data(args))
               if not (PROJECT_ROOT / relative).is_file()]
    if missing:
        raise FileNotFoundError("Missing BH CV/source files: " + ", ".join(missing))
    if not os.path.ismount(DRIVE_MOUNT) or not (DRIVE_MOUNT / "MyDrive").is_dir():
        raise RuntimeError("Mount Google Drive at /content/drive before launching.")
    root = args.save_root.expanduser().resolve()
    mounted = DRIVE_MOUNT.resolve()
    if root == mounted or not root.is_relative_to(mounted):
        raise ValueError("--save-root must be below the mounted /content/drive.")
    if not gpu_available():
        raise RuntimeError("Select a Colab GPU runtime before launching.")
    return root


def fingerprint(args):
    """Reject changed source, data or settings before reusing any model weights."""
    source = sorted(set(
        [str(path.relative_to(PROJECT_ROOT)).replace(os.sep, "/")
         for path in (PROJECT_ROOT / "src").glob("*.py")]
        + list(REQUIRED_SOURCE)
    ))
    files = source + required_data(args)
    hashes = {relative: hashlib.sha256((PROJECT_ROOT / relative).read_bytes()).hexdigest()
              for relative in files}
    # The command captures all recipe settings; use stable placeholders for paths
    # so moving the checkout after a Colab disconnect does not change the identity.
    commands = {mode: build_command(args, Path("PROJECT"), Path("OUTPUT") / mode, mode)[3:]
                for mode in args.target_scalings}
    return {"format_version": 1, "commands": commands, "files_sha256": hashes}


def prepare_comparison(args, output_dir):
    spec = fingerprint(args)
    manifest = output_dir / "run_config.json"
    if manifest.is_file():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved.get("experiment") != spec:
            raise ValueError("This run has different settings, source or data. Use a new --run-name.")
        return
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Existing output has no run_config.json. Use a new --run-name.")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(manifest, {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": source_commit(PROJECT_ROOT),
        "report_id": "G16", "dataset": "bh", "cell": CELL,
        "encoders": args.encoders, "target_modes": args.target_scalings,
        "splits": split_names(args), "check": args.check,
        "expected_trainings": len(split_names(args)) * len(args.encoders) * len(args.target_scalings),
        "experiment": spec,
    })


def validate_results(output_dir, args, mode):
    path = output_dir / "approach1_per_split.csv"
    if not path.is_file():
        raise RuntimeError("Missing results; inspect " + str(output_dir / "console.log"))
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    expected = {(split, encoder) for split in split_names(args) for encoder in args.encoders}
    actual = [(row.get("split"), row.get("encoder")) for row in rows]
    if len(rows) != len(expected) or set(actual) != expected:
        raise RuntimeError("Unexpected or incomplete BH CV experiment set in " + str(path))
    counts = (64, 32, 32) if args.check else (2491, 277, 1187)
    for row in rows:
        if row.get("status") != "success":
            raise RuntimeError("%s / %s failed: %s" % (
                row.get("split"), row.get("encoder"), row.get("error") or "inspect grid.log"))
        if (row.get("dataset"), row.get("split_kind"), row.get("cell"), row.get("target_scaling")) != (
            "bh", "cv", CELL, TARGET_SCALINGS[mode]
        ):
            raise RuntimeError("Unexpected dataset, configuration or target scaling in " + str(path))
        try:
            sizes = tuple(int(float(row.get(key, ""))) for key in ("n_train", "n_valid", "n_test"))
        except (ValueError, OverflowError) as error:
            raise RuntimeError("Missing sample counts in " + str(path)) from error
        if sizes != counts:
            raise RuntimeError("Unexpected train/valid/test sample counts in " + str(path))
        checkpoint = output_dir / "runs" / row["encoder"] / "bh" / row["split"] / CELL / "model.pt"
        if not checkpoint.is_file():
            raise RuntimeError("Missing selected checkpoint: " + str(checkpoint))
        row["target_mode"] = mode
    return rows


def write_comparison(output_dir, rows):
    import pandas as pd
    from artifact_io import atomic_output_path
    from run_approach1_grid import summarize_grid

    results = pd.DataFrame(rows)
    summaries = []
    for mode, group in results.groupby("target_mode", sort=False):
        summary = summarize_grid(group)
        summary.insert(0, "target_mode", mode)
        summary.insert(1, "target_scaling", TARGET_SCALINGS[mode])
        summaries.append(summary)
    for name, frame in (
        ("bh_g16_per_split.csv", results),
        ("bh_g16_summary.csv", pd.concat(summaries, ignore_index=True)),
    ):
        with atomic_output_path(output_dir / name) as temporary:
            frame.to_csv(temporary, index=False)


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.encoders = list(dict.fromkeys(args.encoders))
    args.target_scalings = list(dict.fromkeys(args.target_scalings))
    name = args.run_name + ("_check" if args.check else "")
    output_dir = args.save_root.expanduser().resolve() / name
    count = len(split_names(args)) * len(args.encoders) * len(args.target_scalings)
    print("G16 / BH CV only: %d trainings (%d splits x %d encoders x %d target modes)" % (
        count, len(split_names(args)), len(args.encoders), len(args.target_scalings)), flush=True)
    print("Output:", output_dir, flush=True)
    if args.dry_run:
        for mode in args.target_scalings:
            print(shlex.join(build_command(args, PROJECT_ROOT, output_dir / mode, mode)))
        print("Dry run: no files created or training launched.")
        return 0
    try:
        root = validate_runtime(args)
        output_dir = root / name
        prepare_comparison(args, output_dir)
        completion = output_dir / "completion.json"
        if completion.exists():
            completion.unlink()
        rows = []
        for mode in args.target_scalings:
            mode_dir = output_dir / mode
            mode_dir.mkdir(exist_ok=True)
            command = build_command(args, PROJECT_ROOT, mode_dir, mode)
            write_json(mode_dir / "command.json", {"command": command})
            print("Starting", mode, "| console:", mode_dir / "console.log", flush=True)
            print("Command:", shlex.join(command), flush=True)
            returncode = run_training(command, PROJECT_ROOT, mode_dir)
            if returncode:
                raise RuntimeError("Training exited with code %d; inspect %s" % (
                    returncode, mode_dir / "console.log"))
            rows.extend(validate_results(mode_dir, args, mode))
            write_comparison(output_dir, rows)
            print(mode, "complete; comparison CSVs updated.", flush=True)
        write_json(completion, {
            "status": "success", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_successful": len(rows),
        })
        print("SUCCESS:", len(rows), "trainings; summary:", output_dir / "bh_g16_summary.csv", flush=True)
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Rerun the same command to resume from saved epochs.", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
