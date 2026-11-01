#!/bin/bash
#SBATCH --job-name=syncat-step1
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=slurm/logs/syncat-step1-%j.out
#SBATCH --error=slurm/logs/syncat-step1-%j.err

# Run G10, G6 and G16 with both GINE and D-MPNN. Hold out 10% of the existing
# training portion for internal validation (63/7/30 overall for 70/30 data).
# Select the lowest-validation-loss checkpoint. Keep z-scored targets, MSE,
# shuffling, MultiStepLR, 30 MC-dropout passes and clipped yields.
#
# ---------------------------------------------------------------------------
# QUICK START (submit from the repository root)
# ---------------------------------------------------------------------------
# 1) Pilot: 12 runs (3 cells x 2 encoders x BH fullcv01 / Suzuki split_0).
#       MODE=pilot sbatch slurm/grid_step1.sbatch
#
# 2) Full grid, 144 runs = 3 cells x 2 encoders x 24 splits,
#    as two parallel jobs with separate output folders:
#       MODE=bh     sbatch slurm/grid_step1.sbatch
#       MODE=suzuki sbatch slurm/grid_step1.sbatch
#
# 3) Plumbing check on a GPU (tiny slices, 3 cells, 2 epochs, no BH test):
#       MODE=smoke_light sbatch slurm/grid_step1.sbatch
#
# 4) Everything in ONE job on one GPU (sequential; resubmit to resume):
#       sbatch slurm/grid_step1_all.sbatch
#
# ---------------------------------------------------------------------------
# MODE profiles
# ---------------------------------------------------------------------------
#   full          G10/G6/G16, both encoders, all 24 splits (default; 144 runs)
#   pilot         BH fullcv01 + Suzuki split_0 (12 runs)
#   bh            BH CV+Tests, both encoders (84 runs)
#   suzuki        Suzuki split_0..9, both encoders (60 runs)
#   smoke_light   tiny slices, 2 epochs (12 runs; plumbing only)
#
# Environment overrides (all optional):
#   DATASETS=all|bh|suzuki   CELLS="selected3"   OUT=../logs/...
#   ENCODERS="gine dmpnn" (set gine or dmpnn for a single-encoder job)
#   EXTRA_ARGS="--bh_splits ..."   EPOCHS=500   MC_PASSES=30
#   WORKERS=2   BATCH_SIZE=128   ENV_NAME=syncat   MODULE_NAME=Miniconda3
#   DRY_RUN=1   print the resolved command and exit before using the GPU
#
# Example with a shorter wall time and a custom output folder:
#   MODE=bh OUT=../logs/selected3_try1/ sbatch --time=1-00:00:00 slurm/grid_step1.sbatch
#
# Resubmit the same command to resume: successful matching encoder/recipe rows
# are skipped. Add --rerun_successful via EXTRA_ARGS to repeat them.
# ---------------------------------------------------------------------------

set -euo pipefail

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) started $(date)"

# --- environment (tolerant + overridable) ----------------------------------
ENV_NAME="${ENV_NAME:-syncat}"
MODULE_NAME="${MODULE_NAME:-Miniconda3}"

if ! command -v module >/dev/null 2>&1; then
    for _modinit in /etc/profile.d/modules.sh /usr/share/Modules/init/bash /etc/profile.d/module.sh; do
        if [ -r "$_modinit" ]; then . "$_modinit"; break; fi
    done
fi

if ! command -v conda >/dev/null 2>&1 && command -v module >/dev/null 2>&1; then
    module load "$MODULE_NAME" || true
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda not found. Load it (e.g. 'module load $MODULE_NAME') or set MODULE_NAME." >&2
    exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

# --- locate repo (submit dir, NOT the spooled script) ----------------------
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -d "$REPO_DIR/src" ]; then
    echo "ERROR: no 'src' under $REPO_DIR. Submit from the repository root:" >&2
    echo "       cd <repo> && MODE=pilot sbatch slurm/grid_step1.sbatch" >&2
    exit 1
fi
cd "$REPO_DIR/src"

echo "Repository: $REPO_DIR"
echo "Working directory: $(pwd)"
echo "Conda environment: $CONDA_DEFAULT_ENV"
echo "Conda prefix: $CONDA_PREFIX"
echo "Python executable: $(which python)"
python --version

if command -v git >/dev/null 2>&1; then
    echo "Git branch: $(git branch --show-current)"
    echo "Git commit: $(git rev-parse HEAD)"
fi

# --- thread limits match the allocation ------------------------------------
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONUNBUFFERED=1
export TQDM_DISABLE=1

# --- resolve the run profile ------------------------------------------------
MODE="${MODE:-full}"
DATASETS="${DATASETS:-}"
CELLS="${CELLS:-}"
ENCODERS="${ENCODERS:-gine dmpnn}"
OUT="${OUT:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
EPOCHS="${EPOCHS:-500}"
MC_PASSES="${MC_PASSES:-30}"
WORKERS="${WORKERS:-2}"
BATCH_SIZE="${BATCH_SIZE:-128}"

SMOKE_ARGS=()

case "$MODE" in
    pilot)
        DATASETS="${DATASETS:-all}"
        CELLS="${CELLS:-selected3}"
        OUT="${OUT:-../logs/selected3_validation_pilot/}"
        if [ -z "$EXTRA_ARGS" ]; then
            EXTRA_ARGS="--bh_splits fullcv01_split70 --suzuki_splits split_0"
        fi
        ;;
    bh)
        DATASETS="${DATASETS:-bh}"
        CELLS="${CELLS:-selected3}"
        OUT="${OUT:-../logs/selected3_validation_bh/}"
        ;;
    suzuki)
        DATASETS="${DATASETS:-suzuki}"
        CELLS="${CELLS:-selected3}"
        OUT="${OUT:-../logs/selected3_validation_suzuki/}"
        ;;
    full)
        DATASETS="${DATASETS:-all}"
        CELLS="${CELLS:-selected3}"
        OUT="${OUT:-../logs/selected3_validation_full/}"
        ;;
    smoke_light)
        DATASETS="${DATASETS:-all}"
        CELLS="${CELLS:-selected3}"
        OUT="${OUT:-../logs/selected3_validation_smoke_light/}"
        # Keep an explicit EPOCHS/MC_PASSES override; otherwise use tiny values.
        if [ "$EPOCHS" = "500" ]; then EPOCHS=2; fi
        if [ "$MC_PASSES" = "30" ]; then MC_PASSES=3; fi
        SMOKE_ARGS=(--smoke --smoke_profile light)
        ;;
    *)
        echo "ERROR: unknown MODE='$MODE'. Use pilot, bh, suzuki, full, or smoke_light." >&2
        exit 2
        ;;
esac

mkdir -p "$OUT"

# --- build the command (arrays keep spaces in labels/arguments safe) --------
read -r -a CELL_ARGS <<< "$CELLS"
read -r -a ENCODER_ARGS <<< "$ENCODERS"
CMD=(python -u -W ignore::FutureWarning run_approach1_grid.py
    --datasets "$DATASETS"
    --cv_ids 1 2 3 4 5 6 7 8 9 10
    --test_ids 1 2 3 4
    --split_columns split_70
    --split_ids 0 1 2 3 4 5 6 7 8 9
    --cells "${CELL_ARGS[@]}"
    --encoders "${ENCODER_ARGS[@]}"
    --output_dir "$OUT"
    --epochs "$EPOCHS" --patience 0 --batch_size "$BATCH_SIZE"
    --lr 1e-3 --weight_decay 1e-5 --dropout 0.1
    --emb_dim 384 --layer 2 --attention_layer 2 --num_heads 16
    --reaction_combine concat --seed 42 --num_workers "$WORKERS"
    --shuffle_train --target_scaling zscore --loss mse
    --lr_scheduler multistep --lr_milestones 400 450 --lr_gamma 0.1
    --valid_ratio 0.1 --checkpoint_select best_val
    --mc_dropout_passes "$MC_PASSES" --clip_predictions)

if [ -n "$EXTRA_ARGS" ]; then
    read -r -a EXTRA_ARRAY <<< "$EXTRA_ARGS"
    CMD+=("${EXTRA_ARRAY[@]}")
fi
if [ ${#SMOKE_ARGS[@]} -gt 0 ]; then
    CMD+=("${SMOKE_ARGS[@]}")
fi

echo "MODE=$MODE"
echo "DATASETS=$DATASETS"
echo "OUT=$OUT"
echo "EPOCHS=$EPOCHS  MC_PASSES=$MC_PASSES  WORKERS=$WORKERS  BATCH_SIZE=$BATCH_SIZE"
echo "CELLS=$CELLS"
echo "ENCODERS=$ENCODERS"
printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "DRY_RUN=1: exiting before the GPU check."
    exit 0
fi

# --- fail loudly if no GPU --------------------------------------------------
nvidia-smi
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('GPU:', torch.cuda.get_device_name(0))"

# --- the actual run ---------------------------------------------------------
"${CMD[@]}"

echo "Finished $(date)"
