#!/usr/bin/env bash
set -euo pipefail

# Stage B (M4, M5, M6, M7) GPU Server Launcher for G16 Chemical Feature Fusion.
# Run ONLY after reviewing Stage A results. Final test evaluation is disabled
# unless FINAL_TEST=1 is passed explicitly for frozen configurations.
#
# Modes (first positional arg):
#   env | verify | smoke | validation | confirmation | final_test | analyze
#
# Environment variable overrides:
#   CUDA_DEVICE=0
#   DATA_FOLDER=./Data
#   OUT_ROOT=./logs/chemical_fusion
#   FEATURE_CACHE_DIR=./logs/chemical_fusion/feature_cache
#   EXPERIMENTS="M4 M5 M6 M7"
#   DATASETS="bh suzuki bh_ood"
#   BH_CV_IDS="1"
#   SUZUKI_SPLIT_IDS="1"
#   BH_TEST_IDS="3 4"
#   FOLDS="0 1 2"
#   SEEDS="42 43 44"
#   EPOCHS=500
#   BATCH_SIZE=128
#   HIDDEN=384
#   DEPTH=2
#   DROPOUT=0.1
#   MC_PASSES=30
#   RESUME=1
#   FINAL_TEST=0

MODE="${1:-smoke}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

CUDA_DEVICE="${CUDA_DEVICE:-0}"
DATA_FOLDER="${DATA_FOLDER:-${REPO_ROOT}/Data}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/logs/chemical_fusion}"
FEATURE_CACHE_DIR="${FEATURE_CACHE_DIR:-${OUT_ROOT}/feature_cache}"
EXPERIMENTS="${EXPERIMENTS:-M4 M5 M6 M7}"
DATASETS="${DATASETS:-bh suzuki bh_ood}"
BH_CV_IDS="${BH_CV_IDS:-1}"
SUZUKI_SPLIT_IDS="${SUZUKI_SPLIT_IDS:-1}"
BH_TEST_IDS="${BH_TEST_IDS:-3 4}"
FOLDS="${FOLDS:-0 1 2}"
SEEDS="${SEEDS:-42 43 44}"
EPOCHS="${EPOCHS:-500}"
BATCH_SIZE="${BATCH_SIZE:-128}"
HIDDEN="${HIDDEN:-384}"
DEPTH="${DEPTH:-2}"
DROPOUT="${DROPOUT:-0.1}"
MC_PASSES="${MC_PASSES:-30}"
RESUME="${RESUME:-1}"
FINAL_TEST="${FINAL_TEST:-0}"

LOG_DIR="${OUT_ROOT}/launcher_logs"
mkdir -p "${LOG_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/stage_b_${MODE}_${TIMESTAMP}.log"

RESUME_FLAG=()
if [[ "${RESUME}" == "1" ]]; then
  RESUME_FLAG+=(--resume)
fi

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"

run_logged() {
  echo "[$(date -Iseconds)] CMD: $*" | tee -a "${LOG_FILE}"
  "$@" 2>&1 | tee -a "${LOG_FILE}"
}

case "${MODE}" in
  env)
    run_logged python -c "import sys, torch, rdkit, torch_geometric, pandas, numpy; print('py', sys.version); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available()); print('rdkit', rdkit.__version__); print('pyg', torch_geometric.__version__)"
    run_logged nvidia-smi
    ;;
  verify)
    run_logged python -m pytest test -q
    run_logged python -m flake8 . --count --max-complexity=13 --max-line-length=120 \
      --exclude='./Docs,./syncat_improvement,./logs,./Data' \
      --per-file-ignores="__init__.py:F401, reaction_data.py:C901" --statistics
    ;;
  smoke)
    run_logged python src/run_chemical_fusion_grid.py \
      --preset correctness \
      --experiments M4 M5 M6 M7 \
      --datasets ${DATASETS} \
      --bh-cv-ids ${BH_CV_IDS} \
      --suzuki-split-ids ${SUZUKI_SPLIT_IDS} \
      --bh-test-ids ${BH_TEST_IDS} \
      --data-folder "${DATA_FOLDER}" \
      --feature-cache-dir "${FEATURE_CACHE_DIR}" \
      --out "${OUT_ROOT}/stage_b_smoke" \
      --device cuda:0 \
      --audit-coverage \
      "${RESUME_FLAG[@]}"
    ;;
  validation)
    # Include matched M0 baseline when comparing Stage B candidates.
    STAGE_B_EXPS="${EXPERIMENTS}"
    if [[ " ${STAGE_B_EXPS} " != *" M0 "* ]]; then
      STAGE_B_EXPS="M0 ${STAGE_B_EXPS}"
    fi
    run_logged python src/run_chemical_fusion_grid.py \
      --preset validation \
      --experiments ${STAGE_B_EXPS} \
      --datasets ${DATASETS} \
      --bh-cv-ids ${BH_CV_IDS} \
      --suzuki-split-ids ${SUZUKI_SPLIT_IDS} \
      --bh-test-ids ${BH_TEST_IDS} \
      --folds ${FOLDS} \
      --seeds ${SEEDS} \
      --data-folder "${DATA_FOLDER}" \
      --feature-cache-dir "${FEATURE_CACHE_DIR}" \
      --out "${OUT_ROOT}/stage_b_validation" \
      --hidden "${HIDDEN}" \
      --depth "${DEPTH}" \
      --dropout "${DROPOUT}" \
      --batch-size "${BATCH_SIZE}" \
      --epochs "${EPOCHS}" \
      --mc-passes "${MC_PASSES}" \
      --device cuda:0 \
      --audit-coverage \
      "${RESUME_FLAG[@]}"
    ;;
  confirmation)
    run_logged python src/run_chemical_fusion_grid.py \
      --preset confirmation \
      --experiments ${EXPERIMENTS} \
      --datasets ${DATASETS} \
      --bh-cv-ids ${BH_CV_IDS} \
      --suzuki-split-ids ${SUZUKI_SPLIT_IDS} \
      --bh-test-ids ${BH_TEST_IDS} \
      --folds ${FOLDS} \
      --data-folder "${DATA_FOLDER}" \
      --feature-cache-dir "${FEATURE_CACHE_DIR}" \
      --out "${OUT_ROOT}/stage_b_confirmation" \
      --hidden "${HIDDEN}" \
      --depth "${DEPTH}" \
      --dropout "${DROPOUT}" \
      --batch-size "${BATCH_SIZE}" \
      --epochs "${EPOCHS}" \
      --mc-passes "${MC_PASSES}" \
      --device cuda:0 \
      --audit-coverage \
      "${RESUME_FLAG[@]}"
    ;;
  final_test)
    if [[ "${FINAL_TEST}" != "1" ]]; then
      echo "Refusing final_test without FINAL_TEST=1" >&2
      exit 1
    fi
    run_logged python src/run_chemical_fusion_grid.py \
      --preset final_test \
      --final-test \
      --experiments ${EXPERIMENTS} \
      --datasets ${DATASETS} \
      --bh-cv-ids ${BH_CV_IDS} \
      --suzuki-split-ids ${SUZUKI_SPLIT_IDS} \
      --bh-test-ids ${BH_TEST_IDS} \
      --seeds ${SEEDS} \
      --data-folder "${DATA_FOLDER}" \
      --feature-cache-dir "${FEATURE_CACHE_DIR}" \
      --out "${OUT_ROOT}/stage_b_final_test" \
      --hidden "${HIDDEN}" \
      --depth "${DEPTH}" \
      --dropout "${DROPOUT}" \
      --batch-size "${BATCH_SIZE}" \
      --epochs "${EPOCHS}" \
      --mc-passes "${MC_PASSES}" \
      --device cuda:0 \
      --audit-coverage \
      "${RESUME_FLAG[@]}"
    ;;
  analyze)
    GRID_DIR="${GRID_DIR:-${OUT_ROOT}/stage_b_validation}"
    run_logged python src/analyze_chemical_fusion.py \
      --grid-dir "${GRID_DIR}" \
      --out "${GRID_DIR}/analysis"
    ;;
  *)
    echo "Unknown mode: ${MODE}. Expected: env | verify | smoke | validation | confirmation | final_test | analyze" >&2
    exit 1
    ;;
esac
