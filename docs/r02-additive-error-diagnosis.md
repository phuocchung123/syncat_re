# R02 — Multi-Seed BH Additive Error Decomposition

Diagnostic experiment investigating why baseline `M0` (`D-MPNN + G16`, `1,453,057` params, Step 1 recipe) generalizes poorly to unseen Buchwald–Hartwig additives on `test3` fold 0.

> **Execution status:** Implemented and statically reviewed **without local code execution**. Remote execution on Google Colab Pro (NVIDIA L4) is required before reporting results or claiming passing tests.

## Scope

- Model: unchanged `M0` (`D-MPNN`, `hidden=384`, `depth=2`, `dropout=0.1`, G16 relation network, Step 1 recipe, default CUDA settings).
- Split: `bh_ood` `test3`, clean overlap removal (`n_outer_pool_clean=3058`, row `521` excluded), grouped inner `fold 0` (`n_train=1980`, `n_eval=1078`, 6 unseen validation additives).
- Seeds: `42`, `43`, `44`.
- Outer test strictly locked (`final_test=False`).
- Signed-error convention: `e_i = predicted_yield_i - true_yield_i` (positive = overprediction).
- Prediction modes reported separately: `mc_clipped` (MC-30 dropout + training-bound clipping) and `det_unclipped` (deterministic unclipped).
- Bias decomposition (`SSE_total = SSE_bias + SSE_remaining`) is strictly diagnostic only — validation-derived offsets are never used to adjust predictions.

## Remote Verification & Execution Commands (inside `syncat_re/`)

```bash
# 1. Unit & integration tests (new R02 + chemical fusion suite)
python3 -m pytest test/test_chemical_*.py test/test_additive_error_diagnosis.py -q

# 2. Flake8 check on R02 files
python3 -m flake8 src/analyze_additive_errors.py src/run_r02_diagnosis.py \
  test/test_additive_error_diagnosis.py --max-complexity=13 --max-line-length=120 --statistics

# 3. Real-data smoke test (tiny subset, 2 epochs, hidden=32)
python3 src/run_r02_diagnosis.py \
  --input Data/npz/bh/test3 \
  --out logs/chemical_fusion/g16_additive_error_diagnosis_smoke \
  --smoke

# 4. Full Stage B-F diagnostic run (~48-50 min on NVIDIA L4, ~725 MB VRAM)
python3 src/run_r02_diagnosis.py \
  --input Data/npz/bh/test3 \
  --out logs/chemical_fusion/g16_additive_error_diagnosis \
  --seeds 42 43 44 \
  --resume
```

## Outputs (`<out>/`)

Top-level provenance: `config.json`, `environment.json`, `training_reference.json` (training-only unique additives for Stage E similarity).

Per-seed runs (`runs/M0/bh_ood/test3/fold0/seed{42,43,44}/`): `predictions.csv`, `training_history.csv`, `summary.json`, `split_metadata.json`, `config.json`. (`.pt` checkpoints are discarded when exporting CSV/JSON/PNG summaries to Drive/ZIP.)

Analysis outputs (`analysis/`):
- **10 CSVs:** `predictions_per_reaction.csv`, `metrics_per_seed.csv`, `metrics_per_additive.csv`, `error_decomposition.csv`, `additive_halide_interactions.csv`, `additive_ligand_interactions.csv`, `additive_base_interactions.csv`, `molecular_similarity.csv`, `seed_stability.csv`, `ensemble_comparison.csv`.
- **10 figures (`analysis/figures/`):** `fig_01` through `fig_10` (observed vs predicted, mean signed error, MAE/RMSE, SSE share, bias decomposition, halide/ligand/base heatmaps, similarity vs error, seed vs ensemble).
- **Summary:** `diagnosis_summary.json`, `report_tables.md`.

## Colab Pro Notebook

Open `colab/r02-additive-error-diagnosis.ipynb` on Google Colab Pro with an **NVIDIA L4** GPU runtime. It clones branch `g16-chemical-fusion`, preserves Colab's CUDA PyTorch, runs `pytest` + `flake8` + smoke checks before training, supports resume after disconnects, and exports CSV/JSON/PNG/MD/log files only (discarding `.pt` checkpoints).
