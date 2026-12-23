# R05 — G16 with Matched Additive Difference Supervision

Controlled single-change experiment testing whether adding an auxiliary within-batch matched-additive difference MSE loss improves BH OOD generalization without changing the `D-MPNN + G16` architecture (`1,453,057` trainable parameters).

> **Execution status:** Implemented and statically reviewed **without local code execution**. Remote execution on Google Colab Pro (NVIDIA L4) is required before claiming passing checks or experimental outcomes.

## Objective & Exact Math

For standardized training targets $z_i$ and unclipped, undetached predictions $p_i$ from the single existing forward pass:

- Standard regression loss: $L_{\text{mse}} = \text{mean}((p_i - z_i)^2)$
- Matched pairs $(i, j)$ in the mini-batch ($i < j$): identical `(aryl_halide, nucleophile, catalyst, ligand, base, product)` and different `additive` (strictly inside the current inner training partition, yield-blind).
- Auxiliary loss: $L_{\text{diff}} = \text{mean}\big(((p_i - p_j) - (z_i - z_j))^2\big)$ (exact `0` if batch has no valid pairs).
- Total loss: $L_{\text{total}} = L_{\text{mse}} + \lambda_{\text{diff}} L_{\text{diff}}$ (`M0`: `0.0`, `R05`: `0.25`).

Within a context $c$ having $m_c$ distinct-additive reactions in a mini-batch and residuals $r_i = p_i - z_i$:

$$\sum_{i < j \in c} (r_i - r_j)^2 = m_c \sum_{i \in c} (r_i - \bar{r}_c)^2$$

Thus $L_{\text{diff}}$ penalizes within-context residual variance across additives, is invariant to constant context offsets $\bar{r}_c$, and weights larger in-batch context clusters proportionally to $m_c$. Note that derived matched pairs are **not** independent experimental measurements.

## Backward-Compatible CLI Flag

`src/run_chemical_fusion.py` adds `--difference-loss-weight` (default `0.0`). When `0.0`, `M0` runs identically with zero extra RDKit parsing and zero extra RNG consumption. The weight is included in `config_fingerprint` and `last_state.pt` to prevent accidental cross-resumption between `M0` and `R05`.

## Remote Commands (inside `syncat_re/`)

```bash
# 1. Verify R02 motivation + pre-flight batch pair coverage
python3 src/verify_r02_motivation.py \
  --input Data/npz/bh/test3 \
  --r02-dir /path/to/g16_additive_error_diagnosis \
  --out logs/chemical_fusion/r05_matched_difference/r02_motivation_verified.json

# 2. Full repo pytest & flake8 (report any pre-existing unrelated failures honestly)
python3 -m pytest test -q
python3 -m flake8 . --count --max-complexity=13 --max-line-length=120 \
  --exclude='./Docs,./syncat_improvement,./logs,./Data' \
  --per-file-ignores="__init__.py:F401, reaction_data.py:C901" --statistics

# 3. CPU smoke test (verifies real matched pairs & nonzero L_diff)
python3 src/run_r05_experiment.py \
  --input Data/npz/bh/test3 \
  --out logs/chemical_fusion/r05_matched_difference_smoke \
  --seeds 42 --device cpu --smoke

# 4. Full paired 6-run pilot (M0 & R05 x seeds 42, 43, 44 on NVIDIA L4)
python3 src/run_r05_experiment.py \
  --input Data/npz/bh/test3 \
  --out logs/chemical_fusion/r05_matched_difference \
  --seeds 42 43 44 --r05-weight 0.25 --device cuda --resume
```

## Outputs

- Per run: `config.json`, `environment.json`, `split_metadata.json`, `training_history.csv`, `predictions.csv`, `summary.json`, `matched_pair_coverage.csv`, `console.log`.
- Aggregate (`analysis/`): `metrics_per_seed.csv`, `metrics_per_additive.csv`, `matched_pair_metrics.csv`, `matched_pair_coverage.csv`, `error_decomposition.csv`, `paired_differences.csv`, `experiment_summary.csv`, `report_tables.md`, `r05_summary.json`.
- Figures (`analysis/figures/`): `fig_01`–`fig_09` (consistent M0/R05 colors and shared axes).
- Colab notebook: `colab/r05-matched-difference.ipynb` (`RUN_FULL_TRAINING = False` by default).
