# R10 — Position-Sensitive Ring-Local Isoxazole Descriptors — Frozen Protocol

- **Protocol ID:** `r10-ring-local-features-v1`
- **Status:** Frozen before executing R10 scoring on real `Data/npz/bh/test3` yields
- **Base branch/commit:** `jepa-additive-response` at `a3eb5d3821bf8a6e370e104d074a959806f2602a`
- **Working branch:** `r10-ring-local-features`
- **Prior decision preserved:** JEPA Stage 1 (`jepa-additive-response-v1`) **FAILED** its pre-registered gate (`S = +0.1438`, `9/11` wins, `p = 0.116 > 0.10`; the two dibenzylamino isoxazole regioisomers contributed `71.9%` of probe SSE). That decision remains unchanged. No JEPA Stage 2 or neural training runs in R10.
- **Evidence status:** Exploratory (motivated by the prior JEPA Stage 1 regioisomer observation and R02-Extended regioisomer errors). No post-hoc threshold edits; no claim of statistical significance without evidence.

## 1. Hypothesis

Position-sensitive local electronic and steric representations anchored to the explicit isoxazole ring numbering (`O1-N2-C3-C4-C5`) can improve prediction of 15-dimensional additive-halide yield-response profiles over Morgan fingerprints, especially for regioisomers.

## 2. Locked Split and Shared Evaluation Protocol

Identical to `jepa-additive-response-v1` (reusing `src/jepa_feasibility.py` directly):
- Dataset: `Data/npz/bh/test3`, `n_folds=3`, `fold=0`, `cv_seed=42`, `final_test=False` (rejected if `True`).
- Pool: `3,059` rows → exclude `[521]` (`c1ccc(-c2cnoc2)cc1`) → `3,058` clean rows → **`1,980` optimization rows** (`11` additives × `180` contexts: `15` aryl halides × `4` ligands × `3` bases, `1` product/context, percentage points).
- Inner-validation (`1,078` rows, `6` additives) and outer-test (`896` rows, `5` additives) yields remain strictly sealed.
- **Never exclude difficult additives.** All `11` optimization additives are scored (`165 = 11 × 15` out-of-fold cells).
- Evaluation: `11` leave-one-additive-out (LOAO) folds in canonical sorted additive order. Recompute reference mean `m_T(c)` and ALL feature scalers strictly from the `10` training additives `T` inside every fold (and inside every permutation fold).
- Model: fixed multioutput ridge regression with unpenalized intercept, `alpha = 1.0`, `float64`, zero tuning.
- Permutation test: `999` whole-additive block permutations (`np.random.default_rng(42)`), shared identically across Arms A, B, and C for exact paired comparison; `p = (1 + count(S_perm >= S)) / 1000`.

## 3. Controlled Three-Arm Comparison

| Arm | Name | Feature Matrix (per LOAO training fold `T`) |
| --- | --- | --- |
| **A** | `morgan` | Repository Morgan `log1p` counts (`src/chemical_features.py`: radius `2`, dim `2048`, chirality `True`, `float64`), unscaled (exact reproduction of JEPA Stage 1). |
| **B** | `ring_local` | Fixed `120` position-sensitive RDKit isoxazole `O1-N2-C3-C4-C5` descriptors (below), z-scored strictly on training rows `T` (`ddof=0`; columns with `std_T <= 1e-12` set to `0.0`). |
| **C** | `morgan_plus_ring_local` | Horizontal concatenation `[X_morgan, zscore_T(X_ring_local)]` (`2,168` dims), fit with the same fixed ridge `alpha = 1.0` in `float64`. |

*(Note: zero hyperparameter sweeps or block-weight tuning; raw block squared norms are logged transparently for diagnostics.)*

## 4. Frozen Ring-Local Descriptor Family (`120` descriptors, RDKit only, no AAM)

Isoxazole core identification uses the unique aromatic 5-membered SMARTS `[#8;r5;a]1:[#7;r5;a]:[#6;r5;a]:[#6;r5;a]:[#6;r5;a]:1`, mapped strictly in order `(O1, N2, C3, C4, C5)` (order-independent of input SMILES). Reactions/molecules lacking exactly 1 match or producing non-finite Gasteiger charges fail loudly with explicit validity masks (no silent zero-imputation).

1. **Position substitution indicators (`21` = 7 × 3 carbons `C3, C4, C5`):**
   - `is_sub_{p}`, `is_fused_{p}`, `exo_is_c_{p}`, `exo_is_hetero_{p}`, `exo_is_arom_{p}`, `exo_is_carbonyl_{p}`, `exo_is_sp3_{p}`.
2. **Ring-local Gasteiger partial charges (`21`):**
   - Core ring (`5`): `q_O1`, `q_N2`, `q_C3`, `q_C4`, `q_C5`.
   - Core summaries/gradients (`7`): `q_ring_sum`, `q_ring_abs_sum`, `q_ring_std`, `q_N2_minus_O1`, `q_C3_minus_C5`, `q_C3_minus_N2`, `q_C5_minus_O1`.
   - Per-carbon (`C3, C4, C5`) substituent (`9`): `q_exo_first_{p}`, `q_exo_total_{p}`, `q_sub_mean_{p}` (`0.0` when unsubstituted/fused-only).
3. **Local heteroatom environments (`22`):**
   - Per-carbon (`C3, C4, C5`) subtree (`18`): `sub_hetero_{p}`, `sub_n_{p}`, `sub_o_{p}`, `sub_hal_{p}`, `sub_hbd_{p}`, `sub_dist1_hetero_{p}`.
   - Around coordination sites (`4`): `hetero_d2_N2`, `hetero_d2_O1`, `hetero_d3_N2`, `hetero_d3_O1`.
4. **Substituent size and branching (`24` = 8 × 3 carbons `C3, C4, C5`):**
   - `sub_heavy_{p}`, `sub_mw_{p}`, `sub_mr_{p}` (Crippen molar refractivity contribution sum), `sub_depth_{p}`, `sub_branch_{p}`, `sub_deg1_{p}`, `sub_rings_{p}`, `sub_arom_atoms_{p}`.
5. **Steric proxies around `N2` and `O1` (`8`):**
   - `steric_d2_N2`, `steric_d2_O1`, `steric_d3_N2`, `steric_d3_O1`, `steric_mr_w_N2`, `steric_mr_w_O1`, `steric_mass_w_N2`, `steric_mass_w_O1` (where `*_w_*` weights non-isoxazole atoms by `1 / dist^2`).
6. **Fused-ring environment (`7`):**
   - `has_fused_ring`, `fused_C3_C4`, `fused_C4_C5`, `fused_ring_size`, `fused_ring_is_arom`, `fused_ring_hetero`, `fused_ring_extra_heavy`.
7. **Positional electronic & steric asymmetry (`17`):**
   - `C3 - C5` (`10`): `asym_heavy`, `asym_mw`, `asym_mr`, `asym_depth`, `asym_branch`, `asym_deg1`, `asym_hetero`, `asym_dist1_hetero`, `asym_q_exo_first`, `asym_q_exo_total`.
   - `N2 - O1` (`6`): `asym_steric_d2`, `asym_steric_d3`, `asym_steric_mr_w`, `asym_steric_mass_w`, `asym_hetero_d2`, `asym_hetero_d3`.
   - Fusion (`1`): `asym_fused_C34_minus_C45`.

*(Exocyclic substituent subtrees at `C3, C4, C5` are collected by BFS starting from non-isoxazole neighbors that do NOT share an external ring with the isoxazole core, stopping before re-entering the core ring; fused rings are encoded separately by the fused-ring descriptors.)*

## 5. Metrics and Diagnostic Comparisons (Exploratory)

For every arm (`A`, `B`, `C`) report:
- Pooled skill `S = 1 - SSE_probe / SSE_zero`, `SSE_probe`, `SSE_zero`, pooled RMSE and MAE vs zero baseline, additive wins (`/11`), permutation `n_perm_ge` and `p_value`, and response-profile correlation (flattened `11 × 15` Pearson `r` and Spearman `ρ`, plus per-additive mean correlation).
- Paired deltas `B - A` and `C - A` on pooled `S`, RMSE, MAE, win count, and per-additive SSE.
- **Regioisomer-specific analysis:** detailed predictions, errors, SSE share, and feature-space distances for the two dibenzylamino regioisomers (`c1ccc(CN(Cc2ccccc2)c2ccno2)cc1` vs `c1ccc(CN(Cc2ccccc2)c2ccon2)cc1`), plus structural-only discrimination audit on benzisoxazole and ester regioisomer pairs (`no` val/test yields accessed).
- **Remaining-9 additives summary:** pooled RMSE, MAE, SSE, and skill computed *descriptively* on the other 9 additives (while keeping all 11 additives in the headline metrics!).
- **Reference exploratory check:** JEPA Stage 1 threshold (`S > 0`, `wins >= 6/11`, `p <= 0.10`, unrounded) reported descriptively alongside Arm A/B/C without changing thresholds after seeing results.
- **GPU numerical equivalence:** batched PyTorch CUDA `float64` LOAO ridge + 999 permutations verified against CPU NumPy reference (`max_abs_diff <= 1e-10`).

## 6. Reproducible CLI Commands (inside `syncat_re/`)

```bash
python src/r10_experiment.py --input Data/npz/bh/test3 --out <RUN_DIR> --device cuda --drive-sync-dir <DRIVE_DIR>
python src/analyze_r10.py --exp-dir <RUN_DIR> --drive-sync-dir <DRIVE_DIR>
```
