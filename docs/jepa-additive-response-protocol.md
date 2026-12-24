# SynCat Additive-Response Feasibility Study and Conditional JEPA Pilot — Frozen Protocol

- **Protocol ID:** `jepa-additive-response-v1`
- **Status:** Frozen before executing Stage 1 on real `Data/npz/bh/test3` yields
- **Base commit:** `g16-chemical-fusion` at `ee988ad3ad417165ec3b3a5d9ba1ea37eca607c2`
- **Working branch:** `jepa-additive-response`
- **Scientific framing:** **J1** is a **supervised, JEPA-inspired auxiliary task**. Optimization-set reaction yields define its regression targets. This protocol makes no claim that external JEPA papers prove a reaction-yield gain, uses no atom-to-atom mapping (AAM), no external pretraining, no hyperparameter or model sweep, and no outer-test evaluation.

## 1. Hypothesis

`[hypothesis]` Additive molecular structure may predict relative yield responses across Buchwald–Hartwig aryl halides. If so, training the shared D-MPNN encoder to predict a low-dimensional response embedding derived solely from training labels may improve yield predictions for unseen additives.

## 2. Locked Split Definition (Fixed Before Viewing Yields)

- **Dataset:** `Data/npz/bh/test3` only.
- **Outer test:** Strictly locked (`final_test=False`; any `--final-test` switch is rejected). Outer-test SMILES are used solely to detect and exclude overlapping additives. Outer-test yields are never inspected, scored, or exported.
- **Pool reconstruction:** `train.npz` followed by `valid.npz` via `GraphDataset` + `ConcatGraphDataset` in repository order.
- **Expected counts (hard abort on mismatch):**
  - Original pool rows: `3,059`
  - Excluded zero-based pool index: `[521]` (canonical additive overlapping outer test: `c1ccc(-c2cnoc2)cc1`)
  - Clean eligible rows: `3,058`
  - Grouped additive CV: `n_folds=3`, `fold=0`, `cv_seed=42` (yield-blind sorted canonical additives via `make_grouped_additive_folds`)
  - Optimization rows: `1,980` (`11` canonical additives × `180` contexts)
  - Inner-validation rows: `1,078` (`6` held-out canonical additives; sealed throughout Stage 1)
  - Zero additive overlap between outer test and clean pool, and between optimization and inner validation
- **Context structure on optimization rows:** Using `parse_bh_context_and_additive` and canonical SMILES, a context `c = (aryl_halide, nucleophile, catalyst, ligand, base, product)` must satisfy:
  - Exactly `1` optimization observation per `(additive, context)` cell (`11 × 180 = 1,980`)
  - `15` aryl halides × `4` ligands × `3` bases = `180` contexts
  - `1` product per context (single fragment, unique per `(halide, ligand, base)`)
  - Yield units in percentage points (`[0, 100]`, max `> 1.5`)

## 3. Stage 1 — Deterministic CPU Structure-to-Profile Feasibility Probe

No G16 neural training runs in Stage 1. The six inner-validation additives remain sealed.

1. **Descriptive 2-vs-2 ligand-partition check (optimization rows only):**
   - Subtract the mean yield across the 11 optimization additives in each context `c`.
   - Average these centered differences for each `(additive, halide)` over all 3 bases and each 2-ligand group.
   - Across all 3 distinct 2-vs-2 partitions of the 4 canonically sorted ligands, flatten the two aligned `11 × 15` matrices and report Pearson correlation (plus Spearman as secondary info).
   - Caveat: Reproducibility of a measured profile cannot establish predictability from molecular structure.
2. **Leave-one-additive-out (LOAO) cross-validation inside the 11 optimization additives:**
   - Iterate in canonical sorted additive order. For each held-out additive `a_k`, let `T` be the remaining 10 training additives.
   - Recompute context reference mean `m_T(c) = mean_{a in T} y(a, c)` strictly from `T`. Never precenter all 11 together.
   - Form 15-dimensional halide profiles `P_T(a, h) = mean_{(l, b)} [y(a, c(h, l, b)) - m_T(c(h, l, b))]` over the 12 `(ligand, base)` combinations for halide `h`, using canonical sorted halide order.
   - Use repository Morgan `log1p` counts from `src/chemical_features.py` (`radius=2`, `fpSize=2048`, `includeChirality=True`), cast to `float64`.
   - Fit one fixed multioutput ridge regression with unpenalized intercept and `alpha=1.0` in `float64` (exact dual Woodbury solve, algebraically equivalent to primal ridge). One training example is one additive. No tuning.
   - Predict held-out additive `a_k`'s 15-dim profile from its Morgan vector alone, then score against `P_T(a_k, h)` formed using the same 10-additive reference `m_T(c)`. Baseline predictor is the zero vector (`0.0`).
   - Save a fold-by-fold fit-ID audit and all `165 = 11 × 15` out-of-fold predictions.
3. **Scoring metrics (11 additives are the units of evidence):**
   - Per-additive and pooled RMSE and MAE (probe vs zero).
   - Pooled skill `S = 1 - SSE_probe / SSE_zero` across all 165 cells (`float64`, require `SSE_zero > 0`).
   - Win count: additive `a` is a win iff `SSE_probe(a) < SSE_zero(a)` (strict, unrounded).
4. **One-sided additive-block permutation test:**
   - Canonical sorted additive order, `np.random.default_rng(42)`.
   - Generate `999` random permutations of whole structure-to-additive assignments while keeping each additive's complete 180-row response block intact. Never permute individual reactions or halide cells.
   - Rerun the exact same 11-fold LOAO ridge scoring for each permutation.
   - Compute `p = (1 + count(S_perm >= S)) / 1000` (exact `float64`, unrounded).
5. **Predefined Exploratory PASS Gate (no rounding, no post-hoc changes):**
   - **ALL three** must hold:
     - `S > 0.0`
     - `n_wins >= 6` (of `11` additives)
     - `p <= 0.10`
   - Any missing, invalid, or nonfinite value, zero denominator, incomplete coverage (`!= 165` cells, `!= 11` folds, `!= 999` permutations), or failed integrity check blocks Stage 2.
   - Persist `stage1/gate.json` containing rule, inputs, commit, protocol hash, split hash, data fingerprint, scores, `passed`, and `reasons`, then independently recompute and verify the gate from the saved CSVs.
   - On **FAIL**: preserve negative result, skip all smoke/pilot fits, archive with checksums + ZIP, disconnect Colab.
   - On **PASS**: proceed to Stage 2 CPU smoke check and then the six paired CUDA L4 fits.

## 4. Stage 2 — Paired M0 vs J1 Pilot (PASS Only)

Single controlled change: add the J1 supervised auxiliary response-embedding task behind a default-off option. Gate validation from saved Stage 1 evidence is enforced in both runner and notebook with no force-pass flag.

- **M0 (control):** Fresh D-MPNN + G16 Step 1 (`hidden=384, depth=2, dropout=0.1`), MSE on yield z-scored on the 1,980 optimization rows only. Chemical fusion disabled; R05 `--difference-loss-weight 0.0` in both arms. Never reuse historical M0 predictions or weights.
- **J1 frozen target encoder (optimization rows only):**
  - Recompute the `11 × 15` response matrix using all 11 optimization additives for each context mean `m(c)`.
  - Fit deterministic 3-component PCA via full SVD on the mean-centered `11 × 15` matrix (deterministic sign convention: largest-magnitude loading entry per component is positive). Abort on deficient rank or degenerate scales.
  - Center and scale the 3 component scores to unit population training SD (`ddof=0`). Freeze the transform and save column order, centering, components, scales, explained variance, fit IDs, and `transform_hash`.
  - For a training row `(a, h, l, b)` with ligand `L = l`, compute additive `a`'s profile averaged over the *other three ligands* (`l' != L`) and all `3` bases (`9` cells per halide `h`), using the shared `m(c)`, and project through the frozen transform.
- **J1 predictor head (training only):**
  - Take the live, undetached additive D-MPNN embedding `r_tokens[b, additive_slot[b]]` before G16 pair expansion from the same forward pass.
  - Identify `additive_slot` using `BHRoleAssigner` chemical roles and `r_mask`; reject missing, ambiguous, or padded slots.
  - Apply `LayerNorm(emb_dim) -> Linear(emb_dim, 3)`.
  - Yield path is unchanged; never feed identity, profile, target, or yield into the yield head. Evaluation uses only the ordinary G16 prediction path.
- **Loss:**
  - `L = MSE_yield + 0.10 * (MSE_embedding + 0.10 * V)`
  - `MSE_embedding`: mean squared error over batch rows and 3 coordinates against frozen leave-one-ligand-out targets.
  - `V`: group predicted 3D codes by additive in the minibatch, average within each additive group, compute population SD `s_d = sqrt(var_d + 1e-6)` across distinct group means, then `V = mean_d(max(0, 0.5 - s_d)^2)`. Set `V = 0` if fewer than 2 distinct additives appear in the minibatch.
  - Log every loss term, code variation, and epoch-0 batch-0 auxiliary gradient norm reaching the shared D-MPNN encoder.
- **Parity and resume safety:**
  - Auxiliary option off preserves legacy behavior (zero auxiliary parameters, zero extra RNG draws).
  - J1 predictor head is initialized inside `torch.random.fork_rng` after shared G16 initialization so shared starting weights, epoch shuffling order, and dropout RNG match M0 identically within each seed pair.
  - Log `shared_init_hash` and `first_epoch_row_order_hash` per run.
  - Include arm, split, auxiliary settings, `target_transform_hash`, and `stage1_gate_hash` in resume fingerprints and checkpoint checks. Save `jepa_head_state_dict` inside J1's local `.pt` checkpoint only (never uploaded to Drive/ZIP/Git).
- **Execution order and Step 1 hyperparameters:**
  - Order: `(M0, 42), (J1, 42), (M0, 43), (J1, 43), (M0, 44), (J1, 44)` (6 fresh fits).
  - `hidden=384, depth=2, dropout=0.1, batch_size=128, epochs=500, Adam(lr=0.001, weight_decay=1e-5), MultiStepLR(milestones=[400, 450], gamma=0.1), mc_passes=30, clip_predictions=True`, last epoch only, no validation-based early stopping or checkpoint selection.
  - Report deterministic unclipped and MC-30 clipped metrics separately.
- **Practical screening rule (exploratory single fold):**
  - Compute per-seed `ΔR² = R²_J1 - R²_M0` from saved inner-validation MC-30 clipped predictions.
  - Report mean and sample SD (`ddof=1`). Practical screen PASS requires `mean(ΔR²) > 0` and `mean(ΔR²) > sample_sd(ΔR²)`. No claim of statistical significance.
  - Stop after these 3 seed pairs even on success. No Test 4, extra folds, random splits, or USPTO runs.

## 5. Reproducible CLI Commands (inside `syncat_re/`)

```bash
# Stage 1 feasibility + split lock (CPU)
python src/run_jepa_pilot.py --stage feasibility --input Data/npz/bh/test3 --out <RUN_DIR>

# Stage 2 CPU smoke check (requires verified Stage 1 PASS; separate output dir)
python src/run_jepa_pilot.py --stage smoke --input Data/npz/bh/test3 --out <RUN_DIR> --smoke-out <SMOKE_DIR>

# Stage 2 six paired CUDA fits (requires verified Stage 1 PASS; NVIDIA L4)
python src/run_jepa_pilot.py --stage pilot --input Data/npz/bh/test3 --out <RUN_DIR> --device cuda --drive-sync-dir <DRIVE_DIR> --resume

# Stage 2 analysis, figures, checksum manifest, and ZIP (excludes .pt/.pth)
python src/run_jepa_pilot.py --stage analyze --input Data/npz/bh/test3 --out <RUN_DIR> --drive-sync-dir <DRIVE_DIR>
```
