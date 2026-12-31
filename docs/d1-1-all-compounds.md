# D1_1 — Graph-Only Heavy-Atom Hydrogen Counts (`[n_h1, n_h2, n_h3plus]`) for Every Compound

Frozen protocol document for branch `d1-1-all-compounds` (branched from audited D1 base `d1-isoxazole-hydrogens` at `343b502e492fecb44212c1850b0b5227a913ddac`).

## 1. Research Question `[hypothesis]`

Does exposing each molecule's heavy-atom hydrogen-count distribution (`[n_h1, n_h2, n_h3plus]`) directly to G16 improve prediction on unseen Buchwald–Hartwig (BH) additives while preserving BH random performance?

D1_1 uses information already encoded in the 155-dimensional molecular graph (`preprocess_utils.py | add_mol, atom_fea1 and atom_fea5`). Compared with D1 (`[C3_H, C4_H, C5_H]` on the additive isoxazole ring only), D1_1 changes **both** the descriptor definition and the molecule scope (every real molecule on both reactant and product sides). Consequently, comparing D1_1 with D1 cannot isolate the effect of scope alone.

## 2. Two Fixed Arms (No Tuning, No Early Stopping)

- **M0:** Unchanged Step 1 `D-MPNN + G16` (`emb_dim=384`, `depth=2`, `dropout=0.1`, `1,453,057` trainable parameters).
- **D1_1:** Identical `M0` plus **one shared** zero-initialized trainable projection `W = Linear(3, 384, bias=False)` (`+1,152` params → `1,454,209` total), constructed last under preserved CPU/CUDA RNG state so shared weights and RNG stream match `M0` identically.
- **Graph-only descriptor order:** `["n_h1", "n_h2", "n_h3plus"]` raw integer counts (cast to embedding dtype, no scaling, clipping, presence-bit conversion, or extra channels), computed from existing PyG `g.x` tensors (`0:118` atomic number with heavy atoms `2:118`; `133:137` H bins for `1, 2, 3, >=4`, pooled via `global_add_pool`). Applied strictly after `self.gnn` and before `_add_pair_tokens` (reactants) and `_masked_mean` (products), masked by `r_mask_b` and `p_mask_b` both before and after `W`.
- **No roles / SMARTS / AAM / lookup tables:** Works identically on repeated slots and real zero-count molecules (e.g., `[Na+]` → `[0, 0, 0]`, `[H][H]` → `[0, 0, 0]`). Zero counts never denote padding.
- **Known descriptor collision:** Across the 51 reference structures in `d1-1-bh-hydrogen-reference.csv`, there are 23 distinct vectors; both dibenzylamino regioisomers (`c1ccc(CN(Cc2ccccc2)c2ccno2)cc1` and `c1ccc(CN(Cc2ccccc2)c2ccon2)cc1`) give `[12, 2, 0]`. The underlying D-MPNN still sees full connectivity.
- **Checkpoint isolation:** D1 and D1_1 checkpoints/resume states strictly reject interchange despite identical projection width (`Linear(3, 384, bias=False)`). Opt-in flag `use_d1_1_all_compounds=False` by default preserves M0, D1, and legacy checkpoints.

## 3. Frozen 30-Fit Matrix (5 BH Splits × 2 Arms × 3 Paired Seeds)

| Split | Directory (`syncat_re/Data/...`) | Pool | Exclude | Fit | Test | Role |
|---|---|---:|---:|---:|---:|---|
| BH random FullCV01 | `npz/bh/fullcv01_split70` | 2,768 | 0 | 2,768 | 1,187 | Single random check (ref tol `−0.002`) |
| BH OOD Test 1 | `npz/bh/test1` | 3,058 | 1 | 3,057 | 897 | Outer OOD test |
| BH OOD Test 2 | `npz/bh/test2` | 3,056 | 1 | 3,055 | 899 | Outer OOD test |
| BH OOD Test 3 | `npz/bh/test3` | 3,059 | 1 | 3,058 | 896 | Outer OOD test |
| BH OOD Test 4 | `npz/bh/test4` | 3,056 | 1 | 3,055 | 899 | Outer OOD test |

- CLI matrix flags: `--datasets bh bh_ood --bh-cv-ids 1 --bh-test-ids 1 2 3 4 --seeds 42 43 44 --arms M0 D1_1`.
- Pairing order: for each split, run fresh `M0` then `D1_1` for seed `42`, then `43`, then `44` (`30` fits, `15` pairs).
- Verified companion files (kept outside Git):
  - `d1-1-bh-splits.json` SHA-256: `c9f3e63675c8c39f017f88e07cb6d429038a73f5d859b40fbd18a88bf1bb8107`
  - `d1-1-bh-hydrogen-reference.csv` SHA-256: `df9388cda772ea8163fcba55b979818056adc3e5588ce6fb569519506a502665`
- Group IDs in `d1-1-bh-splits.json` are used strictly for split integrity (independently deriving `excluded_pool_indices` and checking zero overlap), training-side grouped smoke holdouts, and post-prediction anonymous group reporting — never inside the model, features, losses, or scalers.

## 4. Step 1 Recipe & Safeguards

- Optimizer: Adam (`lr=1e-3`, `weight_decay=1e-5`), `batch_size=128`, `epochs=500`, `MultiStepLR([400, 450], gamma=0.1)`, shuffled epochs, training-only z-score MSE, training-only clipping upper bound, last-epoch evaluation, `30` MC-dropout passes (headline, BH percentage points) + deterministic unclipped (`*_det`).
- `--final-test` is disabled by default; outer test is never scored during training epochs.
- Smoke tests run 2 epochs on training-side subsets of all 5 splits (`final_test=False`) inside `<out>/smoke/` (random inner holdout for `fullcv01_split70`; disjoint anonymous groups for `test1`–`test4`).

## 5. Drive Persistence & Safe Shutdown

- Direct Drive root: `/content/drive/MyDrive/SynCat_runs/d1_1_all_compounds/<UTC>-<short-sha>/` (separate from D1).
- Resumable `last_state.pt` saved every 25 epochs under `<out>/_resume_state/<dataset>/<split>/<arm>/seed<seed>/last_state.pt`.
- Resume verifies matching code hash (`code_sha256`), input hashes, manifest SHA-256, schema hash, arm, recipe fingerprint, and RNG state.
- Completed fit artifacts are read back and verified from Drive before skipping on resume and before deleting **only that fit's** temporary `last_state.pt`. Zero `.pt` weights in Git, exports, manifest, or ZIP.
- After Drive manifest/ZIP verification passes: `drive.flush_and_unmount()` → `google.colab.runtime.unassign()` (D1_1 runtime only) → confirm session removed.

## 6. Exact Commands

```bash
# Local checks (from syncat_re/)
python -m pytest test/test_d1_1_all_compounds.py -q
python -m pytest test -q
python -m flake8 . --count --max-complexity=13 --max-line-length=120 --exclude='./Docs,./syncat_improvement,./logs,./Data' --per-file-ignores="__init__.py:F401, reaction_data.py:C901" --statistics

# Local audit + 2-epoch CPU smoke on all 5 splits (final_test=False)
python src/run_d1_1_experiment.py --data-folder ./Data --out ./logs/d1_1_smoke_local --splits-manifest ./output/d1-1-bh-splits.json --hydrogen-ref ./output/d1-1-bh-hydrogen-reference.csv --phase audit --device cpu
python src/run_d1_1_experiment.py --data-folder ./Data --out ./logs/d1_1_smoke_local --splits-manifest ./output/d1-1-bh-splits.json --hydrogen-ref ./output/d1-1-bh-hydrogen-reference.csv --phase smoke --device cpu

# Colab L4 High-RAM full frozen benchmark (writing directly to Drive)
python src/run_d1_1_experiment.py --data-folder ./Data --out "$DRIVE_OUT_DIR" --splits-manifest "$COMPANION_DIR/d1-1-bh-splits.json" --hydrogen-ref "$COMPANION_DIR/d1-1-bh-hydrogen-reference.csv" --phase all --final-test --resume --device cuda
```

## 7. Descriptive Reporting Rules & Disclosures

- Require all 30 unique fits / 15 pairs, 500-epoch histories, exact test row counts, identical `reaction_id`s and `true_yield`s per pair, and finite values.
- Recompute R², MAE, RMSE, and Pearson from saved `predictions.csv` (lead with MC-30 clipped R²; also report `*_det`).
- Report per-seed values, `D1_1 − M0` deltas, mean and sample SD (`ddof=1`) per split, Tests 1–4 individually, unweighted 4-test mean per seed, anonymous group error changes, descriptor collisions, runtime, peak memory, and parameter counts.
- Label `fullcv01_split70` as a single random check against the `−0.002` BH reference tolerance.
- Disclose the historical test-informed G16 choice (`2026-11-24-ood-improvement-index.md`) and cleaned OOD training pools. Results are strictly descriptive; stop after D1_1.
