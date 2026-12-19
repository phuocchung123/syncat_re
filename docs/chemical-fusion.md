# G16 Chemical Feature Fusion

Branch: `g16-chemical-fusion` (branched from `role_aware1` at commit `6a640fe`).

> **Execution status:** All source code, tests, Colab notebooks, and server scripts in this branch were implemented and statically reviewed **without local code execution**. Remote execution on Google Colab Pro or a GPU server is required before claiming passing tests, numerical parity, or scientific gains.

## 1. Architecture Overview

Residual chemical feature fusion is applied at the **individual molecule level** (both reactants and products) strictly **before** G16 constructs unordered pairwise combination tokens (`r_i + r_j`). No atom mapping (AAM), attention layers, role-aware mechanisms, yield-difference heads, xTB/DFT dependencies, or extra `LayerNorm` on the graph path are introduced.

```
Molecule -> [ 2D Graph (155 atom, 9 bond) ] -> D-MPNN (d=384, depth=2, sum) -> h_g [B, S, 384]
         -> [ F1: Morgan count log1p 2048 ] -> Linear(2048,128)-SiLU-Drop-Linear(128,384) -> h_f
         -> [ F2: 14 physchem + 14 mask   ] -> Linear(28,64)-SiLU-Drop-Linear(64,384)    -> h_p
         -> [ F3: 16 Gasteiger + 16 mask  ] -> Linear(32,64)-SiLU-Drop-Linear(64,384)    -> h_e

h = (h_g + alpha_f * h_f + alpha_p * h_p + alpha_e * h_e) * mol_mask
```

- Each enabled branch owns an independent learnable scalar `alpha_*`, initialized to `0.01`.
- Disabled branches are not instantiated (`M0` has `self.fusion = None`, zero extra parameters, and exact `state_dict` key parity with `src/model.py` G16).
- `ChemicalFusionG16Model` reuses `DMPNN`/`GIN` (`src/dmpnn.py`, `src/gin.py`) and `RelationPooling` (`src/model.py`), while eliminating the per-forward `.tolist()` GPU-to-CPU synchronization in `src/model.py`.

### Approximate Trainable Parameter Counts (D-MPNN, width 384, depth 2, `syncat_re` `bias=False`)

| ID | Stage | Graph | Morgan (F1) | Physchem (F2) | Electronic (F3) | Extra Params | Total Params |
|---|---|---|---|---|---|---:|---:|
| M0 | A | Yes | No | No | No | 0 | 1,453,057 |
| M1 | A | Yes | Yes | No | No | 311,809 | 1,764,866 |
| M2 | A | Yes | No | Yes | No | 26,817 | 1,479,874 |
| M3 | A | Yes | No | No | Yes | 27,073 | 1,480,130 |
| M4 | B | Yes | Yes | Yes | No | 338,626 | 1,791,683 |
| M5 | B | Yes | Yes | No | Yes | 338,882 | 1,791,939 |
| M6 | B | Yes | No | Yes | Yes | 53,890 | 1,506,947 |
| M7 | B | Yes | Yes | Yes | Yes | 365,699 | 1,818,756 |

*(Parameter totals are analytical calculations assuming `include_mask=True` for F2/F3 and have not yet been printed by PyTorch.)*

## 2. Chemical Feature Groups (`src/chemical_features.py`)

- **F1 (`morgan`):** `rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True).GetCountFingerprintAsNumPy(mol)`, cast to `float32`, transformed with `np.log1p`.
- **F2 (`physchem`, 14 raw + 14 validity bits = 28):**
  1. `mol_wt` (`Descriptors.MolWt`)
  2. `logp` (`Crippen.MolLogP`)
  3. `tpsa` (`rdMolDescriptors.CalcTPSA`)
  4. `hbd` (`Lipinski.NumHDonors`)
  5. `hba` (`Lipinski.NumHAcceptors`)
  6. `rotatable_bonds` (`Lipinski.NumRotatableBonds`)
  7. `ring_count` (`rdMolDescriptors.CalcNumRings`)
  8. `aromatic_ring_count` (`rdMolDescriptors.CalcNumAromaticRings`)
  9. `fraction_csp3` (`rdMolDescriptors.CalcFractionCSP3`)
  10. `heavy_atom_count` (`Lipinski.HeavyAtomCount`)
  11. `heteroatom_count` (`rdMolDescriptors.CalcNumHeteroatoms`)
  12. `molar_refractivity` (`Crippen.MolMR`)
  13. `formal_charge` (`Chem.GetFormalCharge`)
  14. `num_stereocenters` (`rdMolDescriptors.CalcNumAtomStereoCenters`)
- **F3 (`electronic`, 16 raw + 16 validity bits = 32):** RDKit Gasteiger partial charges computed on an explicit-H copy (`Chem.AddHs`) with `throwOnParamFailure=True` and per-atom `math.isfinite` verification:
  - Global (7): min, max, mean, population std, positive sum, negative sum, max abs charge.
  - Nitrogen `Z=7` (3): min, max, mean.
  - Oxygen `Z=8` (3): min, max, mean.
  - Halogen `Z in {9, 17, 35, 53}` (3): min, max, mean.
- **Missing/invalid handling:** Raw invalid or absent-atom-type entries are stored as `NaN` with `valid_mask = False`. `DescriptorScaler` fits mean/std (`ddof=0`, zero-variance `std <= 1e-12 -> std=1.0`) exclusively on valid entries of unique canonical molecules in the current optimization training split. Invalid entries remain `valid_mask = False` and receive `0.0` only in the standardized numeric slot while explicit mask bits distinguish missing/invalid from valid chemical zeros. If a molecule fails Gasteiger completely (e.g., Pd catalyst or metal ion), the entire electronic branch contribution for that molecule is gated to exact zero and logged in `chemical_feature_coverage.json`.
- **Compact memory layout (USPTO-ready):** Unique-molecule feature tables reserve row `0` strictly for `PAD`; reactions store `[N, S]` `int32` indices gathered per batch in `collate_fn`.

## 3. Training Recipe (Step 1) and Leakage Prevention

- Adam (`lr=1e-3`, `weight_decay=1e-5`), batch size `128`, `500` epochs, MSE loss on z-scored training targets, `MultiStepLR(milestones=[400, 450], gamma=0.1)`, shuffled each epoch with a dedicated seeded `torch.Generator`, no early stopping, last-epoch checkpoint, `30` MC-dropout passes, prediction clipping enabled. Both deterministic (`*_det`) and MC-dropout+clipped metrics are reported. Precision is standard `float32` (no AMP).
- **BH random / Suzuki random / USPTO:** Outer test locked; 3 deterministic random inner validation folds (`cv_seed=42`) identical across M0–M7.
- **BH OOD Tests 1–4:** Overlapping additive training row removed before training (`detect_ood_additive_overlap`); zero shared canonical additives verified against both outer test and inner grouped-by-additive 3-fold CV.
- **Outer test protection:** `--final-test` is disabled by default. Grid runner refuses to mix `inner_val_*` and `outer_test` outputs in the same directory.

## 4. Remote Verification Commands (Run inside `syncat_re/`)

```bash
python -m pytest test -q

python -m flake8 . --count --max-complexity=13 --max-line-length=120 \
  --exclude='./Docs,./syncat_improvement,./logs,./Data' \
  --per-file-ignores="__init__.py:F401, reaction_data.py:C901" --statistics

# Optional real-data smoke test on BH FullCV01, SM split_1, BH OOD Test 3 & 4
RUN_CHEMICAL_FUSION_REAL_SMOKE=1 python -m pytest test/test_chemical_fusion_grid.py -k real_data_smoke -q
```

## 5. Presets and Execution

Stage A (`M0–M3`) and Stage B (`M4–M7`) are strictly separate and never auto-advance.

- **Google Colab Pro:**
  - `colab/chemical-fusion-stage-a.ipynb` (defaults: `M0–M3`, `USE_GOOGLE_DRIVE=False`, `RUN_FULL_TRAINING=False`, `RUN_FINAL_TEST=False`).
  - `colab/chemical-fusion-stage-b.ipynb` (defaults: `M4–M7`; add `"M0"` if running paired deltas in the Stage B folder).
- **Linux GPU server:**
  ```bash
  bash scripts/run_chemical_fusion_stage_a.sh env
  bash scripts/run_chemical_fusion_stage_a.sh verify
  bash scripts/run_chemical_fusion_stage_a.sh smoke
  bash scripts/run_chemical_fusion_stage_a.sh pilot
  bash scripts/run_chemical_fusion_stage_a.sh validation
  bash scripts/run_chemical_fusion_stage_a.sh analyze

  # Only after reviewing Stage A:
  bash scripts/run_chemical_fusion_stage_b.sh smoke
  EXPERIMENTS="M0 M4 M5 M6 M7" bash scripts/run_chemical_fusion_stage_b.sh validation
  EXPERIMENTS="M0 <frozen_winners>" bash scripts/run_chemical_fusion_stage_b.sh confirmation
  FINAL_TEST=1 EXPERIMENTS="M0 <frozen_winners>" bash scripts/run_chemical_fusion_stage_b.sh final_test
  ```

### Presets

1. `correctness` — M0–M7, small subsets, 2 epochs, `hidden=32`, `mc_passes=2`, `smoke=True`.
2. `pilot` — M0–M3, BH FullCV01, SM split_1, BH OOD Test 3 & 4, seed 42, fold 0, 500 epochs, full dims.
3. `validation` — explicit approved `--experiments`, 3 inner folds, seeds `42 43 44`, 500 epochs.
4. `confirmation` — explicit approved `--experiments`, 3 inner folds, seeds `42–46`, 500 epochs.
5. `final_test` — explicit frozen `--experiments` AND explicit `--final-test`, full clean outer training pool.

## 6. Output Structure (`logs/chemical_fusion/<run_group>/`)

- `chemical_fusion_per_split.csv`
- `chemical_fusion_summary.csv`
- `chemical_fusion_paired_differences.csv`
- `chemical_fusion_per_additive.csv`
- `chemical_feature_coverage.csv`
- `chemical_fusion_coefficients.csv`
- `chemical_fusion_efficiency.csv`
- `config.json`, `environment.json`
- `runs/<exp_id>/<dataset>/<split>/<fold_tag>/seed<seed>/`: `model.pt`, `last_state.pt`, `training_history.csv`, `chemical_fusion_coefficients.csv`, `predictions.csv`, `chemical_feature_coverage.json`, `split_metadata.json`, `config.json`, `environment.json`, `summary.json`, `console.log`
- `analysis/`: `summary_report.md` and `fig_*.png`
