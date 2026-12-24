# R02-Extended — Cross-Fold BH OOD Additive Error Diagnosis

Expands R02 (`M0 = D-MPNN + G16`, Step 1 recipe, `1,453,057` trainable params, unchanged) across all six clean grouped-by-additive validation folds of Buchwald–Hartwig OOD `test3` and `test4` (`seeds 42, 43, 44`; **18 total runs**):

- **Reused (3 runs):** `test3` fold `0`, seeds `42, 43, 44` from `G:\My Drive\SynCat_runs\g16_additive_error_diagnosis\`.
- **Phase C priority pilot (3 new runs):** `test4` fold `2`, seeds `42, 43, 44`.
- **Phase D remaining (12 new runs):** `test3` folds `1, 2` and `test4` folds `0, 1`, seeds `42, 43, 44`.

Outer test sets remain strictly locked (`final_test=False`). All training delegates directly to `run_chemical_fusion.run_experiment`.

## Commands (Run on Colab Pro NVIDIA L4 inside `syncat_re/`)

```bash
# 1. Tests & lint
python3 -m pytest test/test_r02_extended.py test/test_additive_error_diagnosis.py test/test_chemical_*.py -q
python3 -m flake8 src/run_r02_extended.py src/analyze_r02_extended.py src/r02_extended_plots_and_reports.py \
  test/test_r02_extended.py --max-complexity=13 --max-line-length=120 --statistics

# 2. CPU smoke test (all phases, tiny subset, 2 epochs, hidden=32)
python3 src/run_r02_extended.py --data-root Data/npz/bh --out /content/r02_ext_smoke \
  --phase all --seeds 42 --device cpu --run-analysis --smoke

# 3. Phase C priority pilot (Test 4 fold 2, seeds 42-44)
python3 src/run_r02_extended.py --data-root Data/npz/bh --out /content/r02_extended_crossfold \
  --reuse-r02-dir /path/to/g16_additive_error_diagnosis --phase phase_c --seeds 42 43 44 --device cuda --resume

# 4. Phase D remaining 12 runs
python3 src/run_r02_extended.py --data-root Data/npz/bh --out /content/r02_extended_crossfold \
  --reuse-r02-dir /path/to/g16_additive_error_diagnosis --phase phase_d --seeds 42 43 44 --device cuda --resume

# 5. Full 18-run analysis + PNG/PDF figures + Markdown/PDF/AI-handoff reports
python3 src/analyze_r02_extended.py \
  --runs-root /content/r02_extended_crossfold/runs \
  --ref-dir /content/r02_extended_crossfold/training_references \
  --manifest /content/r02_extended_crossfold/progress_manifest.csv \
  --out /content/r02_extended_crossfold/analysis \
  --strict-expected 18
```

## Outputs (`analysis/`)

- 20 CSVs covering per-run/fold/pool/additive metrics, exact 3-way bias decomposition, additive-blind context-mean/median baselines, extrapolation metrics, matched-pair sensitivity, `additive × {aryl_halide, halide_family, ligand, base}` ANOVAs, halide-reactivity amplification, molecular similarity & local isoxazole proxies, cross-pool shared-additive overlap, seed stability, ensemble comparison, hypothesis verdicts, and R09–R13 ranking matrix.
- 12 PNG+PDF figure pairs (`analysis/figures/fig_01`–`fig_12`).
- Reports: `r02_extended_research_report.md`, `r02_extended_research_report.pdf`, `r02_extended_ai_handoff.md`, `r02_extended_summary.json`.
- Colab notebook: `colab/r02-extended-crossfold.ipynb`.
