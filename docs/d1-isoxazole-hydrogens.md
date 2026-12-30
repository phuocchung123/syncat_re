# D1 — Isoxazole Ring Hydrogen Positions (`[C3_H, C4_H, C5_H]`) vs Fresh M0

Frozen protocol document for branch `d1-isoxazole-hydrogens` (branched from `r10-ring-local-features` at `b7c352534fbf6b8bcf1408fa2be392b0fe610122`).

## 1. Two Fixed Arms (No Tuning, No Early Stopping)

- **M0:** Unchanged Step 1 `D-MPNN + G16` (`emb_dim=384`, `depth=2`, `dropout=0.1`, `1,453,057` params on `syncat_re` `bias=False` D-MPNN; exact count verified from instantiated model).
- **D1 (BH / BH OOD):** Identical `M0` plus one zero-initialized trainable residual projection `W = Linear(3, 384, bias=False)` (`+1,152` params) applied once to the structurally identified additive embedding strictly **after** `self.gnn` and **before** `_add_pair_tokens`.
- **D1 descriptor order:** `["C3_H", "C4_H", "C5_H"]` raw binary flags from RDKit `BHRoleAssigner` + unique aromatic isoxazole SMARTS `O1-N2-C3-C4-C5` (`GetTotalNumHs(includeNeighbors=True) > 0` on the same sanitized molecule after `RemoveHs`). Zero-init `W` preserves shared weights and RNG stream identically. Missing/ambiguous/masked additives raise loudly (no `[0,0,0]` fallback).
- **Suzuki `split_1` bypass:** No aromatic isoxazole exists in Suzuki `split_1`. Requests for `D1` route straight to `M0` (`requested_arm=D1`, `effective_arm=M0`, `d1_active=false`, `0` new parameters, no `BHRoleAssigner`).

## 2. Frozen 36-Fit Matrix (6 Splits × 2 Requested Arms × 3 Paired Seeds)

| Dataset | Directory (`syncat_re/Data/...`) | Pooled | Exclude | Fit | Test | Role |
|---|---|---:|---:|---:|---:|---|
| `bh` | `npz/bh/fullcv01_split70` | 2,768 | 0 | 2,768 | 1,187 | Single-split check (ref tol `−0.002`) |
| `suzuki` | `processed/suzuki/npz/split_1` | 4,032 | 0 | 4,032 | 1,728 | Bypass check (`effective_arm=M0`, ref tol `−0.009`) |
| `bh_ood` | `npz/bh/test1` | 3,058 | 1 | 3,057 | 897 | Outer OOD test |
| `bh_ood` | `npz/bh/test2` | 3,056 | 1 | 3,055 | 899 | Outer OOD test |
| `bh_ood` | `npz/bh/test3` | 3,059 | 1 | 3,058 | 896 | Outer OOD test (target) |
| `bh_ood` | `npz/bh/test4` | 3,056 | 1 | 3,055 | 899 | Outer OOD test (target) |

Seeds: `42, 43, 44` (paired per split, running fresh `M0` then `D1` for each seed).

## 3. Step 1 Training Recipe & Safeguards

- Optimizer: Adam (`lr=1e-3`, `weight_decay=1e-5`), `batch_size=128`, `epochs=500`, `MultiStepLR([400, 450], gamma=0.1)`, shuffled epochs, training-only z-score MSE, training-only clipping upper bound (`target_upper_bound`), last-epoch evaluation, `30` MC-dropout passes (headline) + deterministic unclipped (`*_det`).
- `--final-test` is disabled by default; outer test is never scored during training epochs.
- Smoke tests always run on training-side subsets with `final_test=False` inside `<out>/smoke/`.
- Prior JEPA Stage 1 FAIL decision (`S=+0.1438, p=0.116`) remains unchanged. Do not launch D2–D5, R09, JEPA Stage 2, or R10 fusion.

## 4. Drive Persistence & Safe Shutdown (User Modification #5 & #7)

- Write **all** outputs directly to Google Drive: `/content/drive/MyDrive/SynCat_runs/d1_isoxazole_hydrogens/<UTC>-<short-sha>/` (audit, smoke, every fit under `outer_test/`, analysis, SHA-256 manifest, verified ZIP).
- Write resumable `last_state.pt` directly to `<DRIVE_OUT_DIR>/_resume_state/.../last_state.pt` every 25 epochs (survives Colab disconnect mid-fit). Automatically delete each fit's `last_state.pt` **only after** its required CSV/JSON/history/log files pass independent read-back verification on Drive. Zero `.pt` weights in Git, exports, manifest, or ZIP.
- After Drive verification passes: `drive.flush_and_unmount()` → `google.colab.runtime.unassign()` → confirm session removed → update `memory/progress.md`, `memory/decisions.md`, and `memory/lessons.md`.

## 5. Exact Commands

```bash
# Local checks (from syncat_re/)
python -m pytest test/test_d1_isoxazole_hydrogens.py -q
python -m pytest test -q
python -m flake8 . --count --max-complexity=13 --max-line-length=120 --exclude='./Docs,./syncat_improvement,./logs,./Data' --per-file-ignores="__init__.py:F401, reaction_data.py:C901" --statistics

# Preflight audit + 2-epoch CPU smoke (final_test=False)
python src/run_d1_experiment.py --data-folder ./Data --out ./logs/d1_smoke_local --phase audit --device cpu
python src/run_d1_experiment.py --data-folder ./Data --out ./logs/d1_smoke_local --phase smoke --device cpu

# Colab L4 High-RAM full frozen benchmark (writing directly to Drive)
python src/run_d1_experiment.py --data-folder ./Data --out "$DRIVE_OUT_DIR" --phase all --final-test --resume --device cuda
```

## 6. Descriptive Reporting Rules & Disclosures

- Report all 6 splits separately (per-seed M0, D1, paired `D1 - M0` mean ± sample SD `ddof=1`, MC-30 clipped R² headline + MAE/RMSE + `*_det`).
- Highlight BH OOD Tests 3 & 4 and unweighted 4-test mean per seed, plus per-additive bias/RMSE/SSE and seen-vs-unseen H patterns.
- Historical G16 choice was test-informed (`sources/text/2026-11-24-ood-improvement-index.md`), and cleaned OOD training pools exclude the 1 overlapping additive row per Test 1–4.
- Results are strictly descriptive; no model selection or follow-up tuning on test scores.
