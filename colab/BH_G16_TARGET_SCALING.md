# BH G16: normal versus z-score targets in Colab

Run **G16** (`comb-none-rn-mlp`) with **D-MPNN only**, using both target
modes on the repository's **10 Buchwald–Hartwig FullCV splits**. The full
comparison contains **20 trainings**: 2 target modes × 10 splits × D-MPNN.

| Setting | Comparison |
| --- | --- |
| Data folders | `Data/npz/bh/fullcv01_split70/` through `fullcv10_split70/` |
| Normal targets | Original 0–100 yields; `--target_scaling none` |
| Z-score targets | `(y - mean_train) / std_train`; training statistics fitted separately for each CV split |
| G16 | Individual and pair tokens, no attention, relation-network pooling, MLP head |
| Optimization | MSE in both target modes; Adam, learning rate `1e-3`, weight decay `1e-5`, shuffled training |
| Default size | Depth 2, width 384, dropout 0.1, batch size 16, 500 epochs |
| DataLoader workers | 2 by default; set with `--num-workers 2` |
| Validation | Existing internal validation split; retain the checkpoint with the lowest validation loss |
| Final evaluation | 30 MC-dropout passes and clipping to 0–100; deterministic metrics also saved |

The selected folders contain 2,491 training, 277 validation and 1,187 held-out
reactions each. **BH `Test1`–`Test4` and Suzuki are excluded.** Each FullCV
split still needs its own `test.npz` for held-out evaluation. These are the
existing ten repeated splits, rather than a newly generated disjoint 10-fold
partition.

Both target modes use identical settings and the same prepared data. Metrics
and saved predictions are in original yield units after inverse-transforming
z-score predictions. MAE and RMSE can therefore be compared in percentage
points. Training and validation loss values use each mode's target scale and
should not be compared directly across modes.

## 1. Review the local changes first

The launcher is `colab/run_bh_g16_drive.py`. Review the local code and tests
before publishing your branch. The clone cell below becomes usable after you
publish the reviewed changes yourself; preparing this guide does not push any
code.

## 2. Select a Colab GPU runtime and mount Drive

Run this in a Colab notebook cell:

```python
from google.colab import drive
import torch

drive.mount('/content/drive')
assert torch.cuda.is_available(), 'Select a GPU runtime before training.'
print('GPU:', torch.cuda.get_device_name(0))
```

## 3. Get only the required code and BH CV data

Run this cell once in a new runtime. If `/content/syncat_re` already exists,
the cell reuses it; verify the printed commit contains your reviewed changes.

```python
from pathlib import Path
import subprocess
import sys

PROJECT = Path('/content/syncat_re')
BRANCH = 'colab'
CV_DIRS = [f'Data/npz/bh/fullcv{i:02d}_split70' for i in range(1, 11)]

if not PROJECT.exists():
    subprocess.run([
        'git', 'clone', '--depth', '1', '--single-branch', '--branch', BRANCH,
        '--filter=blob:none', '--sparse',
        'https://github.com/phuocchung123/syncat_re.git', str(PROJECT),
    ], check=True)

subprocess.run([
    'git', '-C', str(PROJECT), 'sparse-checkout', 'set',
    'src', 'colab', *CV_DIRS,
], check=True)
subprocess.run(['git', '-C', str(PROJECT), 'log', '-1', '--oneline'], check=True)

required = [PROJECT / directory / f'{part}.npz'
            for directory in CV_DIRS for part in ('train', 'valid', 'test')]
missing = [str(path) for path in required if not path.is_file()]
assert not missing, f'Missing prepared CV files: {missing}'
assert (PROJECT / 'colab/run_bh_g16_drive.py').is_file()
print('All 30 prepared BH CV files are present.')
```

The sparse checkout selects the ten CV directories explicitly. It does not
download BH's separate test folders or Suzuki, and graph preparation is not
needed.

## 4. Install the supporting packages

Keep Colab's installed CUDA PyTorch and install the remaining dependencies:

```python
subprocess.run([
    sys.executable, '-m', 'pip', 'install',
    'torch-geometric>=2.6,<3', 'rdkit', 'numpy', 'pandas',
    'scikit-learn', 'scipy', 'matplotlib', 'tqdm',
], check=True)
```

This follows the existing Colab setup without installing the project's pinned
`requirements.txt`, which also pins PyTorch.

## 5. Preview and run a small check

The dry run prints the planned commands without requiring Drive or a GPU,
creating result files, or launching training:

```python
LAUNCHER = PROJECT / 'colab/run_bh_g16_drive.py'
SAVE_ROOT = '/content/drive/MyDrive/SynCat_runs/BH_G16_targets'
BASE = [sys.executable, '-u', str(LAUNCHER), '--save-root', SAVE_ROOT]

subprocess.run(BASE + ['--run-name', 'comparison', '--dry-run'], check=True)
```

Then check D-MPNN with both target modes on small subsets of FullCV 01:

```python
subprocess.run(BASE + ['--run-name', 'comparison', '--check'], check=True)
```

The check performs two one-epoch trainings using 64 training, 32 validation
and 32 held-out reactions per experiment. This tiny check uses 0 DataLoader
workers; ordinary training uses the configured worker count (2 by default).
It saves to
`BH_G16_targets/comparison_check/`, separately from the full comparison. It
cannot be counted as a completed full CV run.

## 6. Run the full 20-training comparison

```python
subprocess.run(BASE + [
    '--run-name', 'comparison',
    '--epochs', '500', '--batch-size', '16', '--mc-passes', '30',
    '--num-workers', '2',
], check=True)
```

Jobs run sequentially on the selected GPU. Normal and z-score targets have
separate output directories and checkpoints. The launcher checks that the
result rows contain only the requested BH CV splits, G16 and D-MPNN.

To run one target mode at a time, use `--target-scalings`. Use the same
selection when resuming a named run, or a new name for a different selection:

```python
# Example: original targets only, D-MPNN and all ten CVs.
subprocess.run(BASE + [
    '--run-name', 'normal_only', '--target-scalings', 'normal',
], check=True)
```

## 7. Resume and inspect results

After reconnecting, mount Drive and restore the code/dependencies in the active
runtime, then run the **same full command with the same run name and settings**.
Completed experiments are skipped, and interrupted training resumes from its
last finished epoch in `model_last.pt`. The selected best-validation checkpoint
remains in `model.pt`.

The launcher records the configuration, source revision and source/data hashes.
It rejects incompatible changes for an existing run name; choose a new name
when changing epochs, batch size, source code, data or other settings. Avoid
launching the same named run in two runtimes at once.

The full comparison writes below:

```text
/content/drive/MyDrive/SynCat_runs/BH_G16_targets/comparison/
    run_config.json
    bh_g16_per_split.csv
    bh_g16_summary.csv
    normal/
        approach1_per_split.csv
        approach1_summary.csv
        runs/dmpnn/bh/fullcv<01..10>_split70/comb-none-rn-mlp/...
    zscore/
        approach1_per_split.csv
        approach1_summary.csv
        runs/dmpnn/bh/fullcv<01..10>_split70/comb-none-rn-mlp/...
```

The combined per-split table has 20 successful rows when the full comparison
finishes. The summary has two target-mode groups for D-MPNN, each reporting
mean and sample standard deviation over ten CV splits. Scaling modes remain
separate when aggregating results.

```python
import pandas as pd

RUN = Path(SAVE_ROOT) / 'comparison'
results = pd.read_csv(RUN / 'bh_g16_per_split.csv')
summary = pd.read_csv(RUN / 'bh_g16_summary.csv')
display(results)
display(summary)
```

The launcher prints log paths for monitoring. Per-experiment directories also
hold selected checkpoints, training history, predictions and plots.
