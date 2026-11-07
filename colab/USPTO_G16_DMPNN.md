# G16 + D-MPNN on USPTO yields (gram scale) in Google Colab

This guide trains **G16** (`comb-none-rn-mlp`: pair tokens, no attention,
relation-network pooling, MLP head) with the **D-MPNN** encoder on
`Data/raw/uspto_yields_above.csv.gz`. It uses the same Colab terminal workflow
as [HUONG_DAN_COLAB_TERMINAL.md](HUONG_DAN_COLAB_TERMINAL.md); one script,
`colab/run_uspto_g16_dmpnn.py`, does the work.

## What the run does

| | |
|---|---|
| Data | USPTO reactions with yields, product mass ≥ 1 g: 197,619 reactions, the file's own 80/20 `train`/`test` split |
| Filter | Drops reactions with more than **12** molecules left of `>>` or more than **3** products (keeps 98.2%), and 10 reactions whose SMILES RDKit cannot parse |
| Why the filter | G16 makes a token for every pair of molecules and a term for every pair of tokens. With all 58 slots that is 1.46 million terms per reaction; with 12 it is 3,003 |
| Validation | 10% of the training reactions, used to keep the best epoch |
| Recipe | Step 1: z-scored yields, MSE, shuffling, Adam (lr 1e-3, weight decay 1e-5), learning rate ×0.1 at 80% and 90% of the epochs, MC dropout (30 passes) and clipping to 0–100 at test time |
| Size | D-MPNN depth 2, width 384, batch 128, **30 epochs** by default (USPTO has 50× more reactions per epoch than Buchwald–Hartwig, so far fewer epochs are needed than the 500 used there) |

Prepared data and results go to Google Drive, under fixed names. If Colab
disconnects, running the same command again continues from the last finished
epoch.

## 0. Once, on your Windows machine: publish the branch

The code lives on branch `colab` in `D:/workspace/syncat_folder/syncat_re`.
Push it so Colab can clone it:

```powershell
git -C "D:/workspace/syncat_folder/syncat_re" push -u origin colab
```

## 1. Connect a GPU runtime, open a terminal, mount Drive

Follow sections 1, 2 and the Drive-mount section of
[HUONG_DAN_COLAB_TERMINAL.md](HUONG_DAN_COLAB_TERMINAL.md). Any GPU works. A T4
(free) is enough; an L4 or A100 with more CPU cores is several times faster.

## 2. Get the code (in the Colab terminal)

```bash
git clone --depth 1 --single-branch --branch colab \
  --filter=blob:none --sparse \
  https://github.com/phuocchung123/syncat_re.git /content/syncat_re
cd /content/syncat_re
git sparse-checkout set --no-cone '/src/' '/colab/' '/Data/raw/uspto_yields_above.csv.gz'
```

This downloads only the source code, the Colab scripts and the 5 MB USPTO
file.

## 3. Install the packages and check the GPU

```bash
python -m pip install "torch-geometric>=2.6,<3" rdkit numpy pandas scikit-learn scipy matplotlib tqdm
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

Keep Colab's own PyTorch; do not install `requirements.txt`.

## 4. Prepare the data (once)

```bash
cd /content/syncat_re
python colab/run_uspto_g16_dmpnn.py --stage prepare
```

This turns every molecule into a graph and saves the result to
`/content/drive/MyDrive/SynCat_runs/uspto_above/data/npz/uspto_above_r12_p3/`.
It uses all CPU cores: about 20–30 minutes with 2 cores, 5–10 minutes with 8
or more. It prints how many reactions each filter removed (also saved as
`prepare_summary.json` next to the data). Later sessions reuse these files.

## 5. Quick check: one epoch

```bash
python colab/run_uspto_g16_dmpnn.py --run-name check_1epoch --epochs 1 --mc-passes 2
```

Watch it in a second terminal with the `tail -F ...` command the script
prints. The line `--- training epoch 0, ... time elapsed(min) X` gives the
time per epoch; multiply by 30 for the full run. It must end with
`SUCCESS: G16 / D-MPNN / USPTO gram scale`.

## 6. Full run

```bash
python colab/run_uspto_g16_dmpnn.py
```

On an A100 or L4 add `--tf32` (faster matrix multiplication). Rough time for 30
epochs: 2–3 hours on a free T4 with 2 CPU cores, under 1 hour on an A100
runtime with 8 or more cores. Most of the time on small runtimes goes to
building batches on the CPU, so more CPU cores help as much as a faster GPU.

**If Colab disconnects:** connect again, mount Drive, repeat steps 2 and 3,
then run exactly the same command. The log shows
`-- TRAINING (resumed from ... after N completed epochs)`. Do not start two
runs with the same `--run-name` at the same time.

## 7. Results

Everything is in `/content/drive/MyDrive/SynCat_runs/uspto_above/runs/G16_dmpnn/`:

| File | Content |
|---|---|
| `completion.json` | Final metrics, written when the run succeeds |
| `monitor/results.json` | Test R², MAE, RMSE (MC dropout + clip, and single pass), validation metrics, selected epoch, subset sizes, all settings |
| `monitor/test_predictions.csv` | One row per test reaction: SMILES, true yield, prediction, single-pass prediction |
| `monitor/monitor.log`, `monitor/history.json` | Per-epoch log and loss/metric history |
| `images/` | Loss and metric curves, test parity plot |
| `model.pt` | Selected checkpoint (best validation loss) |
| `model_last.pt` | Latest epoch, used to resume |

Running the full command again after success only prints the stored results;
add `--rerun` to train or evaluate again.

**What to compare with:** on this gram-scale data with the same random 80/20
split, Yield-BERT is reported at a test R² of about 0.12. USPTO yields come
from patents and depend on things the reaction SMILES does not show (workup,
purification, scale), so every method scores far lower than on
Buchwald–Hartwig or Suzuki–Miyaura. The test set here is the 98% of the
file's test reactions that pass the filter (see `prepare_summary.json`).

## Options

| Option | Default | Meaning |
|---|---|---|
| `--epochs` | 30 | Training epochs |
| `--lr-milestones A B` | 80% and 90% of `--epochs` | Epochs where the learning rate drops ×0.1 |
| `--batch-size` | 128 | Reactions per batch; one batch needs about 5 GB of GPU memory |
| `--max-reactants`, `--max-products` | 12, 3 | Filter; a different value prepares a separate data folder |
| `--num-workers` | CPU cores − 1, at most 8 (2 on a 2-core runtime) | Processes that build batches |
| `--prepare-workers` | all CPU cores | Processes that featurize the data |
| `--mc-passes` | 30 | MC-dropout passes at test time (0 = one normal pass) |
| `--tf32` | off | TensorFloat-32 on A100/L4 |
| `--run-name` | `G16_dmpnn` | Run folder; reuse it to resume, change it for different settings |
| `--save-root` | `/content/drive/MyDrive/SynCat_runs/uspto_above` | Parent folder of `data/` and `runs/` |
| `--dry-run` | | Print the training command only |

## Problems

| Message or symptom | What to do |
|---|---|
| `Google Drive is not mounted` | Mount Drive (step 1), then run the command again |
| `No CUDA GPU is available` | Change the runtime type to a GPU and reconnect |
| `CUDA out of memory` | Add `--batch-size 64 --run-name G16_dmpnn_b64` |
| `use a new --run-name` | The run folder was started with different filter settings; pick another name |
| A non-zero exit code | Read `console.log` and `monitor/monitor.log` in the run folder |
