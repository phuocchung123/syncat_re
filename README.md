# SynCat

**SynCat** is a novel graph-based framework for classifying chemical reactions by leveraging molecule-level cross-attention for precise reagent detection and role assignment. To overcome the limitations of existing methods, it ensures permutation invariance through a pairwise summation of participant embeddings, which balances mechanistic specificity with an order-independent representation. This approach has demonstrated superior performance over established fingerprints like **DRFP** and **RXNFP**, achieving a mean classification accuracy of 0.988 and enhanced scalability on benchmark datasets.

![screenshot](./Image/syncat.png)


## Step-by-Step Installation Guide

1. **Python Installation:**
  Ensure that Python 3.11 or later is installed on your system. You can download it from [python.org](https://www.python.org/downloads/).

2. **Creating a Virtual Environment (Optional but Recommended):**
  It's recommended to use a virtual environment to avoid conflicts with other projects or system-wide packages. Use the following commands to create and activate a virtual environment:

  ```bash
  python -m venv syncat-env
  source syncat-env/bin/activate  
  ```
  Or Conda

  ```bash
  conda create --name syncat-env python=3.11
  conda activate syncat-env
  ```

3. **Cloning and Installing SynCat:**
  Clone the SynCat repository from GitHub and install it:

  ```bash
  git clone https://github.com/phuocchung123/SynCat.git
  cd SynCat
  pip install -r requirements.txt
  pip install black flake8 pytest # black for formating, flake8 for checking format, pytest for testing
  ```


## Reaction-Yield Regression

### Matched-reaction yield differences

The optional [difference model](src/diff_yield.py) learns how the yield changes
when one input molecule changes. Run these examples **from the repository root**.
The first is a CPU smoke check on an inner validation fold of BH Test 3.

```bash
python src/run_diff_yield.py Data/raw/BH/Test3.csv --out logs/diff/bh-smoke --epochs 1 --hidden 16 --mc-passes 2
python src/run_diff_yield.py Data/raw/BH/FullCV_01.csv --out logs/diff/bh-cv01 --fold 0 --seed 42
python src/run_diff_yield.py Data/raw/suzuki/random_split_0.tsv --out logs/diff/sm-0 --fold 0 --seed 42
```

Each invocation needs a fresh output directory. The default is CPU. Use
`--device cuda` on a GPU. Each run fits a new model from the raw split file.
No NPZ preparation or pre-existing weights are required.

**Split rules.** The default is inner fold 0 of three. Repeat with `--fold 1`
and `--fold 2` and paired training seeds in separate directories. BH Test files
exclude training rows containing an outer test additive. The original test rows
stay fixed. Inner folds hold out whole additives in round-robin order over
sorted canonical SMILES. BH FullCV uses `split_70` and Suzuki takes the first
70% in file order. Both use shuffled three-fold validation within the training
pool with fixed split seed 42. Only use `--final-test` in place of `--fold`
after freezing the recipe. It refits on the full eligible pool and scores the
outer test. Use the same exclusions for any comparator.

**Matching.** For BH, keep the first five inputs in dataset order and the
product fixed, varying the sixth input (additive). For Suzuki, keep the
product fixed and replace exactly one component in the reactant multiset.
This tests structural substitutions without assigning chemical roles in
Suzuki. Both require one product. The runner rejects duplicate reactions and
training sets without pairs.

**Learning.** A shared D-MPNN encodes the distinct molecules in the training
pool. The difference head sees the unchanged components, product and two
alternatives. Half the difference of the two orderings gives a signed
correction that reverses when the alternatives swap. Each epoch visits every
direct target and samples the same number of unordered training pairs uniformly
with replacement. Both MSE terms have weight one. Target scaling uses the fit
rows only. The last epoch supplies the model (defaults of 500 epochs, width
128, batch size 128). This is an experimental architecture with its own
direct head. Compare it separately with G16 on identical partitions.

**Prediction.** Average each matched training yield plus its predicted
correction. With no match, use the direct head. `pred` averages 30 dropout
passes and clips to 0–100 for BH or 0–1 for Suzuki. Set `--mc-passes 0` for
clipped deterministic predictions. Compare the unclipped `pred_det` with
`mean_only` (same references with zero correction) and `direct_det`.
Unmatched rows use the direct estimate in all three deterministic columns.

The run writes `loss.csv`, `predictions.csv` with zero-based row indices and
reference counts, `summary.json` with split membership and metrics, and
`model.pt`. The checkpoint **contains training structures and yields** to
support prediction on unlabeled queries. Treat it as training data.

```python
# From src/, using the smoke checkpoint above
from diff_yield import Reaction
from run_diff_yield import Predictor

predictor = Predictor.load("../logs/diff/bh-smoke/model.pt")

def predict_yields(reaction_smiles):
    queries = [Reaction.parse(s, predictor.dataset) for s in reaction_smiles]
    return predictor.predict(queries)
```

### Existing regression workflows

For the **G16-only BH CV comparison** (D-MPNN only, normal and z-score
targets, 10 CV splits, 20 trainings), use the
[Colab launcher and setup guide](colab/BH_G16_TARGET_SCALING.md). It keeps
target modes separate and supports resuming saved training on Drive.

Three datasets are supported. They differ in **where the train/test split comes from** and in **the unit of the target**, which changes the command you run:

| Dataset | File | Target column | Target unit | Split |
| --- | --- | --- | --- | --- |
| Suzuki (10 random splits) | `Data/raw/suzuki/random_split_<id>.tsv` | `y` | fraction, 0–1 | row order of the file (70/30), via `--stage` |
| USPTO above | `Data/raw/uspto_yields_above.csv.gz` | `yield` | percent, 0–100 | the file's own `split` column |
| USPTO below | `Data/raw/uspto_yields_below.csv.gz` | `yield` | percent, 0–100 | the file's own `split` column |
| Buchwald-Hartwig | `Data/raw/BH/FullCV_<01..10>.csv`, `Data/raw/BH/Test<1..4>.csv` | `Output` | percent, 0–100 | one train/test column per training fraction (`split_70` … `split_2.5`); `split` in the Test files |

Every run has the same two stages: **prepare** (read the table, split it, featurize each molecule with RDKit, write `train.npz`, `valid.npz`, `test.npz`) and **train** (train, select the best-validation checkpoint, evaluate it once on the test set). Preparation is single-threaded CPU work and is by far the slower of the two for USPTO; the npz files are written once and reused by every later training run.

All commands run from `src/`.

### Dataset 1-2: USPTO above / below

These files carry a `split` column holding `train`/`test`, so `--train_test_split` tells the pipeline to use it instead of splitting the table itself. The validation set is carved out of the train rows (10%, `--valid_ratio`). Nothing else about the data is modified: no row is dropped, no value rescaled.

**Stage 1 — prepare (~70 min for above, ~110 min for below):**

```bash
python main_finetune.py --prepare_only \
  --data_csv raw/uspto_yields_above.csv.gz \
  --npz_folder npz/npz_uspto_above \
  --train_test_split --reaction_column rxn --y_column yield
```

Swap `above` for `below` in both paths for the other file. `--prepare_only` stops the script before training. Progress is logged every 10,000 reactions to `Data/monitor/monitor.log`.

**Stage 2 — train:**

```bash
python main_finetune.py \
  --data_csv raw/uspto_yields_above.csv.gz \
  --npz_folder npz/npz_uspto_above \
  --model_name model_uspto_above.pt \
  --train_test_split --reaction_column rxn --y_column yield \
  --reaction_combine concat_sub --epochs 100 --patience 10 --batch_size 128
```

Preparation is skipped automatically because the npz folder already holds files, so this goes straight to training.

**Both stages in one command:** drop `--prepare_only` from stage 1 and add the training options — preparation then runs first and training follows in the same process.

Notes specific to these datasets:

- **Give each run its own `--model_name`.** An existing checkpoint at `--model_path/--model_name` is treated as a run to *resume*, so reusing the Suzuki default `model_yield.pt` would pick up its weights.
- **Metrics are in percentage points**, because the targets stay at their original 0–100 scale. A USPTO `MAE: 20.0 pp` corresponds to a Suzuki `MAE: 0.20`; don't compare the raw numbers across the two datasets. R² and Pearson are scale-free and stay comparable.
- **Padding follows the data**: 58 reactant slots for *above*, 36 for *below*, against 14 for Suzuki. That is the number of GNN passes per batch, so USPTO trains several times slower per reaction and its npz files are correspondingly larger.
- **Known issue:** `uspto_yields_below` contains at least one SMILES that RDKit cannot parse, and `reaction_data.py` raises `Boost.Python.ArgumentError` on it during preparation. Preparing that file requires deciding what to do with those rows first.

### Dataset 3: Suzuki, a single split file

For one `random_split_<id>.tsv` outside the multi-split pipeline, the defaults already point at Suzuki (`--reaction_column rxn`, `--y_column y`), and the split comes from row order rather than a column, so **no** `--train_test_split`:

```bash
# prepare only
python main_finetune.py --prepare_only \
  --data_csv raw/suzuki/random_split_0.tsv --npz_folder npz/npz_yield \
  --split_strategy ordered

# train
python main_finetune.py \
  --data_csv raw/suzuki/random_split_0.tsv --npz_folder npz/npz_yield \
  --model_name model_yield.pt --epochs 100 --patience 10
```

`--split_strategy ordered` reproduces the file's intended 70/30 division (the last 30% of rows are the test set); `shuffle` re-splits randomly with `--seed`.

### Dataset 4: Buchwald-Hartwig

The BH folder holds 14 tables of the same 3,955 reactions. `FullCV_01` … `FullCV_10` are ten replicates that each carry **seven** train/test columns, one per training fraction (`split_70`, `split_50`, `split_30`, `split_20`, `split_10`, `split_5`, `split_2.5`), so one file yields seven different experiments — hence `--split_column`. `Test1` … `Test4` are out-of-sample tables with a single `split` column.

Because one raw file maps to several experiments, two helper scripts drive the work. Both are resumable: re-run them and they continue where they stopped.

**Stage 1 — prepare.** One npz folder per (file, split column), written to `Data/npz/bh/`:

```bash
python prepare_bh.py --dry_run                       # print the plan, prepare nothing
python prepare_bh.py --split_columns split_70        # 10 CV folders + Test1-4 (~20 min)
python prepare_bh.py                                 # all 7 columns: 74 folders (~2 h)
python prepare_bh.py --split_columns split_70 --test_ids   # CV files only
python prepare_bh.py --cv_ids                        # Test files only
```

Folder names are `npz/bh/fullcv<id>_split<column>` (e.g. `fullcv01_split70`, `fullcv07_split2_5`) and `npz/bh/test<id>`. Jobs are independent, so several of these commands can run in parallel in different terminals — give each one its own `--monitor_folder` if you want unmixed logs, and never point two at the same folder.

**Stage 2 — train.** One model per prepared folder, with the results collected into one table:

```bash
python train_bh.py --epochs 100 --patience 10                    # 10 CV + 4 Test
python train_bh.py --test_ids --epochs 100 --patience 10          # CV only
python train_bh.py --cv_ids --epochs 100 --patience 10            # Test only
python train_bh.py --cv_ids 1 2 3 --attention_on both \
  --log_dir ../logs/bh_attention_both/ --epochs 100 --patience 10
```

`train_bh.py` accepts every model and training option of `main_finetune.py`, sets `--reaction_column rxn` and `--y_column Output` itself, and reads only the prepared npz folders — it never touches `Data/raw/BH`. A dataset that already succeeded is skipped (`--rerun_successful` retrains it), and a failure is recorded so the remaining datasets still run. `--split_columns` defaults to `split_70`; pass more to train the low-data fractions.

Results land in `--log_dir` (default `../logs/bh/`):

| File | Content |
| --- | --- |
| `bh_results.csv` | one row per dataset: status, best epoch, subset sizes, test MAE/RMSE/R²/Pearson, runtime |
| `bh_summary.csv` | mean and sample std (ddof=1) per metric, grouped by kind (`cv`/`test`) and split column |
| `bh_training.log` | progress across all runs |
| `runs/<dataset>/` | that run's `model.pt`, `monitor/`, `images/` |

### Model options (all datasets)

Each compound is encoded by a shared GINE or D-MPNN. `--attention_on` chooses which compound tokens attend to each other, then `--reactant_pooling` reduces the reactant tokens to a vector `r` while products use a masked mean `p`. Finally, `--reaction_combine` forms the reaction vector fed to the regressor.

| Option | Default | Meaning |
| --- | --- | --- |
| `--attention_on` | `reactants` | which compounds attend to each other — see the table below |
| `--reaction_combine` | `concat` | how `r` and `p` form the reaction vector: `concat` `[r, p]`, `sum`, `sub` (`p - r`), `mul`, `concat_sub` `[r, p, p - r]`, `interaction` `[r, p, \|p - r\|, r * p]` |
| `--attention_layer` | `1` | stacked self-attention layers (intermediate layers use a residual connection) |
| `--num_heads` | `1` | attention heads; must divide `--emb_dim` |
| `--encoder` | `gine` | molecular encoder: `gine` or `dmpnn` |
| `--layer` / `--emb_dim` | `3` / `384` | message-passing depth and embedding size |
| `--dropout`, `--lr`, `--weight_decay` | `0.1`, `1e-3`, `1e-4` | optimization |
| `--patience` | `0` | early-stopping patience on validation loss (0 disables) |
| `--track_test_each_epoch` | off | also score the test set each epoch, for monitoring only |

#### Selected experiments: G10, G6 and G16 with both encoders

The grid runner and both step-1 Slurm jobs now run **only these three
configurations**, each with **GINE and D-MPNN**:

| Report ID | Configuration | Reactant tokens | Attention | Reactant pooling | Head |
| --- | --- | --- | --- | --- | --- |
| G10 | `comb-reactants-mean-mlp` | individual + unordered pair sums | reactants | masked mean | MLP |
| G6 | `ind-none-rn-mlp` | individual | none | relation network | MLP |
| G16 | `comb-none-rn-mlp` | individual + unordered pair sums | none | relation network | MLP |

This is six models per split: **144 runs** across 10 BH CV splits, four BH
out-of-sample tests, and 10 Suzuki splits. `--cells selected3` and
`--encoders gine dmpnn` are the grid defaults. Other historical cells remain
available through explicit `--cells` arguments.

**Internal validation and epoch selection.** Keep the original external test
set fixed. Reserve 10% of the original training portion for validation: for a
70/30 outer split, this gives approximately **63% optimization / 7% internal
validation / 30% test**, with rounding to whole samples. The existing prepared
BH and Suzuki `train.npz` and `valid.npz` already implement this split, so they
can be reused. `--valid_ratio 0.1` controls preparation; changing it does not
resplit cached NPZ files. Do not pass `--merge_valid_into_train` for this
experiment.

After every epoch, compute the loss on internal validation and save the
checkpoint with the **lowest validation loss** (`--checkpoint_select best_val`).
Reload that checkpoint for final test evaluation. Test results never select
the epoch. The Slurm jobs retain the existing 500-epoch budget and MultiStepLR
schedule; `--patience 0` runs the full budget while still selecting the best
validation epoch. Use a positive patience to enable early stopping.

| Setting | Selected Slurm experiment |
| --- | --- |
| Encoders | `gine dmpnn` |
| Epochs / batch size | `500` / `128` |
| Embedding / message-passing depth | `384` / `2` |
| G10 attention layers / heads | `2` / `16` |
| Reaction representation | concatenation `[r, p]` |
| Targets / loss | training-only z-score / MSE |
| Optimizer | Adam, learning rate `1e-3`, weight decay `1e-5` |
| Learning-rate schedule | MultiStepLR, milestones `400 450`, gamma `0.1` |
| Training shuffle / dropout | enabled / `0.1` |
| Internal validation | 10% of original training; never merged |
| Checkpoint selection | lowest internal validation loss |
| Final prediction | 30 MC-dropout passes, clipped to yield range |

The target mean and standard deviation are fitted on the optimization subset
only. Reported metrics and predictions use original target units. Headline
test metrics use MC dropout and clipping; `test_*_det` records deterministic,
unclipped metrics. Checkpoint selection uses deterministic validation loss.

**Quick CPU check** from the repository root (tiny slices, all six models on
one BH CV split and one Suzuki split):

```bash
cd src
python run_approach1_grid.py --smoke --smoke_profile light --device -1 \
    --epochs 2 --output_dir ../logs/selected3_validation_smoke/ \
    --shuffle_train --target_scaling zscore --loss mse \
    --lr_scheduler multistep --lr_milestones 1 --lr_gamma 0.1 \
    --checkpoint_select best_val --mc_dropout_passes 3 --clip_predictions
```

**Full experiment on one GPU**, submitted from the repository root:

```bash
sbatch slurm/grid_step1_all.sbatch
```

It writes `logs/selected3_validation_all/`. For shorter jobs or separate
datasets, use these profiles:

```bash
MODE=pilot sbatch slurm/grid_step1.sbatch        # 12 runs, one split per dataset
MODE=bh sbatch slurm/grid_step1.sbatch           # 84 runs
MODE=suzuki sbatch slurm/grid_step1.sbatch       # 60 runs
MODE=smoke_light sbatch slurm/grid_step1.sbatch  # 12 tiny runs
```

Use `ENCODERS=gine` or `ENCODERS=dmpnn` to run a single encoder, and give
parallel submissions separate `OUT` folders. `DRY_RUN=1` prints the resolved
command before using a GPU. For a single training run with `main_finetune.py`,
use `--encoder gine` or `--encoder dmpnn`; for the grid use `--encoders`.

Results include `encoder`, `n_train`, `n_valid`, `n_test`, `best_epoch`
(zero-based), `val_loss`, and train/test metrics in `approach1_per_split.csv`.
Summary statistics in `approach1_summary.csv` are grouped separately by encoder.
Checkpoints and histories are stored under
`runs/<encoder>/<dataset>/<split>/<cell>/`. Resubmitting skips successful runs
with matching recipe settings; old last-epoch results are retrained. The new
default output folders keep these experiments separate from previous grids.

To merge the BH and Suzuki jobs:

```bash
cd src
python merge_grid_results.py \
    ../logs/selected3_validation_bh/approach1_per_split.csv \
    ../logs/selected3_validation_suzuki/approach1_per_split.csv \
    --output_dir ../logs/selected3_validation/
```

Legacy report comparison/plotting scripts expect one encoder per input table;
filter mixed-encoder results before using those scripts.

#### Model architecture for the selected configurations

Each run uses one molecular encoder with shared weights across every reactant
and product. Reagents on the left of `>>` are included as reactants. Padding
molecules and pairs containing padding are masked throughout.

```mermaid
flowchart TD
    RXN["Reaction SMILES: reactants >> products"] --> GRAPHS["RDKit atom and bond features"]
    GRAPHS --> ENC["Shared molecular encoder: GINE or D-MPNN"]
    ENC --> R["Reactant molecule embeddings: h1 ... hn"]
    ENC --> P["Product molecule embeddings"]
    R --> C["comb: individual embeddings plus hi + hj for i < j"]
    R --> I["ind: individual embeddings"]
    C --> A["G10: masked reactant self-attention"]
    A --> MEAN["G10: masked mean"]
    I --> RN6["G6: relation-network pooling"]
    C --> RN16["G16: relation-network pooling"]
    MEAN --> RV["Reactant vector r: d dimensions"]
    RN6 --> RV
    RN16 --> RV
    P --> PM["Masked product mean: p, d dimensions"]
    RV --> CONCAT["Concatenate r and p: 2d dimensions"]
    PM --> CONCAT
    CONCAT --> HEAD["MLP: Linear 2d to d, ReLU, dropout, Linear d to 1"]
    HEAD --> Y["Predicted yield; inverse z-score for evaluation"]
```

The three branches illustrate three separate configurations; each trained model
uses one branch. Products use the masked mean without molecule-level attention
in all three configurations. With `d = 384`, the reaction vector has 768 features.

The molecular encoders differ in where messages live:

```mermaid
flowchart LR
    F["Atom and bond features"] --> GN["GINE: project atom and bond features"]
    GN --> GC["GINEConv layers with dropout"]
    GC --> GS["Sum atom states per molecule"]
    F --> DI["D-MPNN: initialize directed bond u to v from atom u and bond uv"]
    DI --> DU["Directed bond updates: sum incoming bonds to u, excluding v to u"]
    DU --> DA["Atom readout: atom features plus incoming final bond states"]
    DA --> DS["Sum atom states per molecule"]
    GS --> E["Molecule embedding: d dimensions"]
    DS --> E
```

D-MPNN uses an initial directed-bond projection followed by `layer - 1` shared
message updates with a connection to the initial bond state. Atom readout uses
ReLU and dropout. GINE uses `layer` GINEConv blocks. Both return the same size
molecule vector and use the same reaction-level architecture above.

For RN pooling, each token contributes a learned main effect, and every
unordered pair contributes a learned symmetric interaction:

```text
r = LayerNorm(sum_i phi(x_i) + sum_{i<j} g([x_i + x_j, x_i * x_j]))
```

Here `phi` and `g` are two-layer MLPs with ReLU and dropout; sums include only
valid tokens/pairs. G6 applies RN to individual molecules; G16 applies it to the
expanded set of individual and pair-sum tokens.

```mermaid
flowchart LR
    DATA["Dataset"] --> OUTER["Original outer split"]
    OUTER --> TRAIN70["Original training portion: 70%"]
    OUTER --> TEST["Fixed test set: 30%"]
    TRAIN70 --> OPT["Optimization: 90% of training = 63% overall"]
    TRAIN70 --> VAL["Internal validation: 10% of training = 7% overall"]
    OPT --> EPOCH["Update weights each epoch"]
    EPOCH --> VLOSS["Compute internal validation loss"]
    VAL --> VLOSS
    VLOSS --> BEST["Save checkpoint with lowest validation loss"]
    BEST --> FINAL["Reload selected epoch and evaluate test set"]
    TEST --> FINAL
```

**`--attention_on`**

| Value | Which compounds attend | Note |
| --- | --- | --- |
| `reactants` | everything left of `>>`, products untouched | default |
| `products` | everything right of `>>`, reactants untouched | |
| `both` | each side separately, sharing the same attention weights | a product never sees a reactant |
| `all` | every compound of the reaction in one shared attention | a reactant can attend to a product; the two sides are told apart only by being averaged separately |
| `none` | no molecule-level attention | reactants use the chosen pooling; products use a masked mean |

Reactions in these datasets usually have a single product, and self-attention over one compound reduces to a linear projection of its embedding, so `products` and `both` mostly add capacity rather than interaction between compounds.

The size of the reaction vector follows from the two options — `emb_dim` for `sum`/`sub`/`mul`, `2 × emb_dim` for `concat`, `3 ×` for `concat_sub`, `4 ×` for `interaction` — and is what `Data/monitor/embedding.json` contains.

### Comparing configurations

Both options change the architecture, so give each configuration its own `--model_name`, and reuse one `--npz_folder` per dataset (the prepared graphs do not depend on the model):

```bash
for mode in reactants products both all none; do
  python main_finetune.py \
    --data_csv raw/uspto_yields_above.csv.gz --npz_folder npz/npz_uspto_above \
    --model_name model_above_$mode.pt --attention_on $mode \
    --train_test_split --reaction_column rxn --y_column yield \
    --epochs 100 --patience 10
done
```

A checkpoint records the architecture it was trained with, so reloading one into a differently configured model fails with an explicit message instead of loading silently.

### Outputs

| Path | Content |
| --- | --- |
| `Data/npz/<npz_folder>/{train,valid,test}.npz` | prepared graphs, reused across runs |
| `Data/model/<model_name>` | best-validation checkpoint, including its architecture config |
| `Data/monitor/monitor.log` | preparation progress, per-epoch losses, final test metrics |
| `Data/monitor/embedding.json` | reaction embeddings of the test set |
| `Image/` | `loss_curve.png`, `metric_curves.png`, `test_parity.png` |

## Suzuki Reaction-Yield Regression on 10 Random Splits

The raw splits are `Data/raw/suzuki/random_split_<id>.tsv` (columns: original sample id, `rxn`, `y`). Each file holds the full dataset in a different random order. For split `<id>`, the first 70% of rows form train1 and the last 30% the test set; train1 is divided 90/10 into train/valid with seed `42 + <id>` (≈63/7/30 overall).

The pipeline has strictly separated stages, selected with `--stage`. **`--split_ids` defaults to `9` (a single split), so pass the splits you want explicitly.** Run all commands from `src/`:

```bash
IDS="0 1 2 3 4 5 6 7 8 9"

# 1. prepare -> Data/processed/suzuki/npz/split_<id>/{train,valid,test}.npz + split_metadata.json
python main_finetune.py --stage prepare --split_ids $IDS
# 2. validate every prepared file (exits non-zero if any split is invalid)
python main_finetune.py --stage validate --split_ids $IDS
# 3. train and evaluate each split from its npz files (re-validates them first)
python main_finetune.py --stage train --split_ids $IDS --epochs 100 --patience 10
# 4. the whole workflow in one command: prepare -> validate -> train
python main_finetune.py --stage all --split_ids $IDS --epochs 100 --patience 10
```

Use `--epochs 1` for a quick end-to-end check before committing to a full run.

**Stage by stage.** *prepare* reads each `random_split_<id>.tsv`, derives the subsets, featurizes every molecule once and writes the npz files plus a `split_metadata.json` recording seed, checksums and row counts. Already-valid splits are skipped, so the stage is resumable; `--overwrite` forces regeneration. *validate* re-checks every prepared split against its raw file — row counts, subset ratios (within `--ratio_tolerance`, default 0.01), sample alignment and array shapes — and exits non-zero if any split fails. *train* enforces that barrier again before training anything, so a corrupt split can never be trained on silently.

**One split per process (recommended for long runs).** `run_splits_sequential.py` trains the splits one after another, each in its own process, skipping any split that already has a successful result. It can be interrupted with Ctrl+C and re-run to continue, and unknown arguments are forwarded to `main_finetune.py`:

```bash
python run_splits_sequential.py --epochs 100 --patience 10
python run_splits_sequential.py --split_ids 3 4 5 --epochs 100 --rerun_successful
```

**Collecting results** of splits trained separately:

```bash
python collect_split_results.py                  # splits 0..9
python collect_split_results.py --split_ids 0 1 2
```

**Outputs** land in `logs/suzuki_regression/` (`--log_dir`), named after the splits in the run (e.g. `suzuki_splits_0_to_9`):

| Path | Content |
| --- | --- |
| `<name>.log` | the experiment log for every stage |
| `<name>_results.csv` | one row per split: status, best epoch, test MAE/RMSE/R²/Pearson, runtime |
| `<name>_summary.csv` | mean and sample std (ddof=1) of the test metrics over successful runs |
| `<name>_test_predictions.csv` | per-sample test labels and predictions |
| `runs/<name>_<timestamp>/split_<id>/` | that split's `model.pt`, `monitor/`, `images/` |

Existing result files are never replaced unless `--overwrite_results` is given, and `--skip_aggregate` records per-split results without computing the mean/std across splits.

**Model options** (`--attention_on`, `--reaction_combine`, `--num_heads`, …) work with `--stage` exactly as in a single-file run, and each split writes its checkpoint into its own run folder, so different configurations never collide as long as they use different `--log_dir` values.

**Multi-GPU training.** Add `--gpus 0 1` (or `--gpus all`) to any training command to train with DistributedDataParallel, one process per GPU. The script starts the processes itself, so you don't need `torchrun`. `--batch_size` stays the total batch size and is split evenly across the GPUs (128 → 64 per GPU on 2 GPUs). Validation, checkpointing and the final test evaluation run on the first GPU. Without `--gpus`, training uses the single GPU given by `--device`.

```bash
python main_finetune.py --stage train --gpus 0 1 --epochs 100 --patience 10
python run_splits_sequential.py --gpus 0 1 --epochs 100 --patience 10
```

## Setting Up Your Development Environment

Before you start, ensure your local development environment is set up correctly. Pull the latest version of the `main` branch to start with the most recent stable code.

```bash
git checkout main
git pull
```

## Working on New Features

1. **Create a New Branch**:  
   For every new feature or bug fix, create a new branch from the `main` branch. Name your branch meaningfully, related to the feature or fix you are working on.

   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Develop and Commit Changes**:  
   Make your changes locally, commit them to your branch. Keep your commits small and focused; each should represent a logical unit of work.

   ```bash
   git commit -m "Describe the change"
   ```

3. **Run Quality Checks**:  
   Before finalizing your feature, run the following commands to ensure your code meets our formatting standards and passes all tests:

   ```bash
   ./lint.sh # Check code format
   pytest Test # Run tests
   ```

   Fix any issues or errors highlighted by these checks.

## Integrating Changes

1. **Rebase onto Staging**:  
   Once your feature is complete and tests pass, rebase your changes onto the `staging` branch to prepare for integration.

   ```bash
   git fetch origin
   git rebase origin/staging
   ```

   Carefully resolve any conflicts that arise during the rebase.

2. **Push to Your Feature Branch**:
   After successfully rebasing, push your branch to the remote repository.

   ```bash
   git push origin feature/your-feature-name
   ```

3. **Create a Pull Request**:
   Open a pull request from your feature branch to the `staging` branch. Ensure the pull request description clearly describes the changes and any additional context necessary for review.

## Contributing
- [Phuoc-Chung Nguyen Van](https://github.com/phuocchung123)
- [Tieu-Long Phan](https://tieulongphan.github.io/)

## Publication

[SynCat: molecule-level attention graph neural network for precise reaction classification](https://doi.org/10.1039/D5DD00367A)

### Citation
```
@article{van2025syncat,
author ={Van Nguyen, Phuoc-Chung and To, Van-Thinh and Tran, Nguyen Ngoc Vi and Phan, Tieu-Long and Truong, Tuyen Ngoc and Gärtner, Thomas and Merkle, Daniel and Stadler, Peter},
title  ={SynCat: Molecule-Level Attention Graph Neural Network for Precise Reaction Classification},
journal  ={Digital Discovery},
year  ={2025},
pages  ={-},
publisher  ={RSC},
doi  ={10.1039/D5DD00367A},
url  ={http://dx.doi.org/10.1039/D5DD00367A}
}
```

## License
This project is licensed under MIT License - see the [License](LICENSE) file for details.

## Acknowledgments

This project has received funding from the European Unions Horizon Europe Doctoral Network programme under the Marie-Skłodowska-Curie grant agreement No 101072930 ([TACsy](https://tacsy.eu/) -- Training Alliance for Computational)
