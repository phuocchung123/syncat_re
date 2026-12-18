"""Train the matched-reaction model on one BH or Suzuki partition."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from sklearn.model_selection import KFold
import torch
from torch.nn.functional import mse_loss

from artifact_io import atomic_output_path
from diff_yield import Inputs, Reaction, YieldDifference, reconstruct
from utils import set_seed
from validation import compute_regression_metrics, enable_mc_dropout


@dataclass
class Split:
    dataset: str
    reactions: list[Reaction]
    train: list[int]
    query: list[int]
    excluded: list[int]


def _partition(rows, dataset):
    if dataset == "suzuki":
        cut = len(rows) - int(np.ceil(len(rows) * 0.3))
        return list(range(cut)), list(range(cut, len(rows))), False
    ood = "split" in rows[0]
    column = "split" if ood else "split_70"
    if {r[column] for r in rows} != {"train", "test"}:
        raise ValueError(f"Expected train and test partitions in {column}")
    train = [i for i, r in enumerate(rows) if r[column] == "train"]
    test = [i for i, r in enumerate(rows) if r[column] == "test"]
    return train, test, ood


def split_rows(rows, dataset, fold):
    """Use only structures and split membership. None selects the frozen outer test."""
    if not rows or (fold is not None and fold not in range(3)):
        raise ValueError("Expected data and an inner fold 0, 1, 2 or None for the outer test")
    train, test, ood = _partition(rows, dataset)
    reactions = [Reaction.parse(row["rxn"], dataset) for row in rows]
    if len(set(reactions)) != len(reactions):
        raise ValueError("Duplicate reaction identities make split membership ambiguous")
    excluded = []
    if ood:
        additives = [row.reactants[-1] for row in reactions]
        held = {additives[i] for i in test}
        excluded = [i for i in train if additives[i] in held]
        train = [i for i in train if additives[i] not in held]

    if fold is None:
        query = test
    elif ood:
        # Assign whole additive identities round-robin, independently of training seed.
        valid = set(sorted({additives[i] for i in train})[fold::3])
        query = [i for i in train if additives[i] in valid]
        train = [i for i in train if additives[i] not in valid]
    else:
        splits = KFold(3, shuffle=True, random_state=42).split(train)
        fit, valid = list(splits)[fold]
        query = [train[i] for i in valid]
        train = [train[i] for i in fit]
    if not train or not query:
        raise ValueError("Empty training or evaluation partition")
    return Split(dataset, reactions, train, query, excluded)


def labels(rows, indices, dataset):
    column = "Output" if dataset == "bh" else "y"
    y = torch.tensor([float(rows[i][column]) for i in indices], dtype=torch.float32)
    if not torch.isfinite(y).all():
        raise ValueError("Expected finite yields")
    return y


def train_epoch(model, inputs, y, optimizer, batch_size):
    """Visit each direct target once and sample an equal number of matched edges."""
    order = torch.randperm(len(y), device=y.device)
    sampled = torch.randint(len(inputs.pairs), (len(y),), device=y.device)
    total = y.new_zeros(2)
    for batch in order.split(batch_size):
        pairs = inputs.pairs[sampled[batch]]
        optimizer.zero_grad(set_to_none=True)
        direct, delta = model(inputs, batch, pairs)
        i, j = pairs[:, :2].T
        losses = torch.stack((mse_loss(direct, y[batch]), mse_loss(delta, y[i] - y[j])))
        if not torch.isfinite(losses).all():
            raise FloatingPointError("Non-finite training loss")
        losses.sum().backward()
        optimizer.step()
        total += losses.detach() * len(batch)
    return (total / len(y)).tolist()


@dataclass
class Predictor:
    model: YieldDifference
    dataset: str
    references: list[Reaction]
    train_y: torch.Tensor
    mean: float
    std: float

    @torch.no_grad()
    def predict(self, queries, mc_passes=0):
        """Queries are structures only. All reconstruction happens in original yield units."""
        if not queries or mc_passes < 0:
            raise ValueError("Expected at least one query and nonnegative MC passes")
        device = self.train_y.device
        inputs = Inputs.build(self.references, self.dataset, device, queries)
        indices = torch.arange(len(queries), device=device)

        def one_pass():
            direct, delta = self.model(inputs, indices, inputs.pairs)
            direct = self.mean + self.std * direct
            # A difference has no location shift.
            pred, counts = reconstruct(direct, inputs.pairs, self.std * delta, self.train_y)
            return pred, direct, counts

        self.model.eval()
        det, direct, counts = one_pass()
        # A zero correction tests what the matched training yields explain on their own.
        zero = direct.new_zeros(len(inputs.pairs))
        mean_only, _ = reconstruct(direct, inputs.pairs, zero, self.train_y)
        pred = det
        if mc_passes:
            enable_mc_dropout(self.model)
            try:
                pred = torch.stack([one_pass()[0] for _ in range(mc_passes)]).mean(0)
            finally:
                self.model.eval()
        upper = 100.0 if self.dataset == "bh" else 1.0
        return dict(pred=pred.clamp(0, upper).tolist(), pred_det=det.tolist(),
                    direct_det=direct.tolist(), mean_only=mean_only.tolist(), n_references=counts.tolist())

    def save(self, path, metadata):
        with atomic_output_path(path) as tmp:
            torch.save({
                "format": "diff_yield_v1", "config": self.model.config, "state": self.model.state_dict(),
                "dataset": self.dataset, "mean": self.mean, "std": self.std, "train_y": self.train_y,
                "references": [".".join(r.reactants) + ">>" + r.product for r in self.references],
                "metadata": metadata,
            }, tmp)

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if checkpoint.get("format") != "diff_yield_v1":
            raise ValueError("Expected a diff_yield_v1 checkpoint")
        model = YieldDifference(**checkpoint["config"]).to(device)
        model.load_state_dict(checkpoint["state"])
        dataset = checkpoint["dataset"]
        refs = [Reaction.parse(r, dataset) for r in checkpoint["references"]]
        return cls(model.eval(), dataset, refs, checkpoint["train_y"], checkpoint["mean"], checkpoint["std"])


def fit(args, dataset, train, y):
    inputs = Inputs.build(train, dataset, args.device)
    if not len(inputs.pairs):
        raise ValueError("No matching training pairs in this partition")
    model = YieldDifference(inputs.graphs.x.size(1), inputs.graphs.edge_attr.size(1), args.hidden).to(args.device)
    mean, std = float(y.mean()), float(y.std(unbiased=False)) or 1.0
    scaled = ((y - mean) / std).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, [400, 450], gamma=0.1)
    with (args.out / "loss.csv").open("x", newline="") as handle:
        log = csv.writer(handle)
        log.writerow(["epoch", "direct_mse_z", "delta_mse_z"])
        for epoch in range(1, args.epochs + 1):
            losses = train_epoch(model, inputs, scaled, optimizer, args.batch_size)
            schedule.step()
            log.writerow([epoch, *losses])
            if epoch == 1 or epoch % 25 == 0:
                print(f"Epoch {epoch}  direct MSE {losses[0]:.5f}  delta MSE {losses[1]:.5f}", flush=True)
                handle.flush()
    return Predictor(model, dataset, train, y.to(args.device), mean, std), len(inputs.pairs)


def _scores(truth, predicted):
    # A single common reference pool can give identical predictions for every row.
    metrics = compute_regression_metrics(truth, predicted)
    return {k: float(v) if v is not None and np.isfinite(v) else None for k, v in metrics.items()}


def run(args):
    started = time.monotonic()
    set_seed(args.seed)
    dataset = "suzuki" if args.input.suffix == ".tsv" else "bh"
    with args.input.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t" if dataset == "suzuki" else ","))
    split = split_rows(rows, dataset, None if args.final_test else args.fold)
    train = [split.reactions[i] for i in split.train]
    args.out.mkdir(parents=True, exist_ok=False)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    predictor, n_pairs = fit(args, dataset, train, labels(rows, split.train, dataset))
    stage = "test" if args.final_test else "validation"
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    metadata = dict(dataset=dataset, source=args.input.name, seed=args.seed, stage=stage,
                    fold=None if args.final_test else args.fold, train_indices=split.train,
                    query_indices=split.query, excluded_indices=split.excluded, n_train_pairs=n_pairs,
                    epochs=args.epochs, batch_size=args.batch_size, mc_passes=args.mc_passes,
                    device=args.device, git_commit=commit, command=args.command)
    predictor.save(args.out / "model.pt", metadata)
    query = [split.reactions[i] for i in split.query]
    predictions = predictor.predict(query, args.mc_passes)
    # Evaluation labels first enter the pipeline here, after the last-epoch model is frozen.
    truth = labels(rows, split.query, dataset).tolist()
    with (args.out / "predictions.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "rxn", "yield", *predictions])
        for i, y, *values in zip(split.query, truth, *predictions.values()):
            writer.writerow([i, rows[i]["rxn"], y, *values])
    metrics = {k: _scores(truth, predictions[k]) for k in ("pred", "pred_det", "direct_det", "mean_only")}
    report = dict(**metadata, config=predictor.model.config, n_train=len(train), n_query=len(query),
                  n_fallback=predictions["n_references"].count(0), scores=metrics,
                  seconds=time.monotonic() - started,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{stage}  {len(train)} train rows  {n_pairs} pairs  {len(query)} queries  "
          f"{report['n_fallback']} unmatched  {metrics['pred']}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="BH FullCV_XX.csv, TestN.csv or Suzuki random_split_N.tsv")
    parser.add_argument("--out", type=Path, required=True, help="New run directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fold", type=int, choices=range(3), default=0, help="Inner validation fold (default 0)")
    mode.add_argument("--final-test", action="store_true", help="Refit on eligible train and score the outer test")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mc-passes", type=int, default=30)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    args.command = list(sys.argv if argv is None else [parser.prog, *map(str, argv)])
    if min(args.epochs, args.batch_size, args.hidden) < 1 or args.mc_passes < 0:
        parser.error("epochs, batch size and hidden width must be positive, MC passes nonnegative")
    return run(args)


if __name__ == "__main__":
    main()
