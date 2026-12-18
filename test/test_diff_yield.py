"""Matched substitutions, strict split boundaries and end-to-end checkpoint inference."""

import csv
import json
from pathlib import Path
import sys

import pytest
import torch

SRC = str(Path(__file__).resolve().parents[1] / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from diff_yield import Inputs, Reaction, YieldDifference, matched_pairs, reconstruct  # noqa: E402
from run_diff_yield import Predictor, main, split_rows  # noqa: E402


def bh(additive, first="C", product="CN"):
    return f"{first}.N.O.F.Cl.{additive}>>{product}"


def bh_rows():
    # The last train row shares its additive with the outer test. Neither yield may enter fit.
    rows = [{"rxn": bh(a), "split": "train", "Output": str(5 + i * 10)}
            for i, a in enumerate(["CC", "CCC", "CCO", "CCN", "CO", "CN"])]
    rows.append({"rxn": bh("C~F"), "split": "train", "Output": "excluded"})
    rows.append({"rxn": bh("FC", first="CC"), "split": "test", "Output": "held out"})
    return rows


def test_bh_pairs_match_all_other_roles_and_product_once():
    train = [Reaction.parse(s, "bh") for s in [bh("CC"), bh("CO"), bh("CN", first="O"), bh("CCN", product="O")]]
    assert list(matched_pairs(train, "bh")) == [(1, 0, "CO", "CC")]
    query = [Reaction.parse(bh("CN"), "bh")]
    assert list(matched_pairs(train, "bh", query)) == [(0, 0, "CN", "CC"), (0, 1, "CN", "CO")]
    with pytest.raises(ValueError, match="six ordered"):
        Reaction.parse("C.O>>CN", "bh")


def test_suzuki_pairs_ignore_order_but_preserve_multiplicity():
    refs = [Reaction.parse(s, "suzuki") for s in ["O.N.C>>CO", "C.C.N>>CN", "O.C>>CO"]]
    query = [Reaction.parse("C.N.C>>CO", "suzuki")]
    assert list(matched_pairs(refs, "suzuki", query)) == [(0, 0, "C", "O")]
    assert not list(matched_pairs(refs, "suzuki", [Reaction.parse("C.O.N>>CO", "suzuki")]))


def test_group_folds_and_outer_boundary_are_yield_blind():
    rows = bh_rows()
    final = split_rows(rows, "bh", None)
    assert final.excluded == [6]
    assert final.train == list(range(6))
    assert final.query == [7]
    seen = []
    for fold in range(3):
        part = split_rows(rows, "bh", fold)
        assert sorted(part.query + part.train) == final.train
        held = {part.reactions[i].reactants[-1] for i in part.query + final.query}
        assert all(part.reactions[i].reactants[-1] not in held for i in part.train)
        seen.extend(part.query)
    assert sorted(seen) == final.train
    with pytest.raises(ValueError, match="Duplicate"):
        split_rows(rows + [rows[0]], "bh", 0)


@pytest.mark.parametrize("dataset", ["suzuki", "bh"])
def test_random_folds_leave_outer_test_untouched(dataset):
    rows = [{"rxn": bh("C" * n), "split_70": "train" if n <= 7 else "test"} for n in range(1, 11)]
    assert split_rows(rows, dataset, None).query == [7, 8, 9]
    folds = [split_rows(rows, dataset, k) for k in range(3)]
    assert sorted(i for f in folds for i in f.query) == list(range(7))
    assert all(sorted(f.query + f.train) == list(range(7)) for f in folds)


def test_learned_delta_is_antisymmetric_and_differentiable():
    torch.manual_seed(42)
    model = YieldDifference(155, 9, hidden=8)
    new, old = torch.randn(2, 4, 8)
    context = torch.randn(4, 16)
    delta = model.difference(context, new, old)
    torch.testing.assert_close(delta, -model.difference(context, old, new))
    torch.testing.assert_close(model.difference(context, new, new), torch.zeros(4))
    delta.square().sum().backward()
    assert model.ordered[0].weight.grad.abs().sum() > 0


def test_reconstruct_signed_differences_and_direct_fallback():
    refs = torch.tensor([20., 60.])
    direct = torch.tensor([1., 2., 3.])
    pairs = torch.tensor([[0, 0, 2, 3], [0, 1, 2, 4], [2, 1, 3, 4]])
    y, n = reconstruct(direct, pairs, torch.tensor([10., -20., 1.]), refs)
    torch.testing.assert_close(y, torch.tensor([35., 2., 61.]))
    assert n.tolist() == [2, 0, 1]
    y, n = reconstruct(direct, pairs[:0], torch.empty(0), refs)
    torch.testing.assert_close(y, direct)
    assert n.tolist() == [0, 0, 0]


def test_empty_matching_set_uses_direct_head_in_fraction_units():
    refs = [Reaction.parse("C.O>>CO", "suzuki")]
    queries = [Reaction.parse("N.F>>CN", "suzuki")]
    inputs = Inputs.build(refs, "suzuki", "cpu", queries)
    assert inputs.pairs.shape == (0, 4)
    model = YieldDifference(155, 9, hidden=8)
    with torch.no_grad():
        model.direct[-1].weight.zero_()
        model.direct[-1].bias.fill_(2)
    predictor = Predictor(model, "suzuki", refs, torch.tensor([0.6]), 0.6, 0.25)
    preds = predictor.predict(queries, mc_passes=2)
    assert preds["pred_det"] == pytest.approx([1.1])
    assert preds["pred"] == [1.]
    assert preds["n_references"] == [0]
    assert not model.training


def test_cli_inner_validation_checkpoint_and_no_outer_labels(tmp_path):
    source, out = tmp_path / "Test3.csv", tmp_path / "run"
    rows = bh_rows()
    with source.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    command = [str(source), "--out", str(out), "--epochs", "1", "--hidden", "8", "--mc-passes", "0"]
    report = main(command)
    assert report["stage"] == "validation"
    assert report["excluded_indices"] == [6]
    assert report["n_train_pairs"] == 6
    assert report["n_query"] == 2 and report["n_fallback"] == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["fold"] == 0
    assert summary["scores"]["mean_only"]["pearson"] is None
    predictor = Predictor.load(out / "model.pt")
    fit_y = torch.tensor([float(rows[i]["Output"]) for i in report["train_indices"]])
    torch.testing.assert_close(predictor.train_y, fit_y)
    assert predictor.mean == pytest.approx(fit_y.mean().item())
    assert predictor.std == pytest.approx(fit_y.std(unbiased=False).item())
    with (out / "predictions.csv").open() as handle:
        result = list(csv.DictReader(handle))
    query = [Reaction.parse(row["rxn"], "bh") for row in result]
    assert not set(query).intersection(predictor.references)
    preds = predictor.predict(query)
    assert preds["pred_det"] == pytest.approx([float(r["pred_det"]) for r in result])
    assert preds["mean_only"] == pytest.approx([predictor.mean] * 2)
    with pytest.raises(FileExistsError):
        main(command)
    with pytest.raises(SystemExit):
        main(command + ["--fold", "1", "--final-test"])
