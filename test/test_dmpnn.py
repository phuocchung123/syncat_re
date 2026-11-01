"""Directed bond updates, graph batching, and reaction-model integration."""

import io
import os
import sys

import pytest
import torch
from torch_geometric.data import Batch, Data

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from dmpnn import DMPNN  # noqa: E402
from gin import GIN  # noqa: E402
from model import model  # noqa: E402


def _graph(x=None, edge_index=None):
    if x is None:
        x = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    if edge_index is None:
        # RDKit stores forward bonds followed by their reverse; no adjacency
        # or consecutive-pair assumption is valid for a batched graph.
        edge_index = torch.tensor([[0, 1, 1, 2], [1, 2, 0, 1]])
    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=torch.ones(edge_index.shape[1], 1),
    )


def test_bond_messages_exclude_reverse_edge_with_shuffled_order():
    graph = _graph()
    messages = torch.tensor([[1.0], [2.0], [4.0], [8.0]])
    expected = torch.tensor([[0.0], [1.0], [8.0], [0.0]])
    for order in (torch.arange(4), torch.tensor([2, 0, 3, 1])):
        edges = graph.edge_index[:, order]
        reverse = DMPNN._reverse_indices(edges, graph.num_nodes)
        actual = DMPNN._aggregate_messages(
            messages[order], edges, graph.num_nodes, reverse
        )
        torch.testing.assert_close(actual, expected[order])


def test_forward_matches_hand_computed_directed_updates():
    net = DMPNN(1, 1, depth=2, node_hid_feats=1, dr=0.0)
    with torch.no_grad():
        net.bond_input.weight.copy_(torch.tensor([[1.0, 0.0]]))
        net.bond_update.weight.fill_(1.0)
        net.atom_output.weight.copy_(torch.tensor([[0.0, 1.0]]))
        net.atom_output.bias.zero_()
    graph = _graph(x=torch.tensor([[1.0], [2.0], [3.0]]))
    # Initial bonds: [1, 2, 2, 3]; updated bonds: [1, 3, 5, 3].
    # Atom incoming sums: [5, 4, 3], pooled molecule: 12.
    torch.testing.assert_close(net(graph), torch.tensor([[12.0]]))


def test_batched_embeddings_match_individual_including_bondless_and_empty_graphs():
    torch.manual_seed(4)
    net = DMPNN(2, 1, depth=3, node_hid_feats=8, dr=0.0)
    no_edges = torch.empty((2, 0), dtype=torch.long)
    graphs = [
        _graph(),
        _graph(x=torch.tensor([[3.0, 1.0]]), edge_index=no_edges),
        _graph(x=torch.zeros(1, 2), edge_index=no_edges),  # padding dummy
        _graph(x=torch.empty(0, 2), edge_index=no_edges),
    ]
    expected = torch.cat([net(graph) for graph in graphs])
    actual = net(Batch.from_data_list(graphs))
    assert actual.shape == (4, 8)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[-1], torch.zeros(8))


def test_encoder_gradient_reaches_bond_and_atom_parameters():
    net = DMPNN(2, 1, depth=3, node_hid_feats=8, dr=0.0)
    # Positive weights keep this check independent of inactive ReLUs.
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.fill_(0.1)
    net(_graph()).square().mean().backward()
    for parameter in net.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


@pytest.mark.parametrize("depth", [1, 3])
def test_all_bondless_batch_backpropagates(depth):
    net = DMPNN(2, 1, depth=depth, node_hid_feats=8, dr=0.0)
    graph = _graph(
        x=torch.ones(1, 2), edge_index=torch.empty((2, 0), dtype=torch.long)
    )
    prediction = net(Batch.from_data_list([graph, graph]))
    assert prediction.shape == (2, 8)
    prediction.sum().backward()
    assert all(parameter.grad is not None for parameter in net.parameters())


@pytest.mark.parametrize(
    "tokens,attention,pooling",
    [("comb", "reactants", "mean"), ("ind", "none", "rn"), ("comb", "none", "rn")],
)
def test_dmpnn_reaction_configs_checkpoint_and_permutation(tokens, attention, pooling):
    torch.manual_seed(8)
    net = model(
        2, 1, num_layer=3, emb_dim=8, drop_ratio=0.0,
        encoder="dmpnn", reactant_tokens=tokens, attention_on=attention,
        reactant_pooling=pooling, head="mlp",
    )
    graph = _graph()
    dummy = _graph(
        x=torch.zeros(1, 2), edge_index=torch.empty((2, 0), dtype=torch.long)
    )
    reactants = [Batch.from_data_list([graph, graph]), Batch.from_data_list([graph, dummy])]
    products = [Batch.from_data_list([graph, graph])]
    r_mask = [[True, True], [True, False]]
    p_mask = [[True], [True]]
    pred, _ = net(reactants, products, r_mask, p_mask, torch.device("cpu"))
    assert pred.shape == (2,)
    pred.sum().backward()
    assert net.gnn.bond_input.weight.grad is not None

    permuted_mask = [[True, True], [False, True]]
    permuted, _ = net(
        list(reversed(reactants)), products, permuted_mask, p_mask, torch.device("cpu")
    )
    torch.testing.assert_close(permuted, pred, atol=1e-6, rtol=1e-5)

    checkpoint = io.BytesIO()
    torch.save({"model_config": net.config, "model_state_dict": net.state_dict()}, checkpoint)
    checkpoint.seek(0)
    saved = torch.load(checkpoint, weights_only=False)
    loaded = model.from_config(saved["model_config"])
    loaded.load_state_dict(saved["model_state_dict"])
    assert isinstance(loaded.gnn, DMPNN)
    restored, _ = loaded(reactants, products, r_mask, p_mask, torch.device("cpu"))
    torch.testing.assert_close(restored, pred)


def test_legacy_model_config_defaults_to_gine():
    original = model(2, 1, num_layer=1, emb_dim=8, drop_ratio=0.0)
    legacy_config = dict(original.config)
    legacy_config.pop("encoder")
    loaded = model.from_config(legacy_config)
    loaded.load_state_dict(original.state_dict())
    assert isinstance(loaded.gnn, GIN)
    assert loaded.config["encoder"] == "gine"


def test_invalid_encoder_is_rejected():
    with pytest.raises(ValueError, match="encoder must be one of"):
        model(2, 1, num_layer=1, emb_dim=8, drop_ratio=0.0, encoder="unknown")
