"""Directed bond message passing over the existing molecular graph features."""

import torch
import torch.nn as nn
from torch_geometric.nn.pool import global_add_pool


class DMPNN(nn.Module):
    """Encode a molecule with messages on directed bonds, excluding backtracking.

    Each directed bond u -> v starts from the source atom and bond features.
    Subsequent steps aggregate incoming messages w -> u with w != v, using a
    shared update and a residual connection to the initial bond embedding.
    Incoming final bond states are combined with each atom's original features,
    then summed over atoms to produce one embedding per molecule, as in GINE.
    """

    def __init__(
        self,
        node_in_feats: int,
        edge_in_feats: int,
        depth: int,
        node_hid_feats: int,
        dr: float,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("DMPNN depth must be at least 1")
        self.depth = depth
        self.bond_input = nn.Linear(
            node_in_feats + edge_in_feats, node_hid_feats, bias=False
        )
        self.bond_update = (
            nn.Linear(node_hid_feats, node_hid_feats, bias=False)
            if depth > 1 else nn.Identity()
        )
        self.atom_output = nn.Linear(
            node_in_feats + node_hid_feats, node_hid_feats
        )
        self.dropout = nn.Dropout(dr)

    @staticmethod
    def _reverse_indices(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """Find v -> u for each u -> v regardless of edge order; -1 if absent.

        RDKit molecular graphs have one edge per direction of each bond. Using
        endpoints rather than an edge-position convention also handles shuffled
        edges and batched molecules without connecting different graphs.
        """
        src, dst = edge_index
        keys = src * num_nodes + dst
        reverse_keys = dst * num_nodes + src
        sorted_keys, order = keys.sort()
        positions = torch.searchsorted(sorted_keys, reverse_keys)
        positions = positions.clamp(max=max(keys.numel() - 1, 0))
        if keys.numel() == 0:
            return src.new_empty(0)
        return torch.where(
            sorted_keys[positions] == reverse_keys,
            order[positions],
            torch.full_like(positions, -1),
        )

    @staticmethod
    def _aggregate_messages(
        messages: torch.Tensor,
        edge_index: torch.Tensor,
        num_nodes: int,
        reverse: torch.Tensor,
    ) -> torch.Tensor:
        """Sum messages entering each source atom, excluding the reverse bond."""
        src, dst = edge_index
        incoming = messages.new_zeros((num_nodes, messages.shape[-1]))
        incoming.index_add_(0, dst, messages)
        reverse_messages = messages[reverse.clamp(min=0)]
        reverse_messages = reverse_messages * (reverse >= 0).unsqueeze(-1)
        return incoming[src] - reverse_messages

    def forward(self, data) -> torch.Tensor:
        """Return [number of graphs, hidden size], including bondless graphs."""
        node_feats = data.x
        num_nodes = node_feats.shape[0]
        edge_index = data.edge_index
        src, dst = edge_index

        initial = torch.relu(
            self.bond_input(torch.cat((node_feats[src], data.edge_attr), dim=-1))
        )
        messages = initial
        reverse = self._reverse_indices(edge_index, num_nodes)
        for _ in range(self.depth - 1):
            aggregated = self._aggregate_messages(
                messages, edge_index, num_nodes, reverse
            )
            messages = self.dropout(torch.relu(initial + self.bond_update(aggregated)))

        incoming = messages.new_zeros((num_nodes, initial.shape[-1]))
        incoming.index_add_(0, dst, messages)
        atoms = self.dropout(
            torch.relu(self.atom_output(torch.cat((node_feats, incoming), dim=-1)))
        )
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = edge_index.new_zeros(num_nodes)
        return global_add_pool(atoms, batch, size=getattr(data, "num_graphs", 1))
