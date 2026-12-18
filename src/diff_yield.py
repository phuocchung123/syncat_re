"""Matched single-component substitutions for BH and Suzuki yield regression."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from rdkit import Chem
from torch import nn
from torch_geometric.data import Batch, Data

from dmpnn import DMPNN
from preprocess_utils import dict_list_to_numpy
from reaction_data import _molecule_features


@lru_cache(maxsize=1024)
def _canonical(smiles):
    mol = Chem.MolFromSmiles(smiles.replace("~", "-"))
    if not mol or not mol.GetNumAtoms():
        raise ValueError(f"Invalid component {smiles!r}")
    return Chem.MolToSmiles(mol)


@dataclass(frozen=True)
class Reaction:
    reactants: tuple[str, ...]
    product: str

    @classmethod
    def parse(cls, smiles, dataset):
        left, product = smiles.split(">>")
        if "." in product:
            raise ValueError("Expected one product")
        components = tuple(map(_canonical, left.split(".")))
        if dataset == "bh":
            if len(components) != 6:
                raise ValueError("BH requires six ordered reactants, additive last")
        elif dataset == "suzuki":
            components = tuple(sorted(components))
        else:
            raise ValueError(f"Unsupported dataset {dataset}")
        return cls(components, _canonical(product))

    def substitutions(self, dataset):
        """Keep BH roles fixed. Suzuki has unordered components with multiplicity."""
        if dataset == "bh":
            yield (self.reactants[:-1], self.product), self.reactants[-1]
        else:
            for i, component in enumerate(self.reactants):
                if i == 0 or component != self.reactants[i - 1]:
                    rest = self.reactants[:i] + self.reactants[i + 1:]
                    yield (rest, self.product), component


def matched_pairs(train, dataset, queries=None):
    """Emit (query row, train row, added, removed). Each training edge appears once."""
    index = defaultdict(list)
    for j, row in enumerate(train):
        for key, old in row.substitutions(dataset):
            index[key].append((j, old))
    for i, row in enumerate(train if queries is None else queries):
        for key, new in row.substitutions(dataset):
            for j, old in index.get(key, ()):
                if new != old and (queries is not None or j < i):
                    yield i, j, new, old


def _graph(smiles):
    features = dict_list_to_numpy(_molecule_features(smiles))
    return Data(
        x=torch.from_numpy(features["node_attr"]).float(),
        edge_index=torch.from_numpy(np.stack([features["src"], features["dst"]])).long(),
        edge_attr=torch.from_numpy(features["edge_attr"]).float(),
    )


@dataclass
class Inputs:
    """Structure-only tensors. During fitting these contain training molecules only."""

    graphs: Batch
    counts: torch.Tensor
    products: torch.Tensor
    pairs: torch.Tensor

    @classmethod
    def build(cls, train, dataset, device, queries=None):
        rows = train if queries is None else queries
        molecules = sorted({s for group in (train, rows) for r in group for s in (*r.reactants, r.product)})
        ids = {s: i for i, s in enumerate(molecules)}
        graphs = Batch.from_data_list([_graph(s) for s in molecules]).to(device)
        counts = np.zeros((len(rows), len(ids)), dtype=np.float32)
        for i, row in enumerate(rows):
            for component in row.reactants:
                counts[i, ids[component]] += 1
        products = [ids[r.product] for r in rows]
        pairs = [(i, j, ids[a], ids[b]) for i, j, a, b in matched_pairs(train, dataset, queries)]
        return cls(
            graphs, torch.as_tensor(counts, device=device), torch.tensor(products, device=device),
            torch.tensor(pairs, dtype=torch.long, device=device).reshape(-1, 4),
        )


class YieldDifference(nn.Module):
    """Shared graph encoder, direct fallback and antisymmetric substitution head."""

    def __init__(self, node_dim, edge_dim, hidden=128, depth=2, dropout=0.1):
        super().__init__()
        self.config = dict(node_dim=node_dim, edge_dim=edge_dim, hidden=hidden, depth=depth, dropout=dropout)
        self.encoder = DMPNN(node_dim, edge_dim, depth, hidden, dropout)
        self.project = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU())
        self.direct = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.ordered = nn.Sequential(nn.Linear(4 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1, bias=False))

    def difference(self, context, new, old):
        """Both directions use the same context and the same sampled molecule embeddings."""
        forward = self.ordered(torch.cat((context, new, old), dim=-1))
        reverse = self.ordered(torch.cat((context, old, new), dim=-1))
        return 0.5 * (forward - reverse).squeeze(-1)

    def forward(self, inputs, rows, pairs):
        # Encode each distinct structure once per optimizer step, across both heads.
        h = self.project(self.encoder(inputs.graphs))
        direct_x = torch.cat((inputs.counts[rows] @ h, h[inputs.products[rows]]), dim=-1)
        direct = self.direct(direct_x).squeeze(-1)
        q, _, new, old = pairs.T
        common = inputs.counts[q].clone()
        common[torch.arange(len(q), device=q.device), new] -= 1
        context = torch.cat((common @ h, h[inputs.products[q]]), dim=-1)
        return direct, self.difference(context, h[new], h[old])


def reconstruct(direct, pairs, delta, train_y):
    """Average reference yield + signed delta in the same units, falling back per query."""
    query, reference = pairs[:, :2].T
    estimates = train_y[reference] + delta
    totals = torch.zeros_like(direct).index_add_(0, query, estimates)
    counts = torch.bincount(query, minlength=len(direct))
    return torch.where(counts > 0, totals / counts.clamp_min(1), direct), counts
