"""Neural models. Architectures follow Weber et al. (2019) where the paper specifies them.

- MLP:      one hidden layer of 50 units (paper, Sec. 4).
- GCN:      2 layers, 100-dim node embeddings (paper, Sec. 4).
- SkipGCN:  GCN plus a linear skip connection from the input features to the output
            (paper, Eq. 3:  softmax(A ReLU(A X W0) W1 + X W~1)).
- GraphSAGE / GAT: our extensions, sized to the same 100-dim embedding for a fair comparison.

Every graph model exposes `embed(x, edge_index)`, the hidden layer used as node
embeddings ("NE") for the tree / linear models.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv

HIDDEN = 100


class MLP(nn.Module):
    graph = False

    def __init__(self, in_dim: int, hidden: int = 50, out_dim: int = 2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

    p_drop = 0.0  # paper: no dropout; set by the sensitivity sweep

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor | None = None) -> torch.Tensor:
        return self.fc2(F.dropout(F.relu(self.fc1(x)), self.p_drop, self.training))


class GCN(nn.Module):
    graph = True

    def __init__(self, in_dim: int, hidden: int = HIDDEN, out_dim: int = 2):
        super().__init__()
        # cached=True: the graph is fixed, so the normalised adjacency is computed once.
        self.conv1 = GCNConv(in_dim, hidden, cached=True)
        self.conv2 = GCNConv(hidden, out_dim, cached=True)

    p_drop = 0.0  # paper: no dropout; set by the sensitivity sweep

    def embed(self, x, edge_index):
        return F.relu(self.conv1(x, edge_index))

    def forward(self, x, edge_index):
        return self.conv2(F.dropout(self.embed(x, edge_index), self.p_drop, self.training), edge_index)


class SkipGCN(GCN):
    def __init__(self, in_dim: int, hidden: int = HIDDEN, out_dim: int = 2):
        super().__init__(in_dim, hidden, out_dim)
        self.skip = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x, edge_index):
        h = F.dropout(self.embed(x, edge_index), self.p_drop, self.training)
        return self.conv2(h, edge_index) + self.skip(x)


class GraphSAGE(nn.Module):
    graph = True

    def __init__(self, in_dim: int, hidden: int = HIDDEN, out_dim: int = 2):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden)
        self.conv2 = SAGEConv(hidden, out_dim)

    def embed(self, x, edge_index):
        return F.relu(self.conv1(x, edge_index))

    def forward(self, x, edge_index):
        return self.conv2(self.embed(x, edge_index), edge_index)


class GAT(nn.Module):
    graph = True

    def __init__(self, in_dim: int, hidden: int = HIDDEN, out_dim: int = 2, heads: int = 4):
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden must be divisible by heads")
        self.conv1 = GATConv(in_dim, hidden // heads, heads=heads)  # concat -> hidden
        self.conv2 = GATConv(hidden, out_dim, heads=1)

    def embed(self, x, edge_index):
        return F.elu(self.conv1(x, edge_index))

    def forward(self, x, edge_index):
        return self.conv2(self.embed(x, edge_index), edge_index)


NEURAL_MODELS = {"MLP": MLP, "GCN": GCN, "SkipGCN": SkipGCN, "GraphSAGE": GraphSAGE, "GAT": GAT}
