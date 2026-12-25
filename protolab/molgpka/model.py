"""The MolGpKa graph network, written with NumPy.

Upstream MolGpKa builds this model with PyTorch, torch-geometric and torch-scatter
(`src/utils/net.py`, `src/utils/gcn_conv.py`, kept under `_upstream_reference/`).
torch-scatter has no general wheels and compiles against the exact torch build, so
it is a reliable way to break a CPU-only Hugging Face Space; plain torch would add
roughly two gigabytes of CUDA wheels for inference this size (2.9 M parameters,
five graph convolutions over a few dozen atoms).

The layers below do the same arithmetic in NumPy and use the upstream weights,
converted once to .npz by `scripts/convert_weights.py` with every tensor compared
before and after. `tests/test_parity.py` runs this path and the upstream
torch-geometric path over the same molecules and requires the pKa values to agree.

Forward pass, following net.py exactly:
    five times: GCNConv -> ReLU -> BatchNorm1d (evaluation mode)
    attention pooling over the atoms
    ReLU(fc2) -> ReLU(fc3) -> fc4
"""

import os
from functools import lru_cache

import numpy as np

N_FEATURES = 29
HIDDEN = 1024
BN_EPS = 1e-5  # torch.nn.BatchNorm1d default

ROOT = os.path.abspath(os.path.dirname(__file__))
WEIGHT_FILES = {
    "acid": os.path.join(ROOT, "models", "weight_acid.npz"),
    "base": os.path.join(ROOT, "models", "weight_base.npz"),
}


def add_remaining_self_loops(edge_index, num_nodes):
    """Self-loop every node that has none, each edge weighted 1.

    This is torch_geometric.utils.add_remaining_self_loops with fill_value=1 and no
    edge weights, which is how upstream GCNConv.norm calls it.
    """
    row, col = edge_index
    keep = row != col
    loops = np.arange(num_nodes, dtype=edge_index.dtype)
    edge_index = np.concatenate([edge_index[:, keep], np.stack([loops, loops])], axis=1)
    edge_weight = np.ones(edge_index.shape[1], dtype=np.float32)
    return edge_index, edge_weight


def gcn_conv(x, edge_index, weight, bias):
    """Kipf graph convolution: symmetric normalisation, sum aggregation."""
    num_nodes = x.shape[0]
    x = x @ weight

    edge_index, edge_weight = add_remaining_self_loops(edge_index, num_nodes)
    row, col = edge_index

    deg = np.zeros(num_nodes, dtype=np.float32)
    np.add.at(deg, row, edge_weight)
    with np.errstate(divide="ignore"):
        deg_inv_sqrt = deg ** -0.5
    deg_inv_sqrt[~np.isfinite(deg_inv_sqrt)] = 0.0
    norm = (deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]).astype(np.float32)

    # Messages travel source -> target, so they are summed at edge_index[1].
    out = np.zeros((num_nodes, x.shape[1]), dtype=np.float32)
    np.add.at(out, col, norm[:, None] * x[row])
    return out + bias


def batch_norm(x, weight, bias, running_mean, running_var):
    """BatchNorm1d in evaluation mode: the stored running statistics, not this batch."""
    return (x - running_mean) / np.sqrt(running_var + BN_EPS) * weight + bias


def attention_pool(x, gate_weight, gate_bias):
    """Attention-weighted sum over the atoms of one molecule."""
    gate = x @ gate_weight.T + gate_bias  # (atoms, 1)
    gate = gate - gate.max()
    gate = np.exp(gate)
    gate /= gate.sum()
    return (gate * x).sum(axis=0, keepdims=True)


class GCNNet:
    """MolGpKa's graph network. One instance holds one model's weights."""

    def __init__(self, weights):
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}

    @classmethod
    def load(cls, path):
        with np.load(path) as handle:
            return cls({k: handle[k] for k in handle.files})

    def __call__(self, x, edge_index):
        w = self.w
        for i in range(1, 6):
            x = gcn_conv(x, edge_index, w[f"conv{i}.weight"], w[f"conv{i}.bias"])
            x = np.maximum(x, 0.0)
            x = batch_norm(x, w[f"bn{i}.weight"], w[f"bn{i}.bias"],
                           w[f"bn{i}.running_mean"], w[f"bn{i}.running_var"])

        x = attention_pool(x, w["att.gate_nn.weight"], w["att.gate_nn.bias"])
        x = np.maximum(x @ w["fc2.weight"].T + w["fc2.bias"], 0.0)
        x = np.maximum(x @ w["fc3.weight"].T + w["fc3.bias"], 0.0)
        return x @ w["fc4.weight"].T + w["fc4.bias"]


@lru_cache(maxsize=2)
def load_model(kind):
    """Load and cache the acid or base model."""
    return GCNNet.load(WEIGHT_FILES[kind])
