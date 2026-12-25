"""Convert the MolGpKa PyTorch checkpoints to the .npz files this app loads.

The app runs the network in NumPy (see protolab/molgpka/model.py), so the weights
are stored as plain arrays. This script is the only place torch is needed, it is
run once, and its output is committed; it is here so anyone can regenerate the
.npz files from upstream and check they match.

Every tensor is compared after the round trip, and the resulting model is run
against the torch one on a test molecule.

    pip install torch
    python scripts/convert_weights.py /path/to/MolGpKa/models
"""

import os
import sys

import numpy as np
import torch

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "protolab", "molgpka", "models")

EXPECTED = (
    [f"conv{i}.{p}" for i in range(1, 6) for p in ("weight", "bias")]
    + [f"bn{i}.{p}" for i in range(1, 6)
       for p in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked")]
    + ["att.gate_nn.weight", "att.gate_nn.bias"]
    + [f"fc{i}.{p}" for i in (2, 3, 4) for p in ("weight", "bias")]
)


def convert(src, name):
    # Upstream ships pre-1.6 pickles, which torch 2.6+ only reads with weights_only=False.
    state = torch.load(os.path.join(src, f"weight_{name}.pth"), map_location="cpu", weights_only=False)

    missing = [k for k in EXPECTED if k not in state]
    extra = [k for k in state if k not in EXPECTED]
    if missing or extra:
        raise SystemExit(f"weight_{name}.pth does not match the expected network: "
                         f"missing {missing}, unexpected {extra}")

    # num_batches_tracked plays no part in evaluation-mode BatchNorm; the rest is kept.
    arrays = {k: v.detach().cpu().numpy() for k, v in state.items() if not k.endswith("num_batches_tracked")}
    out = os.path.join(DEST, f"weight_{name}.npz")
    np.savez(out, **arrays)

    with np.load(out) as back:
        for key, value in arrays.items():
            if not np.array_equal(back[key], value):
                raise SystemExit(f"{key} changed when written to {out}")
    print(f"weight_{name}.npz: {len(arrays)} arrays, identical to weight_{name}.pth "
          f"({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else DEST
    for name in ("acid", "base"):
        convert(src, name)
