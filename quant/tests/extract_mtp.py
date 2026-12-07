"""Pull the MTP layer (model.layers.72.*) out of converted shards and rename it to a new index.

For the truncated loader test: a model with num_hidden_layers=N expects its MTP layer at index N.
usage: python3 extract_mtp.py OUT_FILE NEW_INDEX SHARD [SHARD ...]
"""
import sys

from safetensors import safe_open
from safetensors.torch import save_file

out, new_idx, shards = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
src_pfx, dst_pfx = "model.layers.72.", f"model.layers.{new_idx}."
tensors = {}
for sh in shards:
    with safe_open(sh, "pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith(src_pfx):
                tensors[dst_pfx + k[len(src_pfx):]] = f.get_tensor(k)
save_file(tensors, out, metadata={"format": "pt"})
print({"tensors": len(tensors), "out": out})
