"""TP4 shape emulation: slice every routed expert of a truncated NVFP4 model to the per-rank width.

With TP4 each GB10 holds moe_intermediate 1280/4 = 320 rows of gate/up and 320 columns of down.
This writes those slices (rank 0's) into one extra file so a single-GPU vLLM run sees exactly the
per-rank expert shapes (E=512, N=2*320, K=4096 and N=4096, K=320).

usage: python3 slice_experts.py TRUNC_DIR OUT_DIR WIDTH
"""
import json
import os
import re
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

src, out, width = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(out, exist_ok=True)
idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
wm = idx["weight_map"]
pat = re.compile(r"^(model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj))\.(weight_packed|weight_scale|weight_global_scale)$")
handles = {}
sliced = {}
files_with_experts = {fn for k, fn in wm.items() if pat.match(k)}
for k, fn in wm.items():
    m = pat.match(k)
    if not m and fn not in files_with_experts:
        continue
    f = handles.setdefault(fn, safe_open(os.path.join(src, fn), "pt", device="cpu"))
    t = f.get_tensor(k)
    if not m:  # non-expert tensor living in an expert shard (e.g. lm_head): copy as is
        sliced[k] = t.clone()
        continue
    proj, kind = m.group(2), m.group(3)
    if kind == "weight_global_scale":
        sliced[k] = t.clone()
    elif proj in ("gate_proj", "up_proj"):
        sliced[k] = t[:width].contiguous()
    else:  # down_proj: slice the input (column) dim; packed has 2 values per byte, scale one per 16
        cols = width // 2 if kind == "weight_packed" else width // 16
        sliced[k] = t[:, :cols].contiguous()
fn_out = "experts-sliced-%d.safetensors" % width
save_file(sliced, os.path.join(out, fn_out), metadata={"format": "pt"})
new_wm = {}
for k, fn in wm.items():
    new_wm[k] = fn_out if k in sliced else fn
    if k not in sliced:
        dst = os.path.join(out, fn)
        if not os.path.exists(dst):
            os.link(os.path.join(src, fn), dst)
for fn in os.listdir(src):
    p = os.path.join(src, fn)
    if fn.endswith(".safetensors") or fn == "model.safetensors.index.json" or not os.path.isfile(p):
        continue
    dst = os.path.join(out, fn)
    if not os.path.exists(dst):
        os.link(p, dst)
cfg = json.load(open(os.path.join(out, "config.json")))
os.remove(os.path.join(out, "config.json"))  # was a hard link to the source config
cfg["text_config"]["moe_intermediate_size"] = width
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
json.dump({"metadata": idx["metadata"], "weight_map": new_wm}, open(os.path.join(out, "model.safetensors.index.json"), "w"))
print(json.dumps({"sliced_tensors": len(sliced), "file": fn_out, "width": width}))
