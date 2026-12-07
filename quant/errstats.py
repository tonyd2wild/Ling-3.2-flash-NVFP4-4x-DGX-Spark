"""Per-tensor error stats: NVFP4 (our converter) vs the FP8 release dequantized.

usage: python3 errstats.py SHARD.safetensors [layer] [n_experts]
Reference = exact fp32 dequant of the FP8 128x128 block weights (BF16 dequant also shown).
"""
import json
import re
import sys
import time

import torch
from safetensors import safe_open

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from nvfp4lib import dequant_fp8_block, dequant_nvfp4, err_stats, quantize_nvfp4  # noqa: E402

shard = sys.argv[1]
want_layer = int(sys.argv[2]) if len(sys.argv) > 2 else None
n_exp = int(sys.argv[3]) if len(sys.argv) > 3 else 8
dev = "cuda"
pat = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")

f = safe_open(shard, "pt", device="cpu")
keys = list(f.keys())
by = {}
for k in keys:
    m = pat.match(k)
    if m:
        by.setdefault((int(m.group(1)), int(m.group(2))), {})[m.group(3)] = k
layers = sorted({l for l, _ in by})
L = want_layer if want_layer is not None else layers[0]
experts = sorted(e for l, e in by if l == L and len(by[(l, e)]) == 3)
step = max(1, len(experts) // n_exp)
pick = experts[::step][:n_exp]

FACTOR_SETS = {
    "rtn_absmax": (1.0,),
    "mse4": (1.0, 1.125, 1.25, 1.5),
    "mse8": (1.0, 1.0625, 1.125, 1.1875, 1.25, 1.3125, 1.375, 1.5),
}
rows = []
for e in pick:
    ref = {}
    for p in ("gate_proj", "up_proj", "down_proj"):
        k = by[(L, e)][p]
        w = f.get_tensor(k).to(dev)
        s = f.get_tensor(k + "_scale_inv").to(dev)
        ref[p] = dequant_fp8_block(w, s)
    g13 = torch.maximum(ref["gate_proj"].abs().amax(), ref["up_proj"].abs().amax()).view(1)
    for p in ("gate_proj", "up_proj", "down_proj"):
        r = ref[p].unsqueeze(0)
        gam = g13 if p != "down_proj" else r.abs().amax().view(1)
        row = {"layer": L, "expert": e, "proj": p, "shape": list(r.shape[1:])}
        for name, fac in FACTOR_SETS.items():
            torch.cuda.synchronize()
            t0 = time.time()
            packed, sc, gs, deq = quantize_nvfp4(r, gam, fac)
            torch.cuda.synchronize()
            dt = time.time() - t0
            # independent decode of the packed bytes must equal the quantizer's own dequant
            redeq = dequant_nvfp4(packed, sc, gs)
            assert torch.equal(redeq, deq), "pack/decode mismatch"
            st = err_stats(r, deq)
            row[name] = {"nmse": st["nmse"], "snr_db": st["snr_db"], "cos": st["cos"], "rel_max_err": st["rel_max_err"], "ms": dt * 1000}
        # bf16 dequant of the FP8 vs exact fp32 dequant (what a BF16 checkpoint would lose)
        row["bf16_of_fp8"] = err_stats(r, r.to(torch.bfloat16).float())["nmse"]
        rows.append(row)
        print(json.dumps({k: (v if not isinstance(v, dict) else {kk: round(vv, 6) for kk, vv in v.items()}) for k, v in row.items()}))

summ = {}
for name in FACTOR_SETS:
    for p in ("gate_proj", "up_proj", "down_proj"):
        v = [r[name]["nmse"] for r in rows if r["proj"] == p]
        summ[f"{name}/{p}"] = sum(v) / len(v)
print("MEAN_NMSE", json.dumps({k: round(v, 6) for k, v in summ.items()}))
print("MEAN_BF16_OF_FP8_NMSE", sum(r["bf16_of_fp8"] for r in rows) / len(rows))
