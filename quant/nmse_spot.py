"""Spot-check NMSE of the finished NVFP4 experts against the release FP8, from bytes read back off storage.

usage: python3 nmse_spot.py PICK_DIR
  PICK_DIR/fp8_*.bin and PICK_DIR/nvfp4_*.bin are stream_ranges.py dumps (names mode).
Decoding uses nvfp4lib.dequant_nvfp4 (independent of the quantizer) and the exact fp32 FP8 block dequant.
"""
import glob
import json
import os
import re
import struct
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nvfp4lib import dequant_fp8_block, dequant_nvfp4, err_stats  # noqa: E402

TD = {"F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32, "BF16": torch.bfloat16, "U8": torch.uint8}


def load_stream(p):
    out = {}
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        while True:
            b = f.read(4)
            if not b:
                break
            name = f.read(struct.unpack("<I", b)[0]).decode()
            nb = struct.unpack("<Q", f.read(8))[0]
            raw = bytearray(f.read(nb))
            v = h[name]
            t = torch.frombuffer(raw, dtype=torch.uint8)
            out[name] = t.view(TD[v["dtype"]]).reshape(v["shape"]).clone()
    return out


d = sys.argv[1]
fp8, nv = {}, {}
for p in glob.glob(os.path.join(d, "fp8_*.bin")):
    fp8.update(load_stream(p))
for p in glob.glob(os.path.join(d, "nvfp4_*.bin")):
    nv.update(load_stream(p))
dev = "cuda" if torch.cuda.is_available() else "cpu"
rows = []
pat = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(\w+)\.weight$")
for k in sorted(fp8):
    m = pat.match(k)
    if not m:
        continue
    pfx = k[: -len(".weight")]
    ref = dequant_fp8_block(fp8[k].to(dev), fp8[pfx + ".weight_scale_inv"].to(dev))
    q = dequant_nvfp4(nv[pfx + ".weight_packed"].to(dev), nv[pfx + ".weight_scale"].to(dev),
                      nv[pfx + ".weight_global_scale"].to(dev))
    s = err_stats(ref.float(), q.float().reshape(ref.shape))
    rows.append({"layer": int(m.group(1)), "expert": int(m.group(2)), "proj": m.group(3),
                 "nmse": round(s["nmse"], 6), "snr_db": round(s["snr_db"], 2), "cos": round(s["cos"], 5)})
by_layer = {}
for r in rows:
    by_layer.setdefault(r["layer"], []).append(r)
summary = {L: {"n": len(v), "nmse_mean": round(sum(x["nmse"] for x in v) / len(v), 6),
               "nmse_max": max(x["nmse"] for x in v), "snr_db_min": min(x["snr_db"] for x in v),
               "cos_min": min(x["cos"] for x in v)} for L, v in sorted(by_layer.items())}
print(json.dumps({"per_layer": summary, "rows": rows}, indent=1))
