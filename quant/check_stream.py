"""Integrity check of one NVFP4 output shard, fed by stream_ranges.py on stdin (runs where numpy is).

usage: ... | python3 check_stream.py SHARD_NAME EXPECTED_JSON FINAL_INDEX_JSON
  EXPECTED_JSON: {tensor: [dtype, shape]} for the whole NVFP4 model, derived from the release FP8 headers.
Checks: header tensors == index entries for this shard, dtype/shape == expected, byte ranges tile the
file with no gaps/overlaps, NaN/Inf in every non-packed tensor (F32/BF16/F16 exponent all ones,
F8_E4M3FN 0x7F/0xFF), global scales > 0 and finite, no zero block scales in expert weight_scale.
Prints one JSON line.
"""
import json
import struct
import sys

import numpy as np

shard, exp_path, idx_path = sys.argv[1], sys.argv[2], sys.argv[3]
expected = json.load(open(exp_path))
wm = json.load(open(idx_path))["weight_map"]
inp = sys.stdin.buffer


def rd(n):
    b = bytearray()
    while len(b) < n:
        c = inp.read(n - len(b))
        if not c:
            raise EOFError(f"stream ended early ({len(b)}/{n})")
        b += c
    return bytes(b)


SZ = {"F8_E4M3": 1, "BF16": 2, "F16": 2, "F32": 4, "U8": 1, "I64": 8, "I32": 4}
n = struct.unpack("<Q", rd(8))[0]
h = json.loads(rd(n))
h.pop("__metadata__", None)
problems = []
in_idx = {k for k, f in wm.items() if f == shard}
if set(h) != in_idx:
    problems.append(f"header vs index: missing {len(in_idx - set(h))}, extra {len(set(h) - in_idx)}")
spans = []
for k, v in h.items():
    e = expected.get(k)
    if e is None:
        problems.append(f"unexpected tensor {k}")
    elif v["dtype"] != e[0] or list(v["shape"]) != list(e[1]):
        problems.append(f"{k}: {v['dtype']} {v['shape']} != expected {e[0]} {e[1]}")
    a, b = v["data_offsets"]
    nel = 1
    for s in v["shape"]:
        nel *= s
    if b - a != nel * SZ[v["dtype"]]:
        problems.append(f"{k}: byte span {b - a} != {nel} x {SZ[v['dtype']]}")
    spans.append((a, b))
spans.sort()
pos = 0
for a, b in spans:
    if a != pos:
        problems.append(f"gap/overlap at byte {pos} -> {a}")
        break
    pos = b

bad = {}
n_checked = 0
bytes_checked = 0
gscale_min = float("inf")
gscale_max = 0.0
zero_scales = 0
while True:
    hdr = inp.read(4)
    if not hdr:
        break
    ln = struct.unpack("<I", hdr)[0]
    name = rd(ln).decode()
    nb = struct.unpack("<Q", rd(8))[0]
    buf = rd(nb)
    dt = h[name]["dtype"]
    a = np.frombuffer(buf, dtype=np.uint8)
    if dt == "F32":
        u = a.view(np.uint32)
        nf = int(((u & 0x7F800000) == 0x7F800000).sum())
    elif dt == "BF16":
        u = a.view(np.uint16)
        nf = int(((u & 0x7F80) == 0x7F80).sum())
    elif dt == "F16":
        u = a.view(np.uint16)
        nf = int(((u & 0x7C00) == 0x7C00).sum())
    elif dt == "F8_E4M3":
        nf = int(((a & 0x7F) == 0x7F).sum())
    else:
        nf = 0
    if nf:
        bad[name] = nf
    if name.endswith(".weight_global_scale"):
        g = a.view(np.float32)
        gscale_min = min(gscale_min, float(g.min()))
        gscale_max = max(gscale_max, float(g.max()))
        if not (np.isfinite(g).all() and (g > 0).all()):
            problems.append(f"{name}: bad global scale {g.tolist()}")
    if name.endswith(".weight_scale") and ".experts." in name:
        zero_scales += int(((a & 0x7F) == 0).sum())
    n_checked += 1
    bytes_checked += nb
if bad:
    problems.append(f"{len(bad)} tensors with NaN/Inf, e.g. {list(bad.items())[:3]}")
if zero_scales:
    problems.append(f"{zero_scales} zero expert block scales")
print(json.dumps({"shard": shard, "tensors": len(h), "float_tensors_scanned": n_checked,
                  "bytes_scanned": bytes_checked, "file_bytes": 8 + n + pos,
                  "gscale_range": [gscale_min, gscale_max] if gscale_max else None,
                  "problems": problems}))
