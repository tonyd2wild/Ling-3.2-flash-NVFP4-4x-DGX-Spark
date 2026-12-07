#!/usr/bin/env python3
"""Check a finished checkpoint on disk: every index entry exists in its shard (header only, no tensor reads),
no tensor sits in a shard the index does not name, and the file sizes match the headers.

usage: python3 verify_index.py MODEL_DIR    (stdlib only; reads ~1-10 MB of headers in total)
"""
import json
import os
import struct
import sys

d = sys.argv[1]
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
wm = idx["weight_map"]
files = sorted(set(wm.values()))
problems = []
seen = {}
total_bytes = 0
dtypes = {}
for fn in files:
    p = os.path.join(d, fn)
    if not os.path.exists(p):
        problems.append(f"missing file {fn}")
        continue
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    end = 0
    for k, v in h.items():
        if k == "__metadata__":
            continue
        seen[k] = fn
        end = max(end, v["data_offsets"][1])
        dtypes[v["dtype"]] = dtypes.get(v["dtype"], 0) + 1
    size = os.path.getsize(p)
    if size != 8 + n + end:
        problems.append(f"{fn}: size {size} != header end {8 + n + end}")
    total_bytes += size
missing = [k for k in wm if k not in seen]
wrong = [k for k in wm if k in seen and seen[k] != wm[k]]
unindexed = [k for k in seen if k not in wm]
if missing:
    problems.append(f"{len(missing)} indexed tensors not in their shard, e.g. {missing[:3]}")
if wrong:
    problems.append(f"{len(wrong)} tensors in a different shard than the index says, e.g. {wrong[:3]}")
if unindexed:
    problems.append(f"{len(unindexed)} tensors in shards but not in the index, e.g. {unindexed[:3]}")
print(json.dumps({"dir": d, "files": len(files), "indexed_tensors": len(wm), "tensors_on_disk": len(seen),
                  "bytes_on_disk": total_bytes, "GB": round(total_bytes / 1e9, 2),
                  "GiB": round(total_bytes / 2**30, 2), "dtypes": dtypes, "problems": problems}, indent=1))
sys.exit(1 if problems else 0)
