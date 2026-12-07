"""Expected NVFP4 tensor list (name -> [dtype, shape]) from the release FP8 shard headers.

usage: python3 build_expected.py HDR_DIR OUT_JSON
  HDR_DIR holds one stream_ranges.py header-only dump per release shard (*.hdr).
"""
import glob
import json
import os
import re
import struct
import sys

hdr_dir, out = sys.argv[1], sys.argv[2]
EXP = re.compile(r"^(model\.layers\.\d+\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj))\.(weight|weight_scale_inv)$")
exp = {}
n_src = 0
for p in sorted(glob.glob(os.path.join(hdr_dir, "*.hdr"))):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    for k, v in h.items():
        n_src += 1
        m = EXP.match(k)
        if not m:
            exp[k] = [v["dtype"], v["shape"]]
            continue
        if m.group(2) == "weight_scale_inv":
            continue
        assert v["dtype"] == "F8_E4M3", k
        N, K = v["shape"]
        exp[f"{m.group(1)}.weight_packed"] = ["U8", [N, K // 2]]
        exp[f"{m.group(1)}.weight_scale"] = ["F8_E4M3", [N, K // 16]]
        exp[f"{m.group(1)}.weight_global_scale"] = ["F32", [1]]
json.dump(exp, open(out, "w"))
print(json.dumps({"release_tensors": n_src, "expected_nvfp4_tensors": len(exp)}))
