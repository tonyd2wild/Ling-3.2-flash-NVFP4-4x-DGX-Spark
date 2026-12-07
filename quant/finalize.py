#!/usr/bin/env python3
"""Build config.json + model.safetensors.index.json for the NVFP4 checkpoint and check coverage.

usage: finalize.py META_DIR MAN_DIR OUT_DIR
  META_DIR: release small files + the release index (model.safetensors.index.json)
  MAN_DIR:  per-shard manifests written by convert_shard.py
  OUT_DIR:  local staging dir for the small files (copied next to the shards afterwards)
"""
import json
import os
import re
import shutil
import sys

meta, man_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
N = 54
BYTES = {"F8_E4M3": 1, "BF16": 2, "F32": 4, "U8": 1, "F16": 2, "I64": 8, "I32": 4}
EXP = re.compile(r"^(model\.layers\.\d+\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj))\.(weight|weight_scale_inv)$")

src_index = json.load(open(os.path.join(meta, "model.safetensors.index.json")))["weight_map"]
expected = {}
for k, f in src_index.items():
    m = EXP.match(k)
    if m:
        if m.group(2) == "weight":
            for suf in ("weight_packed", "weight_scale", "weight_global_scale"):
                expected[f"{m.group(1)}.{suf}"] = f
    else:
        expected[k] = f

wm = {}
total = 0
problems = []
for i in range(1, N + 1):
    fn = f"model-{i:05d}-of-{N:05d}.safetensors"
    mp = os.path.join(man_dir, fn[:-12] + ".json")
    if not os.path.exists(mp):
        problems.append(f"missing manifest {mp}")
        continue
    m = json.load(open(mp))
    if m.get("nonfinite_in_fp8"):
        problems.append(f"{fn}: {m['nonfinite_in_fp8']} non-finite FP8 values were zeroed")
    for k, (dt, shape) in m["tensors"].items():
        if k in wm:
            problems.append(f"duplicate tensor {k}")
        wm[k] = fn
        n = 1
        for s in shape:
            n *= s
        total += n * BYTES[dt]
missing = sorted(set(expected) - set(wm))
extra = sorted(set(wm) - set(expected))
moved = sorted(k for k in expected if k in wm and wm[k] != expected[k])
if missing:
    problems.append(f"{len(missing)} expected tensors missing, e.g. {missing[:3]}")
if extra:
    problems.append(f"{len(extra)} unexpected tensors, e.g. {extra[:3]}")
if moved:
    problems.append(f"{len(moved)} tensors in a different shard than the release, e.g. {moved[:3]}")

json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(wm.items()))},
          open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=2)

cfg = json.load(open(os.path.join(meta, "config.json")))
cfg["text_config"]["num_nextn_predict_layers"] = 1
q = cfg["quantization_config"]
for extra_mod in ("model.layers.72.eh_proj", "model.layers.72.mlp.gate"):
    if extra_mod not in q["modules_to_not_convert"]:
        q["modules_to_not_convert"].append(extra_mod)
q["store_dtype"] = "nvfp4a16"
q["routed_experts_format"] = {
    "note": "Routed experts (layers 4-71 and MTP layer 72) are NVFP4 in the compressed-tensors tensor "
            "layout; everything else is the release's 128x128 block FP8 / BF16 unchanged. Loading needs the "
            "fp8.py patch in vllm_patch/fp8_nvfp4a16.patch (Fp8Config store_dtype nvfp4a16 -> CompressedTensorsW4A4Nvfp4MoEMethod, A16).",
    "tensors": ["weight_packed (uint8, 2x E2M1, low nibble = even column)",
                "weight_scale (float8_e4m3fn, one per 16 input columns)",
                "weight_global_scale (float32 [1], dequant divides by it; gate and up share one)"],
    "activations": "bf16 (A16)",
    "built_from": "inclusionAI/Ling-3.2-flash FP8 release, exact fp32 dequant then NVFP4 with an 8-candidate "
                  "per-block MSE scale search",
}
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)

for fn in sorted(os.listdir(meta)):
    # README.md (our model card), LICENSE and vllm_patch/ come from hf_card/, not from the release
    if fn in ("config.json", "model.safetensors.index.json", "tree.json", "README.md", "expected_nvfp4.json") \
            or fn.endswith(".safetensors"):
        continue
    p = os.path.join(meta, fn)
    if os.path.isfile(p):
        shutil.copy2(p, os.path.join(out, fn))

print(json.dumps({"tensors": len(wm), "expected": len(expected), "total_size_bytes": total,
                  "total_size_GB": round(total / 1e9, 2), "problems": problems}, indent=1))
sys.exit(1 if problems else 0)
