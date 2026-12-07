#!/usr/bin/env python3
"""Build truncated test models (first N text layers + vision + embeddings + lm_head) from full shards.

Shards are hard-linked (no extra disk); config.json gets num_hidden_layers=N; the index lists only the
tensors the truncated model needs (vLLM reads only the files named in the index and its load_weights
skips layers >= N). Optional MTP: an extra file with layer-72 tensors renamed to layer N.

usage: make_truncated.py KIND SRC_SHARD_DIR META_DIR OUT_DIR N_LAYERS [--clamp 6,7] [--mtp mtp.safetensors] [--filter 1]
  KIND = nvfp4 | fp8   (sets the quantization_config)
"""
import json
import os
import re
import struct
import sys


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def main():
    kind, src, meta, out, nl = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
    clamp = []
    mtp = None
    filt = False
    a = sys.argv[6:]
    while a:
        if a[0] == "--clamp":
            clamp = [int(x) for x in a[1].split(",")]
            a = a[2:]
        elif a[0] == "--mtp":
            mtp = a[1]
            a = a[2:]
        elif a[0] == "--filter":  # write filtered copies (no tensors of layers >= N) instead of hard links
            filt = a[1] == "1"
            a = a[2:]
        else:
            raise SystemExit("bad arg " + a[0])
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(os.path.join(meta, "config.json")))
    tc = cfg["text_config"]
    tc["num_hidden_layers"] = nl
    tc["num_nextn_predict_layers"] = 1
    for i in clamp:
        tc["expert_swiglu_limit_list"][i] = 10
        tc["share_expert_swiglu_limit_list"][i] = 10
    q = cfg["quantization_config"]
    for extra in ("model.layers.72.eh_proj", "model.layers.72.mlp.gate"):
        if extra not in q["modules_to_not_convert"]:
            q["modules_to_not_convert"].append(extra)
    if mtp:  # the MTP layer is renamed 72 -> N for this test; copy its ignore entries too
        for e in list(q["modules_to_not_convert"]):
            if e.startswith("model.layers.72."):
                r = f"model.layers.{nl}." + e[len("model.layers.72."):]
                if r not in q["modules_to_not_convert"]:
                    q["modules_to_not_convert"].append(r)
    if kind == "nvfp4":
        q["store_dtype"] = "nvfp4a16"
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
    for fn in os.listdir(meta):
        if fn in ("config.json", "model.safetensors.index.json") or fn.endswith(".safetensors"):
            continue
        p = os.path.join(meta, fn)
        if os.path.isfile(p):
            dst = os.path.join(out, fn)
            if not os.path.exists(dst):
                os.link(p, dst) if os.stat(p).st_dev == os.stat(out).st_dev else open(dst, "wb").write(open(p, "rb").read())
    lay = re.compile(r"^model\.layers\.(\d+)\.")
    wm = {}
    for fn in sorted(os.listdir(src)):
        if not fn.endswith(".safetensors"):
            continue
        try:
            h = header(os.path.join(src, fn))
        except FileNotFoundError:  # a pipeline shard pushed and removed meanwhile
            continue
        keep = []
        for k in h:
            if k == "__metadata__":
                continue
            m = lay.match(k)
            if m and int(m.group(1)) >= nl:
                continue
            keep.append(k)
        if keep:
            dst = os.path.join(out, fn)
            if not os.path.exists(dst):
                n_all = sum(1 for k in h if k != "__metadata__")
                if filt and len(keep) < n_all:
                    from safetensors import safe_open
                    from safetensors.torch import save_file
                    with safe_open(os.path.join(src, fn), "pt", device="cpu") as f:
                        save_file({k: f.get_tensor(k) for k in keep}, dst, metadata={"format": "pt"})
                else:
                    os.link(os.path.join(src, fn), dst)
            for k in keep:
                wm[k] = fn
    if mtp:
        fn = os.path.basename(mtp)
        dst = os.path.join(out, fn)
        if not os.path.exists(dst):
            os.link(mtp, dst)
        for k in header(mtp):
            if k != "__metadata__":
                wm[k] = fn
    total = sum(os.path.getsize(os.path.join(out, f)) for f in set(wm.values()))
    json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(wm.items()))},
              open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)
    print(json.dumps({"out": out, "tensors": len(wm), "files": sorted(set(wm.values())), "layers": nl,
                      "clamp": clamp, "mtp": bool(mtp)}))


if __name__ == "__main__":
    main()
