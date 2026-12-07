"""Convert one Ling-3.2-flash FP8 shard to our NVFP4-experts shard.

Routed experts (model.layers.N.mlp.experts.E.{gate,up,down}_proj, MTP layer 72 included):
  FP8 e4m3 + 128x128 weight_scale_inv  ->  exact fp32 dequant  ->  NVFP4
  (E2M1 values, E4M3 scale per 16 inputs, fp32 global scale; gate+up share one global scale;
   per-16-block scale picked by a data-free MSE search over 8 candidate multipliers).
Everything else (attention, shared experts, dense MLPs, routers, norms, vision, embeddings,
lm_head) is copied byte-for-byte as shipped (FP8 blocks stay FP8 with weight_scale_inv).

usage: python3 convert_shard.py IN.safetensors OUT.safetensors MANIFEST.json
"""
import json
import os
import re
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nvfp4lib import dequant_fp8_block, dequant_nvfp4, err_stats, quantize_nvfp4  # noqa: E402

FACTORS = (1.0, 1.0625, 1.125, 1.1875, 1.25, 1.3125, 1.375, 1.5)
BATCH = int(os.environ.get("CONV_BATCH", "32"))
STAT_EVERY = 64  # full per-tensor stats for experts with id % 64 == 0
EXP = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$")
DT = {torch.float8_e4m3fn: "F8_E4M3", torch.bfloat16: "BF16", torch.float32: "F32", torch.uint8: "U8",
      torch.float16: "F16", torch.int64: "I64", torch.int32: "I32"}


def main():
    src, dst, man_path = sys.argv[1], sys.argv[2], sys.argv[3]
    t0 = time.time()
    dev = "cuda"
    f = safe_open(src, "pt", device="cpu")
    keys = list(f.keys())
    experts = {}  # (L, E) -> {proj: key}
    others = []
    for k in keys:
        m = EXP.match(k)
        if m:
            if m.group(4) == "weight":
                experts.setdefault((int(m.group(1)), int(m.group(2))), {})[m.group(3)] = k
        else:
            others.append(k)
    # every expert weight must have its scale here
    for (L, E), d in experts.items():
        for p, k in d.items():
            if k + "_scale_inv" not in keys:
                raise SystemExit(f"missing scale for {k}")

    out = {}
    for k in others:
        if k.endswith("_scale_inv") and EXP.match(k):
            continue
        out[k] = f.get_tensor(k)
    n_copied = len(out)

    stats = []
    agg = {}  # (L, proj) -> [sum_err2, sum_ref2, n]
    nonfinite = 0

    def run(L, E_list, proj, shared_amax=None):
        nonlocal nonfinite
        ws = torch.stack([f.get_tensor(experts[(L, e)][proj]) for e in E_list]).to(dev)
        ss = torch.stack([f.get_tensor(experts[(L, e)][proj] + "_scale_inv") for e in E_list]).to(dev)
        ref = dequant_fp8_block(ws, ss)
        del ws, ss
        nf = (~torch.isfinite(ref)).sum().item()
        if nf:
            nonfinite += nf
            ref = torch.nan_to_num(ref, nan=0.0, posinf=0.0, neginf=0.0)
        return ref

    by_layer = {}
    for (L, E), d in experts.items():
        by_layer.setdefault(L, []).append(E)
    for L in sorted(by_layer):
        es = sorted(by_layer[L])
        gu = [e for e in es if "gate_proj" in experts[(L, e)] and "up_proj" in experts[(L, e)]]
        lone = [e for e in es if ("gate_proj" in experts[(L, e)]) != ("up_proj" in experts[(L, e)])]
        if lone:
            raise SystemExit(f"layer {L}: gate/up split across shards for experts {lone[:5]} (not handled)")
        dn = [e for e in es if "down_proj" in experts[(L, e)]]
        for i in range(0, len(gu), BATCH):
            b = gu[i:i + BATCH]
            rg = run(L, b, "gate_proj")
            ru = run(L, b, "up_proj")
            gam = torch.maximum(rg.abs().amax(dim=(1, 2)), ru.abs().amax(dim=(1, 2)))
            for proj, r in (("gate_proj", rg), ("up_proj", ru)):
                packed, sc, gs, deq = quantize_nvfp4(r, gam, FACTORS)
                a = agg.setdefault((L, proj), [0.0, 0.0, 0])
                a[0] += (deq - r).double().pow(2).sum().item()
                a[1] += r.double().pow(2).sum().item()
                a[2] += len(b)
                for j, e in enumerate(b):
                    if e % STAT_EVERY == 0:
                        st = err_stats(r[j], deq[j])
                        assert torch.equal(dequant_nvfp4(packed[j], sc[j], gs[j:j + 1]), deq[j])
                        stats.append({"layer": L, "expert": e, "proj": proj, **st})
                packed, sc, gs = packed.cpu(), sc.cpu(), gs.cpu()
                for j, e in enumerate(b):
                    pfx = f"model.layers.{L}.mlp.experts.{e}.{proj}"
                    out[pfx + ".weight_packed"] = packed[j].clone()
                    out[pfx + ".weight_scale"] = sc[j].clone()
                    out[pfx + ".weight_global_scale"] = gs[j:j + 1].clone()
            del rg, ru
        for i in range(0, len(dn), BATCH):
            b = dn[i:i + BATCH]
            rd = run(L, b, "down_proj")
            gam = rd.abs().amax(dim=(1, 2))
            packed, sc, gs, deq = quantize_nvfp4(rd, gam, FACTORS)
            a = agg.setdefault((L, "down_proj"), [0.0, 0.0, 0])
            a[0] += (deq - rd).double().pow(2).sum().item()
            a[1] += rd.double().pow(2).sum().item()
            a[2] += len(b)
            for j, e in enumerate(b):
                if e % STAT_EVERY == 0:
                    st = err_stats(rd[j], deq[j])
                    stats.append({"layer": L, "expert": e, "proj": "down_proj", **st})
            packed, sc, gs = packed.cpu(), sc.cpu(), gs.cpu()
            for j, e in enumerate(b):
                pfx = f"model.layers.{L}.mlp.experts.{e}.down_proj"
                out[pfx + ".weight_packed"] = packed[j].clone()
                out[pfx + ".weight_scale"] = sc[j].clone()
                out[pfx + ".weight_global_scale"] = gs[j:j + 1].clone()
            del rd
    t_conv = time.time() - t0

    tmp = dst + ".tmp"
    save_file(out, tmp, metadata={"format": "pt"})
    os.replace(tmp, dst)
    t_save = time.time() - t0 - t_conv

    # read-back check of the written header
    g = safe_open(dst, "pt", device="cpu")
    wk = set(g.keys())
    assert wk == set(out.keys()), "written key set differs"
    tensors = {k: [DT.get(v.dtype, str(v.dtype)), list(v.shape)] for k, v in out.items()}
    n_exp_lin = sum(1 for k in out if k.endswith(".weight_packed"))
    man = {
        "src": os.path.basename(src), "dst": os.path.basename(dst),
        "src_bytes": os.path.getsize(src), "dst_bytes": os.path.getsize(dst),
        "n_src_tensors": len(keys), "n_dst_tensors": len(out), "n_copied": n_copied,
        "n_expert_linears": n_exp_lin, "nonfinite_in_fp8": nonfinite,
        "layer_nmse": {f"{L}.{p}": a[0] / a[1] for (L, p), a in sorted(agg.items())},
        "layer_counts": {f"{L}.{p}": a[2] for (L, p), a in sorted(agg.items())},
        "stats": stats, "factors": FACTORS,
        "t_convert_s": round(t_conv, 1), "t_save_s": round(t_save, 1),
        "tensors": tensors,
    }
    with open(man_path, "w") as fh:
        json.dump(man, fh)
    print(json.dumps({k: v for k, v in man.items() if k not in ("tensors", "stats")}))


if __name__ == "__main__":
    main()
