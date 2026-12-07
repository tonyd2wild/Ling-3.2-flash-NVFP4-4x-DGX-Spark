"""Aggregate the per-shard conversion manifests into whole-model error stats (stdlib only).

usage: python3 agg_stats.py MAN_DIR OUT_JSON
"""
import glob
import json
import math
import os
import sys

man_dir, out = sys.argv[1], sys.argv[2]
acc = {}  # (layer, proj) -> [sum_nmse, count]
nonfinite = 0
n_shards = 0
t_conv = 0.0
for p in sorted(glob.glob(os.path.join(man_dir, "*.json"))):
    m = json.load(open(p))
    n_shards += 1
    nonfinite += m.get("nonfinite_in_fp8", 0)
    t_conv += m.get("t_convert_s", 0.0)
    for key, v in m["layer_nmse"].items():
        c = m["layer_counts"][key]
        a = acc.setdefault(key, [0.0, 0])
        a[0] += v * c
        a[1] += c
per_layer = {}
tot_s = tot_c = 0
by_proj = {}
for key, (s, c) in acc.items():
    L, proj = key.split(".")
    per_layer.setdefault(int(L), {})[proj] = round(s / c, 6)
    tot_s += s
    tot_c += c
    bp = by_proj.setdefault(proj, [0.0, 0])
    bp[0] += s
    bp[1] += c
layer_means = {L: sum(v.values()) / len(v) for L, v in per_layer.items()}
mean = tot_s / tot_c
res = {
    "shards": n_shards, "expert_matrices": tot_c, "layers": len(per_layer),
    "nmse_mean": round(mean, 6), "snr_db_mean": round(-10 * math.log10(mean), 2),
    "nmse_by_proj": {k: round(v[0] / v[1], 6) for k, v in by_proj.items()},
    "worst_layer": max(layer_means, key=layer_means.get), "worst_layer_nmse": round(max(layer_means.values()), 6),
    "best_layer": min(layer_means, key=layer_means.get), "best_layer_nmse": round(min(layer_means.values()), 6),
    "nonfinite_values_in_fp8_source": nonfinite, "convert_seconds_total": round(t_conv),
    "per_layer": dict(sorted(per_layer.items())),
}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "per_layer"}, indent=1))
