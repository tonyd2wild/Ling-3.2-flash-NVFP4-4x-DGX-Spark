#!/usr/bin/env bash
# integrity.sh - after all 54 shards are on the storage host and finalize.py has written $LING_WORK/work/final:
#  1) release FP8 headers -> expected NVFP4 dtype/shape list
#  2) every output shard on the storage host: header vs index vs expected, byte tiling, NaN/Inf in all
#     non-packed tensors (only those bytes cross the wire, ~1/6 of the data; the storage host just reads
#     files, page cache dropped)
#  3) header-only verify_index on the storage host
#  4) NMSE spot check from bytes read back off the storage host (layers 4, 37, 70, 72; experts 0, 129, 300, 511)
# env: STORE_HOST (user@host, required), SRC_DIR, DST_DIR, LING_WORK: same meaning as in run_pipeline.py.
#      $LING_WORK/meta must hold the release's model.safetensors.index.json.
# The storage host needs only python3 (stdlib); numpy/torch work runs here, inside the vLLM image.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LING_WORK="${LING_WORK:-$HOME/ling32flash}"
cd "$LING_WORK"
STORE="${STORE_HOST:?set STORE_HOST=user@host of the box that holds the shards}"
SSH="ssh -o ControlPath=$LING_WORK/ctl/store -o BatchMode=yes $STORE"
SRC="${SRC_DIR:-/var/tmp/models/Ling-3.2-flash-FP8}"
DST="${DST_DIR:-/var/tmp/models/Ling-3.2-flash-NVFP4}"
IMAGE=vllm/vllm-openai:nightly-eff4de9be3c901c6ad12cb651de64e4b10ced219
DRUN="docker run --rm -i --user $(id -u):$(id -g) -e HOME=/w/work/home -v $LING_WORK:/w -v $HERE:/w/scripts:ro -w /w --entrypoint python3 $IMAGE -I"
mkdir -p meta/fp8_headers results work/picks work/home
name(){ printf "model-%05d-of-00054.safetensors" "$1"; }

echo "== 1 headers $(date -u +%T)"
for i in $(seq 1 54); do f=$(name $i)
  [ -s meta/fp8_headers/$f.hdr ] || $SSH "python3 - $SRC/$f names:" < "$HERE/stream_ranges.py" > meta/fp8_headers/$f.hdr
done
$DRUN /w/scripts/build_expected.py /w/meta/fp8_headers /w/meta/expected_nvfp4.json

echo "== 2 shard scan $(date -u +%T)"
: > results/integrity.jsonl
for i in $(seq 1 54); do f=$(name $i)
  $SSH "python3 - $DST/$f float" < "$HERE/stream_ranges.py" \
    | $DRUN /w/scripts/check_stream.py "$f" /w/meta/expected_nvfp4.json /w/work/final/model.safetensors.index.json \
    >> results/integrity.jsonl || echo "{\"shard\": \"$f\", \"problems\": [\"scan failed\"]}" >> results/integrity.jsonl
done
python3 - <<'EOF'
import json
rows=[json.loads(l) for l in open("results/integrity.jsonl")]
bad=[r for r in rows if r.get("problems")]
print(json.dumps({"shards_scanned": len(rows), "tensors": sum(r.get("tensors",0) for r in rows),
  "float_tensors_scanned": sum(r.get("float_tensors_scanned",0) for r in rows),
  "GB_scanned": round(sum(r.get("bytes_scanned",0) for r in rows)/1e9,2),
  "file_GB": round(sum(r.get("file_bytes",0) for r in rows)/1e9,2),
  "shards_with_problems": [(r["shard"], r["problems"][:2]) for r in bad]}, indent=1))
EOF

echo "== 3 verify_index on the storage host (headers only) $(date -u +%T)"
$SSH "python3 - $DST" < "$HERE/verify_index.py" > results/verify_index_store.json; cat results/verify_index_store.json | head -12

echo "== 4 NMSE spot check $(date -u +%T)"
rm -f work/picks/*.bin
python3 - <<'EOF' > work/picks/plan.txt
import json
wm=json.load(open("meta/model.safetensors.index.json"))["weight_map"]
want={}
for L in (4,37,70,72):
    for e in (0,129,300,511):
        for p in ("gate_proj","up_proj","down_proj"):
            b=f"model.layers.{L}.mlp.experts.{e}.{p}"
            f=wm[b+".weight"]
            want.setdefault(f,{"fp8":[],"nv":[]})
            want[f]["fp8"]+= [b+".weight", b+".weight_scale_inv"]
            want[f]["nv"] += [b+".weight_packed", b+".weight_scale", b+".weight_global_scale"]
for f,v in sorted(want.items()):
    print(f, ",".join(v["fp8"]), ",".join(v["nv"]))
EOF
while read -r f fp8 nv; do
  $SSH "python3 - $SRC/$f names:$fp8" < "$HERE/stream_ranges.py" > "work/picks/fp8_$f.bin"
  $SSH "python3 - $DST/$f names:$nv" < "$HERE/stream_ranges.py" > "work/picks/nvfp4_$f.bin"
done < work/picks/plan.txt
docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/w/work/home -v $LING_WORK:/w -v $HERE:/w/scripts:ro -w /w --entrypoint python3 $IMAGE \
  -I /w/scripts/nmse_spot.py /w/work/picks > results/nmse_spot.json
python3 -c "import json; d=json.load(open('results/nmse_spot.json')); print(json.dumps(d['per_layer'], indent=1))"
echo "== done $(date -u +%T)"
