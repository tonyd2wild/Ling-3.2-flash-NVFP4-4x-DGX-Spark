#!/usr/bin/env bash
# run_trunc_test.sh MODEL_SUBDIR OUT_NAME UTIL [eager] [mtp]   (extra docker env via DOCKER_ENV="-e K=V ...")
# Loads $LING_WORK/trunc/<MODEL_SUBDIR> (built by make_truncated.py) in the GB10 vLLM nightly with the
# patched fp8.py (../../patches/patched/fp8.py, from patches/prepare.sh) mounted.
set -euo pipefail
MODEL="$1"; OUTN="$2"; UTIL="$3"; shift 3
HERE="$(cd "$(dirname "$0")" && pwd)"
LING_WORK="${LING_WORK:-$HOME/ling32flash}"
FP8_PY="${FP8_PY:-$(cd "$HERE/../.." && pwd)/patches/patched/fp8.py}"
IMAGE="${IMAGE:-vllm/vllm-openai:nightly-eff4de9be3c901c6ad12cb651de64e4b10ced219}"
SITE=/usr/local/lib/python3.14/dist-packages/vllm
mkdir -p "$LING_WORK/results"
docker rm -f ling32flash-test >/dev/null 2>&1 || true
# GB10: page cache from reading the shards is not "free" to CUDA, so the KV sizing after warmup sees too
# little memory. Drop clean page cache every 15 s while the test runs (mapped pages are never dropped).
( while true; do sleep 15; sync; echo 1 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1; done ) &
FLUSHER=$!
trap 'kill $FLUSHER 2>/dev/null || true' EXIT
# shellcheck disable=SC2086
docker run --rm --gpus all --ipc=host --name ling32flash-test \
  -v "$LING_WORK:/w" -v "$HERE:/w/scripts:ro" \
  -v "$FP8_PY:$SITE/model_executor/layers/quantization/fp8.py:ro" \
  ${DOCKER_ENV:-} \
  --entrypoint python3 "$IMAGE" -I /w/scripts/test_trunc.py "/w/trunc/$MODEL" "/w/results/$OUTN.json" "$UTIL" "$@" \
  > "$LING_WORK/results/$OUTN.log" 2>&1 || rc=$?
rc=${rc:-0}
sudo -n chown -R "$(id -u):$(id -g)" "$LING_WORK/results" 2>/dev/null || true
exit $rc
