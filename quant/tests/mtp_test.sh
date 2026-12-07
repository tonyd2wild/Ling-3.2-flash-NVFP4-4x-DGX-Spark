#!/usr/bin/env bash
# mtp_test.sh - after shards 53/54 are converted: load the real NVFP4 MTP layer (72) as layer 8 of the
# 8-layer cut and run it as the MTP draft (3 tokens). Checks that the MTP experts load and spec decode runs.
# (Acceptance on a cut model means nothing: the draft expects layer-71 hidden states.)
# Runs in $LING_WORK (default ~/ling32flash, same folder as run_pipeline.py) with KEEP_TEST_SHARDS=1.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LING_WORK="${LING_WORK:-$HOME/ling32flash}"
cd "$LING_WORK"
IMAGE=vllm/vllm-openai:nightly-eff4de9be3c901c6ad12cb651de64e4b10ced219
RUN="docker run --rm --user $(id -u):$(id -g) -e HOME=/w/work/home -v $LING_WORK:/w -v $HERE:/w/scripts:ro -w /w --entrypoint python3 $IMAGE -I"
until [ -f work/man/model-00053-of-00054.json ] && [ -f work/man/model-00054-of-00054.json ]; do sleep 20; done
for i in 02 53 54; do test -f "work/out/model-000$i-of-00054.safetensors" || { echo "out shard $i missing"; exit 1; }; done
rm -rf trunc/nvfp4_L8_mtp trunc/mtp72_as8.safetensors
$RUN /w/scripts/extract_mtp.py /w/trunc/mtp72_as8.safetensors 8 \
  /w/work/out/model-00002-of-00054.safetensors /w/work/out/model-00053-of-00054.safetensors /w/work/out/model-00054-of-00054.safetensors
$RUN /w/scripts/make_truncated.py nvfp4 /w/work/out /w/meta /w/trunc/nvfp4_L8_mtp 8 --clamp 6,7 \
  --mtp /w/trunc/mtp72_as8.safetensors --filter 1
export DOCKER_ENV="${DOCKER_ENV:-$(cat "$HERE/docker_env.txt")}"
bash "$HERE/run_trunc_test.sh" nvfp4_L8_mtp nvfp4_L8_mtp_eager 0.42 eager mtp || echo "TEST rc=$?"
grep -A12 "Backends selected" results/nvfp4_L8_mtp_eager.log | grep -E "moe|mtp|MTP" | cut -c60-220 || true
grep -E "SpecDecoding|acceptance|Error|error:" results/nvfp4_L8_mtp_eager.log | tail -5 | cut -c1-250 || true
grep -E "^\{" results/nvfp4_L8_mtp_eager.log | cut -c1-200 || true
echo MTP_TEST_DONE
