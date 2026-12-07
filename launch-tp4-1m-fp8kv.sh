#!/usr/bin/env bash
# launch-tp4-1m-fp8kv.sh <rank>: the setup we serve with day to day.
# 1M context (the official YaRN x4 override in hf_1m.json) + FP8 KV cache + MTP 3 draft tokens.
# Same rules as launch-tp4.sh (same NODE_IPS / MODEL_DIR config, workers 3, 2, 1 first, then the head 0).
# Any of the three values can still be overridden from the environment.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export KVDTYPE="${KVDTYPE:-fp8}"
export MAXLEN="${MAXLEN:-1048576}"
export HF_OVERRIDES="${HF_OVERRIDES:-$(cat "$HERE/hf_1m.json")}"
exec "$HERE/launch-tp4.sh" "$@"
