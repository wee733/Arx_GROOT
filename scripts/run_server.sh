#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ensure_repo
ensure_venv
ensure_inference_ready

model_path="${MODEL_PATH:-$GR00T_MODEL_ID}"
embodiment_tag="${EMBODIMENT_TAG:-OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT}"
device="${GR00T_DEVICE:-cuda:0}"

echo "Starting GR00T policy server"
echo "  model: $model_path"
echo "  embodiment: $embodiment_tag"
echo "  endpoint: $GR00T_HOST:$GR00T_PORT"

cd "$GR00T_DIR"
run_uv python gr00t/eval/run_gr00t_server.py \
    --model-path "$model_path" \
    --embodiment-tag "$embodiment_tag" \
    --device "$device" \
    --host "$GR00T_HOST" \
    --port "$GR00T_PORT" \
    "$@"
