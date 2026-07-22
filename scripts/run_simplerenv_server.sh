#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ensure_repo
ensure_venv
ensure_inference_ready

cd "$GR00T_DIR"
run_uv python gr00t/eval/run_gr00t_server.py \
    --model-path "${MODEL_PATH:-nvidia/GR00T-N1.7-SimplerEnv-Fractal}" \
    --embodiment-tag SIMPLER_ENV_GOOGLE \
    --host "$GR00T_HOST" \
    --port "$GR00T_PORT" \
    --use-sim-policy-wrapper \
    "$@"
