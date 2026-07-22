#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ensure_repo
client_python="$GR00T_DIR/gr00t/eval/sim/SimplerEnv/simpler_uv/.venv/bin/python"
[[ -x "$client_python" ]] || die "SimplerEnv is not installed. Run: make setup-simplerenv"

cd "$GR00T_DIR"
"$client_python" gr00t/eval/rollout_policy.py \
    --n-episodes "${SIMPLER_EPISODES:-1}" \
    --policy-client-host "$GR00T_HOST" \
    --policy-client-port "$GR00T_PORT" \
    --max-episode-steps "${SIMPLER_MAX_STEPS:-300}" \
    --env-name "${SIMPLER_ENV_NAME:-simpler_env_google/google_robot_pick_coke_can}" \
    --n-action-steps "${SIMPLER_ACTION_STEPS:-1}" \
    --n-envs "${SIMPLER_NUM_ENVS:-1}" \
    "$@"
