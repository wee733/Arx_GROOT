#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ensure_repo
ensure_venv

dataset="$GR00T_DIR/demo_data/droid_sample"
tag="OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT"
log_dir="$GR00T_OUTPUT_DIR/replay-smoke"
mkdir -p "$log_dir"
cd "$GR00T_DIR"

server_pid=""
cleanup() {
    if [[ -n "$server_pid" ]] && kill -0 "$server_pid" 2>/dev/null; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

echo "Starting weight-free ReplayPolicy server on $GR00T_HOST:$GR00T_PORT ..."
PYTHONUNBUFFERED=1 run_uv python gr00t/eval/run_gr00t_server.py \
    --dataset-path "$dataset" \
    --embodiment-tag "$tag" \
    --execution-horizon 8 \
    --host "$GR00T_HOST" \
    --port "$GR00T_PORT" \
    >"$log_dir/server.log" 2>&1 &
server_pid=$!

server_ready=0
for _ in $(seq 1 30); do
    if grep -q 'Server is ready and listening' "$log_dir/server.log" 2>/dev/null; then
        server_ready=1
        break
    fi
    kill -0 "$server_pid" 2>/dev/null || break
    sleep 1
done
if (( server_ready == 0 )); then
    sed -n '1,200p' "$log_dir/server.log" >&2
    die "ReplayPolicy server did not become ready"
fi

echo "Running the official open-loop client against ReplayPolicy ..."
run_uv python gr00t/eval/open_loop_eval.py \
    --dataset-path "$dataset" \
    --embodiment-tag "$tag" \
    --host "$GR00T_HOST" \
    --port "$GR00T_PORT" \
    --traj-ids 1 \
    --execution-horizon 8 \
    --steps 16 \
    --save-plot-path "$log_dir/replay.png"

echo "Replay server/client smoke test passed. Logs: $log_dir"
