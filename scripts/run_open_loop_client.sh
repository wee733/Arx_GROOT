#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ensure_repo
ensure_venv

output="$GR00T_OUTPUT_DIR/droid-client"
mkdir -p "$output"

cd "$GR00T_DIR"
read -r -a traj_ids <<< "${TRAJ_IDS:-1 2}"
run_uv python gr00t/eval/open_loop_eval.py \
    --dataset-path demo_data/droid_sample \
    --embodiment-tag OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT \
    --host "$GR00T_HOST" \
    --port "$GR00T_PORT" \
    --traj-ids "${traj_ids[@]}" \
    --execution-horizon 8 \
    "$@"
for traj_id in "${traj_ids[@]}"; do
    source_plot="/tmp/open_loop_eval/traj_${traj_id}.jpeg"
    [[ -f "$source_plot" ]] && cp "$source_plot" "$output/traj_${traj_id}.jpeg"
done
