#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ensure_repo
ensure_venv

ensure_inference_ready

output="$GR00T_OUTPUT_DIR/droid-base"
mkdir -p "$output"

cd "$GR00T_DIR"
read -r -a traj_ids <<< "${TRAJ_IDS:-1 2}"
run_uv python scripts/deployment/standalone_inference_script.py \
    --model-path "$GR00T_MODEL_ID" \
    --dataset-path demo_data/droid_sample \
    --embodiment-tag OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT \
    --traj-ids "${traj_ids[@]}" \
    --inference-mode pytorch \
    --execution-horizon 8 \
    "$@"
for traj_id in "${traj_ids[@]}"; do
    source_plot="/tmp/stand_alone_inference/traj_${traj_id}.jpeg"
    [[ -f "$source_plot" ]] && cp "$source_plot" "$output/traj_${traj_id}.jpeg"
done
