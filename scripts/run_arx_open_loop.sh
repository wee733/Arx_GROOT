#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ensure_repo
ensure_venv
ensure_inference_ready

dataset="${DATASET:-}"
checkpoint="${CHECKPOINT:-}"
[[ -n "$dataset" ]] || die "Set DATASET=/absolute/path/to/arx_lerobot_dataset"
[[ -n "$checkpoint" ]] || die "Set CHECKPOINT=/absolute/path/to/checkpoint-N"
dataset="$(realpath "$dataset")"
checkpoint="$(realpath "$checkpoint")"
[[ -d "$dataset/meta" ]] || die "Invalid dataset: $dataset"
[[ -f "$checkpoint/processor_config.json" ]] || die \
    "Checkpoint processor_config.json not found: $checkpoint"

output_dir="${OUTPUT_DIR:-$GR00T_OUTPUT_DIR/arx-open-loop/$(basename "$checkpoint")}" 
mkdir -p "$output_dir"

read -r -a traj_ids <<< "${TRAJ_IDS:-0}"
(( ${#traj_ids[@]} >= 1 )) || die "TRAJ_IDS must contain at least one trajectory ID"

cd "$GR00T_DIR"
for traj_id in "${traj_ids[@]}"; do
    [[ "$traj_id" =~ ^[0-9]+$ ]] || die "TRAJ_IDS contains a non-integer value: $traj_id"
    run_uv python gr00t/eval/open_loop_eval.py \
        --dataset-path "$dataset" \
        --embodiment-tag NEW_EMBODIMENT \
        --model-path "$checkpoint" \
        --traj-ids "$traj_id" \
        --execution-horizon 16 \
        --steps "${EVAL_STEPS:-400}" \
        --modality-keys single_arm gripper \
        --save-plot-path "$output_dir/traj_${traj_id}.jpeg" \
        "$@"
done
