#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ISAACLAB_DIR="${ISAACLAB_DIR:-$HOME/IsaacLab}"
ISAACLAB_CONDA_ENV="${ISAACLAB_CONDA_ENV:-isaaclab}"
dataset="$WORKSPACE_ROOT/datasets/isaaclab_mimic/franka_stack_10_demos.hdf5"
url="https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/IsaacLab/Mimic/franka_stack_datasets/dataset.hdf5"
expected_sha="e0954647328801b091b81604915acd4eff2093b2b26ff0b05753c8f85fbb61b3"
log_dir="$GR00T_OUTPUT_DIR/isaaclab-mimic"
log_file="$log_dir/replay_episode_0.log"

require_command curl
require_command sha256sum
[[ -x "$ISAACLAB_DIR/isaaclab.sh" ]] || die "Isaac Lab not found at $ISAACLAB_DIR"

mkdir -p "$(dirname "$dataset")" "$log_dir"
if [[ ! -f "$dataset" ]]; then
    curl --fail --location --retry 3 --output "$dataset" "$url"
fi
actual_sha="$(sha256sum "$dataset" | awk '{print $1}')"
[[ "$actual_sha" == "$expected_sha" ]] || die "Franka dataset checksum mismatch: $actual_sha"

# The upstream replay tool unconditionally creates Se3Keyboard, so its headless
# experience lacks omni.appwindow. Use the tutorial's normal GUI mode on DISPLAY.
[[ -n "${DISPLAY:-}" ]] || die "DISPLAY is unset; upstream replay_demos.py cannot run headless in this Isaac Lab build"

conda_sh="${CONDA_SH:-}"
if [[ -z "$conda_sh" ]] && command -v conda >/dev/null 2>&1; then
    conda_sh="$(conda info --base)/etc/profile.d/conda.sh"
fi
[[ -n "$conda_sh" && -f "$conda_sh" ]] || die \
    "Conda initialization script not found; set CONDA_SH or load conda first"
source "$conda_sh"
conda activate "$ISAACLAB_CONDA_ENV"

echo "Replaying official Franka Mimic episode 0 (GUI on DISPLAY=$DISPLAY) ..."
set +e
(
    cd "$ISAACLAB_DIR"
    unset CUDA_VISIBLE_DEVICES
    TERM=xterm PYTHONUNBUFFERED=1 ./isaaclab.sh -p scripts/tools/replay_demos.py \
        --task Isaac-Stack-Cube-Franka-IK-Rel-v0 \
        --device cpu \
        --dataset_file "$dataset" \
        --select_episodes 0
) 2>&1 | tee "$log_file"
status=${PIPESTATUS[0]}
set -e

if grep -q 'Traceback (most recent call last)' "$log_file"; then
    die "Isaac Lab replay raised an exception; see $log_file"
fi
(( status == 0 )) || die "Isaac Lab replay exited with status $status; see $log_file"
echo "Isaac Lab Mimic replay passed. Log: $log_file"
