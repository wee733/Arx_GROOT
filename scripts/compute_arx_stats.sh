#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ensure_repo
ensure_venv
dataset="${DATASET:-}"
[[ -n "$dataset" ]] || die "Set DATASET=/absolute/path/to/arx_lerobot_dataset"
dataset="$(realpath "$dataset")"
[[ -d "$dataset/meta" ]] || die "Dataset meta directory not found: $dataset/meta"

cd "$GR00T_DIR"
run_uv python gr00t/data/stats.py \
    --dataset-path "$dataset" \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path "$WORKSPACE_ROOT/configs/arx_r5/arx_r5_config.py"
