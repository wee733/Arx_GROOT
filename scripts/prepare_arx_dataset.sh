#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ensure_repo
ensure_venv
require_command ffprobe

dataset="${DATASET:-}"
[[ -n "$dataset" ]] || die "Set DATASET=/absolute/path/to/arx_lerobot_dataset"
dataset="$(realpath "$dataset")"
[[ -d "$dataset/meta" ]] || die "Dataset meta directory not found: $dataset/meta"

echo "1/4 Metadata and full parquet/video validation ..."
run_uv python "$WORKSPACE_ROOT/scripts/validate_arx_dataset_runtime.py" "$dataset" "$@"

echo "2/4 Fresh statistics (content-aware cache invalidation) ..."
DATASET="$dataset" bash "$WORKSPACE_ROOT/scripts/compute_arx_stats.sh"

echo "3/4 Statistics and metadata fingerprint validation ..."
python3 "$WORKSPACE_ROOT/scripts/validate_arx_dataset.py" "$dataset"

echo "4/4 Pinned official GR00T loader smoke test ..."
run_uv python "$WORKSPACE_ROOT/scripts/smoke_arx_loader.py" \
    "$dataset" \
    --config "$WORKSPACE_ROOT/configs/arx_r5/arx_r5_config.py"

echo "ARX dataset preparation complete: $dataset"
