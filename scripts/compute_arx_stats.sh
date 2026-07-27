#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ensure_repo
ensure_venv
require_command sha256sum
dataset="${DATASET:-}"
[[ -n "$dataset" ]] || die "Set DATASET=/absolute/path/to/arx_lerobot_dataset"
dataset="$(realpath "$dataset")"
[[ -d "$dataset/meta" ]] || die "Dataset meta directory not found: $dataset/meta"

fingerprint_inputs() {
    (
        cd "$dataset"
        for path in meta/info.json meta/modality.json meta/episodes.jsonl; do
            [[ -f "$path" ]] || die "Missing stats input: $dataset/$path"
            sha256sum "$path"
        done
        find data -type f -name 'episode_*.parquet' -print0 \
            | sort -z \
            | xargs -0 -r sha256sum
    )
    sha256sum "$WORKSPACE_ROOT/configs/arx_r5/arx_r5_config.py"
}

inputs_digest="$(fingerprint_inputs | sha256sum | awk '{print $1}')"
fingerprint_file="$dataset/meta/arx_stats_inputs.sha256"
previous_digest="$(awk 'NR==1 {print $1}' "$fingerprint_file" 2>/dev/null || true)"
force_stats="${FORCE_STATS:-0}"
[[ "$force_stats" =~ ^[01]$ ]] || die "FORCE_STATS must be 0 or 1"

if [[ "$force_stats" == "1" || "$inputs_digest" != "$previous_digest" ]]; then
    echo "Dataset content/config changed; forcing fresh GR00T statistics ..."
    rm -f -- "$dataset/meta/stats.json" "$dataset/meta/relative_stats.json"
fi

cd "$GR00T_DIR"
run_uv python gr00t/data/stats.py \
    --dataset-path "$dataset" \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path "$WORKSPACE_ROOT/configs/arx_r5/arx_r5_config.py"

tmp_fingerprint="$(mktemp "$dataset/meta/.arx_stats_inputs.XXXXXX")"
printf '%s  arx-stats-inputs-v1\n' "$inputs_digest" > "$tmp_fingerprint"
mv -f -- "$tmp_fingerprint" "$fingerprint_file"
echo "ARX statistics input fingerprint: $inputs_digest"
