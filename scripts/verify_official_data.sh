#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_command ffprobe
ensure_repo

datasets=(
    droid_sample
    libero_demo
    simplerenv_bridge_sample
    simplerenv_fractal_sample
    cube_to_bowl_5
)

for dataset in "${datasets[@]}"; do
    root="$GR00T_DIR/demo_data/$dataset"
    [[ -s "$root/meta/info.json" ]] || die "Missing metadata: $root/meta/info.json"
    [[ -s "$root/meta/modality.json" ]] || die "Missing modality map: $root/meta/modality.json"
    mapfile -t parquets < <(find "$root/data" -type f -name '*.parquet' -print | sort)
    mapfile -t videos < <(find "$root/videos" -type f -name '*.mp4' -print | sort)
    ((${#parquets[@]} > 0)) || die "No materialized parquet in $root"
    ((${#videos[@]} > 0)) || die "No materialized video in $root"
    for parquet in "${parquets[@]}"; do
        [[ -s "$parquet" ]] || die "Empty parquet: $parquet"
        [[ "$(head -c 4 "$parquet")" == "PAR1" ]] || die "Invalid parquet header: $parquet"
        [[ "$(tail -c 4 "$parquet")" == "PAR1" ]] || die "Invalid parquet footer: $parquet"
    done
    codecs=()
    for video in "${videos[@]}"; do
        [[ -s "$video" ]] || die "Empty video: $video"
        codec="$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name \
            -of default=noprint_wrappers=1:nokey=1 "$video" | head -n1)"
        [[ -n "$codec" ]] || die "ffprobe could not read: $video"
        codecs+=("$codec")
    done
    printf '[PASS] %-30s parquet=%d videos=%d codec=%s\n' \
        "$dataset" "${#parquets[@]}" "${#videos[@]}" "$(printf '%s\n' "${codecs[@]}" | sort -u | paste -sd, -)"
done

echo "Verifying every demo_data Git LFS object against its tracked SHA-256 ..."
lfs_count=0
while read -r oid _ path; do
    [[ "$path" == demo_data/* ]] || continue
    file="$GR00T_DIR/$path"
    [[ -s "$file" ]] || die "Missing LFS object: $path"
    actual="$(sha256sum "$file" | awk '{print $1}')"
    [[ "$actual" == "$oid" ]] || die "LFS hash mismatch: $path"
    lfs_count=$((lfs_count + 1))
done < <(git -C "$GR00T_DIR" lfs ls-files --long)
(( lfs_count > 0 )) || die "No tracked demo_data LFS objects were found"

echo "Official demo datasets are materialized and readable (${lfs_count} LFS objects verified)."
