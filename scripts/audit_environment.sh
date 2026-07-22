#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

echo "== Host =="
sed -n 's/^PRETTY_NAME=//p' /etc/os-release | tr -d '"'
uname -r
free -h | sed -n '1,3p'
printf '%-10s %-50s %s\n' "purpose" "configured path" "free GiB"
for entry in \
    "workspace:$WORKSPACE_ROOT" \
    "HF_HOME:$HF_HOME" \
    "uv-cache:$UV_CACHE_DIR" \
    "uv-venv:$UV_PROJECT_ENVIRONMENT"; do
    label="${entry%%:*}"
    path="${entry#*:}"
    printf '%-10s %-50s %s\n' "$label" "$path" "$(free_gib "$path")"
done

echo "== GPU =="
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,compute_cap --format=csv,noheader 2>/dev/null || true
nvcc --version 2>/dev/null | tail -n4 || true

echo "== Tools =="
git --version 2>/dev/null || true
git lfs version 2>/dev/null || true
uv --version 2>/dev/null || true
python3 --version 2>/dev/null || true
ffmpeg -version 2>/dev/null | head -n1 || true
docker --version 2>/dev/null || true

echo "== GR00T =="
if [[ -d "$GR00T_DIR/.git" ]]; then
    git -C "$GR00T_DIR" describe --tags --exact-match 2>/dev/null || true
    git -C "$GR00T_DIR" rev-parse HEAD
    du -sh "$GR00T_DIR"
    [[ -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]] && "$UV_PROJECT_ENVIRONMENT/bin/python" --version || echo "uv environment: not installed at $UV_PROJECT_ENVIRONMENT"
else
    echo "repository: not cloned"
fi

echo "== Hugging Face =="
if hf auth whoami >/dev/null 2>&1; then
    echo "authentication: present"
else
    echo "authentication: absent"
fi
