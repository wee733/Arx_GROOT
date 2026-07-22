#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_command git
require_command git-lfs
require_command uv
require_command ffmpeg

# Check every write target before cloning or materializing LFS objects.
repo_free="$(free_gib "$GR00T_DIR")"
venv_free="$(free_gib "$UV_PROJECT_ENVIRONMENT")"
uv_free="$(free_gib "$UV_CACHE_DIR")"
if [[ -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]]; then
    venv_required="$MIN_RUNTIME_FREE_GB"
    uv_required="$MIN_RUNTIME_FREE_GB"
else
    venv_required="$MIN_SETUP_FREE_GB"
    uv_required="$MIN_UV_CACHE_FREE_GB"
fi
(( repo_free >= 2 )) || die "Only ${repo_free} GiB free for the repository filesystem"
(( venv_free >= venv_required )) || die \
    "Only ${venv_free} GiB free at $UV_PROJECT_ENVIRONMENT; need at least ${venv_required} GiB"
(( uv_free >= uv_required )) || die \
    "Only ${uv_free} GiB free at $UV_CACHE_DIR; need at least ${uv_required} GiB"

if [[ ! -d "$GR00T_DIR/.git" ]]; then
    parent="$(dirname "$GR00T_DIR")"
    mkdir -p "$parent"
    echo "Cloning NVIDIA/Isaac-GR00T at $GR00T_REF ..."
    GIT_LFS_SKIP_SMUDGE=1 git clone \
        --recurse-submodules --shallow-submodules --depth 1 \
        --branch "$GR00T_REF" \
        https://github.com/NVIDIA/Isaac-GR00T.git "$GR00T_DIR"
fi

ensure_repo

head_commit="$(git -C "$GR00T_DIR" rev-parse HEAD)"
if [[ "$head_commit" != "$GR00T_COMMIT" ]]; then
    [[ -z "$(git -C "$GR00T_DIR" status --porcelain --untracked-files=no)" ]] || die \
        "Official repository has tracked/submodule changes; refusing to switch commits"
    echo "Pinning the verified N1.7 GA commit $GR00T_COMMIT ..."
    GIT_LFS_SKIP_SMUDGE=1 git -C "$GR00T_DIR" fetch --depth 1 origin "$GR00T_COMMIT"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$GR00T_DIR" checkout --detach "$GR00T_COMMIT"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$GR00T_DIR" submodule update --init --recursive --depth 1
    head_commit="$(git -C "$GR00T_DIR" rev-parse HEAD)"
fi
[[ "$head_commit" == "$GR00T_COMMIT" ]] || die \
    "Refusing to alter repo at $head_commit; expected pinned $GR00T_COMMIT"
[[ -z "$(git -C "$GR00T_DIR" status --porcelain --untracked-files=no)" ]] || die \
    "Official repository has tracked/submodule changes; preserve or commit them before setup"

echo "Fetching only official demo data and platform wheels from Git LFS ..."
git -C "$GR00T_DIR" lfs pull \
    --include='demo_data/**,scripts/deployment/dgpu/wheels/**,scripts/deployment/orin/wheels/**,scripts/deployment/spark/wheels/**,scripts/deployment/thor/wheels/**' \
    --exclude='media/**'

repo_free="$(free_gib "$GR00T_DIR")"
venv_free="$(free_gib "$UV_PROJECT_ENVIRONMENT")"
uv_free="$(free_gib "$UV_CACHE_DIR")"
(( repo_free >= 2 )) || die "Only ${repo_free} GiB free at $GR00T_DIR; keep at least 2 GiB working margin"
(( venv_free >= venv_required )) || die \
    "Only ${venv_free} GiB free at $UV_PROJECT_ENVIRONMENT; need at least ${venv_required} GiB before uv sync"
(( uv_free >= uv_required )) || die \
    "Only ${uv_free} GiB free at $UV_CACHE_DIR; need at least ${uv_required} GiB before uv sync"

echo "Creating the official locked Python 3.12 environment ..."
uv --project "$GR00T_DIR" sync --python 3.12 --frozen

echo "Verifying imports and CUDA ..."
run_uv python - <<'PY'
import torch
import gr00t
import flash_attn
import importlib.metadata
import torchcodec

assert torch.cuda.is_available(), "PyTorch cannot see CUDA"
major, minor = torch.cuda.get_device_capability(0)
print("GR00T import: OK")
print("PyTorch:", torch.__version__, "CUDA runtime:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0), "capability:", f"{major}.{minor}")
print("flash-attn:", importlib.metadata.version("flash-attn"))
print("torchcodec:", importlib.metadata.version("torchcodec"))
PY

echo "Decoding one official AV1 DROID frame through torchcodec ..."
run_uv python - <<'PY'
import os
from pathlib import Path

import numpy as np

from gr00t.utils.video_utils import get_frames_by_indices

videos = Path(os.environ["GR00T_DIR"]) / "demo_data" / "droid_sample" / "videos"
sample = next(videos.rglob("*.mp4"))
frames = get_frames_by_indices(str(sample), [0])
assert frames.ndim == 4 and frames.shape[0] == 1 and frames.shape[-1] == 3
assert frames.dtype == np.uint8
print("torchcodec AV1 decode: OK", sample, frames.shape, frames.dtype)
PY

echo "Setup complete. Next: make replay-smoke, then make open-loop"
