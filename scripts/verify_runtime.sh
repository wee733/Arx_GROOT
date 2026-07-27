#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[[ -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]] || die \
    "GR00T Python environment is absent at $UV_PROJECT_ENVIRONMENT"

echo "Verifying GR00T imports and CUDA runtime ..."
run_uv python - <<'PY'
import importlib.metadata

import flash_attn
import gr00t
import torch
import torchcodec

print("GR00T import: OK")
print("PyTorch:", torch.__version__, "CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    visible = torch.cuda.device_count()
    print("Visible CUDA devices:", visible)
    for index in range(visible):
        major, minor = torch.cuda.get_device_capability(index)
        print("GPU", index, torch.cuda.get_device_name(index), "capability", f"{major}.{minor}")
print("flash-attn:", importlib.metadata.version("flash-attn"))
print("torchcodec:", importlib.metadata.version("torchcodec"))
PY

echo "Decoding official AV1 DROID frames through the pinned GR00T loader ..."
run_uv python - <<'PY'
import os
from pathlib import Path

import numpy as np

from gr00t.utils.video_utils import get_frames_by_indices

videos = Path(os.environ["GR00T_DIR"]) / "demo_data" / "droid_sample" / "videos"
sample = next(videos.rglob("*.mp4"))
frames = get_frames_by_indices(str(sample), [0, 1])
assert frames.ndim == 4 and frames.shape[0] == 2 and frames.shape[-1] == 3
assert frames.dtype == np.uint8
print("torchcodec/FFmpeg AV1 decode: OK", sample, frames.shape, frames.dtype)
PY

echo "GR00T runtime verification complete"
