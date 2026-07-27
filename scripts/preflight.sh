#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

failures=0
warnings=0

pass() { printf '[PASS] %s\n' "$*"; }
warn() { printf '[WARN] %s\n' "$*"; warnings=$((warnings + 1)); }
fail() { printf '[FAIL] %s\n' "$*"; failures=$((failures + 1)); }

check_command() {
    if command -v "$1" >/dev/null 2>&1; then
        pass "$1: $(command -v "$1")"
    else
        fail "missing command: $1"
    fi
}

echo "GR00T N1.7 preflight"
echo "  repository: $GR00T_DIR"
echo "  HF cache:   $HF_HOME"
echo "  uv cache:   $UV_CACHE_DIR"
echo "  uv venv:    $UV_PROJECT_ENVIRONMENT"
echo

for cmd in git git-lfs uv ffmpeg ffprobe nvidia-smi hf; do
    check_command "$cmd"
done

if command -v nvidia-smi >/dev/null 2>&1; then
    gpu_line="$(nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader 2>/dev/null | head -n1 || true)"
    vram_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || true)"
    if [[ -n "$gpu_line" ]]; then
        pass "GPU: $gpu_line"
    else
        fail "nvidia-smi cannot query the GPU"
    fi
    if [[ "$vram_mib" =~ ^[0-9]+$ ]] && (( vram_mib >= 16384 )); then
        pass "VRAM ${vram_mib} MiB meets the official 16 GiB inference minimum"
    else
        fail "GR00T N1.7 inference needs at least 16 GiB VRAM"
    fi
fi

if command -v ffmpeg >/dev/null 2>&1; then
    ffmpeg_major="$(ffmpeg -version 2>/dev/null | sed -n '1s/.*version \([0-9][0-9]*\).*/\1/p')"
    if [[ "$ffmpeg_major" =~ ^[4-7]$ ]]; then
        pass "FFmpeg major version $ffmpeg_major is supported by torchcodec"
    else
        fail "FFmpeg 4-7 is required; detected major version '${ffmpeg_major:-unknown}'"
    fi
fi

if [[ -d "$GR00T_DIR/.git" ]]; then
    head_commit="$(git -C "$GR00T_DIR" rev-parse HEAD 2>/dev/null || true)"
    if [[ "$head_commit" == "$GR00T_COMMIT" ]]; then
        pass "official N1.7 GA commit: $head_commit"
    else
        fail "repository commit is $head_commit, expected pinned $GR00T_COMMIT"
    fi
    if [[ -z "$(git -C "$GR00T_DIR" status --porcelain --untracked-files=no)" ]]; then
        pass "official repository has no tracked or submodule modifications"
    else
        warn "official repository has tracked/submodule changes; setup will not overwrite them"
    fi
else
    warn "official repository has not been cloned yet"
fi

repo_free="$(free_gib "$GR00T_DIR")"
hf_free="$(free_gib "$HF_HOME")"
uv_free="$(free_gib "$UV_CACHE_DIR")"
venv_free="$(free_gib "$UV_PROJECT_ENVIRONMENT")"
echo "  free space: repo=${repo_free} GiB, venv=${venv_free} GiB, HF=${hf_free} GiB, uv=${uv_free} GiB"
if (( repo_free >= 2 )); then
    pass "repository filesystem has at least 2 GiB working margin"
else
    fail "repository filesystem has ${repo_free} GiB free; keep at least 2 GiB working margin"
fi
if [[ -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]]; then
    venv_required="$MIN_RUNTIME_FREE_GB"
    uv_required="$MIN_RUNTIME_FREE_GB"
    if "$UV_PROJECT_ENVIRONMENT/bin/python" - <<'PY' >/dev/null 2>&1
import importlib

required = ("torch", "gr00t", "flash_attn", "torchcodec", "transformers")
for name in required:
    importlib.import_module(name)
PY
    then
        pass "GR00T venv contains the required runtime modules"
    else
        fail "GR00T venv exists but is incomplete; run 'make setup'"
    fi
else
    venv_required="$MIN_SETUP_FREE_GB"
    uv_required="$MIN_UV_CACHE_FREE_GB"
fi
if (( venv_free >= venv_required )); then
    pass "venv filesystem has at least ${venv_required} GiB free"
else
    fail "venv filesystem has ${venv_free} GiB free; need at least ${venv_required} GiB"
fi
if (( uv_free >= uv_required )); then
    pass "uv cache filesystem has at least ${uv_required} GiB free"
else
    fail "uv cache filesystem has ${uv_free} GiB free; need at least ${uv_required} GiB"
fi
if model_cache_ready; then
    hf_required="$MIN_RUNTIME_FREE_GB"
    pass "base and Cosmos model weights are already cached"
else
    hf_required="$MIN_INFERENCE_FREE_GB"
fi
if (( hf_free >= hf_required )); then
    pass "HF filesystem has at least ${hf_required} GiB free"
else
    fail "HF filesystem has ${hf_free} GiB free; need at least ${hf_required} GiB"
fi

if model_cache_ready; then
    pass "base and gated Cosmos weights are available for offline use"
elif command -v hf >/dev/null 2>&1 && timeout 30 hf auth whoami >/dev/null 2>&1; then
    pass "Hugging Face authentication is present"
    if timeout 60 hf download "$GR00T_COSMOS_MODEL_ID" --include '*.safetensors' --dry-run --format quiet >/dev/null 2>&1; then
        pass "access granted for gated backbone $GR00T_COSMOS_MODEL_ID"
    else
        fail "authenticated, but access to $GR00T_COSMOS_MODEL_ID is not granted"
    fi
elif hf_credential_present; then
    fail "a local Hugging Face credential exists, but authentication cannot be verified and the model cache is incomplete; huggingface.co may be unreachable, so copy the complete base and Cosmos cache from the 5090 machine"
else
    fail "Hugging Face is not authenticated; accept the Cosmos model terms and run 'hf auth login'"
fi

if command -v docker >/dev/null 2>&1; then
    if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q 'nvidia'; then
        pass "Docker NVIDIA runtime is configured"
    else
        warn "Docker has no NVIDIA runtime; bare-metal GR00T works, but GPU containers will not"
    fi
else
    warn "Docker is not installed (optional for the bare-metal uv path)"
fi

echo
echo "Summary: ${failures} failure(s), ${warnings} warning(s)"
(( failures == 0 ))
