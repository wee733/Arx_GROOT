#!/usr/bin/env bash

set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -f "$WORKSPACE_ROOT/.env" ]]; then
    # .env is intentionally a shell-format, user-owned configuration file.
    # shellcheck disable=SC1091
    source "$WORKSPACE_ROOT/.env"
fi

export GR00T_DIR="${GR00T_DIR:-$WORKSPACE_ROOT/Isaac-GR00T}"
export GR00T_REF="${GR00T_REF:-main}"
export GR00T_COMMIT="${GR00T_COMMIT:-9c7e746b2cd37a810070a98ef41d290a07e806c2}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$GR00T_DIR/.venv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$UV_CACHE_DIR/python}"
export UV_TOOL_DIR="${UV_TOOL_DIR:-$UV_CACHE_DIR/tools}"
export UV_TOOL_BIN_DIR="${UV_TOOL_BIN_DIR:-$UV_TOOL_DIR/bin}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export GR00T_WHEELHOUSE="${GR00T_WHEELHOUSE:-}"
export GR00T_FFMPEG_ROOT="${GR00T_FFMPEG_ROOT:-}"
if [[ -n "$GR00T_FFMPEG_ROOT" && -d "$GR00T_FFMPEG_ROOT/lib" ]]; then
    export LD_LIBRARY_PATH="$GR00T_FFMPEG_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export GR00T_OUTPUT_DIR="${GR00T_OUTPUT_DIR:-$WORKSPACE_ROOT/outputs}"
export ARX_DATA_ROOT="${ARX_DATA_ROOT:-$WORKSPACE_ROOT/datasets}"
export ARX_CHECKPOINT_ROOT="${ARX_CHECKPOINT_ROOT:-$WORKSPACE_ROOT/checkpoints}"
export GR00T_LFS_INCLUDE="${GR00T_LFS_INCLUDE:-demo_data/**,scripts/deployment/dgpu/wheels/**,scripts/deployment/orin/wheels/**,scripts/deployment/spark/wheels/**,scripts/deployment/thor/wheels/**}"
export GR00T_FLASH_ATTN_WHEEL="${GR00T_FLASH_ATTN_WHEEL:-}"
export GR00T_FLASH_ATTN_WHEEL_URL="${GR00T_FLASH_ATTN_WHEEL_URL:-}"
export GR00T_FLASH_ATTN_SHA256="${GR00T_FLASH_ATTN_SHA256:-4e2f9e39313266b1544b68138b15b91ee6221eccf14f7902b7c6620351340810}"
export GR00T_OFFLINE="${GR00T_OFFLINE:-0}"
if [[ "$GR00T_OFFLINE" == "1" ]]; then
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
    export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"
    # transformers 4.57 still calls model_info() while patching tokenizer
    # regexes, even when every tokenizer file is local. GR00T ships a guarded
    # short-circuit for non-Mistral model IDs; enable it for real offline runs.
    export GROOT_PATCH_MISTRAL="${GROOT_PATCH_MISTRAL:-1}"
fi

export GR00T_MODEL_ID="${GR00T_MODEL_ID:-nvidia/GR00T-N1.7-3B}"
export GR00T_COSMOS_MODEL_ID="${GR00T_COSMOS_MODEL_ID:-nvidia/Cosmos-Reason2-2B}"
export GR00T_DROID_MODEL_ID="${GR00T_DROID_MODEL_ID:-nvidia/GR00T-N1.7-DROID}"
export GR00T_LIBERO_MODEL_ID="${GR00T_LIBERO_MODEL_ID:-nvidia/GR00T-N1.7-LIBERO}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export GR00T_HOST="${GR00T_HOST:-127.0.0.1}"
export GR00T_PORT="${GR00T_PORT:-5555}"
export MIN_SETUP_FREE_GB="${MIN_SETUP_FREE_GB:-20}"
export MIN_UV_CACHE_FREE_GB="${MIN_UV_CACHE_FREE_GB:-15}"
export MIN_INFERENCE_FREE_GB="${MIN_INFERENCE_FREE_GB:-15}"
export MIN_RUNTIME_FREE_GB="${MIN_RUNTIME_FREE_GB:-5}"

die() {
    echo "ERROR: $*" >&2
    exit 1
}

require_command() {
    command -v "$1" >/dev/null 2>&1 || die "Required command not found: $1"
}

ensure_repo() {
    [[ -d "$GR00T_DIR/.git" ]] || die "Official repository not found at $GR00T_DIR. Run: make setup"
}

ensure_venv() {
    [[ -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]] || die \
        "GR00T environment is missing at $UV_PROJECT_ENVIRONMENT. Run: make setup"
    "$UV_PROJECT_ENVIRONMENT/bin/python" - <<'PY' >/dev/null 2>&1 || die \
        "GR00T environment at $UV_PROJECT_ENVIRONMENT is incomplete. Run: make setup"
import importlib

required = ("torch", "gr00t", "flash_attn", "torchcodec", "transformers")
for name in required:
    importlib.import_module(name)
PY
}

free_gib() {
    local path="$1"
    local probe="$path"
    while [[ ! -e "$probe" ]]; do
        probe="$(dirname "$probe")"
    done
    df -Pk "$probe" | awk 'NR==2 {printf "%d", $4 / 1024 / 1024}'
}

run_uv() {
    local args=(--project "$GR00T_DIR" run --frozen)
    if [[ -n "$GR00T_WHEELHOUSE" || -n "$GR00T_FLASH_ATTN_WHEEL" || -n "$GR00T_FLASH_ATTN_WHEEL_URL" ]]; then
        # Locally installed locked wheels have file:// provenance, so an automatic
        # uv sync would try to replace them from the unreachable URLs in uv.lock.
        args+=(--no-sync)
    fi
    uv "${args[@]}" "$@"
}

model_cache_ready() {
    python3 "$WORKSPACE_ROOT/scripts/verify_model_cache.py" \
        "$HF_HOME" --fast >/dev/null 2>&1
}

hf_credential_present() {
    [[ -n "${HF_TOKEN:-}" || -s "$HF_HOME/token" || -s "$HF_HOME/stored_tokens" ]]
}

ensure_inference_ready() {
    require_command hf
    local hf_free required_free
    hf_free="$(free_gib "$HF_HOME")"
    if model_cache_ready; then
        required_free="$MIN_RUNTIME_FREE_GB"
    else
        required_free="$MIN_INFERENCE_FREE_GB"
    fi
    (( hf_free >= required_free )) || die \
        "Only ${hf_free} GiB free for HF_HOME=$HF_HOME; need at least ${required_free} GiB"
    if model_cache_ready; then
        return
    fi
    hf_credential_present || die \
        "Model cache is incomplete and no local Hugging Face credential is present. Run 'make hf-login' or copy the complete HF cache from the 5090 machine."
    timeout 30 hf auth whoami >/dev/null 2>&1 || die \
        "A local Hugging Face credential exists, but authentication cannot be verified while the model cache is incomplete. The official endpoint may be unreachable; copy the complete base and Cosmos cache from the 5090 machine."
    timeout 60 hf download "$GR00T_COSMOS_MODEL_ID" --include '*.safetensors' \
        --dry-run --format quiet >/dev/null 2>&1 || die \
        "The local Hugging Face credential was recognized, but access to $GR00T_COSMOS_MODEL_ID or its download endpoint failed. Copy the complete base and Cosmos cache from the 5090 machine."
}
