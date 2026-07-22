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
export GR00T_OUTPUT_DIR="${GR00T_OUTPUT_DIR:-$WORKSPACE_ROOT/outputs}"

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
    uv --project "$GR00T_DIR" run --frozen "$@"
}

model_cache_ready() {
    local base_root="$HF_HOME/hub/models--nvidia--GR00T-N1.7-3B/snapshots"
    local cosmos_root="$HF_HOME/hub/models--nvidia--Cosmos-Reason2-2B/snapshots"
    local base_shard_1 base_shard_2 cosmos_weight
    base_shard_1="$(find -L "$base_root" -type f -name 'model-00001-of-00002.safetensors' -size +100M -print -quit 2>/dev/null || true)"
    base_shard_2="$(find -L "$base_root" -type f -name 'model-00002-of-00002.safetensors' -size +100M -print -quit 2>/dev/null || true)"
    cosmos_weight="$(find -L "$cosmos_root" -type f -name 'model.safetensors' -size +100M -print -quit 2>/dev/null || true)"
    [[ -n "$base_shard_1" && -n "$base_shard_2" && -n "$cosmos_weight" ]]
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
    hf auth whoami >/dev/null 2>&1 || die \
        "Run 'make hf-login' after accepting access to $GR00T_COSMOS_MODEL_ID"
    hf download "$GR00T_COSMOS_MODEL_ID" --include '*.safetensors' --dry-run --format quiet \
        >/dev/null 2>&1 || die "Hugging Face account lacks access to $GR00T_COSMOS_MODEL_ID"
}
