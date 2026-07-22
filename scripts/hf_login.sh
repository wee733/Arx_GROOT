#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_command hf
mkdir -p "$HF_HOME"
echo "Hugging Face credentials will be stored under HF_HOME=$HF_HOME"
echo "First accept access at: https://huggingface.co/nvidia/Cosmos-Reason2-2B"
hf auth login

if hf download "$GR00T_COSMOS_MODEL_ID" --include '*.safetensors' --dry-run --format quiet >/dev/null 2>&1; then
    echo "Access to $GR00T_COSMOS_MODEL_ID verified."
else
    die "Login succeeded, but gated access to $GR00T_COSMOS_MODEL_ID is not active"
fi
