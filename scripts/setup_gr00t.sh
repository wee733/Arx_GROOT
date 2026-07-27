#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_command git
require_command git-lfs
require_command uv
require_command ffmpeg
require_command sha256sum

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
    --include="$GR00T_LFS_INCLUDE" \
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
flash_configured=0
sync_args=(--project "$GR00T_DIR" sync --python 3.12 --frozen)
if [[ -n "$GR00T_FLASH_ATTN_WHEEL" || -n "$GR00T_FLASH_ATTN_WHEEL_URL" ]]; then
    flash_configured=1
    sync_args+=(--no-install-package flash-attn)
fi

if [[ -n "$GR00T_WHEELHOUSE" ]]; then
    require_command python3
    wheelhouse_tool="$WORKSPACE_ROOT/scripts/fetch_locked_wheelhouse.py"
    lock_path="$GR00T_DIR/uv.lock"
    echo "Verifying the locked local wheelhouse at $GR00T_WHEELHOUSE ..."
    python3 "$wheelhouse_tool" "$lock_path" "$GR00T_WHEELHOUSE" --verify-only
    mapfile -t wheelhouse_packages < <(
        python3 "$wheelhouse_tool" "$lock_path" "$GR00T_WHEELHOUSE" --print-packages
    )
    mapfile -t wheelhouse_paths < <(
        python3 "$wheelhouse_tool" "$lock_path" "$GR00T_WHEELHOUSE" --print-paths
    )
    for package in "${wheelhouse_packages[@]}"; do
        sync_args+=(--no-install-package "$package")
    done
    echo "Syncing cache-resident locked packages with network access disabled ..."
    uv "${sync_args[@]}" --offline
    echo "Installing the separately verified locked wheelhouse packages ..."
    uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --offline --no-deps \
        "${wheelhouse_paths[@]}"
else
    uv "${sync_args[@]}"
fi

if (( flash_configured )); then
    flash_wheel="$GR00T_FLASH_ATTN_WHEEL"
    if [[ -z "$flash_wheel" ]]; then
        require_command curl
        wheel_dir="$UV_CACHE_DIR/manual-wheels"
        mkdir -p "$wheel_dir"
        wheel_name="flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
        flash_wheel="$wheel_dir/$wheel_name"
        if [[ ! -f "$flash_wheel" ]]; then
            echo "Downloading flash-attn through the configured transport URL ..."
            partial="$flash_wheel.partial"
            rm -f -- "$partial"
            curl --fail --location --retry 3 --retry-delay 2 \
                --output "$partial" "$GR00T_FLASH_ATTN_WHEEL_URL"
            mv -f -- "$partial" "$flash_wheel"
        fi
    fi
    flash_wheel="$(realpath "$flash_wheel")"
    [[ -f "$flash_wheel" ]] || die "Configured flash-attn wheel does not exist: $flash_wheel"
    actual_sha256="$(sha256sum "$flash_wheel" | awk '{print $1}')"
    [[ "$actual_sha256" == "$GR00T_FLASH_ATTN_SHA256" ]] || die \
        "flash-attn SHA-256 mismatch: got $actual_sha256, expected $GR00T_FLASH_ATTN_SHA256"
    echo "flash-attn SHA-256 verified: $actual_sha256"
    uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --offline --no-deps \
        "$flash_wheel"
fi

bash "$WORKSPACE_ROOT/scripts/verify_runtime.sh"

echo "Setup complete. Next: make replay-smoke, then make open-loop"
