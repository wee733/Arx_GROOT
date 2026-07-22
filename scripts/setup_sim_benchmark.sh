#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ensure_repo
require_command uv

benchmark="${1:-}"
repo_free="$(free_gib "$GR00T_DIR")"
uv_free="$(free_gib "$UV_CACHE_DIR")"
(( repo_free >= 15 )) || die \
    "Only ${repo_free} GiB free; the separate simulation environment needs more room"
(( uv_free >= MIN_UV_CACHE_FREE_GB )) || die \
    "Only ${uv_free} GiB free at UV_CACHE_DIR=$UV_CACHE_DIR; need at least ${MIN_UV_CACHE_FREE_GB} GiB"

case "$benchmark" in
    libero)
        echo "The official script recreates gr00t/eval/sim/LIBERO/libero_uv and ~/.libero."
        echo "Proceeding because 'make setup-libero' was explicitly requested."
        (cd "$GR00T_DIR" && bash gr00t/eval/sim/LIBERO/setup_libero.sh)
        ;;
    simplerenv)
        echo "The official script recreates gr00t/eval/sim/SimplerEnv/simpler_uv."
        echo "Proceeding because 'make setup-simplerenv' was explicitly requested."
        (cd "$GR00T_DIR" && bash gr00t/eval/sim/SimplerEnv/setup_SimplerEnv.sh)
        client_python="$GR00T_DIR/gr00t/eval/sim/SimplerEnv/simpler_uv/.venv/bin/python"
        # GA commit 9c7e746's SimplerEnv island omits these two PolicyClient
        # dependencies even though its rollout imports server_client.py.
        uv pip install --python "$client_python" msgpack==1.1.0 msgpack-numpy==0.4.8
        "$client_python" -c "from gr00t.policy.server_client import PolicyClient; print('SimplerEnv PolicyClient: OK')"
        ;;
    *)
        die "Usage: $0 {libero|simplerenv}"
        ;;
esac
