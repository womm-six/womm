#!/usr/bin/env bash
# womm launcher: upstream larp's own linux/run.sh, with the settings womm was tuned and measured with.
# Usage: ./womm-play.sh /path/to/the-game-executable.exe [run.sh options]
# Anything you export yourself wins over these defaults.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
if [[ ! -f $here/linux/run.sh || ! -f $here/bin/larp.exe ]]; then
  echo 'womm goes on top of the larp v1.3.1-linux-rc.3 FULL package: linux/run.sh or bin/larp.exe is missing here.' >&2
  exit 2
fi
# vkd3d-proton: keep its pipeline library cache; no_descriptor_heap, together with the PR #595 port in larp.exe, stops the black boxes of issue #138 on NVIDIA.
export VKD3D_CONFIG="${VKD3D_CONFIG:-pipeline_library_app_cache,no_descriptor_heap}"
# Texture uploads stay on the graphics queue (the copy-queue path is opt-in, =1).
export LARP_TEXSEND_COPY="${LARP_TEXSEND_COPY:-0}"
# The ported #5522 fog fix stays off: it was a suspect in one GPU fault and has not been cleared.
export LARP_FOG_FIX_5522="${LARP_FOG_FIX_5522:-0}"
exec bash "$here/linux/run.sh" "$@"
