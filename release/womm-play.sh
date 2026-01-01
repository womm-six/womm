#!/usr/bin/env bash
# womm launcher: upstream larp's own linux/run.sh, with the settings womm was tuned and measured with.
# Usage: ./womm-play.sh /path/to/the-game-executable.exe [run.sh options]
# Anything you export yourself wins over these defaults (for example LARP_SUBMIT_AHEAD=0 for one run).
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
if [[ ! -f $here/linux/run.sh || ! -f $here/bin/larp.exe ]]; then
  echo 'womm goes on top of the larp v1.3.1-linux-rc.3 FULL package: linux/run.sh or bin/larp.exe is missing here.' >&2
  exit 2
fi
d() { export "$1=${!1:-$2}"; }
# vkd3d-proton: keep its pipeline library cache; no_descriptor_heap, together with the PR #595 port in larp.exe, stops the black boxes of issue #138 on NVIDIA.
d VKD3D_CONFIG pipeline_library_app_cache,no_descriptor_heap
# Texture uploads stay on the graphics queue (the copy-queue path is opt-in, =1).
d LARP_TEXSEND_COPY 0
# The ported #5522 fog fix stays off: it was a suspect in one GPU fault and has not been cleared.
d LARP_FOG_FIX_5522 0
# Submitting: large late submissions go in closed groups (#3326); the title's submissions are prepared and sent from a
# thread of ours, which also does the wait for list translation (=2); a waiting submission translates its own untaken lists.
d LARP_SEND_AS_PREPARED 1
d LARP_SUBMIT_AHEAD 2
d LARP_WAIT_HELP 1
# Ray tracing updates reuse their full build's decoded indices (#6364).
d LARP_RT_INDEX_REUSE 1
# Shorter lock holds: copy heaps made outside their mutex (#6433), memory windows looked up under a read lock,
# a list's last texture use cached, view slots returned in two short holds.
d LARP_LOCK_TRIM 1
d LARP_LOOSE_SPLIT 1
d LARP_USES_CACHE 1
d LARP_SLOT_RETURN_SPLIT 1
d LARP_TEXTURE_AT_CACHE 1
# The title's job workers are woken at its main thread's task-graph joins when work is queued.
d LARP_JOIN_WAKE 1
# Textures: the driver's size answers kept by description; mip-ahead threads make shown textures first and skip one
# another thread is already making (fewer and shorter hitches near the memory limit).
d LARP_SIZE_CACHE 1
d LARP_MIPS_EDGE 1
d LARP_AHEAD_SKIP 1
# Card memory: streamed textures moved into fuller heaps so empty ones can go back; new geometry goes to the fullest
# large buffer; near the budget, streamed textures held 16 s or longer are let go sooner.
d LARP_TEX_COMPACT 1
d LARP_GEOMETRY_PACK 1
d LARP_GRACE_EDGE_MB 128
# Audio: XMA decoded a ring ahead; the decoder's context updates by compare-and-swap; non-finite reverb input zeroed.
d LARP_XMA_AHEAD 1
d LARP_XMA_ATOMIC 1
d LARP_REVERB_FINITE 1
# Storage workers at normal priority.
d LARP_DSTORAGE_PRIORITY normal
exec bash "$here/linux/run.sh" "$@"
