#!/usr/bin/env bash
# Run one E002 stage on one authorised GPU, detached from the session, with START/END lines and a per-stage log.
#   stage.sh <gpu 6|7> <log name> <e002.module> [args...]
# The stage refuses a GPU that already carries a compute process of this user (one stage per GPU)
# or that has less free memory than E002_NEED_MIB (default 20000).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
gpu="$1"; name="$2"; shift 2
case "$gpu" in 6|7) ;; *) echo "only GPU 6 and GPU 7 are authorised for E002" >&2; exit 2;; esac
export E002_RUN="${E002_RUN:-$HOME/vtc-runs/lightweight-training/E002-model-guided-routing/$(cat "$HOME/vtc-runs/lightweight-training/E002-model-guided-routing/CURRENT")}"
# shellcheck disable=SC1091
source "$here/env.sh"
log="${E002_LOG:-$E002_RUN/logs/$name.log}"

if [ -n "${E002_DETACHED:-}" ]; then
  echo "START $(date -u +%FT%TZ) host=$(hostname) gpu=$gpu name=$name module=$*"
  if "$E002_PY" -B -m "$@"; then code=0; else code=$?; fi
  echo "END $(date -u +%FT%TZ) gpu=$gpu name=$name code=$code"
  exit "$code"
fi

mine() {
  local uuid
  uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader --id="$gpu")"
  nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u="$uuid" '$1==u {print $2}' |
    while read -r pid; do
      [ "$(ps -o user= -p "$pid" | tr -d ' ')" = "$(id -un)" ] && echo "$pid"
    done
}
if [ -e "$log" ]; then log="$E002_RUN/logs/$name-$(date -u +%Y%m%dT%H%M%SZ).log"; fi
busy="$(mine)" || { echo "cannot tell who uses GPU $gpu; not launching" >&2; exit 3; }
if [ -n "$busy" ]; then
  echo "GPU $gpu already carries a compute process of this user (pid $(echo "$busy" | tr '\n' ' ')); one stage per GPU" >&2
  exit 3
fi
free="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits --id="$gpu" | tr -d ' ,')"
if ! [[ "$free" =~ ^[0-9]+$ ]] || [ "$free" -lt "${E002_NEED_MIB:-20000}" ]; then
  echo "GPU $gpu has only ${free:-unknown} MiB free (need ${E002_NEED_MIB:-20000}); not launching" >&2
  exit 4
fi
if [ ! -e "$E002_RUN/logs/gpu-sample.stop" ] && ! pgrep -u "$(id -un)" -f "e002\.gpu_sample" >/dev/null; then
  nohup setsid "$E002_PY" -B -m e002.gpu_sample >/dev/null 2>&1 &
fi
E002_DETACHED=1 E002_LOG="$log" CUDA_VISIBLE_DEVICES="$gpu" nohup setsid "$here/stage.sh" "$gpu" "$name" "$@" >>"$log" 2>&1 < /dev/null &
echo "launched pid=$! gpu=$gpu log=$log"
