#!/usr/bin/env bash
# Drive the E002 stages of one lane in dependency order on one GPU, stopping at the first failure.
#   pipeline.sh <lane> <gpu 6|7> [small|full]
#     lane q  native Qwen: features, the `qwen` part, its variants (Qwen interventions need lane x)
#     lane a  AD-Copilot:  features, the `ad` part, its variants, directions 2/4/6/7, acceptance
#     lane x  cross-model: the `qwen-ad` part and its variants (needs lanes q and a first); runs on native Qwen, then Qwen interventions and acceptance
#     lane s  CPU only: parse-rule decision, summary tables, overlays, closeout provenance
#   `small` (default) runs only the fixed small batch plus the small-batch interventions; `full` adds every
#   remaining question and re-runs what is missing. Finished records are never redone.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lane="$1"; gpu="$2"; scope="${3:-small}"
stage="$here/stage.sh"
export E002_RUN="${E002_RUN:-$HOME/vtc-runs/lightweight-training/E002-model-guided-routing/$(cat "$HOME/vtc-runs/lightweight-training/E002-model-guided-routing/CURRENT")}"

run() {  # run <log name> <e002.module> [args...] : wait for the END line and fail on a non-zero code
  local name="$1"; shift
  local out code
  while true; do
    set +e; out="$("$stage" "$gpu" "$name" "$@" 2>&1)"; code=$?; set -e
    case "$code" in 0) break ;; 3|4) sleep 60 ;; *) echo "$out"; return "$code" ;; esac
  done
  log="${out##*log=}"
  until grep -q '^END ' "$log" 2>/dev/null; do sleep 15; done
  tail -n 1 "$log"
  tail -n 1 "$log" | grep -q 'code=0$'
}

small() { [ "$scope" = small ] && echo "--small"; }

case "$lane" in
  q)
    run extract-qwen e002.extract --model qwen $(small)
    run main-qwen e002.main_table --part qwen $(small)
    run extract-qwen-r2 e002.extract --model qwen --support R2
    run main-qwen-r2 e002.main_table --part qwen --variant r2
    run main-qwen-shift e002.main_table --part qwen --variant shift
    ;;
  a)
    run extract-ad e002.extract --model ad $(small)
    run main-ad e002.main_table --part ad $(small)
    run extract-ad-r2 e002.extract --model ad --support R2
    run main-ad-r2 e002.main_table --part ad --variant r2
    run main-ad-shift e002.main_table --part ad --variant shift
    run nested-ad e002.nested --model ad --directions 2 4 6 7
    run acceptance-ad e002.acceptance --model ad
    ;;
  x)
    run main-qwen-ad e002.main_table --part qwen-ad $(small)
    run main-qwen-ad-r2 e002.main_table --part qwen-ad --variant r2
    run main-qwen-ad-shift e002.main_table --part qwen-ad --variant shift
    run nested-qwen e002.nested --model qwen --directions 2 6 7
    run acceptance-qwen e002.acceptance --model qwen
    ;;
  s)
    source "$here/env.sh"
    export CUDA_VISIBLE_DEVICES=""
    "$E002_PY" -B -m e002.acceptance --model rules
    "$E002_PY" -B -m e002.summarize
    "$E002_PY" -B -m e002.overlays
    ;;
  *) echo "unknown lane $lane" >&2; exit 2 ;;
esac
echo "LANE $lane ($scope) DONE $(date -u +%FT%TZ)"
