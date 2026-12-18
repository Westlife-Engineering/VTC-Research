#!/usr/bin/env bash
set -euo pipefail
d="$(cd "$(dirname "$0")" && pwd)"
source "$d/../../runtime.sh"
dest="$R/extension/severity"
mode="${1:-assess}"
index="${2:-01}"
case "$mode" in
  replay)
    "$PY" -B -u "$d/experiment.py" seal --tests "$dest/tests-$index.log"
    "$PY" -B -u "$d/experiment.py" replay
    exit 0 ;;
  assess) flags=() ;;
  verify) flags=(--verify) ;;
  audit) flags=(--audit)
    export PYTHONPATH="$R/expert/isolated:$PYTHONPATH" ;;
  *) exit 2 ;;
esac
test -z "$CUDA_VISIBLE_DEVICES"
pids=()
for ds in VisA MVTec KSDD2; do
  test -s "$R/runs/$(cat "$R/control/severity-test-$ds-id")/accepted.json"
  for type in quality paired; do
    extra=()
    if [[ "$type" == "paired" ]]; then
      if [[ "$mode" == "audit" ]]; then continue; fi
      extra=(--paired)
    fi
    log="$dest/$mode-$index-$ds-$type"
    test ! -e "$log.log"
    (
      rc=0
      nice -n 12 "$PY" -B -u "$d/analysis.py" "$ds" "${flags[@]}" "${extra[@]}" > "$log.log" 2>&1 || rc=$?
      echo "$rc" > "$log.rc"
      echo "$mode" "$ds" "$type" "$rc"
      exit "$rc"
    ) &
    pids+=("$!")
  done
done
ret=0
for pid in "${pids[@]}"; do wait "$pid" || ret=1; done
exit "$ret"
