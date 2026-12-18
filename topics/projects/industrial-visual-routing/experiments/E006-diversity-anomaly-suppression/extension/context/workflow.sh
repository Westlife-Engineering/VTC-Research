#!/usr/bin/env bash
# One-off CPU analysis after context replay, with isolated bootstrap streams per dataset.
set -euo pipefail
d="$(cd "$(dirname "$0")" && pwd)"
source "$d/../../runtime.sh"
dest="$R/extension/context"
mode="${1:-assess}"
index="${2:-01}"
case "$mode" in
  route)
    "$PY" -B -u "$d/replay_context.py" seal --tests "$dest/tests-$index.log"
    for phase in dev cal test; do "$PY" -B -u "$d/replay_context.py" "$phase"; done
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
  test -s "$R/runs/$(cat "$R/control/context-test-$ds-id")/accepted.json"
  log="$dest/$mode-$index-$ds"
  test ! -e "$log.log"
  (
    rc=0
    nice -n 12 "$PY" -B -u "$d/context_stats.py" "$ds" "${flags[@]}" > "$log.log" 2>&1 || rc=$?
    echo "$rc" > "$log.rc"
    echo "$mode" "$ds" "$rc"
    exit "$rc"
  ) &
  pids+=("$!")
done
ret=0
for pid in "${pids[@]}"; do wait "$pid" || ret=1; done
exit "$ret"
