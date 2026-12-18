#!/usr/bin/env bash
# Run from this worktree after the normal-response audit. The first invocation
# locks all rules and the archived score identity. Re-entry verifies each stage.
set -euo pipefail
directory="$(cd "$(dirname "$0")" && pwd)"
source "$directory/../../runtime.sh"
a="$R/extension/adaptive"
test -s "$a/response-lock.json"
test -s "$R/runs/$(cat "$R/control/adaptive-normal-responses-id")/accepted.json"
test -z "$CUDA_VISIBLE_DEVICES"
if ! test -e "$a/policy-seal.json"; then
  "$PY" -B -u "$directory/policy_run.py" seal --tests "$a/policy-tests-02.log"
fi
"$PY" -B -u "$directory/policy_run.py" dev
"$PY" -B -u "$directory/policy_run.py" cal
"$PY" -B -u "$directory/cache_maps.py" test
"$PY" -B -u "$directory/policy_run.py" test
