#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
  ""|*/*) echo "Usage: launch.sh diag_SCRIPT.py [arg ...]" >&2; exit 2 ;;
  diag_*.py) ;;
  *) echo "Expected a diag_*.py script" >&2; exit 2 ;;
esac
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
script="$here/$1"
if [[ ! -f "$script" ]]; then
  echo "Unknown diagnostic script: $1" >&2
  exit 2
fi
shift
# Keep archived diagnostic source hashes valid. Its LLaVA imports resolve
# from the current E002 location through Python's normal module search.
llava=$(cd "$here/../../E002-llava-fourier-budget-sweep" && pwd -P)
export PYTHONPATH="$llava${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python3}" "$script" "$@"
