#!/bin/bash
# Preflight receipts live outside the worktree. Run from E009-industrial-ad/mmad.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
P=$HOME/vtc-envs/block-local-official/s2prune/bin/python
A=$HOME/VTC-Research-routing/.tmp/ivr/analysis/bin/python
B=$("$P" -c 'import json;print(json.load(open("resolved.json"))["root"])')
export MPLCONFIGDIR="$B/mpl"
stage="$1"
shift
case "$stage" in
  check)
    "$P" -m unittest -v test_engine test_selector
    (cd .. && "$P" -m unittest -v mmad.test_data && "$A" -m unittest -v mmad.test_stats)
    ;;
  smoke)
    "$P" -u run.py smoke "$@"
    ;;
  validate)
    "$P" verify.py --smoke "$@"
    ;;
  run)
    "$P" -u run.py evaluate "$@"
    ;;
  score)
    "$P" verify.py
    "$A" stats.py --manifest "$B/manifest.jsonl" --pred-dir "$B/predictions" --out-dir ../results/mmad
    "$P" audit.py
    "$P" formats.py
    "$A" figures.py --results-dir ../results/mmad
    sed -i 's/\r$//' ../results/mmad/*.csv ../results/mmad/strict/*.csv
    ;;
  *) exit 2 ;;
esac
