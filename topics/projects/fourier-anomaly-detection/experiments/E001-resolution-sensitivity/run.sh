#!/usr/bin/env bash
# CPU by default. Only an explicit "start" or "resume" dispatches isolated workers.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$HOME/vtc-envs/fad-e001/deps"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$HOME/vtc-runs/fad-e001/tmp"
mkdir -p "$TMPDIR"
export CUDA_VISIBLE_DEVICES=""
python="$HOME/vtc-envs/block-local-official/s2prune/bin/python"
case ${1:-help} in
  test) shift; exec "$python" -m pytest -q -p no:cacheprovider tests "$@" ;;
  prepare) shift; exec nice -n 15 "$python" -u -m fad.preflight "$@" ;;
  check|start|resume|score) exec "$python" -u -m fad.run "$@" ;;
  *) echo 'Usage: ./run.sh test | prepare MANIFEST SHA256 OUT | check | start | resume RUN_DIR | score RUN_DIR STAGE'; exit 2 ;;
esac
