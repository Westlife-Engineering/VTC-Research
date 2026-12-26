#!/usr/bin/env bash
# Same environment as the locked run.sh. Only resume may dispatch GPU workers.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$HOME/vtc-envs/fad-e001/deps"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$HOME/vtc-runs/fad-e001/tmp" CUDA_VISIBLE_DEVICES=""
python="$HOME/vtc-envs/block-local-official/s2prune/bin/python"
case $1 in
  verify) exec nice -n 12 "$python" -u parallel_score.py "$@" ;;
  resume) exec "$python" -u parallel_score.py "$@" ;;
  *) echo 'Usage: ./parallel.sh verify CAMPAIGN NEW_DIR | resume CAMPAIGN VERIFIED_DIR'; exit 2 ;;
esac
