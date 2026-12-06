#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
PY=/root/vtc-lmms-clean/env/bin/python
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PY" -B -u -c 'from stage2_eval import check_budget, mount, run; check_budget(); mount(); run("s2a-full-docvqa_val-W1", "docvqa_val", "W1", None); check_budget()'
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -B -u stage2_diagnose.py --phase full --tasks ocrbench docvqa_val
