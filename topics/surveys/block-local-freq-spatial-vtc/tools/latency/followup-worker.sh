#!/usr/bin/env bash
set -euo pipefail
root=$1
lane=$2
index=$3
cores=$4
source_root="$HOME/vtc-assets/baseline-sources/gpu41-official"
environments="$HOME/vtc-envs/block-local-official"
code=$(cd "$(dirname "$0")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

run_case() {
    local method=$1
    shift
    local cmd=(taskset -c "$cores" "$environments/$method/bin/python" "$code/followup.py"
               "$root" "$lane" "$method" "$index" "$@")
    printf '%q ' "${cmd[@]}"
    printf '\n'
    "${cmd[@]}"
}

if [[ $lane == bifocal ]]; then
    export HF_HUB_CACHE="$HOME/vtc-assets/block-local-official/bifocal-hub"
    export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
    export PYTHONPATH="$source_root/Bifocal:$source_root/LLaVA:$source_root/lmms-eval"
    run_case bifocal 576 length-scan --activity timing
    run_case bifocal 576 projections --activity timing
    for budget in 576 128; do
        run_case bifocal "$budget" repeat --activity timing
        run_case bifocal "$budget" repeat --activity profile
    done
    run_case bifocal 576 length-scan --activity profile
    run_case bifocal 576 projections --activity profile
else
    export PYTHONPATH="$source_root/S2Prune"
    run_case s2prune 576 parity --activity timing
    for budget in 576 64; do
        run_case s2prune "$budget" crossed-backend --backend sdpa --activity timing
        run_case s2prune "$budget" crossed-backend --backend sdpa --activity profile
    done
fi
