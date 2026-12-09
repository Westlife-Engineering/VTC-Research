#!/usr/bin/env bash
set -euo pipefail
root=$1
method=$2
index=$3
source_root="$HOME/vtc-assets/baseline-sources/gpu41-official"
code=$(cd "$(dirname "$0")" && pwd)
python="$HOME/vtc-envs/block-local-official/$method/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
if [[ $method == bifocal && $index == 4 ]]; then
    cores=76-83
    export HF_HUB_CACHE="$HOME/vtc-assets/block-local-official/bifocal-hub"
    export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
    export PYTHONPATH="$source_root/Bifocal:$source_root/LLaVA:$source_root/lmms-eval"
elif [[ $method == s2prune && $index == 5 ]]; then
    cores=92-99
    export PYTHONPATH="$source_root/S2Prune"
else
    exit 2
fi
run_case() {
    cmd=(taskset -c "$cores" "$python" "$code/followup.py" "$root" "$method" "$method" "$index" "$@")
    printf '%q ' "${cmd[@]}"
    printf '\n'
    "${cmd[@]}"
}
if [[ $method == bifocal ]]; then
    run_case 576 projections --activity timing
    run_case 576 projections --activity profile
else
    for budget in 576 64; do
        run_case "$budget" crossed-backend --backend sdpa --activity timing
    done
    for budget in 576 64; do
        run_case "$budget" crossed-backend --backend sdpa --activity profile
    done
    for budget in 576 64; do
        run_case "$budget" profiler-effect --backend sdpa --activity control
        run_case "$budget" profiler-effect --backend sdpa --activity exposed
    done
fi
touch "$root/$method.done"
