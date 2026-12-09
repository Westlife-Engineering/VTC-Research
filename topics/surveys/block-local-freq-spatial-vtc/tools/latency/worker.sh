#!/usr/bin/env bash
set -euo pipefail
method=$1
index=$2
root=$3
source_root="$HOME/vtc-assets/baseline-sources/gpu41-official"
environments="$HOME/vtc-envs/block-local-official"
code=$(cd "$(dirname "$0")" && pwd)
python="$environments/$method/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
if [[ $method == bifocal ]]; then
    export HF_HUB_CACHE="$HOME/vtc-assets/block-local-official/bifocal-hub"
    export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
    export PYTHONPATH="$source_root/Bifocal:$source_root/LLaVA:$source_root/lmms-eval"
    budgets=(576 128 192 64)
else
    export PYTHONPATH="$source_root/S2Prune"
    budgets=(576 64 192 128 32)
fi

if [[ $index == cpu ]]; then
    exec "$python" "$code/measure.py" "$root" "$method" 576 cpu
fi

non_gpu=()
if (( index < 4 )); then
    # Distinct physical cores for both workers on NUMA 0.
    case $index in
        0) preferred=12-19;;
        1) preferred=28-35;;
        2) preferred=44-51;;
        3) preferred=52-59;;
    esac
else
    case $index in
        4) preferred=76-83;;
        5) preferred=92-99;;
        6) preferred=108-115;;
        7) preferred=116-123;;
    esac
fi
if taskset -c "$preferred" true; then
    non_gpu=(taskset -c "$preferred")
fi

for phase in probe formal; do
    for budget in "${budgets[@]}"; do
        if [[ $phase == formal && -f "$root/$method/$budget/probe-oom" ]]; then
            continue
        fi
        cmd=("${non_gpu[@]}" "$python" "$code/measure.py" "$root" "$method" "$budget" "$phase" --index "$index")
        printf '%(%FT%T%z)T ' -1
        printf '%q ' "${cmd[@]}"
        printf '\n'
        outcome=0
        "${cmd[@]}" || outcome=$?
        if (( outcome == 88 )); then
            touch "$root/$method/$budget/$phase-oom"
        elif (( outcome != 0 )); then
            touch "$root/$method.hold"
            exit "$outcome"
        fi
    done
done
touch "$root/$method.done"
