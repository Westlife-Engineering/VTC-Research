#!/usr/bin/env bash
# From the gpu41 routing worktree root, source this file for local replay.
# Does not activate or upgrade another experiment's environment.
if [[ ! -f topics/projects/industrial-visual-routing/environment.sh || ! -d .tmp/ivr ]]; then
    printf '%s\n' "Start in the root of the routing worktree on gpu41." >&2
    return 1
fi
umask 077
export ROOT="$PWD" R="$PWD/.tmp/ivr"
export T="$ROOT/topics/projects/industrial-visual-routing"
export O="$ROOT/topics/surveys/block-local-freq-spatial-vtc"
export E1="$T/experiments/E001-qwen-public-replay"
export E2="$T/experiments/E002-qwen-ocrbench"
export E3="$T/experiments/E003-industrial-quality"
export E4="$T/experiments/E004-deployment-cost"
export OLD="$HOME/vtc-runs/block-local-freq-spatial-vtc"
export HIST="$OLD/gpu41-20261207T193956Z-c54ac4a820ae" LT="$OLD/gpu41-latency-20261209"
export SRC="$HOME/vtc-assets/baseline-sources/gpu41-official/S2Prune"
export DATA="$HOME/vtc-assets/block-local-official" IA="$R/industrial"
export PY="$HOME/vtc-envs/block-local-official/s2prune/bin/python" TP="$R/tools/bin/python"
export AP="$R/analysis/bin/python" UV="$HOME/vtc-envs/tools/bootstrap/bin/uv"
export TMPDIR="$R/tmp" UV_CACHE_DIR="$R/uv-cache" PIP_CACHE_DIR="$R/pip-cache"
export MPLCONFIGDIR="$R/mpl" HF_HOME="$R/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$T:$E3:$R/extra"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export GIT_TERMINAL_PROMPT=0

routing_run_path() {
    local identifier
    [[ "$1" =~ ^[a-z0-9_-]+$ ]] || return 1
    read -r identifier < "$R/$1-id" || return 1
    [[ "$identifier" =~ ^[0-9]{8}T[0-9]{6}Z-gpu41-[0-9a-f]{32}$ ]] || return 1
    printf '%s/%s\n' "$R" "$identifier"
}

routing_analysis() {
    CUDA_VISIBLE_DEVICES='' PYTHONPATH="$T:$E3" "$AP" "$@"
}

routing_extras() {
    local selection
    selection="$R/inputs/industrial-lock.json"
    "$TP" -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["protocol"]["iso"][sys.argv[2]]))' \
        "$selection" "$1"
}

export F P1 PA
F=$(routing_run_path first)
P1=$(routing_run_path replay)
PA=$(routing_run_path parity7)
