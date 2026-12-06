#!/usr/bin/env bash
set -euo pipefail
D=/root/autodl-tmp/vtc-lmms-clean
E=/root/vtc-lmms-clean/env
CODE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
export PATH="$E/bin:$PATH" PYTHONPATH="$CODE:$D/src/lmms-eval-9a895c4424b71c65745cf260c6a6b25b25c3e428" HF_HOME="$D/hf" XDG_CACHE_HOME="$D/cache" TMPDIR="$D/tmp"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline LMMS_EVAL_PLUGINS=v2plugin TOKENIZERS_PARALLELISM=false
export V2_PROCESSOR="$D/models/Qwen2.5-VL-3B-Instruct/66285546d2b821cf421d4f5eb2576359d3770cd3"
tag=$1 task=$2 arm=$3 mode=$4
shift 4
out="$D/logs/$tag"
mkdir "$out"
export V2_TRACE="$out/trace.jsonl"
model=qwen2_5_vl
weights=$V2_PROCESSOR
if [[ $arm == W1 ]]; then
    model=qwen2_5_vl_fourier
    weights="$D/models/Fourier-Qwen2.5-VL-3B-0.67/efa34af7f4a8a63503d700e5e8595235960f8a67"
fi
args=(python -m lmms_eval --model "$model" --model_args "pretrained=$weights,min_pixels=200704,max_pixels=1806336,dtype=bfloat16,attn_implementation=sdpa" --tasks "$task" --batch_size 1 --log_samples --output_path "$out/results")
if [[ $mode == simple ]]; then args+=(--force_simple); fi
args+=("$@")
cd "$D/datasets"
printf '%q ' "${args[@]}" >"$out/command.txt"
date +%s >"$out/start"
"${args[@]}" >"$out/cli.log" 2>&1
date +%s >"$out/end"
# The historical CLI may catch an exception and return exit status zero.
test -n "$(find "$out/results" -name '*results*.json' -print -quit)"
