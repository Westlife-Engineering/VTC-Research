#!/bin/bash
# 占卡进程组的入口: 每张指定的空闲 GPU 一个 LLaVA-1.5-7B 推理循环, 不保存任何结果。
# 由 hold.sh start 启动, 每次调用是一个独立实例, 有自己的时限。不要直接调用。
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
STATE="${HOLD_STATE:-/tmp/vtc-hold-native-resolution}"
MIN="${HOLD_MINUTES:-30}"
PY=/home/zengzx/vtc-envs/fourier-llava/env/bin/python
MODEL=/home/zengzx/vtc-assets/models-by-rev/liuhaotian/llava-v1.5-7b@4481d270cc22
IMAGES='/home/zengzx/vtc-assets/training/playground/data/textvqa/train_images/*.jpg'

echo "$(date '+%F %T') 启动: GPU=[$HOLD_GPUS] 时限=${MIN} 分钟" >> "$STATE/hold.log"
pids=()
on_term() {
    echo "$(date '+%F %T') 终止: 关闭 ${#pids[@]} 个 worker" >> "$STATE/hold.log"
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null; done
    wait
    exit 0
}
trap on_term TERM INT HUP
for gpu in $HOLD_GPUS; do
    CUDA_VISIBLE_DEVICES=$gpu PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
        "$PY" -u "$HERE/hold.py" --model "$MODEL" --image-glob "$IMAGES" --minutes "$((MIN - 1))" \
        >> "$STATE/gpu$gpu.log" 2>&1 &
    pids+=($!)
done
wait
echo "$(date '+%F %T') 本实例的 worker 已全部退出: GPU=[$HOLD_GPUS]" >> "$STATE/hold.log"
