#!/bin/bash
# 临时占卡工具: 做准备、修故障或两步之间, 用真实的 LLaVA-1.5-7B 推理循环占住空闲显卡。
# 不保存任何结果, 不写仓库, 到时限自动退出。
#   hold.sh start [分钟] ["卡号列表"]   占住这些卡里当前空闲的; 默认 30 分钟、全部 8 张。已在占的卡自动跳过, 可以多次调用补卡
#   hold.sh stop ["卡号列表"]           不带卡号: 全部终止。带卡号: 只释放这些卡, 其余继续占着
#   hold.sh status                     每张卡是否在占、大约还剩多久、最新心跳
# 续时: 对要续的卡先 stop 再 start, 中间会空出约 20 秒。准备阶段时间长的话, 一开始就 start 60。
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
STATE="${HOLD_DIR:-/tmp/vtc-hold-native-resolution}"
workers() { pgrep -f "$HERE/hold.py" || true; }
gpu_of() { tr '\0' '\n' < "/proc/$1/environ" 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p' | head -n 1; }

case "${1:-}" in
start)
    minutes="${2:-30}"
    want="${3:-0 1 2 3 4 5 6 7}"
    free=""
    for gpu in $want; do
        used=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
        if [ "$used" -eq 0 ]; then free="$free $gpu"; else echo "跳过 GPU $gpu: 已有 $used 个计算进程"; fi
    done
    if [ -z "$free" ]; then echo "没有空闲的卡, 未启动"; exit 1; fi
    mkdir -p "$STATE"
    (cd /tmp && HOLD_STATE="$STATE" HOLD_MINUTES="$minutes" HOLD_GPUS="$free" \
        setsid nohup timeout -s TERM -k 10 "$((minutes * 60))s" bash "$HERE/worker.sh" \
        >> "$STATE/hold.log" 2>&1 < /dev/null &)
    sleep 3
    echo "已在这些卡上启动占卡:$free, 时限 $minutes 分钟"
    ;;
stop)
    count=0
    if [ "$#" -ge 2 ]; then
        wanted=" $2 "
        for pid in $(workers); do
            gpu=$(gpu_of "$pid")
            case "$wanted" in
                *" $gpu "*) kill -TERM "$pid" 2>/dev/null && count=$((count + 1)) ;;
            esac
        done
        echo "已释放 $count 张:$2"
    else
        for pid in $(workers); do
            kill -TERM "$pid" 2>/dev/null && count=$((count + 1))
        done
        if [ "$count" -gt 0 ]; then echo "已终止全部 $count 个占卡 worker"; else echo "没有在运行的占卡进程"; fi
    fi
    ;;
status)
    pids="$(workers)"
    if [ -n "$pids" ]; then
        for pid in $pids; do
            gpu=$(gpu_of "$pid")
            minutes=$(tr '\0' ' ' < "/proc/$pid/cmdline" | sed -n 's/.*--minutes \([0-9]*\).*/\1/p')
            [ -z "$minutes" ] && minutes=0
            elapsed=$(ps -o etimes= -p "$pid" | tr -d ' ')
            left=$(( (minutes + 1) * 60 - elapsed ))
            [ "$left" -lt 0 ] && left=0
            printf 'GPU %s  占用中  约剩 %d 分 %d 秒  %s\n' "$gpu" "$((left / 60))" "$((left % 60))" \
                "$(grep -h 'iter=' "$STATE/gpu$gpu.log" 2>/dev/null | tail -n 1 | cut -c1-70)"
        done | sort -k2 -n
    else
        echo "未运行"
    fi
    ;;
*)
    sed -n '2,7p' "$0"
    exit 2
    ;;
esac
