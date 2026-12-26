#!/usr/bin/env bash
# Separate transient holder so the 1–7 timer and its supervisor can continue uninterrupted.
set -euo pipefail
name=fad2_gpu0_gap
# The legacy 1–7 supervisor stops matching absolute "benchmark.sh card" processes
# as a group. Keep the separately leased card in its own verified tmux PGID.
directory="$HOME/llava_latency_benchmark"
script=./benchmark.sh
card=GPU-35f143fb-349e-472c-ca50-1f0c7a86f6b6
test "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" = "$card"
verify_zero_holder() {
    leader=$(tmux list-panes -t "=$name" -F '#{pane_pid}')
    [[ $leader =~ ^[0-9]+$ && "$leader" = "$(ps -p "$leader" -o pgid= | tr -d ' ')" ]]
    [[ "$(ps -p "$leader" -o args=)" == "bash $script card 0 $card" ]]
    [[ "$(readlink -f "/proc/$leader/cwd")" == "$(readlink -f "$directory")" ]]
    tr '\0' '\n' <"/proc/$leader/environ" | grep -Fx 'GPUS=0'
}
case "$1" in
    stop)
        if tmux has-session -t "=$name" 2>/dev/null; then
            verify_zero_holder
            kill -TERM -- "-$leader"
            for n in $(seq 1 60); do
                if ! kill -0 -- "-$leader" 2>/dev/null; then break; fi
                sleep 1
            done
            if kill -0 -- "-$leader" 2>/dev/null; then echo 'GPU 0 holder has not exited'; exit 1; fi
        fi ;;
    start)
        if ! tmux has-session -t "=$name" 2>/dev/null; then
            tmux new-session -d -s "$name" -c "$directory" "exec env GPUS=0 bash '$script' card 0 '$card'"
            sleep 0.5
        fi
        verify_zero_holder ;;
    check) verify_zero_holder ;;
    *) exit 2 ;;
esac
