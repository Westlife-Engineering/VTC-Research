#!/usr/bin/env bash
# tmux 3.0a starts a session from the existing server environment. Inject GPUS
# into *this session's command* without editing the user's script or global state.
set -euo pipefail
benchmark="$HOME/llava_latency_benchmark/benchmark.sh"
export GPUS=1,2,3,4,5,6,7
guard() {
    local p
    p=$(command tmux list-panes -t '=llava_latency_benchmark' -F '#{pane_pid}')
    tr '\0' '\n' <"/proc/$p/environ" | grep -Fx "GPUS=$GPUS" || return 1
    [[ ! -f "$HOME/llava_latency_benchmark/gpu0.pgid" ]] || return 1
    command tmux list-panes -t '=llava_latency_benchmark' -F '#{pane_start_command}'
}
tmux() {
    if [[ $1 == new-session ]]; then
        local a=( "$@" ) last=$(( $#-1 ))
        a[$last]="GPUS=$GPUS ${a[$last]}"
        command tmux "${a[@]}"
    else
        command tmux "$@"
    fi
}
export -f tmux
case "${1:-}" in
    stop)
        if command tmux has-session -t '=llava_latency_benchmark' 2>/dev/null; then guard; fi
        bash "$benchmark" stop
        ;;
    start)
        GPUS=1,2,3,4,5,6,7 bash "$benchmark" start
        guard || { bash "$benchmark" stop; exit 1; }
        ;;
    check) guard ;;
    *) exit 2 ;;
esac
