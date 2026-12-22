#!/usr/bin/env bash
# Run with R=<new or resumable run directory> BASE=<verified two-dataset run directory>.
set -euo pipefail
umask 077
source "$HOME/vtc-envs/e010/env.sh"
: "${R:?set the extension run path}" "${BASE:?set the original E010 run path}"
test "$R" != "$BASE" && test -s "$BASE/config.json" || exit 2
export R BASE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$R/.mpl"
mkdir -p "$R"/{src,logs,locks,output,analysis}
exec 9>"$R/pipeline.lock"
flock -n 9
cd "$(dirname "$0")"
if [[ ${1:-} != --follow ]]; then
    for src in *.py; do
        if [[ -f "$R/src/$src" ]]; then cmp "$src" "$R/src/$src"; else cp "$src" "$R/src/"; fi
    done
    if [[ ! -s "$R/config.json" ]]; then
        "$E010_ANALYSIS" -u "$R/src/extension.py" >"$R/logs/prepare.log" 2>&1
    fi
    if [[ ! -f "$R/finished" ]]; then
        test ! -e "$R/abort" || exit 3
        if [[ ! -f "$R/cards.csv" ]]; then
            nvidia-smi --query-gpu=index,uuid,name,driver_version --format=csv,noheader > "$R/cards.csv"
        fi
        touch "$R/go"
        "$E010_PY" -u "$R/src/schedule.py" >>"$R/logs/schedule.log" 2>&1
    fi
fi
until [[ -e "$R/finished" ]]; do
    test ! -e "$R/abort" || exit 3
    sleep 3
done
cd "$R/analysis"
for stage in score summarize plot; do
    args=()
    if [[ "$stage" = plot ]]; then args+=(--atlas); fi
    "$E010_ANALYSIS" -u "$R/src/$stage.py" "${args[@]}" 2>&1 | tee "$R/logs/$stage.$$.log"
done
touch "$R/analyzed"
