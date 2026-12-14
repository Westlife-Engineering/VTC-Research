#!/bin/bash
set -eu
source .tmp/ivr/base.sh
run="$1"
attempt="$run/attempt-01"
for i in {0..7}; do
 (
  # Let the bounded regression exit first. Recheck UUID, memory and processes.
  while ! grep -q '^exit ' "$F/attempt-01/$i.log"; do sleep 1; done
  if ! grep -q '^exit 0 ' "$F/attempt-01/$i.log"; then echo "regression $i failed"; exit 1; fi
  idle=0
  for trial in {1..12}; do
    read -r uuid mem util <<< "$(nvidia-smi -i "$i" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')"
    if (( mem < 16 && util == 0 )) && pids=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) && [[ -z "$pids" ]]; then idle=1; break; fi
    sleep 2
  done
  if (( ! idle )); then echo "skip $i"; exit 0; fi
  export CUDA_VISIBLE_DEVICES="$uuid"
  date -u -Ins; echo "$uuid"
  set +e; "$PY" -u "$run/replay.py" "$run" "$i"; rc=$?
  echo "exit $rc $(date -u -Ins)"
  if [ "$rc" -gt 0 ]; then touch "$attempt/$i.failed"; fi
 ) > "$attempt/$i.log" 2>&1 &
done
wait
