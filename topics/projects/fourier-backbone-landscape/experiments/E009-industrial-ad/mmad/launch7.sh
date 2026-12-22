#!/bin/bash
# Start after the no-observer control and instrumented smoke have been reconciled.
set -euo pipefail
umask 077
export E009_MMAD_CFG=extended.json PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
P=$HOME/vtc-envs/block-local-official/s2prune/bin/python
N=$("$P" -c 'from extend import read; print(read("extended.json")["root"])')
cd "$(dirname "$0")"
remaining=$("$P" - <<'PY'
import datetime, time
from extend import read
from pathlib import Path
cfg = read('extended.json')
root = Path(cfg['root'])
assert read(root/'parity.json')['exact']
assert read(root/'validated.json')['total'] == 253
end = datetime.datetime.fromisoformat(cfg['start_utc'].replace('Z', '+00:00')).timestamp()+cfg['hard_seconds']
print(int(end-time.time())-60)
PY
)
test "$remaining" -gt 0
test "$(du -s -B1 "$N" | cut -f1)" -lt 21474836480
nvidia-smi
date -u
timeout --kill-after=20s "${remaining}s" "$P" -u run.py evaluate "$@"
date -u
