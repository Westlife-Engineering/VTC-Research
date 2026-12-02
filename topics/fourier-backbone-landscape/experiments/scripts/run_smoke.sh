#!/usr/bin/env bash
set -eu -o pipefail
cd /home/zengzx/vtc-fourier-eval
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
run_id=$(date +%Y%m%d-%H%M%S)
out="logs/smoke-$run_id"
mkdir "$out"
env/bin/python smoke.py loop > "$out/loop.log" 2>&1
arms=(dense fourier dct spatial zero)
extra=()
if [[ ${1:-} == digits ]]; then arms=(dense zero); extra=(--digits-control); fi
for arm in "${arms[@]}"; do
    nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv,noheader,nounits > "$out/$arm.gpus"
    nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader > "$out/$arm.apps"
    uuid=$(awk -F', ' 'NR==FNR && FILENAME==ARGV[1]{busy[$1]=1; next} $3>=10900 && $4==0 && !busy[$2]{print $2; exit}' "$out/$arm.apps" "$out/$arm.gpus")
    if [ -z "$uuid" ]; then echo "no idle GPU for $arm"; exit 3; fi
    echo "$arm $uuid"
    CUDA_VISIBLE_DEVICES="$uuid" timeout 15m env/bin/python smoke.py "$arm" "${extra[@]}" > "$out/$arm.log" 2>&1
done
if [[ ${1:-} == digits ]]; then exit 0; fi
env/bin/python - "$out" <<'PY'
import json
import sys
from pathlib import Path
directory = Path(sys.argv[1])
rows = [json.loads((directory / (arm + ".log")).read_text().splitlines()[-1]) for arm in ("dense","fourier","dct","spatial","zero")]
assert len({r["pixel_sha256"] for r in rows}) == 1
assert all(r["orig_grid"] == rows[0]["orig_grid"] for r in rows)
assert all(r["comp_grid"] == rows[1]["comp_grid"] for r in rows[1:4])
assert rows[1]["comp_vis_tokens"] < rows[0]["comp_vis_tokens"]
(directory / "summary.json").write_text(json.dumps(rows, indent=2))
PY
