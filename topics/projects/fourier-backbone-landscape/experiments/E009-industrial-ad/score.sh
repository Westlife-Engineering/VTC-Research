#!/usr/bin/env bash
# Run inside E009 after both datasets have accepted test receipts.
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
readarray -t paths < <(python3 -c 'import json; c=json.load(open("resolved.json"));print(c["analysis"]);print(c["root"])')
py=${paths[0]}
root=${paths[1]}
export MPLCONFIGDIR="$root/mpl"
"$py" -u run.py --phase score --config resolved.json
"$py" audit.py
"$py" plots.py --results-dir results
"$py" cases.py --config resolved.json
