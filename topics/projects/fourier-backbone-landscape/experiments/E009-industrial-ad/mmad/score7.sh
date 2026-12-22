#!/bin/bash
# CPU only, once all workers have exited. Run in E009-industrial-ad/mmad.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg
P=$HOME/vtc-envs/block-local-official/s2prune/bin/python
A=$HOME/VTC-Research-routing/.tmp/ivr/analysis/bin/python
N=$("$P" -c 'from seven import ROOT;print(ROOT)')
export MPLCONFIGDIR="$N/mpl"
E009_MMAD_CFG=extended.json "$P" verify.py > "$N/verified.log"
"$P" seven.py merge
"$A" seven.py stats
"$P" seven.py audit
"$A" official.py --seven > "$N/official.log" 2>&1
"$A" seven.py initial
"$A" contrasts7.py
"$A" tables7.py
"$A" association.py
"$A" figures7.py
