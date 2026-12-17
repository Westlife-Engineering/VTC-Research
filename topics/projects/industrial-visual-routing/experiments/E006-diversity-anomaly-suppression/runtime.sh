# Source from the E006 worktree. No historical setup scripts are executed.
set -euo pipefail
umask 077
export E6="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export T="$(cd "$E6/../.." && pwd)"
export ROOT="$(cd "$T/../../.." && pwd)"
cd "$ROOT"
export PLAN_SHA=1abc5c96142d351597480445ed64cf8f4562d4c9
export R="$ROOT/.tmp/e006" E005_HISTORY="$HOME/VTC-Research-routing/.tmp/ivr"
export H5="$HOME/VTC-Research-routing-E005/.tmp/e005"
export E5="$T/experiments/E005-divprune-anomaly-routing"
export E3="$T/experiments/E003-industrial-quality" E4="$T/experiments/E004-deployment-cost"
export DATA="$HOME/vtc-assets/block-local-official"
export SRC="$HOME/vtc-assets/baseline-sources/gpu41-official/S2Prune"
export PY="$HOME/vtc-envs/block-local-official/s2prune/bin/python"
export TP="$E005_HISTORY/tools/bin/python"
export TMPDIR="$R/tmp" HF_HOME="$R/hf" XDG_CACHE_HOME="$R/cache" MPLCONFIGDIR="$R/mpl"
export PIP_CACHE_DIR="$R/pip-cache" UV_CACHE_DIR="$R/uv-cache" TORCH_HOME="$R/torch"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export SNAP="$R/code/sdpa" CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$SNAP:$E6:$E5:$T:$E3:$E4:$E005_HISTORY/extra:$SRC"
export CUDA_VISIBLE_DEVICES=''
