# Source inside the separate gpu41 checkout. The shared host and old runs are read-only.
set -euo pipefail
umask 077
export E1="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export IVT_RUNS="${IVT_RUNS:-$HOME/vtc-runs/efficient-industrial-vtc}"
export IVT_ASSETS="${IVT_ASSETS:-$HOME/vtc-assets}"
export IVT_OLD="${IVT_OLD:-$HOME/VTC-Research-routing/.tmp/ivr}"
export PY="$HOME/vtc-envs/block-local-official/s2prune/bin/python"
export PYTHONPATH="$E1:$IVT_OLD/extra" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=42
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$IVT_RUNS/hf"
export TMPDIR="$IVT_RUNS/tmp" XDG_CACHE_HOME="$IVT_RUNS/compiled" TORCH_HOME="$IVT_RUNS/torch"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$TMPDIR" "$IVT_RUNS"/{provenance,jobs,logs}
cd "$E1"
