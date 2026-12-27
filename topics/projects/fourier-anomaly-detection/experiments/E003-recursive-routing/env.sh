# Source this file from any directory on gpu41. All mutable state belongs to E003.
set -euo pipefail
umask 077
export E="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORK="$(cd "$E/../../../../.." && pwd)"
export R="$HOME/vtc-runs/fourier-anomaly-detection/E003-recursive-routing"
export PY="$HOME/vtc-envs/block-local-official/s2prune/bin/python"
export TOOLPY="$HOME/vtc-envs/fad-e002/repo/bin/python"
export IVT_RUNS="$R" IVT_OLD="$HOME/VTC-Research-routing/.tmp/ivr" IVT_ASSETS="$HOME/vtc-assets"
export E1="$WORK/topics/projects/efficient-industrial-vtc/experiments/E001-lightweight-routing"
export E6="$WORK/topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression"
export PYTHONPATH="$E:$E1:$IVT_OLD/extra"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$R/cache/hf" TORCH_HOME="$R/cache/torch" CUDA_CACHE_PATH="$R/cache/cuda"
export XDG_CACHE_HOME="$R/cache" MPLCONFIGDIR="$R/cache/mpl" PIP_CACHE_DIR="$R/cache/pip"
export TRITON_CACHE_DIR="$R/cache/triton" TORCHINDUCTOR_CACHE_DIR="$R/cache/inductor"
export TMPDIR="$R/tmp" TMP="$R/tmp" TEMP="$R/tmp" PIP_DISABLE_PIP_VERSION_CHECK=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$R"/{tmp,cache,provenance,locks,logs,state,manifests,build,runs,bank,queue}
cd "$E"
