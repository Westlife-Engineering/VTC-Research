# Source from the E001 worktree. Never write to the shared model, dataset or environment.
set -euo pipefail
umask 077
export LT_EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LT_ROOT="${LT_ROOT:-$HOME/vtc-runs/lightweight-training/E001-routing-adaptation}"
export LT_PY="$HOME/vtc-envs/block-local-official/s2prune/bin/python"
export TMPDIR="$LT_ROOT/tmp" PYTHONPATH="$LT_EXP" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HOME="$LT_ROOT/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$LT_ROOT/torch" XDG_CACHE_HOME="$LT_ROOT/compiled" CUDA_CACHE_PATH="$LT_ROOT/cuda"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=42
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$LT_ROOT"/{tmp,provenance,logs,cache,runs,manifests,compiled,scores}
cd "$LT_EXP"
