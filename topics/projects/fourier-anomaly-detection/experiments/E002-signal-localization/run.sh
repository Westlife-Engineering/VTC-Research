#!/usr/bin/env bash
# gpu41. The dispatcher alone can lease a physical GPU, using its UUID.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${E002_RUN:?set E002_RUN to a new or resumable execution path}"
export E001_RUN="${E001_RUN:-$HOME/vtc-runs/fad-e001/campaigns/20261225T133935Z-gpu41-1aa9e82ca9134ec3bf92b1e897e6fa78}"
export TMPDIR="$E002_RUN/tmp" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$HOME/vtc-envs/fad-e001/deps:$E001_RUN/source"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
export TRITON_CACHE_DIR="$E002_RUN/tmp/triton" CUDA_CACHE_PATH="$E002_RUN/tmp/cuda"
mkdir -p "$TMPDIR" "$E002_RUN"/{logs,meta,rgb,build,source,tasks,stages}
python="$HOME/vtc-envs/block-local-official/s2prune/bin/python"
case "${1:-}" in
  build) /usr/local/cuda/bin/nvcc -std=c++14 -O3 --shared -Xcompiler=-fPIC -arch=sm_86 -o "$E002_RUN/build/integrals.so" signalops/integrals.cu ;;
  test) shift; exec "$python" -B -m pytest -q -p no:cacheprovider tests "$@" ;;
  python) shift; exec "$python" -B -u "$@" ;;
  *) module="$1"; shift; exec "$python" -B -u -m "signalops.$module" "$@" ;;
esac
