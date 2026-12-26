#!/usr/bin/env bash
# gpu39 only. Service subprocesses are bound by UUID by the parent.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${E002_RUN:?set E002_RUN to a gpu39 Run}"
export E002_ENV="${E002_ENV:-$HOME/vtc-envs/fad-e002-gpu39}"
export E001_RUN="$E002_RUN/parent" E002_BASE="$E002_RUN/parent" E002_PREV="$E002_RUN/parent"
export TMPDIR="$E002_RUN/tmp" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$(cd ../E001-resolution-sensitivity && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
export CUDA_CACHE_PATH="$TMPDIR/cuda" TRITON_CACHE_DIR="$TMPDIR/triton" MPLCONFIGDIR="$TMPDIR/matplotlib"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[[ "$(hostname -s)" == gpu39 && "$E002_RUN" == /*-gpu39-* && ! -d "$E002_RUN/stages/P3" ]]
mkdir -p "$E002_RUN"/{logs,meta,rgb,build,source,tasks,stages,private,tmp,parent}
python="$E002_ENV/bin/python"
case "${1:-}" in
  build)
    for src in signalops/integrals.cu expansion/nearest.cu; do
      lib="$E002_RUN/build/$(basename "$src" .cu).so"
      test ! -e "$lib"
      /usr/local/cuda/bin/nvcc -std=c++14 -O3 --shared -Xcompiler=-fPIC -arch=sm_75 -o "$lib" "$src"
      /usr/local/cuda/bin/cuobjdump --list-elf "$lib" | grep sm_75
      ldd "$lib"
      sha256sum "$lib" "$src"
    done ;;
  python) shift; exec "$python" -B -u "$@";;
  *) module="$1"; shift; exec "$python" -B -u -m "redistribution.$module" "$@";;
esac
