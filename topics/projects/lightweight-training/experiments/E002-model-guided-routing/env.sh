# Source from the E002 worktree. Never write to shared models, datasets or the E001 environment.
set -euo pipefail
umask 077
export E002_EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export E002_WORKTREE="$(git -C "$E002_EXP" rev-parse --show-toplevel)"
export E002_PY="$HOME/vtc-envs/lt-e002/bin/python"
export E002_RUN_ROOT="${E002_RUN_ROOT:-$HOME/vtc-runs/lightweight-training/E002-model-guided-routing}"
export E002_RUN="${E002_RUN:?set E002_RUN to the run directory, e.g. $E002_RUN_ROOT/<run_id>}"
case "$E002_RUN" in "$E002_RUN_ROOT"/*) ;; *) echo "E002_RUN must live under $E002_RUN_ROOT" >&2; exit 2;; esac
export TMPDIR="$E002_RUN/tmp" PYTHONPATH="$E002_EXP" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HOME="$E002_RUN/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$E002_RUN/torch" XDG_CACHE_HOME="$E002_RUN/compiled" CUDA_CACHE_PATH="$E002_RUN/cuda"
export TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=42
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-}"
mkdir -p "$E002_RUN"/{tmp,provenance,logs,progress}
cd "$E002_EXP"
