# Source from the original E006 worktree. RUN_ID must identify a private run.
source "$(dirname "${BASH_SOURCE[0]}")/../runtime.sh"
export F="$E6/efficiency" X="$E6/extension"
[[ "${RUN_ID:?set RUN_ID}" =~ ^[0-9]{8}T[0-9]{6}Z-gpu41-[0-9a-f]{32}$ ]]
export U="$R/efficiency/$RUN_ID"
export PYTHONPATH="$F:$PYTHONPATH:$X"
export TMPDIR="$U/tmp" XDG_CACHE_HOME="$U/cache" HF_HOME="$U/hf" TORCH_HOME="$U/torch"
export MPLCONFIGDIR="$U/mpl" PIP_CACHE_DIR="$U/pip" CUDA_CACHE_PATH="$U/cuda"
export NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=42
mkdir -p "$TMPDIR"
