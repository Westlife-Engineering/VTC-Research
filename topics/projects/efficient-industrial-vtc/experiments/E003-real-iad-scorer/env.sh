# Run from the independent gpu41 checkout.
export E3="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$E3/../E001-lightweight-routing/env.sh"
export E2="$(cd "$E3/../E002-defect-context" && pwd)"
export S0_RUNS="${S0_RUNS:-$IVT_RUNS/E003/real-s0}"
export PYTHONPATH="$E3:$E2:$PYTHONPATH" CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$S0_RUNS"/{logs,jobs}
cd "$E3"
