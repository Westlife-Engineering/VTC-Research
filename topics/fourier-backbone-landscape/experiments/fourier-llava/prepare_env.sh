#!/usr/bin/env bash
# Linux x86_64. Create an isolated user-owned environment; never activate the system env.
# Directory layout splits shared assets (VTC_ASSETS_HOME), shared tools (VTC_TOOLS_HOME),
# per-experiment env (FOURIER_ENV), off-repo runs (FOURIER_RUNS_HOME), and off-root TMPDIR.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(git -C "$here" rev-parse --show-toplevel)

assets_home=$(realpath -m "${VTC_ASSETS_HOME:-$HOME/vtc-assets}")
tools_home=$(realpath -m "${VTC_TOOLS_HOME:-$HOME/vtc-envs/tools}")
env_root=$(realpath -m "${FOURIER_ENV:-$HOME/vtc-envs/fourier-llava}")
runs_home=$(realpath -m "${FOURIER_RUNS_HOME:-$HOME/vtc-runs/fourier-llava}")
tmp_dir=$(realpath -m "${TMPDIR:-$HOME/tmp}")
llava_src=$(realpath -m "${LLAVA_SRC:-$env_root/src/LLaVA}")

guard_outside_repo() {
    local p="$1"
    case "$p/" in
        "$repo/"*|/|"$HOME/")
            echo "Refusing unsafe path (must be a dedicated directory outside Git): $p" >&2
            exit 2
            ;;
    esac
}
for d in "$assets_home" "$tools_home" "$env_root" "$runs_home" "$tmp_dir" "$llava_src"; do
    guard_outside_repo "$d"
done

mkdir -p \
    "$assets_home"/{models,models-by-rev,datasets,cache/hf-hub,cache/hf-datasets} \
    "$tools_home"/{bootstrap,python} \
    "$env_root"/{src,cache/uv,cache/pip} \
    "$runs_home" \
    "$tmp_dir"

for d in "$tmp_dir" "$env_root" "$tools_home" "$assets_home"; do
    if [[ ! -w "$d" ]]; then
        echo "Directory is not writable: $d" >&2
        exit 2
    fi
done
echo "=== Off-repo disk status ==="
df -h "$tmp_dir" "$env_root" "$assets_home" | awk '!seen[$0]++'

# Route ALL temporary files away from root /tmp (e.g. gpu41 '/' has ~5 GiB free).
export TMPDIR="$tmp_dir"
export UV_PYTHON_INSTALL_DIR="$tools_home/python"
export UV_CACHE_DIR="$env_root/cache/uv"
export PIP_CACHE_DIR="$env_root/cache/pip"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$assets_home/cache/hf-hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$assets_home/cache/hf-datasets}"
export PYTHONNOUSERSITE=1
unset PYTHONHOME PYTHONPATH

retry() {
    local attempts="$1" delay="$2"
    shift 2
    local n=1
    until "$@"; do
        if (( n >= attempts )); then
            echo "Command failed after ${attempts} attempts: $*" >&2
            return 1
        fi
        echo "Attempt ${n}/${attempts} failed; retrying in ${delay}s: $*" >&2
        sleep "$delay"
        n=$((n + 1))
        delay=$((delay * 2))
    done
}

base_python=${BOOTSTRAP_PYTHON:-python3}
uv() { PYTHONPATH="$tools_home/bootstrap" "$base_python" -m uv "$@"; }
if ! uv --version 2>/dev/null | grep -q '^uv 0\.8\.22'; then
    retry 3 5 "$base_python" -m pip install --upgrade --target "$tools_home/bootstrap" 'uv==0.8.22'
fi

if [[ ! -x "$env_root/env/bin/python" ]]; then
    # Honors UV_PYTHON_INSTALL_MIRROR when set in the environment.
    retry 3 5 uv python install 3.10
    uv venv --managed-python --python 3.10 --seed "$env_root/env"
fi

py="$env_root/env/bin/python"
"$py" -c 'import sys; from pathlib import Path; assert sys.version_info[:2] == (3,10) and Path(sys.prefix).resolve() == Path(sys.argv[1]).resolve() and sys.prefix != sys.base_prefix' "$env_root/env"

rev=c121f0432da27facab705978f83c4ada465e46fd
llava_url=${LLAVA_GIT_URL:-https://github.com/haotian-liu/LLaVA.git}
if [[ ! -e "$llava_src" ]]; then
    mkdir -p "$(dirname "$llava_src")"
    retry 3 5 git clone --no-checkout "$llava_url" "$llava_src"
fi
if [[ $(git -C "$llava_src" rev-parse HEAD 2>/dev/null || true) != "$rev" || ! -f "$llava_src/llava/model/builder.py" ]]; then
    # Never overwrite an existing modified checkout.
    if [[ -f "$llava_src/llava/model/builder.py" && -n $(git -C "$llava_src" status --porcelain) ]]; then
        echo "Dirty LLaVA checkout: $llava_src" >&2
        exit 2
    fi
    if ! git -C "$llava_src" cat-file -e "${rev}^{commit}" 2>/dev/null; then
        retry 3 5 git -C "$llava_src" fetch --depth 1 origin "$rev"
    fi
    git -C "$llava_src" checkout --detach "$rev"
fi
test "$(git -C "$llava_src" rev-parse HEAD)" = "$rev"
test -z "$(git -C "$llava_src" status --porcelain --untracked-files=no)"

retry 3 5 "$py" -m pip install -r "$here/requirements.txt"
"$py" -c 'import pathlib,site,sys; (pathlib.Path(site.getsitepackages()[0])/"fourier_llava_src.pth").write_text(sys.argv[1]+"\n")' "$llava_src"
"$py" -m pip check

PYTHONPATH="$here" "$py" - <<'CHECK'
import inspect
import sys
import torch
import torch.nn.functional as F
from calflops import calculate_flops
from fourier_compressor.integrations.llava import apply_to_llava
from llava.model.builder import load_pretrained_model
from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
from lmms_eval.models.simple.llava import Llava
import llava_compat

assert torch.__version__ == "2.5.1+cu124", f"Unexpected torch version: {torch.__version__}"
llava_compat.patch_llava_transformers_compat()
sig = inspect.signature(LlavaLlamaForCausalLM.forward)
assert "cache_position" in sig.parameters, "cache_position compat patch did not apply"

print("[STATIC-IMPORT-OK] env:", sys.prefix)
print("  torch:", torch.__version__, "cuda_runtime:", torch.version.cuda)
print("  llava:", load_pretrained_model.__module__, "compat_sha256:", llava_compat.patch_fingerprint()[:12])
print("  lmms_eval:", Llava.__module__, "fourier:", apply_to_llava.__module__, "calflops:", calculate_flops.__module__)

if torch.cuda.is_available():
    dev = torch.cuda.current_device()
    name = torch.cuda.get_device_name(dev)
    cap = torch.cuda.get_device_capability(dev)
    arches = torch.cuda.get_arch_list()
    x = torch.randn(1, 4, 16, 64, device="cuda", dtype=torch.float16)
    y = F.scaled_dot_product_attention(x, x, x)
    torch.cuda.synchronize()
    assert y.shape == x.shape and torch.isfinite(y).all()
    print(f"[GPU-SMOKE-OK] device={name} capability={cap} arch_list={arches}")
else:
    print("[STATIC-ONLY] No CUDA device detected; GPU op check and real model generation deferred.")
CHECK

"$py" -m pip freeze > "$env_root/environment.freeze.txt"
echo "Wrote freeze to $env_root/environment.freeze.txt"
