#!/usr/bin/env bash
# Linux x86_64. Create an isolated user-owned environment; never activate the system env.
# Directory layout splits shared assets (VTC_ASSETS_HOME), shared tools (VTC_TOOLS_HOME),
# per-experiment env (FOURIER_ENV), off-repo runs (FOURIER_RUNS_HOME), and off-root TMPDIR.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(git -C "$here" rev-parse --show-toplevel)
env_marker="${FOURIER_ENV:-$HOME/vtc-envs/fourier-llava}/torch_build"
saved_build=""
if [[ -f "$env_marker" ]]; then saved_build=$(cat "$env_marker"); fi
export FOURIER_TORCH_BUILD=${FOURIER_TORCH_BUILD:-${saved_build:-cu124}}
if [[ -n "$saved_build" && "$saved_build" != "$FOURIER_TORCH_BUILD" ]]; then
    echo "Existing environment uses $saved_build; select a fresh FOURIER_ENV" >&2; exit 2
fi
check_mode=${FOURIER_ENV_CHECK:-auto}
case "$check_mode" in auto|static|gpu) ;; *) exit 2 ;; esac
if [[ "$check_mode" != static ]] && command -v nvidia-smi >/dev/null; then
    drivers=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)
    if [[ -n "$drivers" ]]; then
        check_mode=gpu
        floor=525.60.13
        [[ "$FOURIER_TORCH_BUILD" != cu118 ]] || floor=450.80.02
        driver=$(head -1 <<< "$drivers")
        if [[ $(printf '%s\n' "$floor" "$driver" | sort -V | head -1) != "$floor" ]]; then
            echo "Driver $driver below $floor for $FOURIER_TORCH_BUILD" >&2; exit 2
        fi
    fi
fi
export FOURIER_ENV_CHECK="$check_mode"
case "$FOURIER_TORCH_BUILD" in
    cu124) requirements="$here/requirements.txt" ;;
    cu118) requirements="$here/requirements-cu118.txt" ;;
    *) echo "Choose cu124 or cu118 for FOURIER_TORCH_BUILD" >&2; exit 2 ;;
esac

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
if "$base_python" -c 'import sys; sys.exit(sys.version_info < (3, 8))'; then
    uv() { PYTHONPATH="$tools_home/bootstrap" "$base_python" -m uv "$@"; }
    if ! uv --version 2>/dev/null | grep -q '^uv 0\.8\.22'; then
        retry 3 5 "$base_python" -m pip install --upgrade --target "$tools_home/bootstrap" 'uv==0.8.22'
    fi
else
    # gpu39 ships Python 3.6. Extract only the verified standalone Linux binary.
    bootstrap_uv="$tools_home/bootstrap/uv-0.8.22"
    if [[ ! -x "$bootstrap_uv" ]]; then
        bootstrap_binary() {
            "$base_python" - "$bootstrap_uv" <<'BOOTSTRAP'
import hashlib, io, os, sys, tempfile, urllib.request, zipfile
url = ("https://files.pythonhosted.org/packages/3a/a9/a83cee9b8cf63e57ce64ba27c77777cc66410e144fd178368f55af1fa18d/"
       "uv-0.8.22-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl")
with urllib.request.urlopen(os.environ.get("UV_BOOTSTRAP_WHEEL_URL", url), timeout=90) as stream:
    data = stream.read()
if hashlib.sha256(data).hexdigest() != "8efec4ef5acddc35f0867998c44e0b15fc4dace1e4c26d01443871a2fbb04bf6":
    raise ValueError("uv bootstrap wheel checksum mismatch")
with zipfile.ZipFile(io.BytesIO(data)) as wheel:
    entry, = [n for n in wheel.namelist() if n.endswith("/uv")]
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(sys.argv[1]), delete=False) as f:
        f.write(wheel.read(entry))
    os.chmod(f.name, 0o755)
    os.replace(f.name, sys.argv[1])
BOOTSTRAP
        }
        retry 3 5 bootstrap_binary
    fi
    uv() { "$bootstrap_uv" "$@"; }
    uv --version | grep -q '^uv 0\.8\.22'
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

retry 3 5 "$py" -m pip install -r "$requirements"
"$py" -c 'import pathlib,site,sys; (pathlib.Path(site.getsitepackages()[0])/"fourier_llava_src.pth").write_text(sys.argv[1]+"\n")' "$llava_src"
"$py" -m pip check

PYTHONPATH="$here" "$py" - <<'CHECK'
import inspect
import os
import sys
import torch
import torch.nn.functional as F
from calflops import calculate_flops
from fourier_compressor.integrations.llava import apply_to_llava
from llava.model.builder import load_pretrained_model
from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
from lmms_eval.models.simple.llava import Llava
import llava_compat

assert torch.__version__ == "2.5.1+" + os.environ["FOURIER_TORCH_BUILD"], torch.__version__
llava_compat.patch_llava_transformers_compat()
sig = inspect.signature(LlavaLlamaForCausalLM.forward)
assert "cache_position" in sig.parameters, "cache_position compat patch did not apply"

print("[STATIC-IMPORT-OK] env:", sys.prefix)
print("  torch:", torch.__version__, "cuda_runtime:", torch.version.cuda)
print("  llava:", load_pretrained_model.__module__, "compat_sha256:", llava_compat.patch_fingerprint()[:12])
print("  lmms_eval:", Llava.__module__, "fourier:", apply_to_llava.__module__, "calflops:", calculate_flops.__module__)

mode = os.environ["FOURIER_ENV_CHECK"]
if mode != "static" and torch.cuda.is_available():
    count = torch.cuda.device_count()
    if os.environ.get("FOURIER_PLACEMENT") == "turing-pair" and count != 2:
        raise RuntimeError("Expose exactly two authorized GPUs for the pair environment check")
    arches = torch.cuda.get_arch_list()
    for dev in range(count):
        cap = torch.cuda.get_device_capability(dev)
        if os.environ.get("FOURIER_PLACEMENT") == "turing-pair":
            assert cap == (7, 5) and "sm_75" in arches
        x = torch.randn(1, 32, 64, 128, device=f"cuda:{dev}", dtype=torch.float16)
        for q, causal in [(x, True), (x[:, :, :1], False)]:
            y = F.scaled_dot_product_attention(q, x, x, is_causal=causal)
            assert y.shape == q.shape and torch.isfinite(y).all()
        print(f"[GPU-SMOKE-OK] device={dev} capability={cap} arch_list={arches}")
    if count == 2:
        assert torch.equal(x, x.to("cuda:0").to("cuda:1"))
elif mode == "gpu":
    raise RuntimeError("CUDA initialization failed; inspect wheel, driver and visible authorized GPUs")
else:
    print("[STATIC-ONLY] GPU readiness unverified")

CHECK

printf "%s\n" "$FOURIER_TORCH_BUILD" > "$env_marker"
"$py" -m pip freeze > "$env_root/environment.freeze.txt"
echo "Wrote freeze to $env_root/environment.freeze.txt"
