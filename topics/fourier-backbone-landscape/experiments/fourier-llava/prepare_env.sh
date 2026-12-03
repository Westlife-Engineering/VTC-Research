#!/usr/bin/env bash
# Linux x86_64. Create an isolated user-owned environment; never activate the system env.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(git -C "$here" rev-parse --show-toplevel)
root=$(realpath -m "${FOURIER_HOME:-$HOME/vtc-fourier-llava}")
case "$root/" in "$repo/"*|/|"$HOME/") echo "Choose a dedicated directory outside Git" >&2; exit 2;; esac
mkdir -p "$root"/{tools,src,cache}
export UV_PYTHON_INSTALL_DIR="$root/tools/python" UV_CACHE_DIR="$root/cache/uv" PIP_CACHE_DIR="$root/cache/pip" PYTHONNOUSERSITE=1
unset PYTHONHOME PYTHONPATH
base_python=${BOOTSTRAP_PYTHON:-python3}
uv() { PYTHONPATH="$root/tools/bootstrap" "$base_python" -m uv "$@"; }
if ! uv --version 2>/dev/null | grep -q '^uv 0\.8\.22'; then
    "$base_python" -m pip install --upgrade --target "$root/tools/bootstrap" 'uv==0.8.22'
fi
if [[ ! -x "$root/env/bin/python" ]]; then
    uv python install 3.10
    uv venv --managed-python --python 3.10 --seed "$root/env"
fi
py="$root/env/bin/python"
"$py" -c 'import sys; from pathlib import Path; assert sys.version_info[:2] == (3,10) and Path(sys.prefix).resolve() == Path(sys.argv[1]).resolve() and sys.prefix != sys.base_prefix' "$root/env"
rev=c121f0432da27facab705978f83c4ada465e46fd
src="$root/src/LLaVA"
if [[ ! -e "$src" ]]; then git clone --no-checkout https://github.com/haotian-liu/LLaVA.git "$src"; fi
if [[ $(git -C "$src" rev-parse HEAD) != "$rev" || ! -f "$src/llava/model/builder.py" ]]; then
    # Do not change an existing modified checkout.
    if [[ -f "$src/llava/model/builder.py" && -n $(git -C "$src" status --porcelain) ]]; then echo "Dirty LLaVA checkout: $src" >&2; exit 2; fi
    git -C "$src" checkout --detach "$rev"
fi
test "$(git -C "$src" rev-parse HEAD)" = "$rev"
test -z "$(git -C "$src" status --porcelain --untracked-files=no)"
"$py" -m pip install -r "$here/requirements.txt"
"$py" -c 'import pathlib,site,sys; (pathlib.Path(site.getsitepackages()[0])/"fourier_llava_src.pth").write_text(sys.argv[1]+"\n")' "$src"
"$py" -m pip check
"$py" - <<'CHECK'
from llava.model.builder import load_pretrained_model
from lmms_eval.models.simple.llava import Llava
from fourier_compressor.integrations.llava import apply_to_llava
from calflops import calculate_flops
import torch
assert torch.__version__ == "2.5.1+cu124"
print("LLaVA imports OK; environment:", __import__("sys").prefix)
CHECK
"$py" -m pip freeze > "$root/environment.freeze.txt"
