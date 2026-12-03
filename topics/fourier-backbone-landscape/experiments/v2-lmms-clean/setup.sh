#!/usr/bin/env bash
set -euo pipefail
D=/root/autodl-tmp/vtc-lmms-clean
E=/root/vtc-lmms-clean/env
export TMPDIR="$D/tmp" PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
CODE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
cd "$D/src"
# Expose only the image's immutable CUDA stack in the isolated venv.
base=/root/miniconda3/lib/python3.12/site-packages
site="$E/lib/python3.12/site-packages"
for file in "$base"/{torch,torchgen,functorch,torchvision,torchvision.libs,triton,nvidia} "$base"/{torch-,torchvision-,triton-,nvidia_}*.dist-info; do
    if [[ -e "$file" && ! -e "$site/${file##*/}" ]]; then ln -s "$file" "$site/"; fi
done
"$E/bin/python" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple 'pip==25.1.1' wheel setuptools
"$E/bin/python" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple ./lmms-eval-9a895c4424b71c65745cf260c6a6b25b25c3e428 ./Fourier-Compressor-3e30ffa8dd24fde54f1326cacf217529344f6a16 'transformers==4.51.3' 'qwen-vl-utils==0.0.11' 'datasets==3.6.0' 'peft==0.15.2' 'accelerate==1.6.0' 'openai==1.66.3' 'av==12.3.0' 'torch==2.5.1+cu124' 'torchvision==0.20.1+cu124'
"$E/bin/python" -m pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple pyarrow==17.0.0
bash "$CODE/build_decord.sh"
"$E/bin/python" -m pip check
"$E/bin/python" -m pip freeze > "$D/logs/freeze.txt"
"$E/bin/python" -m lmms_eval --help > "$D/logs/cli-help.txt"
