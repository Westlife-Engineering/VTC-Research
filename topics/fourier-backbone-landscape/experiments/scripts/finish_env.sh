#!/usr/bin/env bash
set -eu -o pipefail
cd /home/zengzx/vtc-fourier-eval
export TMPDIR="$PWD/tmp" PIP_CACHE_DIR="$PWD/pip-cache"
env/bin/python -m pip install --no-index --find-links=wheels datasets==3.6.0 av==12.3.0 accelerate==1.6.0 numpy==1.26.4 pyarrow==17.0.0 transformers==4.51.3 qwen-vl-utils==0.0.11
env/bin/python -m pip check
env/bin/python -m pip freeze > logs/freeze.txt
env/bin/python -c 'import torch,torchvision,transformers,pyarrow,datasets; print(torch.__version__,torchvision.__version__,transformers.__version__,pyarrow.__version__,datasets.__version__)'
