#!/bin/bash
set -eu
env="$R/peer/isolated"
export UV_HTTP_TIMEOUT=240 UV_CONCURRENT_DOWNLOADS=4 UV_NATIVE_TLS=true
if ! test -x "$env/bin/python"; then "$UV" venv --python "$PY" "$env";fi
"$UV" pip install --python "$env/bin/python" --index-url https://pypi.org/simple \
 torch==2.7.0 torchvision==0.22.0 transformers==4.51.3 accelerate==1.0.1 \
 pillow==10.4.0 numpy==1.24.4 scipy==1.14.1 pandas==2.0.3 pyarrow==17.0.0 'qwen-vl-utils==0.0.11' 'huggingface_hub==0.36.2'
"$UV" pip freeze --python "$env/bin/python" > "$R/peer/base.env"
