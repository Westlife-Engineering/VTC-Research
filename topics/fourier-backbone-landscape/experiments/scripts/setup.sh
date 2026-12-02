#!/usr/bin/env bash
set -eu -o pipefail
cd /home/zengzx/vtc-fourier-eval
export TMPDIR="$PWD/tmp" PIP_CACHE_DIR="$PWD/pip-cache"
mkdir -p "$TMPDIR" src logs
if [ ! -x env/bin/python ]; then
  curl -fLsS --retry 2 -o "$TMPDIR/miniconda.sh" https://repo.anaconda.com/miniconda/Miniconda3-py311_24.7.1-0-Linux-x86_64.sh
  bash "$TMPDIR/miniconda.sh" -b -p "$PWD/env"
fi
for pair in whyisverysmart/Fourier-Compressor:3e30ffa8dd24fde54f1326cacf217529344f6a16 EvolvingLMMs-Lab/lmms-eval:05842777298da5a9b2e1aea3a50518e79a420786; do
  repo=${pair%:*}
  rev=${pair#*:}
  dir="src/${repo#*/}-$rev"
  if [ ! -d "$dir" ]; then
    curl -fLsS --retry 2 "https://codeload.github.com/$repo/tar.gz/$rev" -o "$TMPDIR/$rev.tgz"
    tar xzf "$TMPDIR/$rev.tgz" -C src
  fi
done
mkdir -p wheels
index=https://mirror.sjtu.edu.cn/pytorch-wheels/cu118
for spec in torch-2.5.1 torchvision-0.20.1; do
  file="$spec+cu118-cp311-cp311-linux_x86_64.whl"
  curl -fLsS --retry 2 -o "wheels/$file" "$index/${file/+/%2B}"
done
env/bin/python -m pip download --index-url https://pypi.tuna.tsinghua.edu.cn/simple --only-binary=:all: --dest wheels wheels/torch*.whl transformers==4.51.3 qwen-vl-utils==0.0.11 av==12.3.0 pyarrow==17.0.0 datasets==3.6.0 accelerate==1.6.0 numpy==1.26.4
env/bin/python -m pip install --no-index --find-links=wheels 'torch==2.5.1+cu118' 'torchvision==0.20.1+cu118'
bash finish_env.sh
