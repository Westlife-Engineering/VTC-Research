#!/usr/bin/env bash
set -euo pipefail
D=/root/autodl-tmp/vtc-lmms-clean
E=/root/vtc-lmms-clean/env
cd "$D/src"
tar xf decord.tgz
src="$D/src"/decord-6a3617cef035535193f390f86399dde139fa2a53
# Build the Python 3.12 bindings with upstream setup.py. Reuse the published
# x86_64 C ABI library and its bundled FFmpeg libraries (ctypes, no Python ABI).
site="$E/lib/python3.12/site-packages"
mkdir -p "$src/build"
cp "$site/decord/libdecord.so" "$src/build/"
cp -a "$site/decord.libs" "$src/"
cd "$src/python"
"$E/bin/python" setup.py bdist_wheel
"$E/bin/pip" install --no-deps --force-reinstall dist/decord-*.whl
cp -a "$src/decord.libs/." "$site/decord.libs/"
"$E/bin/python" -c 'import decord; print(decord.__version__); print(decord.cpu(0)); print(decord.ndarray.array([1,2]).asnumpy())'
"$E/bin/pip" check
"$E/bin/pip" freeze > "$D/logs/freeze.txt"
"$E/bin/python" -m lmms_eval --help > "$D/logs/cli-help.txt"
