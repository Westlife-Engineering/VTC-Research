#!/bin/bash
set -euo pipefail
umask 077
B=$(python3 -c 'import json;print(json.load(open("resolved.json"))["root"])')
mkdir "$B/source"
cp -- *.py *.sh *.json "$B/source/"
(cd "$B/source"; sha256sum * > ../source.sha256)
git diff HEAD >"$B/tracked.diff"
for name in *.py *.sh *.json; do
    git diff --no-index /dev/null "$name" || test $? -eq 1
done >"$B/new-files.diff"
nvidia-smi > "$B/devices.txt"
