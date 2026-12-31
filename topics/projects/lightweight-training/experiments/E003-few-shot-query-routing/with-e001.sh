#!/usr/bin/env bash
# Run E003 Python with the pinned E001 package and an independent output root.
set -euo pipefail
e003=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
parent=${E001_TREE:-"$HOME/VTC-Research-lt-e001"}
rel=topics/projects/lightweight-training/experiments/E001-routing-adaptation
rev=70ba7cca95057dcd2e529e8f83dc0f9a04570046
fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ "$(git -C "$parent" rev-parse HEAD)" == "$rev" ]] || fail "Expected E001 $rev at $parent"
changes=$(git -C "$parent" status --porcelain --untracked-files=all -- "$rel/env.sh" "$rel/lt")
[[ -z "$changes" ]] || fail "E001 code differs from $rev: $changes"
export E001_EXP="$parent/$rel" E003_EXP="$e003"
export LT_ROOT="$HOME/vtc-runs/lightweight-training/E003-few-shot-query-routing"
py="$HOME/vtc-envs/block-local-official/s2prune/bin/python"
[[ -x "$py" && -r "$E001_EXP/env.sh" ]] || fail "Missing interpreter or E001 env.sh"
cd "$e003"
if [[ ${1:-} == --check ]]; then
    CUDA_VISIBLE_DEVICES='' PYTHONPATH="$E001_EXP:$e003" "$py" -B -s - <<'PY'
import importlib.util, os
from pathlib import Path
base = Path(os.environ['E001_EXP']).resolve()
for name in ('data_build', 'data_audit', 'train_extension', 'host', 'routes',
             'routes_map', 'worker', 'score_io', 'score', 'locks'):
    spec = importlib.util.find_spec('lt.' + name)
    if spec is None or Path(spec.origin).resolve() != base / 'lt' / (name + '.py'):
        raise SystemExit('Wrong or missing E001 module: ' + name)
    compile(Path(spec.origin).read_bytes(), spec.origin, 'exec')
print('E001 module paths and syntax OK:', base)
print('E003 output root:', os.environ['LT_ROOT'])
PY
    exit 0
fi
(( $# > 0 )) || fail 'Usage: bash with-e001.sh --check | <Python arguments>'
# The parent env changes directory and clears CUDA visibility. Default to CPU.
devices=${CUDA_VISIBLE_DEVICES:-}
source "$E001_EXP/env.sh"
cd "$e003"
export PYTHONPATH="$E001_EXP:$e003" CUDA_VISIBLE_DEVICES="$devices"
exec "$LT_PY" -B "$@"
