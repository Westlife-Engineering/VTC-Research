#!/bin/bash
source "$(dirname "$0")/runtime.sh"
test "$(git rev-parse HEAD)" = "$PLAN_SHA"
test "$(git branch --show-current)" = codex/industrial-routing-e006
git merge-base --is-ancestor "$PLAN_SHA" origin/main
git diff --exit-code HEAD -- "$E6/PLAN.md" "$E6/IMPLEMENTATION.md" "$E6/"*.csv "$T/IDEAS.md" "$E5" "$T/shared"
mkdir -p "$R"/{logs,control,tmp,hf,cache,inputs,mpl,code,preflight,manifest,public}
if [[ ! -e "$R/control/preflight-id" ]]; then
    "$TP" -B tools/register_run.py --new-id --host gpu41 > "$R/control/preflight-id"
fi
A="$R/preflight/$(cat "$R/control/preflight-id")"
mkdir -p "$A"
date -Is
git status --short --branch
git rev-parse HEAD HEAD^{tree}
nvidia-smi --query-gpu=index,name,uuid,memory.free,driver_version --format=csv
df -h "$R"
free -g
for asset in inputs/{VisA,MVTec,KSDD2,7B-texts}.json public/model.log; do
    test -r "$E005_HISTORY/$asset"
    if [[ ! -L "$R/$asset" ]]; then ln -sT "$E005_HISTORY/$asset" "$R/$asset"; fi
    test "$R/$asset" -ef "$E005_HISTORY/$asset"
done
OLD=$(cat "$H5/snap-path")
# Default verify_evidence does not create temporary files. Reserve rebuild for separate, new paths.
R="$H5" SNAP="$OLD" "$PY" -B "$E5/verify_evidence.py" | tee "$A/previous.log"
mkdir -p "$SNAP"/{shared,e005}
cp "$T"/shared/*.py "$SNAP/shared/"
cp "$E5"/*.py "$SNAP/e005/"
git -C "$SRC" rev-parse HEAD > "$SNAP/upstream.head"
git -C "$SRC" diff --binary HEAD > "$SNAP/upstream.diff"
"$PY" -B -m pip freeze > "$SNAP/pip-freeze.txt"
for f in upstream.head upstream.diff pip-freeze.txt; do
    cmp "$OLD/$f" "$SNAP/$f"
done
"$PY" -B - <<'PY'
import json, os, sys
from pathlib import Path
from sdpa import variant
import protocol
snap = Path(os.environ["SNAP"])
engine = snap / "shared/engine.py"
text, patch = variant(engine)
assert patch == json.loads((Path(os.environ["E005_HISTORY"])/"inputs/backend-protocol.json").read_bytes())["protocol"]["patch"]
engine.with_suffix(".unmodified").write_bytes(engine.read_bytes())
engine.write_text(text)
(snap/"sdpa-patch.json").write_text(json.dumps(patch, indent=2)+"\n")
import torch, transformers, scipy, PIL
from shared import engine as base
assert Path(base.__file__).resolve() == engine
base.check_upstream()
print(sys.version, torch.__version__, torch.version.cuda, transformers.__version__, PIL.__version__)
for m in [torch,transformers,scipy,base,base.q]:
    print(m.__file__,protocol.hashfile(m.__file__))
assert torch.__version__=="2.4.1+cu121" and transformers.__version__=="4.49.0"
# Keep the historical preflight intact. Only the output root guard is adapted for the new snapshot.
src = Path(os.environ["E5"])/"preflight.py"
code = src.read_text()
assert code.count('".tmp/e005"') == 1
new = code.replace('".tmp/e005"', '".tmp/e006"')
(snap/"preflight_e006.py").write_text(new)
if (snap/"preflight.json").exists():
    assert not (snap/"accepted.json").exists(), "already prepared, use a new snapshot for changes"
    (snap/"preflight.json").rename(snap/"earlier-preflight.json")
exec(compile(new, str(src), "exec"), {"__name__":"__main__", "__file__":str(src)})
PY
cmp "$OLD/shared/engine.py" "$SNAP/shared/engine.py"
"$PY" -B -m unittest discover -s "$E5" -p 'test_*.py' -v
(cd "$SNAP"; sha256sum shared/* e005/* preflight.json preflight_e006.py sdpa-patch.json pip-freeze.txt upstream.* > sha256.txt)
sha256sum "$E6"/{PLAN.md,IMPLEMENTATION.md,matrix.csv,industrial.csv} "$T"/IDEAS.md > "$A/design.sha256"
"$PY" -B - <<'PY'
from pathlib import Path
import json, os, time
from protocol import hashfile
snap=Path(os.environ["SNAP"])
(snap/"accepted.json").write_text(json.dumps({"sha256":hashfile(snap/"sha256.txt"),"time":time.time()})+"\n")
PY
date -Is
