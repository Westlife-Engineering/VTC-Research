#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${LMMS_SRC:?pinned lmms-eval checkout}" "${EVAL_DATA:?directory containing E001-style local task mounts}" "${MODEL_DIR:?pinned vanilla checkpoint}"
[[ $(git -C "$LMMS_SRC" rev-parse HEAD) == 9a895c4424b71c65745cf260c6a6b25b25c3e428 ]]
arm=$1 weights=$(realpath "$2") task=$3 out=$(realpath -m "$4")
case "$task" in mme|textvqa_val|docvqa_val|ocrbench) ;; *) exit 2;; esac
case "$arm" in vanilla) ratio=1;; official|r067) ratio=2/3;; r075) ratio=3/4;; r050) ratio=1/2;; *) exit 2;; esac
python "$here/check_assets.py" training_base "$MODEL_DIR"
if [[ $arm == official ]]; then python "$here/check_assets.py" official_fourier_reference "$weights"; fi
if [[ $arm == vanilla ]]; then [[ "$weights" == "$(realpath "$MODEL_DIR")" ]]; fi
if [[ $arm == r* ]]; then
  python - "$weights/config.json" "$ratio" <<'PY'
import json,sys
from fractions import Fraction
with open(sys.argv[1]) as f: assert Fraction(json.load(f)["fourier_compression"]["side_ratio"])==Fraction(sys.argv[2])
PY
fi
mkdir -p "$(dirname "$out")"; mkdir "$out"
export PYTHONPATH="$here:$here/../E001-qwen-fourier-reproduction:$LMMS_SRC${PYTHONPATH:+:$PYTHONPATH}"
export E008_EVAL_RATIO=$ratio V2_TRACE="$out/trace.jsonl" LMMS_EVAL_PLUGINS=e008_eval HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python "$here/evaluation_inputs.py" "$task" "$EVAL_DATA" "$out/source-groups.json"
python "$here/check_assets.py" fourier_code
cd "$EVAL_DATA"
cmd=(python -m lmms_eval --model e008_qwen --model_args "pretrained=$weights,min_pixels=200704,max_pixels=1806336,dtype=bfloat16,attn_implementation=sdpa" --tasks "$task" --batch_size 1 --log_samples --output_path "$out/results")
printf '%q ' "${cmd[@]}" > "$out/command.sh"
"${cmd[@]}" > "$out/cli.log" 2>&1
python - "$out" "$task" <<'PY'
import json,sys
from pathlib import Path
root,task=Path(sys.argv[1]),sys.argv[2]
samples,=root.rglob("*samples*.jsonl")
result,=root.rglob("*results*.json")
assert task in json.loads(result.read_text())["results"]
ids=[json.loads(line)["doc_id"] for line in samples.open()]
assert sorted(ids)==list(range(dict(ocrbench=1000,docvqa_val=5349,textvqa_val=5000,mme=2374)[task]))
PY
