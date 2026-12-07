# gpu41 官方复现命令

以下为 gpu41 上未来执行用的 Bash 命令。此次只在服务器执行过只读查询和文件头检查。运行条件是一张可独占的 RTX 3090；先从 `nvidia-smi` 选择其 UUID，填入环境变量 `GPU_UUID`。两套方法分别开 shell，从公共变量开始。每次正式评测使用新建的 Run 目录。大文件留在用户自己的 `/home`。

## 公共路径与下载

```bash
set -euo pipefail
export SRC="$HOME/vtc-assets/baseline-sources/gpu41-official"
export DATA="$HOME/vtc-assets/block-local-official"
export ENVROOT="$HOME/vtc-envs/block-local-official"
export UV="$HOME/vtc-envs/tools/bootstrap/bin/uv"
export PY310="$HOME/vtc-envs/tools/python/cpython-3.10.18-linux-x86_64-gnu/bin/python3"
export UV_PYTHON_INSTALL_DIR="$HOME/vtc-envs/tools/python"
export TMPDIR="$ENVROOT/tmp" PIP_CACHE_DIR="$ENVROOT/pip-cache" UV_CACHE_DIR="$ENVROOT/uv-cache"
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_CACHE="$HOME/vtc-assets/cache/hf-hub"
export HF_DATASETS_CACHE="$DATA/arrow"
export RUNROOT="$HOME/vtc-runs/block-local-freq-spatial-vtc"
export LOCKFILE="$HOME/VTC-Research/topics/surveys/block-local-freq-spatial-vtc/experiments/assets.lock.json"
mkdir -p "$SRC" "$DATA" "$TMPDIR" "$RUNROOT"
df -h "$DATA" "$TMPDIR"
nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv
```

从包含本计划的项目版本读取锁文件。下段用已从 gpu41 读到真实文件头的镜像，下载固定 revision，按作者发布的 LFS SHA-256 或 Git blob SHA-1 逐个验收。OCRBench 直接读 gpu41 原有快照。服务端对部分带查询参数请求返回过 429，命令沿用固定的原始文件 URL 并对临时 HTTP 故障重试。SHA 不符时保留临时文件用于诊断。先做 Bifocal 时选 `bifocal`，准备 S²Prune 时选 `s2prune`，一次准备两套时选 `all`。

```bash
export ASSET_GROUP=bifocal
"$PY310" - <<'PY'
import hashlib
import json
import os
import subprocess
from pathlib import Path

root = Path(os.environ["DATA"])
groups = {"bifocal": {"OCRBench", "RefCOCO"},
          "s2prune": {"Qwen2.5-VL-7B-Instruct", "MMBench"}}
groups["all"] = groups["bifocal"] | groups["s2prune"]
selected = groups[os.environ["ASSET_GROUP"]]
for asset in json.loads(Path(os.environ["LOCKFILE"]).read_text()):
    if asset["directory"] not in selected:
        continue
    for f in asset["files"]:
        if asset["directory"] == "OCRBench":
            dest = (Path(os.environ["HF_HUB_CACHE"]) / "datasets--echo840--OCRBench"
                    / "snapshots" / asset["revision"] / f["path"])
        else:
            dest = root / asset["directory"] / f["path"]
        existing = dest.is_file()
        if asset["directory"] == "OCRBench" and not existing:
            raise FileNotFoundError(dest)
        src = dest if existing else dest.with_name(dest.name + ".part")
        if not existing:
            dest.parent.mkdir(parents=True, exist_ok=True)
            prefix = "datasets/" if asset["type"] == "dataset" else ""
            url = "https://hf-mirror.com/{}{}/resolve/{}/{}".format(
                prefix, asset["id"], asset["revision"], f["path"])
            subprocess.run(["curl", "-4", "-fL", "--retry", "4", "-o", str(src), url], check=True)
        if src.stat().st_size != f["bytes"]:
            raise ValueError(f"size mismatch: {src}")
        if "sha256" in f:
            h, expected = hashlib.sha256(), f["sha256"]
        else:
            h, expected = hashlib.sha1(), f["git_blob"]
            h.update(("blob " + str(f["bytes"]) + chr(0)).encode())
        with src.open("rb") as stream:
            for chunk in iter(lambda: stream.read(2**20), b""):
                h.update(chunk)
        if h.hexdigest() != expected:
            raise ValueError(f"hash mismatch: {src}")
        if not existing:
            src.rename(dest)
        print(dest, h.hexdigest(), flush=True)
PY
```

## Bifocal 环境与数据入口

在新的专属目录执行一次以下步骤。项目的两个方法可分别准备；Bifocal 只需清单中的 RefCOCO 与已缓存的三项资产。Python 3.12 匹配评测包的安装元数据。LLaVA 的项目依赖声明属于旧环境，按 Bifocal README 的 `--no-deps` 装入 LLaVA；评测器安装时使用 Bifocal 的 constraints 保持 Torch/Transformers 各项版本。lmms-eval 锁 sentencepiece 0.1.99，Python 3.12 下需具备 CMake 与 C++ 工具链来构建源码包。

```bash
git clone https://github.com/EIT-NLP/Bifocal.git "$SRC/Bifocal"
git -C "$SRC/Bifocal" checkout --detach e50d76571ac933e641d8259f0f5e6c80953d9d85
git clone https://github.com/EvolvingLMMs-Lab/lmms-eval.git --branch v0.3.4 --depth 1 "$SRC/lmms-eval"
test "$(git -C "$SRC/lmms-eval" rev-parse HEAD)" = a863517758764b2da7be0b5649d68fa744ab73e6
git clone "$HOME/vtc-envs/fourier-llava/src/LLaVA" "$SRC/LLaVA"
git -C "$SRC/LLaVA" checkout --detach c121f0432da27facab705978f83c4ada465e46fd

"$UV" python install 3.12
"$UV" venv --seed --python 3.12 "$ENVROOT/bifocal"
source "$ENVROOT/bifocal/bin/activate"
cd "$SRC/Bifocal"
python -m pip install -r requirements.txt
python -m pip install --no-deps -e "$SRC/LLaVA"
python -m pip install -c requirements.txt -e "$SRC/lmms-eval"
python -m pip install --no-deps -e .
bash install.sh
bash install.sh check
python -c 'import torch,transformers; from bifocal.models.llava_bifocal import LlavaBifocal; print(torch.__version__, transformers.__version__)'
```

**在专用评测器 checkout 绑定本地数据。** gpu41 当前用户无 HF token，而 OCRBench 的原 YAML 主动要求 token。下面只把两个任务的数据来源指向已验哈希的公开 parquet；原 split、任务名、图像/问题预处理、模型参数与评分函数均沿用 v0.3.4。RefCOCO 的变更写入独立的 testA YAML，保留其他 split 的模板。该步骤需在干净的专用评测器 checkout 上执行一次。验收时保存完整 diff。

```bash
python - <<'PY'
import os
from pathlib import Path
tasks = Path(os.environ["SRC"]) / "lmms-eval/lmms_eval/tasks"
ref = Path(os.environ["DATA"]) / "RefCOCO/data/testA-00000-of-00001.parquet"
ocr = (Path(os.environ["HF_HUB_CACHE"]) / "datasets--echo840--OCRBench/snapshots"
       / "92a54bd1384387c178d5a07140a2d85e0a3d12e1/data/test-00000-of-00001.parquet")
for name, split, file in [("refcoco/refcoco_bbox_rec_testA.yaml","testA",ref),
                          ("ocrbench/ocrbench.yaml","test",ocr)]:
    p = tasks / name
    s = p.read_text()
    assert file.is_file() and "dataset_path: parquet" not in s
    binding = f'dataset_path: parquet\ndataset_kwargs:\n  data_files:\n    {split}: "{file}"\n'
    if split == "testA":
        s = s.rstrip() + "\n" + binding
    else:
        old = "dataset_path: echo840/OCRBench\ndataset_kwargs:\n  token: True\n"
        assert s.count(old) == 1
        s = s.replace(old, binding)
    p.write_text(s)
PY
git -C "$SRC/lmms-eval" diff -- lmms_eval/tasks/refcoco lmms_eval/tasks/ocrbench
```

**运行官方脚本。** 模型路径最后一级须含 `llava`，以进入原版 LLaVA 加载分支。CLIP 配置以 `openai/clip-vit-large-patch14-336` 查找视觉塔，下面为同一用户的专用 hub 建立指向已校验分片的固定 revision 映射，避免依赖网络或旧缓存的 `refs/main`。

```bash
export MODEL_PATH="$HOME/vtc-assets/models-by-rev/liuhaotian/llava-v1.5-7b@4481d270cc22"
CLIP_REV=ce19dc912ca5cd21c8a653c79e251e808ccabcd1
CLIP_HUB="$DATA/bifocal-hub/models--openai--clip-vit-large-patch14-336"
mkdir -p "$CLIP_HUB/snapshots" "$CLIP_HUB/refs"
ln -sfn "$HOME/vtc-assets/models-by-rev/openai/clip-vit-large-patch14-336@ce19dc912ca5" "$CLIP_HUB/snapshots/$CLIP_REV"
printf '%s' "$CLIP_REV" > "$CLIP_HUB/refs/main"
export HF_HUB_CACHE="$DATA/bifocal-hub" HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${GPU_UUID:?select an idle GPU UUID}" NPROC=1
cd "$SRC/Bifocal"
B_RUN="$RUNROOT/bifocal-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$B_RUN"
touch "$B_RUN/smoke.start"
bash scripts/smoke.sh 2>&1 | tee "$B_RUN/smoke.log"
(cd results/smoke && find . -type f -newer "$B_RUN/smoke.start" -print0) > "$B_RUN/smoke.files0"
test -s "$B_RUN/smoke.files0"
tar -C results/smoke --null -T "$B_RUN/smoke.files0" -cf "$B_RUN/smoke.tar"
sha256sum "$B_RUN/smoke.tar" > "$B_RUN/smoke.sha256"
git -C "$SRC/lmms-eval" diff > "$B_RUN/evaluator-data-paths.diff"
python -m pip freeze > "$B_RUN/environment.txt"
for b in 576 128; do
    OUTPUT="$B_RUN/budget$b" bash scripts/eval.sh "$b" ocrbench,refcoco_bbox_rec_testA 2>&1 | tee "$B_RUN/budget$b.log"
done
```

smoke 的两组样本由作者脚本写入 `$SRC/Bifocal/results/smoke/`。正式运行另存上面的 Run 路径。OCRBench YAML 设 `max_new_tokens=128`、贪心、1 beam；REC 继承模板及模型默认生成设置。两任务各按自己原有的配置运行。

## S²Prune 环境与作者命令

在新 shell 执行“公共路径与下载”，把下载代码首行改为 `export ASSET_GROUP=s2prune`。直接使用 gpu41 已有的 CPython 3.10.18；选择 cu121 版本的 Torch，配套 torchvision 0.19.1 用于 Qwen 图像处理。这一环境独立于 Bifocal。

```bash
git clone https://github.com/yuanyuanjia71-spec/S2Prune.git "$SRC/S2Prune"
git -C "$SRC/S2Prune" checkout --detach de3e6d497bc03e286c29fd79a3e443d76864a140
"$UV" venv --seed --python "$PY310" "$ENVROOT/s2prune"
source "$ENVROOT/s2prune/bin/activate"
cd "$SRC/S2Prune"
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install -e .
python -m unittest discover -s tests -v
export MODEL_PATH="$DATA/Qwen2.5-VL-7B-Instruct"
export CUDA_VISIBLE_DEVICES="${GPU_UUID:?select an idle GPU UUID}"
S_RUN="$RUNROOT/s2prune-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$S_RUN"
export S_RUN
python - <<'PY'
from pathlib import Path
from io import BytesIO
import os
import pyarrow.parquet as pq
from PIL import Image
f = Path(os.environ["DATA"]) / "MMBench/en/dev-00000-of-00001.parquet"
pf = pq.ParquetFile(f)
assert pf.metadata.num_rows == 4329
row = next(pf.iter_batches(batch_size=1, columns=["image"])).to_pylist()[0]["image"]
Image.open(BytesIO(row["bytes"])).convert("RGB").save(Path(os.environ["S_RUN"]) / "smoke.png")
PY
python scripts/smoke_test.py --model-path "$MODEL_PATH" --image "$S_RUN/smoke.png" --device cuda:0 2>&1 | tee "$S_RUN/smoke.log"
python -m pip freeze > "$S_RUN/environment.txt"
python scripts/evaluate.py --model-path "$MODEL_PATH" --dataset MMBench \
    --data-root "$DATA/MMBench" --split dev --mmbench-lang en --budget 64 \
    --device cuda:0 --output-dir "$S_RUN/mmbench_en_b64" 2>&1 | tee "$S_RUN/mmbench_en_b64.log"
```

完成后读取 `summary.json`、`run_config.json`、`per_sample.csv`，核 4,329 个唯一 ID、576→64 实发数和逐题得分。正式表对齐方式见[实验计划](PLAN.md)。
