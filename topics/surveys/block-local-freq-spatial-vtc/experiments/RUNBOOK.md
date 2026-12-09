# gpu41 官方复现参考命令

本手册提供参考路径、资产校验脚本和起跑模板，**不是死板脚本**。执行 agent 可根据 gpu41 实时卡况与环境反馈自由调整顺序、改写为非交互后台脚本、并行准备两套环境，或做最小本地代码适配（须保留 `git diff` 与 `pip freeze`）。大文件统一放在用户自己的 `/home`。

## 公共路径与下载

gpu41 已有 `$SRC/{Bifocal,LLaVA,lmms-eval,S2Prune}` 和两套环境。复用时跳过下文的克隆、建环境和安装步骤。`S2Prune/` 已含首轮 dense、双卡与显存补丁，环境以 editable 方式指向该目录。换源时沿用[同一正式目录](../../../../protocols/reproducibility.md#工程执行与现场自愈)。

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

从锁文件下载固定 revision 并逐个校验大小与 SHA-256 / Git blob。下方脚本默认读取 `HF_ENDPOINT` 并开启断点续传（`-C -`），**仅为参考实现**：如遇超时、429 限流或连接中断，执行 agent 可自行切换镜像（如其他 HF 镜像、ModelScope）、更换下载器（`aria2c` / `huggingface-cli` / 并发脚本）或复用服务器已有缓存；克隆 GitHub 仓库或 `pip`/`uv` 安装遇阻时亦可自由换源与重试——**唯一硬要求是最终落盘文件通过 `assets.lock.json` 哈希或目标 commit SHA 校验**。OCRBench 直接读 gpu41 原有快照；先做 Bifocal 时选 `bifocal`，准备 S²Prune 时选 `s2prune`，一次准备两套时选 `all`。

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
            endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
            url = "{}/{}{}/resolve/{}/{}".format(
                endpoint, prefix, asset["id"], asset["revision"], f["path"])
            subprocess.run(
                ["curl", "-4", "-fL", "-C", "-", "--connect-timeout", "30",
                 "--retry", "6", "--retry-delay", "5", "-o", str(src), url],
                check=True,
            )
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

在新的专属目录准备环境。下方以 Python 3.12 + 作者约束版本为例；`lmms-eval v0.3.4` 锁 `sentencepiece==0.1.99` 在 Python 3.12 下需要源码编译，且旧版 LLaVA `--no-deps` 与 Torch 2.11.0 可能存在兼容问题。如遇构建或导入失败，执行 agent 可自行调整 Python 小版本、wheel 来源或兼容依赖，确保 `LlavaBifocal` 和 `install.sh check` 通过并记录 `pip freeze`。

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

**绑定本地模型。** 模型路径最后一级须含 `llava`，以进入原版 LLaVA 加载分支。CLIP 配置以 `openai/clip-vit-large-patch14-336` 查找视觉塔，下面为同一用户的专用 hub 建立指向已校验分片的固定 revision 映射，避免依赖网络或旧缓存的 `refs/main`。

```bash
export MODEL_PATH="$HOME/vtc-assets/models-by-rev/liuhaotian/llava-v1.5-7b@4481d270cc22"
CLIP_REV=ce19dc912ca5cd21c8a653c79e251e808ccabcd1
CLIP_HUB="$DATA/bifocal-hub/models--openai--clip-vit-large-patch14-336"
mkdir -p "$CLIP_HUB/snapshots" "$CLIP_HUB/refs"
ln -sfn "$HOME/vtc-assets/models-by-rev/openai/clip-vit-large-patch14-336@ce19dc912ca5" "$CLIP_HUB/snapshots/$CLIP_REV"
printf '%s' "$CLIP_REV" > "$CLIP_HUB/refs/main"
export HF_HUB_CACHE="$DATA/bifocal-hub" HF_HUB_OFFLINE=1
```

## S²Prune 环境与资产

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
python -c 'import os, pyarrow.parquet as pq; from pathlib import Path; p=Path(os.environ["DATA"])/"MMBench/en/dev-00000-of-00001.parquet"; assert pq.ParquetFile(p).metadata.num_rows == 4329'
```

以上完成环境与资产准备。执行 GPU 实验时使用对应方法的 shell；若已退出，先重新执行首节的公共变量定义，再激活对应环境并恢复下列模型路径。

## Bifocal 的 GPU 实验

先查询空闲卡，按可用卡数直接设置 `CUDA_VISIBLE_DEVICES` 与 `NPROC`（无需交互式输入）。smoke 固定单卡验证；正式质量评测优先多卡数据并行提速，也可把 `576` 与 `128` 分到不同卡组并发运行。如需单独测单卡延迟，再独占 1 卡运行（遇 OOM 直接跳过）。

```bash
source "$ENVROOT/bifocal/bin/activate"
export MODEL_PATH="$HOME/vtc-assets/models-by-rev/liuhaotian/llava-v1.5-7b@4481d270cc22"
export HF_HUB_CACHE="$DATA/bifocal-hub" HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv

# 示例：按实际空闲卡填写（单卡 smoke，多卡正式评测）
export SMOKE_GPU="<idle_gpu_uuid_or_index>"
export EVAL_GPUS="<idle_gpu_1>,<idle_gpu_2>"   # 按实际空闲卡数调整
export EVAL_NPROC=2                            # 与 EVAL_GPUS 数量一致

cd "$SRC/Bifocal"
B_RUN="$RUNROOT/bifocal-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$B_RUN"
touch "$B_RUN/smoke.start"
CUDA_VISIBLE_DEVICES="$SMOKE_GPU" NPROC=1 bash scripts/smoke.sh 2>&1 | tee "$B_RUN/smoke.log"
(cd results/smoke && find . -type f -newer "$B_RUN/smoke.start" -print0) > "$B_RUN/smoke.files0"
test -s "$B_RUN/smoke.files0"
tar -C results/smoke --null -T "$B_RUN/smoke.files0" -cf "$B_RUN/smoke.tar"
sha256sum "$B_RUN/smoke.tar" > "$B_RUN/smoke.sha256"
git -C "$SRC/lmms-eval" diff > "$B_RUN/evaluator-data-paths.diff"
python -m pip freeze > "$B_RUN/environment.txt"
```

核对两档 smoke 产出八题结果后，执行完整评测（agent 也可将 `576` 和 `128` 拆到两组空闲卡并行跑）：

```bash
for b in 576 128; do
    CUDA_VISIBLE_DEVICES="$EVAL_GPUS" NPROC="$EVAL_NPROC" \
        OUTPUT="$B_RUN/budget$b" bash scripts/eval.sh "$b" ocrbench,refcoco_bbox_rec_testA \
        2>&1 | tee "$B_RUN/budget$b.log"
done
```

smoke 的两组样本由作者脚本写入 `$SRC/Bifocal/results/smoke/`。正式运行另存上面的 Run 路径。OCRBench YAML 设 `max_new_tokens=128`、贪心、1 beam；REC 继承模板及模型默认生成设置。

## S²Prune 的 GPU 实验

**资源原则：**
1. **质量评测默认双卡跑（2×RTX 3090）以防 OOM**：先检查 `$SRC/S2Prune/s2prune/qwen.py` 与 `scripts/evaluate.py` 的设备加载方式；如上游仅支持单卡 `--device cuda:0`，由执行 agent 做最小本地适配（如 `device_map="auto"` 并在剪枝层/前向中对齐跨卡张量设备），将完整 diff 存入 `$S_RUN/s2prune-local.diff`。
2. **补跑本机 dense 对照**：复用同一加载、预处理、prompt、贪心解码与评分逻辑，在完整 `MMBench` 英文 dev（4,329 行）上同时产出 `B=64` 与本机 dense 对照（空闲卡足够时可多组双卡并发或按样本分片并发，合并时校验 4,329 个唯一 ID 无重无漏）。
3. **长尾显存摸底**：完成官方 `smoke_test.py`（`max_new_tokens=16`）后，额外用正式上限 `max_new_tokens=1024` 抽测少量样本并记录 `torch.cuda.max_memory_allocated()`。
4. **单卡延迟测量（可选，遇 OOM 直接跳过）**：仅在需要测本地 3090 延迟时独占 1 卡运行；若单卡触发 OOM，记录报错与峰值显存后直接跳过测速任务，不影响质量复现。

```bash
source "$ENVROOT/s2prune/bin/activate"
cd "$SRC/S2Prune"
export MODEL_PATH="$DATA/Qwen2.5-VL-7B-Instruct"
nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv

# 示例：分配 2 张空闲 3090 给质量评测（防 OOM）
export S2_GPUS="<idle_gpu_1>,<idle_gpu_2>"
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

# 1) smoke 与真实长度(1024)摸底：具体设备参数按本地双卡适配方式调整
CUDA_VISIBLE_DEVICES="$S2_GPUS" python scripts/smoke_test.py \
    --model-path "$MODEL_PATH" --image "$S_RUN/smoke.png" --device cuda:0 \
    2>&1 | tee "$S_RUN/smoke.log"
python -m pip freeze > "$S_RUN/environment.txt"
```

确认双卡适配、四预算 smoke 与 `max_new_tokens=1024` 显存摸底通过后，跑完整 `MMBench` 英文 dev 的 `B=64` 与本机 dense 对照（命令参数按双卡适配及可选分片脚本调整，并保存 `git diff`）：

```bash
# 2) 参考入口（上游单卡原形；双卡防 OOM 适配与本机 dense 入口由执行 agent 落盘并保存 diff）
CUDA_VISIBLE_DEVICES="$S2_GPUS" python scripts/evaluate.py --model-path "$MODEL_PATH" --dataset MMBench \
    --data-root "$DATA/MMBench" --split dev --mmbench-lang en --budget 64 \
    --device cuda:0 --output-dir "$S_RUN/mmbench_en_b64" 2>&1 | tee "$S_RUN/mmbench_en_b64.log"
git -C "$SRC/S2Prune" diff > "$S_RUN/s2prune-local.diff"
```

完成后读取 `summary.json`、`run_config.json`、`per_sample.csv`（以及本机 dense 对应输出），核对 4,329 个唯一 ID、576→64 实发数和逐题得分。正式表对齐方式见[实验计划](PLAN.md)。
