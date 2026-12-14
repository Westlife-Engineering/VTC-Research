# E005 代码接入与 gpu41 环境复用

本页记录 Tier 2 已核对的源码路径和执行端接入步骤。新工作树和服务器命令需按 [E005 计划](PLAN.md) 的授权范围执行。启动前先核对从 GitHub 拉取的 E005 提交和既有工作树的实时状态。

## 1　目录和依赖

| 用途 | 位置和要求 |
| --- | --- |
| 运行工作树 | `~/VTC-Research-routing-e005`。E005 的代码修改、运行配置和可提交产物在这里整理。 |
| 新私有根 | `~/VTC-Research-routing-e005/.tmp/e005`。存 E005 的快照、配置、锁、正常特征库、缓存、预测、日志和逐图审计。仓库忽略 `.tmp/`。 |
| 历史证据 | `~/VTC-Research-routing/.tmp/ivr`。在这条原路径只读核验模型文件清册、冻结输入、旧校准和测试预测。保留原先的路径和哈希。 |
| 7B 原版模型 | `~/vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct`，Hugging Face revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`。核对实际配置、processor、tokenizer、index 和五个 safetensors 分片。 |
| 上游源码 | `~/vtc-assets/baseline-sources/gpu41-official/S2Prune`，commit `de3e6d497bc03e286c29fd79a3e443d76864a140`。复用已有兼容补丁，核对清单中的补丁和实际导入的 `s2prune` 三个模块。 |
| 推理与分析 | 推理 Python 为 `~/vtc-envs/block-local-official/s2prune/bin/python`，历史记录为 Python 3.10.18、torch 2.4.1+cu121、transformers 4.49.0、Pillow 10.4.0。历史 `extra` 提供 scipy 与 NVML 等补充路径。上一轮分析环境位于旧根的 `analysis/bin/python`，工具环境位于旧根的 `tools/bin/python`。首轮现场保存实际 import 路径、版本和 freeze。 |
| 三库输入 | 只读取旧根 `inputs/{VisA,MVTec,KSDD2}.json` 与 `7B-texts.json`。图与掩码路径由冻结 manifest 内的绝对路径定位。VisA 20220922 保留作者 1cls 及隔离项，MVTec AD 2019 和 KSDD2 沿用旧版训练/测试与去重结果。 |

检查依据为[模型、数据与环境资产清单](../E003-industrial-quality/results/assets.lock.json)及[资产说明](../../ASSETS.md)。旧工业锁和 SDPA 锁可作来源证据。E005 另外生成自己的运行配置、数据角色清单和快照指纹。比较源文件字节数与 SHA-256，校对输入 manifest 与提示，运行时核对图像字节和尺寸。遇到文件或依赖差异时，先写明归因，再按计划走兼容修复及同图回归。

**环境重定向。** 上一轮的 [environment.sh](../../environment.sh) 在导入时将 `R` 固定为当前目录的 `.tmp/ivr`，还会将临时文件和模型缓存一起指到此处。E005 使用显式新私有根和独立的历史根变量。旧 [driver.py](../../shared/driver.py) 含上轮截止时间，且 worker 的 `PYTHONPATH` 会被替换成快照、`R/extra` 和上游路径。旧 [sdpa.py](../E004-deployment-cost/sdpa.py) 校验历史提交、引擎字节和臂集合。旧 [backend_score.py](../E004-deployment-cost/backend_score.py) 依赖上述历史设计与父 Run。因此按其逻辑实现 E005 入口及评分衔接，保留 E001–E004 源文件与锁原件。worker 实际导入的 E005 文件需随快照传递并验哈希。

## 2　授权后可运行的预检

以下 Bash 从已同步并核对的 gpu41 工作树运行，**unverified**。该片段映射历史文件、生成新的 SDPA 引擎快照、读版本并运行选择器的 CPU 测试。按 [PLAN.md](PLAN.md) 的参数调用 `"$PY" "$E5/worker.py"`，显式路径将 E005 入口与历史 `shared.worker` 区分开。

```bash
cd "$HOME/VTC-Research-routing-e005"
set -euo pipefail
umask 077
git status --short --branch
git rev-parse HEAD
export R="$PWD/.tmp/e005" E005_HISTORY="$HOME/VTC-Research-routing/.tmp/ivr"
export T="$PWD/topics/projects/industrial-visual-routing" DATA="$HOME/vtc-assets/block-local-official"
export SRC="$HOME/vtc-assets/baseline-sources/gpu41-official/S2Prune"
export PY="$HOME/vtc-envs/block-local-official/s2prune/bin/python"
export E5="$T/experiments/E005-divprune-anomaly-routing"
export E3="$T/experiments/E003-industrial-quality" E4="$T/experiments/E004-deployment-cost"
export TMPDIR="$R/tmp" HF_HOME="$R/hf" XDG_CACHE_HOME="$R/cache"
export PIP_CACHE_DIR="$R/pip-cache" UV_CACHE_DIR="$R/uv-cache" MPLCONFIGDIR="$R/mpl"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR" "$HF_HOME" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$R/code" "$R/inputs" "$R/public"
for asset in inputs/{VisA,MVTec,KSDD2,7B-texts}.json public/model.log; do
    test -r "$E005_HISTORY/$asset"
    if [[ -L "$R/$asset" ]]; then
        test "$(readlink -f -- "$R/$asset")" = "$(readlink -f -- "$E005_HISTORY/$asset")"
    else
        ln -sT -- "$E005_HISTORY/$asset" "$R/$asset"
    fi
done
SNAP=$(mktemp -d "$R/code/e005.XXXXXXXX")
export SNAP
mkdir "$SNAP/shared" "$SNAP/e005"
cp -- "$T"/shared/*.py "$SNAP/shared/"
cp -- "$E5"/*.py "$SNAP/e005/"
export PYTHONPATH="$SNAP:$T:$E3:$E4:$E005_HISTORY/extra:$SRC"
CUDA_VISIBLE_DEVICES='' "$PY" -B - <<'PYCODE'
import json
import os
from pathlib import Path
from sdpa import variant

snapshot = Path(os.environ["SNAP"])
engine = snapshot / "shared" / "engine.py"
text, patch = variant(engine)
history = Path(os.environ["E005_HISTORY"])
historical = json.loads((history / "inputs" / "backend-protocol.json").read_text())
assert patch == historical["protocol"]["patch"], "SDPA variant differs from the archived patch"
engine.with_suffix(".unmodified").write_bytes(engine.read_bytes())
engine.write_text(text, encoding="utf-8")
(snapshot / "sdpa-patch.json").write_text(json.dumps(patch, indent=2) + "\n")
PYCODE
git -C "$SRC" rev-parse HEAD
git -C "$SRC" diff --stat
df -h "$R"
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
CUDA_VISIBLE_DEVICES='' "$PY" -B - <<'PYCODE'
import os
import sys
from pathlib import Path
import PIL
import scipy
import torch
import transformers
from shared import engine

assert Path(engine.__file__).resolve() == Path(os.environ["SNAP"]).resolve(strict=True) / "shared" / "engine.py"
engine.check_upstream()
print(sys.version, torch.__version__, torch.version.cuda, transformers.__version__, PIL.__version__)
print(torch.__file__, transformers.__file__, scipy.__file__, engine.__file__)
PYCODE
CUDA_VISIBLE_DEVICES='' "$PY" -B -m pip freeze > "$SNAP/pip-freeze.txt"
CUDA_VISIBLE_DEVICES='' "$PY" -B -m unittest discover -s "$E5" -p 'test_*.py' -v
CUDA_VISIBLE_DEVICES='' "$PY" -B "$E5/preflight.py"
```

历史 `shared` 是普通 Python 包，故快照包含 `__init__.py` 和其他 `shared` 模块。`sdpa.variant` 从 E004 路径导入，依赖同目录 `timing_health` 和 `segment_scope`。片段只从历史后端锁读取补丁校验信息，最终只写新快照。已核对本地 `shared/engine.py` 的 SHA-256 为 `e633f50ad374425da6f074cd9bde4b60abb8c45878db60cb4f9d39c64157706b`，并在内存用原 `variant` 生成 SDPA 引擎，SHA-256 为 `e23032709d8bfe96d19b90c5337d96b9a5578123aabd62bbd9de16df1388856b`。执行端另外核对历史原件和实际 import 路径。

`$E5` 指向 E005 工作树中实验目录，使 `protocol.py` 能通过相对路径读取 E003 的资产锁。派发前保存 `$SNAP/e005/` 的代码哈希，校验 `$E5` 入口与所存版本一致。每组 worker 继承相同的 `R`、`SNAP` 和 `PYTHONPATH`，CLI 调度器负责分发、整合、逐项核对最终统计。续跑沿用最初的快照、配置和校验值，代码发生兼容性修复时另存受影响运行的快照与原因。

旧 `shared.specs.manifest` 与 `Engine.check_upstream` 会通过 `R` 找输入，以上逐文件映射均用于读取。若复用旧 worker 的 `table`，它还会读取各库的 `*.blocks.json`，即使 E005 的臂不使用块策略。可去掉这一不适用的读取，或按需单文件映射。新配置、预测、日志与缓存始终写在 E005 私有根。

## 3　接入选择器和正常库

1. **输入固定。** 复用 [Engine.prepare](../../shared/engine.py#L213) 的 RGB 图、`direct` 几何和原处理器，以 `672×672` 得 576 个视觉格。单图单请求、BF16 冻结模型、种子 42。参考 [SDPA 变体](../E004-deployment-cost/sdpa.py#L34) 显式传入 `attention_implementation="sdpa"`，逐层核对视觉/文本的 SDPA 实现，沿用显式因果掩码、完整词表投影和原三轴 M-RoPE。
2. **按类固定正常库。** 从冻结清单按 E005 规则选择 `official=train,split=dev,gold=0` 的正常图。按 `(source, category)` 建库，同样经过 `Engine.prepare`，使用 `p.visual_tokens` 即 merger 后、语言首层之前的张量。worker 每个分片按类构建并在内存共享给 AN、ST、DY，记录库张量哈希、参考图 ID、组 ID、图像哈希、形状和 dtype。汇总时同库同类的分片和阶段应对齐参考清单和指纹，出现差异先核查。正常库、开发评测、校准和测试在图像组及已知重复图层面隔离。KSDD2 的开发评测排除参考库的整个对应图像组。执行端如改用可重建的本地缓存，记录模型与预处理版本，并核对相同 dtype 和张量字节。
3. **薄接入点。** 沿用 [Engine.entry / prefill](../../shared/engine.py#L262) 的 depth=0 路径。V 臂直接调用历史选择器，其他压缩臂将 `method`、`lam`、同产品 `bank` 和 `p.visual_tokens` 传给 [selector.py](selector.py) 的 `select(x, k, method, lam=0., bank=None)`。D 沿用原 576 行路径，V/AN/ST/DY/SP 为 192 行。类别用于寻址正常库，掩码、异常标签、阈值和测试分数只供评分。保留贪心选取顺序供审计，将选出的 ID 按原图行序排序后送入模型。原位置信号、文本和特殊 token 随 `keep_positions` 保留。断言 192 个索引唯一且在 0–575 内，28 层均按本臂长度运行。记录原视觉指纹、所选索引、位置、候选分数和输出 JSONL。同一作业内共用当前图的视觉塔输出，各臂以新建的 KV 状态前向。
4. **功能回归。** KSDD2 开发小试从本轮新运行中的 V 核对 ST/DY/SP 在 `λ=0` 时的选点、位置、生成 ID 和候选分数。复核 D/V 的 `image_grid_thw`、576/192 视觉 token、首层及后续长度、提示、实际后端。历史同图核验在校准阶段先抽样匹配旧 SDPA 的 D/V，开发小试与旧同图样本交集可以为空。首批记录分片起止时间、逐图进度与峰值显存，供现场调度使用。

## 4　评分、旧对照与产物

- 缺陷提示固定为 `Does this image show a defective product or surface? Answer yes or no only.`。使用 [Engine.decode](../../shared/engine.py#L411) 的首生成位置候选 log-softmax（Yes 9454、No 2753），记录全精度分差 `s = logP(Yes) - logP(No)`。沿用 32 ID 上限和 [scoring.defect](../../shared/scoring.py#L61) 自然回答核验规则。排序、校准报警和自然回答分别计分。
- 用 [cutoff / calibrate](../../shared/scoring.py#L78) 在各库、各类别、各方法的正常校准集分别浮点取第 `ceil(0.95*n)` 个秩统计量，测试用原始精度的 `s > cutoff`。同时报校准同分、测试实际误报率、TP/FP 与分母，测试实际误报率可能偏离目标 5%。对测试逐图配对，按类别及图像组重采样，并保留救回与新增漏检/误报。使用 [E003 分析约定](../E003-industrial-quality/ANALYSIS.md) 中已有口径做同协议对比。微小缺陷门槛沿用冻结 manifest，真值掩码用于离线覆盖诊断。
- **D/V 随本轮各阶段重跑**，E005 主表使用本轮预测、校准和测试。历史 SDPA 记录 `sdcal7`、`sdtest7` 和 `sdscore7` 供回归查验。校准阶段选同图配对核对实际后端与掩码路径、输入和提示、模型与处理器、精度、格点几何、选点、位置和候选分数。对照回执记录抽样 ID、父 Run 和源文件哈希，发现差异先定位原因。E003 eager 数值仅为另一历史设置的参照。[上轮运行记录](../../results/runs.csv) 核对 E004 时按类别等权，E005 主裁决按图计算误报和召回。
- DY 仅在校准阶段额外保留已选 0、32、64、191 格时的多样性向量，已选格填零，汇总按选取顺序剔除。评分器从 AN 逐图提取 A_max，校验 ST、DY 的异常图一致性。A_max 仅出现在离线分数、独立校准和配对统计中，派发器不要补跑此臂。
- 每条私有预测含 `(source, split, sample_id, arm)`、标签与组 ID、prompt/图/特征指纹、预算、选点、候选分数及生成记录。按逻辑分片做完整 ID/臂集合、有限分数和无重复检查，再原子标记完成。运行配置与快照指纹吻合的分片才可续用。记录环境、GPU UUID、硬件开销、父 Run、失败与重试。大件在执行端保留可回读位置、字节与 SHA-256，Git 仅登记 E005 轻量实现、锁定配置、报告、可核对汇总和运行登记。
