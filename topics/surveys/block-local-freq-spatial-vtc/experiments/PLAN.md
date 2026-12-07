# gpu41 · 按作者发布版本复现 Bifocal 和 S²Prune

**目标。** 在 gpu41（RTX 3090，24 GiB/卡）上运行两份官方实现，用可公开本地打分的完整 split 对照论文对应行。两项研究各自绑定宿主、预算定义、预处理、prompt 和评分器。首批覆盖三个公开任务；论文整表涉及的其他基准列为扩展范围。当前任务授权为服务器只读核查和公开资料检索，执行里程碑 `not-run`。[资产清单](ASSETS.md) · [参考命令](RUNBOOK.md)

## 执行边界与 Agent 自主空间

为避免过细的流程约束拖慢执行，本计划只锁死科学底线，其余操作细节由执行 agent 按现场环境与空闲卡况自主决定：

- **必须守住的底线**：① 使用锁定的模型/数据 revision 与完整 split；② 保持论文对齐的剪枝算法、prompt、预处理与官方评分器；③ 保留逐题原始预测、最终 `git diff`、`pip freeze`、实际执行命令、硬件/卡数配置与指标核对结果。
- **执行 agent 可自主调整的范围**：
  - **顺序与并行**：不必固定“先 Bifocal 后 S²Prune”，可在 CPU 阶段并行准备环境与数据，按空卡情况谁先就绪先跑谁，或用多卡并行跑不同任务、预算档与样本分片。
  - **资源与卡数**：质量评测默认多卡并行提速（Bifocal）或双卡防 OOM（S²Prune）；延迟测量保持单卡独占，**若单卡测速触发 OOM 直接跳过，不阻塞质量复现**。
  - **环境与最小代码适配**：依赖版本号与 `RUNBOOK.md` 命令均为参考基线。遇到编译失败（如 Python 3.12 下 `sentencepiece`）、依赖冲突、双卡模型切分、本机 dense 对照、数据分片合并或非交互选卡调度时，agent 可直接修改环境配置或编写最小补丁/包装脚本，如实留存 `git diff` 与环境快照即可。
  - **网络、镜像与故障自愈**：下载模型/数据/代码或安装包遇到超时、429 限流或断连时，agent 可自行切换镜像源（如 `HF_ENDPOINT`、ModelScope、GitHub 镜像、PyPI/PyTorch 国内源）、更换下载工具或加断点续传/并发/重试参数，或复用本机已有缓存——**只要最终文件的大小与 `assets.lock.json` 哈希 / Git commit SHA 校验一致即可**。遇到任务中断、临时缓存占盘等常见工程异常，可自行续跑、清理本任务临时缓存并换卡重试。

## 先准备环境、模型和数据集

gpu41 已拉取仓库并核过已有资产。准备阶段使用 CPU 和磁盘，两套方法可分开或并行准备，无需等 GPU 空闲。

| 准备项 | Bifocal | S²Prune |
| --- | --- | --- |
| 环境 | 建独立虚拟环境（参考 Python 3.12、Torch 2.11.0、Transformers 4.54.0、LLaVA、lmms-eval v0.3.4），执行 decoder patch 检查。**注意**：Python 3.12 构建 `sentencepiece==0.1.99` 或 Torch 2.11.0 搭旧版 LLaVA `--no-deps` 可能报错，agent 可按需调整 Python/依赖版本并记录差异。 | 用已有 CPython 3.10.18 建独立环境（参考 Torch 2.4.1 cu121、torchvision 0.19.1、Transformers 4.49.0），运行 CPU 单元测试。 |
| 模型 | 复用已校验的 LLaVA-1.5-7B 和 CLIP-L/14@336，将视觉塔绑定到本地快照。 | 下载 Qwen2.5-VL-7B-Instruct 的五个权重分片及配置、tokenizer、processor，约 16.60 GB。 |
| 数据集 | 复用已有 OCRBench test（1,000 题），补 RefCOCO testA（约 130 MB），将两个任务绑定到本地 parquet。 | 补 MMBench 英文 dev（约 97 MB），核对 4,329 行，保留作者 loader 所用的 `en/` 目录结构。 |

参考命令见 [RUNBOOK.md](RUNBOOK.md)（非强制，agent 可改为非交互脚本），资产版本与哈希锁见 [ASSETS.md](ASSETS.md)。

## 实验一：Bifocal

采用 `EIT-NLP/Bifocal` 的 LLaVA-1.5-7B 发布路径。在 CLIP-L/14@336 的 576 个 patch 上做粗细粒度选择，作者插件走 batch 1、FP16 模型、LLM SDPA、`vicuna_v1` 模板，任务 YAML 提供生成参数（插件取出 `until`，按 EOS 和生成上限停止）。隔离环境安装原版 Llama decoder patch；每个预算使用独立进程与独立输出目录。[作者插件](https://github.com/EIT-NLP/Bifocal/blob/e50d76571ac933e641d8259f0f5e6c80953d9d85/bifocal/models/llava_bifocal.py) · [预算实现](https://github.com/EIT-NLP/Bifocal/blob/e50d76571ac933e641d8259f0f5e6c80953d9d85/bifocal/config.py)

1. **作者 smoke。** 运行 `scripts/smoke.sh`（单卡即可），分别以 576 和 128 档读 RefCOCO testA 前八条表达式，验证补丁、模型类、视觉塔和逐题输出。
2. **第一批论文结果（优先多卡数据并行）。** 两档分别跑完整 `ocrbench` 与 `refcoco_bbox_rec_testA`。官方 `scripts/eval.sh` 原生支持 `NPROC`（底层 `lmms-eval` / `accelerate` 数据并行），质量评测有几张空闲 3090 就按实际卡数设 `NPROC`（也可同时把 `576` 与 `128` 分到不同卡并行跑）。576 为原模型；128 是前 16 层各 224 行、后 16 层各 32 行的层平均。OCRBench 完整 1,000 题聚合值乘 1,000 转为论文分数；RefCOCO testA 1,975 个区域展开为 5,657 条表达式，以 Acc@IoU≥0.5 对表。
3. **可选单卡延迟测量与扩展。** 如需测延迟/显存，独占 1 张空闲 3090 单独运行并记录 `prefill`/端到端耗时与峰值显存（**如遇 OOM 直接跳过**）。扩复现范围时可沿用同套脚本追加 64、192 档或作者 `general` / `grounding` 组。

| 论文定位与指标 | 原模型 576 | Bifocal 层平均 128 |
| --- | ---: | ---: |
| v2 表 1，OCRBench，总分 / 1000 | 314 | 262 |
| v2 表 2，RefCOCO testA，Acc@0.5（%） | 64.4 | 66.4 |

以上是 `primary-paper` 对账目标。留存有效样本数、原始预测、作者 scorer 输出、同题差值与分差定位。历史 Fourier 评分修正可作单独诊断，本表保留作者协议原分。[原文 v2 表 1](https://arxiv.org/pdf/2610.18399v2#page=10) · [表 2](https://arxiv.org/pdf/2610.18399v2#page=11) · [RefCOCO 预处理与评分](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/a863517758764b2da7be0b5649d68fa744ab73e6/lmms_eval/tasks/refcoco/utils_rec.py) · [OCRBench 计分](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/a863517758764b2da7be0b5649d68fa744ab73e6/lmms_eval/tasks/ocrbench/utils.py)

参考显存：Bifocal v2 附录 H 表 10 在 TextVQA 报告原模型和 128 档峰值显存为 **13.5 / 13.4 GiB**（[原文表 10](https://arxiv.org/pdf/2610.18399v2#page=28)），24 GiB 3090 余量充足。

## 实验二：S²Prune

基于作者的 Qwen2.5-VL-7B-Instruct 加载器、`scripts/smoke_test.py` 与 `scripts/evaluate.py`。固定 672×672、576 个初始视觉 token、BF16、eager attention、seed 42。第 0 层读完整序列后物理删除未选 token；记录保留顺序、区域配额及 M-RoPE/缓存对齐。正式评测生成上限 1,024。[发布配置](https://github.com/yuanyuanjia71-spec/S2Prune/blob/de3e6d497bc03e286c29fd79a3e443d76864a140/configs/qwen2_5_vl_7b.json) · [推理实现](https://github.com/yuanyuanjia71-spec/S2Prune/blob/de3e6d497bc03e286c29fd79a3e443d76864a140/s2prune/qwen.py)

1. **防 OOM 双卡策略与真实长度摸底。** `Qwen2.5-VL-7B` BF16 权重约 15.5 GiB，叠加 `eager` attention 与 `max_new_tokens=1024` 在单张 24 GiB 3090 上余量较紧。因此 **质量评测优先采用双卡模型并行（2×RTX 3090 分摊模型权重，目的为避免 OOM）**。由于上游 `evaluate.py` 默认单卡 `--device cuda:0`，授权执行 agent 核查 `s2prune/qwen.py` 并做最小本地适配（如 `device_map="auto"` 与跨卡张量对齐，保存 `git diff` 并校验剪枝索引/输出一致）。先跑 CPU allocator tests 与单图四预算 smoke（32 / 64 / 128 / 192），再额外用真实生成上限（`max_new_tokens=1024`）跑少量样本摸底峰值显存与耗时。
2. **第一批论文结果（含本机 dense 对照）。** 在完整 MMBench 英文 dev（4,329 行）上跑两组对照：
   - **剪枝臂（`B=64`，5×5）**：沿用作者默认 prompt、贪心生成、图片解码与选项解析，对标论文 Qwen-7B 表 1 的 **84.6%**（`primary-paper`，[原文表 1](https://arxiv.org/pdf/2609.01224v1#page=6)）。
   - **本机 dense 对照臂**：因发布 CLI 仅接受四个剪枝预算，授权执行 agent 复用同一加载/预处理/prompt/解码/评分路径补跑本机 dense（576 token 不剪枝）并留存代码 diff，用于归因分差（区分环境/数据差异与剪枝逻辑差异）。
   - 若空闲卡充裕（如 4/6/8 卡），agent 可同时起多组双卡进程并行跑不同臂（dense 与 `B=64` 并发，或按样本索引分片并行后按 4,329 个唯一 ID 合并校验无重无漏）。
3. **单卡延迟测量（可选，OOM 直接跳过）与扩展。** 若测论文表 3 对应的本地 RTX 3090 延迟（`prefill_ms` 等），**必须保持单卡独占（1×RTX 3090）**，标作 RTX 3090 本地结果（作者表 3 为单卡 RTX 5090）。**若单卡实测或显存摸底触发 OOM，直接跳过延迟测量任务，记录 OOM 报错与峰值显存即可，不阻塞质量复现。** 后续扩展可在同一英文 dev 追加 32 / 128 / 192 档或其他任务。[数据加载](https://github.com/yuanyuanjia71-spec/S2Prune/blob/de3e6d497bc03e286c29fd79a3e443d76864a140/s2prune/data.py) · [评分实现](https://github.com/yuanyuanjia71-spec/S2Prune/blob/de3e6d497bc03e286c29fd79a3e443d76864a140/s2prune/metrics.py) · [效率表 3](https://arxiv.org/pdf/2609.01224v1#page=8)

## 如何验收

gpu41 可按[后台调度与 CLI agent 交接](../../../../protocols/reproducibility.md#后台调度与-cli-agent-交接)灵活推进准备、smoke 与全量评测；出现论文分差时，按[四条复现方法](../../../../protocols/benchmark-evaluation.md#复现结果与论文有差异时)定位原因。

每次执行保存模型、数据、方法、评测器的 revision、全部本地 `git diff`、`pip freeze`、CUDA/驱动、实际使用的卡数与 UUID、有效配置、真实命令、stdout/stderr、逐题预测和聚合输出。每个方法、预算、分片及独立尝试使用独立输出目录（S²Prune 会按已存在 CSV 的样本 ID 跳过题目）。合并或验收前按输入清单检查样本唯一性、数量与指标分母；原始结果留在 gpu41，轻量摘要与证据哈希按仓库规范登记。[评测规范](../../../../protocols/benchmark-evaluation.md) · [复现规范](../../../../protocols/reproducibility.md)

**本轮决策（2026-12-08）。** 首轮复现两个官方基线系统，替代此前拟在 gpu39 做 TRODO 四臂的顺序。资源策略调整为：**Bifocal 质量评测按空卡数多卡并行，S²Prune 质量评测双卡跑防 OOM 并补本机 dense 对照，单卡延迟测量保留单卡且遇 OOM 直接跳过**；放开非核心执行限制由执行 agent 现场统筹。当前仍待获得执行授权并等 gpu41 释放空闲 3090。
