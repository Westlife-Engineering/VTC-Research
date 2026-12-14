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

---

## 增量计划（2026-12-09）· gpu41 单卡 RTX 3090 延迟补测

[首轮质量评测](REPORT-GPU41.md)已完成。本轮单独测延迟，Tier 2 已做静态核查，待授权执行，计划不另设 GPU 卡时上限。**以下路径、脚本与改法供参考。** 执行 agent 按实际入口复查，在授权内自行选卡、换源、适配代码、排障和重试。

### 测什么

两组都用原论文数据集、首轮权重与发布预处理，batch 1。每臂独立进程，同组各档在同一张独占 3090 上串行测，相对本组 dense 576 算加速比。两组可随空卡并行，优先分置 NUMA 0（卡 0–3）与 NUMA 1（卡 4–7）。绑核和线程数按现场调整。

| 方法与发布配置 | 主对照与扩展预算 | 论文效率表（dense → 主对照，`primary-paper`） |
| --- | --- | --- |
| [Bifocal 表 10](https://arxiv.org/pdf/2610.18399v2#page=28) · LLaVA-1.5-7B，FP16，LLM SDPA，TextVQA | 576 → 层均 128（前后各 16 层，224→32），另测 192（336→48）、64（112→16） | Prefill 50.36→28.61 ms（1.76×），TTFT 89.32→70.61 ms（1.27×），峰值 13.5→13.4 GiB，FLOPs 8.450→2.458 T |
| [S²Prune 表 3](https://arxiv.org/pdf/2609.01224v1#page=8) · Qwen2.5-VL-7B-Instruct，672²，BF16，eager，POPE | 576 → 64（5×5），另测 192（9×9）、128（8×8）、32（4×4）。第 0 层处理 576 个视觉 token，随后剪枝 | Prefill 56.97→28.66 ms（1.99×），KV 31.50→4.50 MB，FLOPs 8.181→1.596 T。论文用 RTX 5090 |

**多题对照。** TextVQA validation 和 POPE adversarial 各用前 10 题预热，再取固定连续子集（如 100 题），各档共用题号和顺序。每题只生成 1 个 token，Bifocal 对照表 10 的 prefill 和 TTFT，S²Prune 对照表 3 的 prefill。报均值、中位数、P90 和同机加速比。16 / 64 token 长生成留给固定单样本。

**固定输入拆解。** 各从上述子集选 1 题，沿用 [Fourier 单卡方案](../../../projects/fourier-backbone-landscape/history/plans/GPU41-SINGLE-GPU-LATENCY-PLAN.md)与[延迟协议](../../../../protocols/latency-measurement.md)。`probe` 核对设备、实际序列长度、有限 logits、KV 和注意力后端。计时项各预热 20 次、正式 100 次。

- `continuous` 从视觉塔入口到首 logits。`clean` 关闭插桩，从内存 RGB 图与问题到生成返回并同步，固定贪心生成 1 / 16 / 64 token，单 token 耗时近似 TTFT。
- `segments` 拆解首 token 路径（预处理、视觉塔、压缩、投影、LLM prefill），16 / 64 token 再测 decode，TPOT 按后续 N−1 步计。核对各段之和与插桩墙钟、插桩墙钟与同长度 clean 的差值。
- 留存样本、资产 revision 与哈希、命令、diff、环境、卡号/UUID、逐次记录与每秒遥测。按 4×25 次查看中位数漂移。分列 PyTorch 峰值分配和 NVML 整卡采样峰值。FLOPs 按实际模型与逐层图文长度估算，注明计入范围。

**断点续跑。** 按方法、预算、测量模式和生成长度分项保存结果与完成状态，多题对照单独记进度。重启沿用原 Run 目录和各组原卡 UUID，跳过配置一致且已验收的项，继续未跑项。只有中断或受干扰的项重新预热、整项重测，保留原尝试记录。原卡被占时可先跑另一组。实现可参考下文 `launch/case_latency.py`。

### gpu41 现状与执行提示

两套环境和三份权重均在，分段计时与固定长度生成还需适配。首轮启动参数见 `~/vtc-runs/block-local-freq-spatial-vtc/prep/run-quality.sh`，其中启用了离线模式，下载新数据时可另开环境。源码在 `~/vtc-assets/baseline-sources/gpu41-official/`，虚拟环境在 `~/vtc-envs/block-local-official/`。常用缓存未见以下两套数据，镜像可查到对应快照，按需取分片并补记哈希。

**Bifocal · `Bifocal/` + `bifocal` 环境**

- TextVQA 可取 `lmms-lab-encoder/textvqa@9c0699cd19768ac5ab97568f6b3cbac4c0062884` 的 `data/validation-*`（3 片共约 920 MB）。沿用 `textvqa_val` 的问题大小写处理、短答后缀、关闭 OCR 提示及 `vicuna_v1`。首轮 CLIP 专用缓存为 `~/vtc-assets/block-local-official/bifocal-hub`，配合 `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`。
- 环境内 Llama 补丁与作者文件哈希一致。可沿用 `LlavaBifocal` 初始化（已调用 `apply`），逐题设置和清除 query，把词嵌入计入端到端。插件会按长度重排，首轮还加了首题跟踪钩子，固定顺序和 clean 计时可绕开外层循环。
- 压缩档直接调用 `vision_tower.forward`，普通模块钩子可能漏记。可分别计内层 CLIP（压缩档改用 `bmm` 和 softmax 取注意力）、一级选点（有 query 时含全量投影、贪心选择与残差池化）、入选后投影。LLM prefill 可拆为层 0–14、层 15 额外注意力捕获、二次剪枝、层 16–31。前后层 KV 长度不同，按层求和。

**S²Prune · `S2Prune/` + `s2prune` 环境**

- POPE 可取 `lmms-lab-encoder/POPE@4db1276663dfa5eb8ad16a52d24c31a09e470896` 的 `Full/adversarial-*`（单片约 85 MB）。将内嵌图片原字节落盘，按 `id/image_path/question/answer` 组织 manifest。若用默认 test，先筛 `category=adversarial`，`--manifest` 路径会跳过 split 筛选。原生入口也可用 `coco/coco_pope_adversarial.json` 配 `val2014/`，缺图或缺答案会跳题。
- `S2Prune/` 已保留首轮 dense、双卡与显存补丁。单卡用 `cuda:0`，去掉首轮的 `--two-gpu`。先测五档固定 64 token 的单卡峰值，OOM 时记录报错与峰值，跳过受阻项。现有 `smoke_test.py` 只遍历四个剪枝档，生成上限也不保证实际长度。
- S²Prune 并列报告两项耗时。`continuous` 从 `prepare_input` 内的视觉塔入口计至 `greedy_decode` 算出首 logits。`prefill` 沿用 `evaluate.py` 的同步墙钟，只计 `s2prune_prefill`（层 0–27，剪枝档含 ERC、CPU Laplacian 配额、选点及序列和 KV 压缩），用这一项对照表 3 的 1.99×。可选同卡补 576/64 的 SDPA 诊断，主结果用 eager。
- 固定长度时绕过 EOS、识别到 yes/no 和重复后缀三处早停。取到第 N 个 token 即返回，避免原循环再做一次前向。逐次计时可绕开已有 CSV 的跳题逻辑。
- 在 decode 前统计含文本的逐层 KV。发布实现也会压缩第 0 层 KV，按 BF16、28 层、4 个 KV 头、头维 128 推算，仅视觉部分为 31.5→3.5 MiB（`estimate`）。论文 7× 单列参照，实测按缓存张量报告。

**遥测与汇总。** `~/vtc-runs/fourier-llava/single-3090-latency-prep/launch/` 下的 `nvml_status.py sample <UUID>` 每次只采一帧，可由外层循环调用。`review_blocks.py` 依赖 Fourier 的 `E00*/` 目录、attempt/profile/telemetry 字段及 100 次正式记录，可按本轮输出适配。E002 的 `measure.py`、`page_probe.py` 可参考计时逻辑。
