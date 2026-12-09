# LLaVA-1.5-13B 复现与 OCRBench 对照计划

目标是检查 LLaVA-1.5 从 7B 换到 13B 后，官方 Fourier-144 相对各自原版的变化是否仍为异形文字识别上升、场景文字问答下降。先校验 GQA，再跑 OCRBench。本轮比较 **576 → 144** 这一对预算和各自的发布权重，结论适用于这两套系统。现有 7B 的五档曲线保留作背景。

交接范围为 **gpu41 的 8 张共享 RTX 3090 中当前空闲的卡、环境与权重准备、冒烟、GQA 双臂、OCRBench 两类题、结果分析及回填**。收到研究者的执行指令后，按此范围跑到分析和回填完成。GPU 卡数、磁盘和墙钟均无额外上限，记录实际占用和耗时。启动前在共享基线上核对实验索引，按 [实验登记工具](../../../../tools/new_experiment.py) 登记新 ID，引用本计划和 E002。留存本次源码改动，Git 提交和推送按各自授权执行。

## 1. 环境、权重与冒烟

- 复用 gpu41 已有的 `/home/zengzx/vtc-envs/fourier-llava/env` 与 E002 的 [装载和兼容配置](../experiments/E002-llava-fourier-budget-sweep/PLAN.md)。已核这套环境为 Python 3.10、PyTorch 2.5.1+cu124、torchvision 0.20.1+cu124、Transformers 4.40.2、Accelerate 0.30.1。代码基线为 LLaVA `c121f0432da27facab705978f83c4ada465e46fd`、Fourier `3e30ffa8dd24fde54f1326cacf217529344f6a16`、lmms-eval `9a895c4424b71c65745cf260c6a6b25b25c3e428`。执行时核实实际导入路径、CUDA 可用性和版本，复用 [E002 锁定的 CLIP](../experiments/E002-llava-fourier-budget-sweep/weights.lock.json) 与数据缓存。需要适配依赖时记录差异。
- 下载原版 `liuhaotian/llava-v1.5-13b@901a44b9113dea67b976e71f58d4e372cf9de81a` 和 Fourier `whyisverysmart/Fourier-LLaVA-v1.5-13B-144@afdc9c9e4fa12d31a00af2eda7ffb8467a3317fe`，按固定 revision 校验配置、分片索引与文件哈希，留存锁表。两份权重约 53 GB（十进制，按文件清单）；原版是 PyTorch 分片，Fourier 是 safetensors 分片。核对模型、projector 和实际使用的视觉塔，检查原生加载器的缺失/多余键。原版不开 Fourier，F144 在 CLIP 后、projector 前用 `reserve=12`，两臂各用独立进程。 [原版快照](https://huggingface.co/liuhaotian/llava-v1.5-13b/commit/901a44b9113dea67b976e71f58d4e372cf9de81a) · [Fourier 文件清单](https://huggingface.co/whyisverysmart/Fourier-LLaVA-v1.5-13B-144/tree/main) · [算子入口](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/llava/monkey_patch.py)

**从 gpu39 的 7B 脚本迁移时，至少核查以下三处。**

| 位置 | 适配与验收 |
| --- | --- |
| [`placement.py`](../experiments/E002-llava-fourier-budget-sweep/placement.py) 与 [`llava_entry.py`](../experiments/E002-llava-fourier-budget-sweep/llava_entry.py) | gpu39 双卡路径固定为 Turing（sm75）和 32 decoder 层。为 Ampere（3090，sm86）加适用的分卡入口，从 13B 配置读取 40 层、40 KV heads、hidden size 5120、head dim 128，更新层映射、KV bytes 和设备检查。默认从两卡切分试起，核对视觉塔、projector、输入和输出头的实际放置，验证跨卡 prefill 和 cached decode。 [13B 配置](https://huggingface.co/liuhaotian/llava-v1.5-13b/blob/main/config.json) |
| [`protocol.py`](../experiments/E002-llava-fourier-budget-sweep/protocol.py) 与 [`pipeline.py`](../experiments/E002-llava-fourier-budget-sweep/pipeline.py) | 现有权重路由和 GQA 论文锚点固定为 7B，正式流水线的双卡调度只接受 2080 Ti。新增独立的 13B 配置或薄封装，给调度器正确的卡组宽度和实测显存余量。保持 7B 原入口可用。记录实际 FP16、SDPA 和 CUDA/TF32 设置，排查运行时加载、张量跨卡与缓存错误。 |
| [`offline_tasks.py`](../experiments/E002-llava-fourier-budget-sweep/offline_tasks.py) 与 [`quality.py`](../experiments/E002-llava-fourier-budget-sweep/quality.py) | GQA 文本与动态取图都要读到锁定的 balanced 子集。OCRBench 原路径按 1,000 题聚合，且要求 ID 连续。筛出 250 题后，按冻结的原始 `doc_id` 集合验收；若框架重编号，保存并校验回原 ID 的映射。固定版 CLI 的 `--limit` 是前缀截取，正式评测用题号清单。复用原生逐题判分函数。 |

两臂沿用 E002 的 336×336 补边、`vicuna_v1`、贪心、batch size 1 与各任务原生解码和评分配置。离线用同一张非方图和少量固定样本，确认两臂像素、题面、真值及同任务解码配置对齐，视觉塔同为 576 个 patch，投影后送入 LLM 实际为 576 / 144 个视觉 token。检查有限 logits、至少一个带 KV 的生成步、非空回答及原生评分。冒烟只用于验通路。当前 13B 在 gpu41 的执行状态为 `not-run`。

## 2. GQA 对齐后接跑 OCRBench

1. **GQA 对账。** 两臂各跑锁定的 [balanced testdev 12,578 题及配套图像](../experiments/E002-llava-fourier-budget-sweep/datasets.lock.json)。核对完整、唯一的样本 ID 及输入对齐，重聚合原生 exact match。以 [Fourier v3 表 3，PDF 第 10 页](https://arxiv.org/pdf/2508.06038v3#page=10) 的 **63.3% 原版、62.7% F144** 为锚点（`primary-paper`，原版行是论文转引），报告原始计数和两臂分别相对锚点的偏差。沿用 E002 的每臂绝对差 **≤2 个百分点** 作为本轮对齐线。超限先核题本、取图、短答提示、预处理、解码、评分、实际 checkpoint 和视觉预算。需要定位迁移回归时可用已缓存的 7B 做同题短跑，修复后复跑受影响单元。若确认结果有效但偏差仍未解释，留档并停在 GQA 对账，反馈具体阻塞。
2. **OCRBench 配对。** GQA 合格后，自动接跑同两臂。使用 E002 同一 [OCRBench v1 test 快照](../experiments/E002-llava-fourier-budget-sweep/datasets.lock.json)，按原始类别选全量 **50 道 Irregular Text Recognition + 200 道 Scene Text-centric VQA**，冻结 250 个原始 `doc_id`。沿用 E002 的原生短语匹配计分、无额外短答后缀。逐题核对顺序、类别、答案与图像标识，保存两臂的原始回答、判分与转移。
3. **执行 agent 自己分析。** 对两类分别报正确数/分母、准确率、相对同规模原版的变化及对→错、错→对，并排比较 7B 与 13B 的压缩差值。7B 的 144 档参照为异形文字 **38→40**（2 道变错、4 道变对），场景问答 **133→117**（24 道变错、8 道变对）。检查 13B 原版的得分是否接近满分，分别找有代表性的改对和改错原图，核对真实标注、预测及评分命中，说明可观察到的漏字、读错位置、措辞或其他差异。必要时用冻结预测做离线评分核查。给出方向是否复现、效应改了多少和证据边界，注明结论受一两题波动影响的情况。 [7B F144 逐类转移](../experiments/E002-llava-fourier-budget-sweep/summaries/847ef2fd3bce1b38/ocrbench-f144-strata.csv)

## 3. 后台、自主排障与收尾

- **每有两张空闲卡，就派发一个已就绪任务。** 用 `tmux` 或等效调度器常驻，动态配对。多对卡空闲时可并行不同臂或不重叠的样本分片，各任务独占分配到的卡，空闲资源变化后接续派发。两卡是默认起点，遇 OOM 可按实际情况用更多空闲卡重新分片。阶段就绪后自动接续。启动和交接时由 agent 核对首批有效输出，稳定后交回后台。
- Agent 自主选卡、调整并发和分片、换下载镜像并校验哈希、修兼容报错、续跑已完成部分之后的任务。记录心跳、样本或分片进度、GPU UUID、真实命令、日志、`git diff`、`pip freeze`、配置和证据哈希。根据下载、加载或样本进度及进程状态判断停滞，避免照搬旧流水线的固定无输出超时。失败或停滞先排障，只复跑受影响单元，保留独立 attempt。持续无法恢复或需要改变科学口径时再汇报。 [执行与恢复规范](../../../../protocols/reproducibility.md)

## 4. 将结果插回已有对比位置

| 已有文档 | 写入位置与内容 |
| --- | --- |
| [E002 结果与验收](../experiments/E002-llava-fourier-budget-sweep/REPORT.md) | 紧挨「历史 gpu39 双卡记录与质量评测」之前，插入同级的 **7B / 13B 质量对照**。GQA 对账表并列论文、本机、差值。OCRBench 表并列两种规模、两类的分母、原版与 F144 的得分及双向转移。标明 13B 来自 gpu41。 |
| [E002 可读报告](../experiments/E002-llava-fourier-budget-sweep/READABLE-REPORT-GPU39.md) | 在 §4.1 的 GQA 对账表后加短对照，在 §5.1 的子类别表和像素分桶之间插入两类题的 7B / 13B 并列比较及代表例；把 13B 明确标为 gpu41 补测。§8 第 2 项随证据更新，保留原 7B 提问及观察。 |
| [课题主要发现](../FINDINGS.md) | 证据验收后，在开头「Fourier 压缩对读字和定位的影响不同」旁补一段带边界的规模结论，并链接到比较表。方向相同、相反或证据不足均按实写。 |

原始预测、样本清单、下载与运行日志放在仓外运行目录，按新实验 ID 登记 Run/attempt、紧凑指标、验收状态和证据定位。250 题切片只填入两类题的比较位置，1000 题 OCRBench 总分表和 gpu39 历史原始运行记录保留原口径。回读核验数据、表格、链接和试验状态，更新实验索引与课题当前状态。最终交付包括**结果解读、已回填的文档位置、证据入口和未解决的异常**。
