# Fourier-LLaVA-1.5-7B 实验计划

**gpu39 当前执行版本（2026-12-05，Tier 3）。** 完成 §0–5 的四库评测、正式测速和验收后，执行 [§6 RefCOCO validation 增量评测](#6--refcoco-validation-五臂全量定位评测)。本轮停靠和续跑规则见该节开头，机器进展与实测见 [gpu39 运行记录](RUN-REPORT-GPU39.md)。

2026-12-03 · Tier 2 · 待执行。目标是回答固定 336×336 图像输入时，576 → 256 / 144 / 64 / 36 个视觉 token 的五套模型在论文任务、细粒度文字任务及推理成本上分别表现如何。结论归于“权重＋压缩配置”的组合。

首次在 gpu39 部署用 `pipeline.py run --quick` 验两臂的真实生成、两种注意力入口与各测速模式，短跑结果仅用于部署验收。正式分段终点为根模型返回 FP32 logits；报告分别列插桩墙钟减分段和、插桩墙钟减干净墙钟及干净墙钟减分段和。漂移告警取第二项。[固定 Transformers 前向](https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/models/llama/modeling_llama.py)

## 执行顺序与授权

**gpu39 双卡部署。** 对 RTX 2080 Ti 使用 [双卡 FP16 配置](README.md#gpu39--rtx-2080-ti-双卡-fp16)。下文的每臂单卡和单卡测速对应 3090/4090；gpu39 每臂占两张卡、一个进程，五臂测速固定同一对卡。Stage 1 先核验实际层放置、FP16 KV、同页像素与有限 logits，再按原门槛进入全量。Stage 4 独立报告双卡每卡峰值和含跨卡传输的延迟。

| 阶段 | 交付 | 自动放行条件 |
|---|---|---|
| 0 同步与准备 | gpu41 工作副本、独立 venv、离线可读的六套资产与四库数据（含 GQA 双子集）、任务版本清单 | 提交、文件校验与离线首次取图通过，资源满足授权 |
| 1 模型接入与冒烟 | 任意 CWD 离线 prefill+解码验收、五臂实际 token 数、四任务生成和计分记录 | 结构、像素一致性、样本、评分检查通过 |
| 2 论文质量校准 | 两库五臂对账表，优先 Vanilla 和 Fourier-144 | 首对通过预登记门槛，再补三臂；全矩阵通过后进入补测 |
| 3 额外质量补测 | DocVQA、OCRBench 两库五臂及逐题诊断 | 覆盖率、输入一致性、原生分数重聚合通过 |
| 4 效率 | 五臂 FLOPs（含漏计项说明）、KV cache、连续 prefill、分段时间、TTFT、端到端 | 计时和计数边界通过自检 |
| 5 验收停靠 | 一页结论、配置、结果表与失败记录 | 释放 GPU，等用户审查 |

gpu41 已在基底提交 `d25d01b` 的工作区接入统一入口 [pipeline.py](pipeline.py)。2026-12-04 已完成 CPU 接口验收；正式五套权重的 CUDA 生成及以下实测结果待验证。按授权指定主机、卡号、阶段、墙钟和磁盘余量，可从单个入口连续推进。命令与验收范围见 [README](README.md#运行入口与-cpu-验收)。

## 口径对照：每个效率数字回答什么问题

| 来源 | 固定量与变化量 | 计时与统计 | 可用于对账的指标 |
|---|---|---|---|
| Fourier 原论文，LLaVA-1.5-7B | 固定 576 个输入视觉 token，比较 Vanilla 和专门适配的 256/144/64/36 权重 | RTX 4090 24 GB 上用 calflops；A100 40 GB 上测 TTFT、KV cache。作者未公开完整计时脚本、注意力后端、prompt 长度、预热/重复次数及聚合方法 | Table 5 五档 FLOPs；图 5 从 576 到 36 的 TTFT 84.4 → 58.1 ms，KV cache 312.5 → 42.5 MB。报告列硬件、单位和计时起点；3090 的毫秒数标为本机实测。[Fourier §5.4](https://arxiv.org/pdf/2508.06038v3#page=11) |
| Braco | 主表固定 576 输入，改变保留预算；AnyRes 大输入是另一组实验 | 单 A100、batch 1、单图和定长 prompt，CUDA Events 连续覆盖视觉塔至 LLM prefill；20 次预热＋100 次正式取均值。FLOPs 用 PyTorch Profiler。单独的 compressor 表还区分投影前/后 | 本计划**仅借鉴**连续 prefill 计时边界与 20+100 重复策略，不切回 Braco 的原生 LLaVA 评测脚本。若用 PyTorch Profiler 检查算子，单列为诊断；Fourier FLOPs 对账用 calflops（见 §4 漏计项规则）。[Braco Table 2、附录 J.4–J.5](https://arxiv.org/html/2609.35232v2#A10.SS5) |
| 本项目已测 Qwen | 单 RTX 4090，BF16/SDPA，同一张文档页改变输入分辨率，W1 固定 ratio=2/3，压缩在 merger 后 | 每臂、每档、每模式 5＋20，主要报中位数和四分位数；CUDA 同步墙钟分段，另取无钩子单 token 和 16/64 token 端到端。已测请求显存，缺 FLOPs 和独立 KV 字节 | 用于检查计时方法和理解瓶颈。最高档 16 token 组纯 LLM prefill 116.3 → 49.3 ms（2.36×），整次 1520.7 → 1491.9 ms（1.02×）。引用加速比时必须标明窗口。[Qwen 单页原始汇总](../E001-qwen-fourier-reproduction/s2a-profile/summary.csv) |
| 本计划 LLaVA | 单 RTX 3090 主表，FP16/SDPA（FLOPs 单独进程用 LLM eager），固定 336×336、固定图文；每个预算配专属权重，压缩在 CLIP 后、projector 前 | 每臂、每个**延迟模式及适用生成长度**各自 20＋100。预热走与正式重复相同路径；前 20 条标记 warmup，排除出统计。连续 prefill 以均值和标准差为主；其余延迟同时报均值、中位数、Q1–Q3 和样本数 | 预热规则仅用于延迟。全量跑分每题计分一次；FLOPs 与 KV 按固定输入单独计数和复核，避免把 profiler 开销带入延迟。3090 与 4090 分表 |

## 实现分工与验收

| 功能 | 直接复用 | 本项目实现与验收口径 |
|---|---|---|
| 五臂质量评测 | 固定版 `lmms-eval` 原生 CLI、四任务的 YAML/dataloader/prompt/scorer、原生逐题输出、`LLaVA@c121f043` 原生加载器与官方 `apply_to_llava` | 复用仓内 [llava_compat.py](llava_compat.py)（为 `transformers==4.40.2` 接收并透传 `cache_position` + 将 CLIP 绑定至已校验绝对路径）。五臂统一走同一薄适配器注册入口并保留内置 `llava` 的任务参数映射：Vanilla 禁用 Fourier 补丁，四压缩臂加载前调用 `apply_to_llava(reserve=...)`。记录最终生效的模板、stop、采样、最大长度、cache、dtype、注意力后端、兼容补丁 SHA 与视觉权重。每臂新进程；质量任务保留 YAML 自然回答长度。 |
| 离线数据与逐题诊断 | 复用相同 revision 的资产，以及 Qwen 的对齐、分桶、转移与 ANLS/HME100k 统计逻辑 | 锁定四库 revision 并离线挂载（含 GQA 的 `testdev_balanced_instructions` 与 `testdev_balanced_images` 双子集）。为 LLaVA 接入图片 ID、像素指纹和实际特征长度；以任务和 `doc_id` 配对，并核对 prompt、真值、像素，防止排序改变或空 `doc_hash` 导致错配。按源页去重与按题加权分别记分母；两种 OCRBench 评分各自注明转移表口径。[Qwen 诊断实现](../E001-qwen-fourier-reproduction/stage2_diagnose.py) |
| 独立效率脚本 | 复用 Qwen 的固定长度、干净/分段配对、重复明细、统计和显存窗口设计；复用 `LLaVA` 的 `process_images`、`vicuna_v1` 与 `tokenizer_image_token` | 包装 `encode_images` 对 `vision_tower` → 官方 `compress_square` → `mm_projector` 打点（`compress_square` 为普通函数，不能挂 module hook），再接 LLM → logits；新增连续 CUDA Events、单独进程的 LLM-eager `calflops`（附 CLIP `bmm` 与 Fourier `fft/ifft` 漏计补算列）及兼容 `DynamicCache`/legacy `tuple` 的实际 K/V tensor 读取。每请求新建输入和空 cache；分段模式才装钩子，干净模式只留必要 patch。CPU 像素哈希与写盘放计时窗外。[Qwen 计时代码](../E001-qwen-fourier-reproduction/profile_latency.py) |
| 自动调度 | 已有环境、权重与 LLaVA 兼容入口 | 实现任务队列、GPU 分配、心跳、逐单元验收与恢复。将完整命令、源码 commit、兼容补丁及未提交代码指纹、资产 revision、输出路径随任务保存；仅有退出码或日志 end 字样不足以验收。 |

## Qwen 三组经验如何进入放行条件

1. **论文校准。** Qwen MME 的 scorer 要求同图题对完整，曾调整冒烟题数；不同 benchmark 应按各自数据单位取样。LLaVA 的校准锚点取自 Table 3，优先 GQA、ScienceQA-IMG。超过门槛先查 split、选项抽取、模板及生成默认值。上游版本若切换 Chat/Simple 或 scorer，另建指纹，保留原结果。[Qwen 校准报告](../E001-qwen-fourier-reproduction/RUN-REPORT.md)
2. **全量补测。** DocVQA W1 曾在 2,614/5,349 处中断；零退出码、部分 trace、冒烟成功都不足以认定全量完成。使用正常日志级别，验收唯一 `doc_id` 集合、预测数、原生结果文件和离线重聚合。失败前缀归档；未实现可靠按 ID 续跑时，只重跑该任务单元。HME100k 大小写须对同一批回答在 CPU 复算，两列并存。[Qwen 全量及中断记录](../E001-qwen-fourier-reproduction/STAGE-2A-REPORT.md)
3. **效率。** 纯 LLM prefill、视觉塔到 logits、RGB 到首 token、RGB 到末 token 各自单列；后台 CLI 用时另列为整库墙钟。固定 N=16/64 时 decode 有 N−1 步。用相同输入、相同长度、同臂 greedy token 序列一致性检查钩子；用独立无钩子单 token 请求核对 TTFT。首 token 选择、拼接和同步产生的残差单列。若分段与干净端到端差超出 Qwen 的诊断参考线 max(25 ms, 干净端到端的 10%)，留存重复明细并检查漂移，端到端主表取干净请求。峰值显存同时报告常驻量、绝对峰值和增量。[Qwen 测速报告](../E001-qwen-fourier-reproduction/s2a-profile/SINGLE-PAGE-LATENCY.md)

## 0 · 环境、权重和数据

1. 在已授权的 `gpu41` 工作区检出固定提交，读取实际 GPU UUID、占用、驱动、空闲空间及用户配额。仅分配获准的空闲卡；4090 若纳入复测，单独记主机与表格。已核权重文件约 66.81 GiB，另按环境、下载临时空间、Hub 原始分片与 datasets Arrow 缓存分别预算空间。
2. 按 [环境说明](README.md) 拆分仓外长期目录：`VTC_ASSETS_HOME=$HOME/vtc-assets`（跨课题模型与数据）、`VTC_TOOLS_HOME=$HOME/vtc-envs/tools`（共用 `uv`/Python）、`FOURIER_ENV=$HOME/vtc-envs/fourier-llava`（独立 Python 3.10 venv 与 `LLAVA_SRC`）、`FOURIER_RUNS_HOME=$HOME/vtc-runs/fourier-llava`（运行日志）以及 `TMPDIR=$HOME/tmp`（防爆 5 GiB 系统根分区 `/tmp`）。运行 [prepare_env.sh](prepare_env.sh)，分别记录**静态导入验收**（无卡模式可跑）与**有卡 GPU 验收**（3090 核 `(8,6)`、FP16 SDPA 实跑）；冻结安装包与源码/补丁 SHA。
3. 用 [prepare_weights.py](prepare_weights.py) 和 [官方资产锁](weights.lock.json) 下载并验证 Vanilla、四套 Fourier 权重及共享 CLIP-L/14-336，在 `$VTC_ASSETS_HOME/models/` 与 `models-by-rev/` 建立软链别名。运行阶段强制 `HF_HUB_OFFLINE=1`、`HF_DATASETS_OFFLINE=1`，由 [llava_compat.py](llava_compat.py) 将 CLIP 绑定到已校验绝对路径，不依赖工作目录或 `refs/main`。
4. 锁定 `lmms-eval@9a895c4424b71c65745cf260c6a6b25b25c3e428`、Fourier `3e30ffa8dd24fde54f1326cacf217529344f6a16`、LLaVA `c121f0432da27facab705978f83c4ada465e46fd` 及 [llava_compat.py](llava_compat.py) SHA-256。为每个任务记录 YAML、固定 dataset revision、split、样本数、主指标和离线缓存路径。**GQA 特别要求**：`gqa.yaml` 读取 `testdev_balanced_instructions/testdev`，而 `lmms_eval/tasks/gqa/utils.py` 首次取图时动态调用 `load_dataset("lmms-lab/GQA", "testdev_balanced_images", split="testdev", token=True)`；数据准备阶段钉住同一 revision 仅下载上述两个 balanced 子集（勿拉取 30 GB 全库），并在 `HF_HUB_OFFLINE=1`、`HF_DATASETS_OFFLINE=1` 下走到首次取图验收通过。

## 1 · 五臂入口与小样验收

| 臂 | 权重简称 | reserve | 每图实际送入 LLM |
|---|---|---:|---:|
| 原版 | llava-v1.5-7b | 无补丁 | 576 |
| F256 | Fourier-LLaVA-v1.5-7B-256 | 16 | 256 |
| F144 | Fourier-LLaVA-v1.5-7B-144 | 12 | 144 |
| F64 | Fourier-LLaVA-v1.5-7B-64 | 8 | 64 |
| F36 | Fourier-LLaVA-v1.5-7B-36 | 6 | 36 |

五臂统一走同一薄适配器，继承原生 `llava` simple 适配器与内置 `llava` 的任务参数映射（避免 `scienceqa_img.yaml` 等按注册名分派 `model_specific_generation_kwargs` 时产生分叉），使用 `vicuna_v1`、FP16、batch 1、SDPA 和各任务 YAML 的生成参数。所有臂加载前先应用 [llava_compat.py](llava_compat.py)（透传 `cache_position` + 绝对路径绑定本地 CLIP）；原版禁用 Fourier 补丁，四压缩臂在加载前调用 `apply_to_llava(reserve=...)`，五臂各自独立进程。

**首条判别性冒烟（必过门禁）**：在 3090 上从**仓库目录与一个无关目录（任意 CWD）**在严格离线模式下，对 Vanilla 与 F144（随后补齐五臂）运行同一张**非方形图**的完整 prefill 与至少 1 个有缓存（`use_cache=True`）的 decode 步；同时核对两臂 `image_aspect_ratio="pad"` 后的 `pixel_values` 一致、提示 token 与生成参数一致、ViT patch 特征为 576、压缩并投影后送进 LLM 的视觉长度分别为 576 / 256 / 144 / 64 / 36。

随后四任务各取固定 4–6 题，同一任务五臂使用同一 ID 清单。检查像素哈希、prompt、真值、非空输出、原生 scorer、输出行数；冒烟只验通路。记录通过的精确命令供调度器生成全量任务。

## 2 · 论文校准

优先全量运行 Vanilla、F144 的 `gqa` 和 `scienceqa_img`。固定提交下 GQA 使用 `lmms-lab/GQA / testdev_balanced_instructions / testdev`（配 `testdev_balanced_images`），ScienceQA 使用 `lmms-lab/ScienceQA / ScienceQA-IMG / test`。两者均走原生 exact match，×100 报告。ScienceQA-IMG 对应原 LLaVA 的图像题口径，报告显式记录映射；作者未发布完整运行命令。此前讨论的 MME 属于 Fourier-Qwen Table 4，LLaVA Table 3 没有 MME 锚点；POPE 存在 Accuracy/F1 口径选择，本轮优先选择上述两库。

| Table 3 论文锚点（分） | Vanilla | F256 | F144 | F64 | F36 |
|---|---:|---:|---:|---:|---:|
| GQA | 62.0 | 62.7 | 61.7 | 60.4 | 59.5 |
| ScienceQA 图像题 | 66.8 | 69.9 | 69.0 | 69.3 | 69.0 |

每格并列论文值、实测值、绝对差、相对本地 Vanilla 的差值。**拟定项目门槛**为每格绝对差 ≤2.0 个百分点；作者基线行有转引，小于容差的方向波动原样报告。首对四格通过后复用已有结果并补三臂六格。若超限，自动检查数据 split、选项抽取、conversation template、生成长度、视觉塔、权重别名与实际 token。只对定位并修复的原因重跑相关格；仍超限则停在校准报告，禁止反复换 scorer 挑分。[论文 §5.1–5.2、Table 3](https://arxiv.org/html/2508.06038v3#S5.SS2) · [固定提交任务定义](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/tasks)

## 3 · DocVQA、OCRBench 五臂补测

先 `ocrbench` 全部 1,000 题，再 `docvqa_val` 全部 5,349 题。10 个任务单元共享相同题面、真值、原图和评分版本。OCRBench 同报历史原生总分及各类分，CPU 用同批输出补算 HME100k 大小写修正分。DocVQA 报官方 ANLS ×100。原始回答与逐题配对 JSONL 写仓外 `$FOURIER_RUNS_HOME`。

以本地 Vanilla 为参照，逐臂报告双向转移、按类别/原图分辨率的分母和退步/改善数；DocVQA 同报 ANLS 连续分差及满分转移。每库每压缩臂最多导出 25 条有题号、问题、真值及双臂回答的退步例。核对每臂题号无重漏、同题输入一致、CPU 重聚合与原生分数一致。既有 Qwen 数据可作背景；其动态分辨率和不同权重影响跨模型比较。

## 4 · FLOPs、KV cache 与延迟

单张真实文档、同一原始问题和模板；优先复用 Qwen 档案的 DocVQA question_id 56438。输入构造严格复用 LLaVA 原生链（`process_images` 保留 `image_aspect_ratio="pad"`、`vicuna_v1` 双角色模板、`DEFAULT_IMAGE_TOKEN`、`tokenizer_image_token(..., IMAGE_TOKEN_INDEX)`、`image_sizes` 与 `attention_mask`），并与质量适配器对同图同题核对最终输入。冻结图片哈希、非视觉 token 数和实际输入形状。五臂共享同一块独占 GPU、固定 336×336 处理与同一后端。3090 主表；若另获 4090 授权，用相同协议另表。多卡仅并行质量任务。

- **论文效率对账（FLOPs）。** 用独立进程的 `calflops==0.3.2` 统计单次多模态 prompt 前向（含视觉塔、压缩、投影及 LLM 至 logits，排除后续 decode）。因 `calflops==0.3.2` 未注册 `F.scaled_dot_product_attention`，该独立进程**仅将 LLM 切为 `attn_implementation="eager"`**（让 Llama 注意力的 `torch.matmul` 进入计数；质量与延迟仍保持 SDPA）。此外，源码核实 `calflops==0.3.2` 同样未计入 **CLIP 注意力的两次 `torch.bmm`** 与 **Fourier DCT 的 `torch.fft.fft`/`torch.fft.ifft`**；报告**保留两列**：① 原版 `calflops`（LLM-eager）读数，② 按实际形状补算的 CLIP `bmm` 与 `fft/ifft` 遗漏项及合计（明示 MAC/FLOP 换算约定，避免重复计数）。Table 5 五档锚点依次为 **8.54 / 4.30 / 2.81 / 1.75 / 1.38 T**。先核 Vanilla/F144；任一相对偏差 >10% 触发算子覆盖与输入核查（项目告警值）。作者未公开完整脚本与注意力后端，eager 标明为本项目的可复查计数选择，不得改写乘数贴近锚点。
- **KV cache。** 在一次 `use_cache=True, return_dict=True` 的完整 prompt prefill 后读取返回的实际逐层 K/V tensor，同时兼容 `transformers==4.40.2` 的 `DynamicCache`（`key_cache`/`value_cache` 或按层迭代）与 legacy `tuple`，每个张量仅计一次 `numel() × element_size()`；记录层数、实际序列长度（同时验证压缩后 LLM 序列确实缩短）、dtype，列 bytes、MiB，若同论文 MB 对照明示换算。仅 prefill 的 cache 和 decode 后增长量分别列，不能用 allocated 峰值替代。作者的 TTFT 和 KV 在 A100 40GB 测；3090/4090 毫秒数注明本机实测。[Fourier §5.4、图 5 和表 5](https://arxiv.org/pdf/2508.06038v3#page=11)
- **连续 prefill。** 预先准备 GPU 输入，用一对 CUDA Events 从视觉塔入口到首次完整 prompt 的 logits 就绪，计入 ViT、compressor、projector、多模态拼接及 LLM prefill。固定单图/问题、batch 1、20 次预热、100 次正式，报均值、标准差及中位数。此项对齐 Braco 的计时范围与统计办法。[Braco 附录 J.5](https://arxiv.org/html/2609.35232v2#A10.SS5)
- **分段与干净测量。** 分段拆开 preprocess/H2D、ViT、Fourier compressor（Vanilla=0）、projector、LLM prefill 至首 logits、后续 decode；单列拼接和首 token 选取等残差。注意 `compress_square` 是官方补丁模块内导入的普通函数（非 `nn.Module`），因此对 `vision_tower` 和 `mm_projector` 挂模块钩子，并在官方补丁实际调用的 `encode_images` / `compress_square` 引用处包 CUDA Events（始终调用官方实现）。墙钟边界做 CUDA 同步。另用无分段钩子的独立进程 1-token 请求估计 TTFT（含 generate 返回开销），16/64-token 请求测干净端到端；greedy、关闭 EOS 早停、断言生成长度。TPOT = decode/(N−1)。缓存、模型加载和图片解码在计时前准备，重新构造每次请求；同臂同长度检查插桩前后输出 token 一致。上述延迟模式每臂、每个适用长度各为 20+100；保存全部正式重复和峰值 allocated/reserved、模型常驻基线。报告 compressor、纯 LLM prefill、连续 prefill、TTFT、端到端加速比及视觉占比。FLOPs profiler 与正式计时分进程。

## 5 · 自动运行、恢复和交付

- **调度。** 使用 `pipeline.py plan/run/status/resume`，在服务器端脱离 SSH 前台运行。质量任务按“任务 × 臂”入队，默认每卡一个独立进程，禁止多个进程争同卡；只使用获准设备。阶段 4 选择首张实际空闲的授权卡，绑定设备 UUID 和驱动，串行测五臂。空闲授权卡动态领取未开始的质量单元，全忙时在授权墙钟内等待。
- **恢复。** 每单元记录配置指纹（代码、兼容补丁 SHA、权重、数据、prompt、dtype、后端、预算及主机）、状态、尝试号、开始/结束时间、心跳、退出码、完成题数、命令和日志路径。校验产物后原子写完成标记；相同指纹已验收单元跳过。新尝试写新目录，保留失败原件；无可靠逐题恢复支持时只重跑失败单元。不得跨版本拼分。
- **例外。** 可恢复的网络超时退避重试最多两次；GPU 被占等资源恢复。进程无心跳时结合样本进度、GPU 利用率和日志确认卡死。遇持续报错、校准偏差未解、数据或权重校验失败、越过授权预算、独占冲突或异常显存增长时停止相关任务，清理本轮子进程，发一条含已完成单元、错误位置、剩余预算与恢复命令的报告。正常阶段只写状态，最终一次汇报。
- **交付。** 仓内实验目录存参数、脚本、质量对账表、两库诊断及五臂效率表；机器环境、共享权重/数据、原始日志和逐题输出留仓外（`$FOURIER_ENV` / `$VTC_ASSETS_HOME` / `$FOURIER_RUNS_HOME`）。验收覆盖校准 10 格、补测 10 格、五臂效率；缺项说明原因。给出速度/质量权衡，注明论文数、实测数、近似值。最终确认本轮 GPU 进程释放、无重资产暂存；停在全局文档更新和 git commit/push 之前。

## 6 · RefCOCO validation 五臂全量定位评测

### gpu39 顺序与续跑规则

2026-12-05 用户授权追加 RefCOCO。§0–5 的评测、测速和验收全部结束后再开始本节。原计划出现规定的停靠情况时，先按本轮授权处理。校准每格绝对偏差 >2 pp 时保留正式分数、偏差和协议，最多做两次明确假设的单因素诊断。有实现错误则修复、复测受影响格；正式结果有效而仍超限则单列未对齐并继续。Vanilla ScienceQA-IMG 保留原先的正式分数和独立的 CQM-A 对照。补测和测速遇到实际验收错误时，先保留现场、定位并复测，无法修复的缺项标明影响，推进其余可独立验收的工作。正式延迟保持同一有序 2080 Ti 对、每组 20 次预热和 100 次记录，以同卡 Vanilla 为速度比分母。

### 资产、口径与入口

- 使用本目录当前工作树和现有环境 `$HOME/vtc-envs/fourier-llava/env/bin/python`，保留已有效的未提交改动。复用锁定五臂权重、FP16、336×336 视觉输入、`vicuna_v1` 与 SDPA。
- 仅评测 `lmms-lab/RefCOCO` revision `a5dff0b3194715fda69b2d6a0d2aaafb41eaa407` 的 `val`。执行 `prepare`，核对 36 个分块、8,811 条源标注、每臂 25,080 条展开后的指代表达式。沿用 `lmms-eval@9a895c4424b71c65745cf260c6a6b25b25c3e428` 的 REC 数据预处理、提示、框解析和七项评分。预测与真值使用原生 scorer 规定的原图归一化坐标，禁止按真值逐题选择坐标解释。[固定版 REC 实现](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/tasks/refcoco)
- 入口 [refcoco_val.py](refcoco_val.py)。GPU 2/3 已恢复授权，0–9 号卡按实时空闲情况调度。初始方案是每臂一个进程、两张空闲 RTX 2080 Ti。可自主调整并发、运行顺序和模型分层；遇到 OOM 优先在更多空闲卡上重新切分。同一槽位预算保留原权重、FP16、算子、注意力实现、分辨率和解码参数。显存检查和停滞检测持续生效，其他用户作业保持原状。

```bash
cd ~/VTC-Research/topics/projects/fourier-backbone-landscape/experiments/E002-llava-fourier-budget-sweep
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
py="$HOME/vtc-envs/fourier-llava/env/bin/python"
"$py" refcoco_val.py prepare
"$py" refcoco_val.py run "$ARM" --gpus "$GPU_PAIR"
"$py" refcoco_val.py summary
```

### 分块恢复与交付

- 在 tmux 中执行，动态检查空闲 GPU。遇到脚本、数据、适配器、评分、OOM 或中断时，保留 attempt、命令、日志与 trace。先实跑最小失败单元，再续跑尚未过验收的分块。公共推理改动须核对前后输出行为，仅作废受影响的结果。记录实际 GPU UUID、驱动、切分、代码变更、根因和复测证据。
- 五臂 `vanilla`、`f256`、`f144`、`f64`、`f36` 全量通过后，运行 `summary`。按分块号与 `doc_id` 查每臂 25,080 条无重漏，核对表达式、真值、图片、提示和实际模型输入。核查原生指标重聚合，保留原始回答、视觉 trace 与每次运行日志。
- 主表逐臂报告有效题数、mean IoU、ACC@0.5、ACC@0.1/0.3/0.7/0.9 和 Center ACC。与原计划完成情况一起记录技术调整、缺项和原因。原始数据输出位于 `~/vtc-runs/fourier-llava/refcoco-val-v1/`；仓内保存紧凑报告。核对本轮 GPU 进程已释放，工作树停在 commit 和 push 之前。
