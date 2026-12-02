# 实验执行计划书：Fourier-Qwen2.5-VL-3B 细粒度漏测补测与分阶段延迟诊断（`gpu39`）

> **给执行代理（GPT）的定位说明**：本计划书承接 [PPT 第 16 页](../PPT_report/Fourier_Braco_VTC_Report_final.pptx)「轻量受控与补测」中的**细粒度补测**主线与 [04-REPRO-PLAYBOOK.md](../04-REPRO-PLAYBOOK.md) 已锁定的静态资产，并已吸收 **2026-12-03 `gpu39` 实测网络/硬件审计与 5 项协议修订**。当前处于 **Tier 2（静态方案就绪，资源状态 `blocked`：2026-12-03 00:12 检查时 10 卡全满）**；首次 Tier 3 授权建议限定为**资产拼装 + 建环境 + 单卡低分辨率 Smoke + RefCOCO 回环校验**，测得真实单题耗时与显存后再定全量并行卡数。

---

## 0. 目标与工作边界

1. **核心研究目标（先做最急需的细粒度补测，暂不做全量微调与 LLaVA/Braco 重训）**：
   - 使用现成公开权重 `Fourier-Qwen2.5-VL-3B-0.67` 与同底座原版 `Qwen2.5-VL-3B-Instruct`，补齐原论文未报告的 3 个细粒度基准：**DocVQA**、**OCRBench**、**RefCOCO**。
   - 不只出总分，还要交付：**① 逐题正误转移与典型错例包**（重点抓「原版对、Fourier 错」及子类/分辨率掉分热区）；**② 免训对照拆解**（拆开同一压缩实现下两套发布权重的分差、正交幅值尺度校正影响，并与同格空间平均池化直比）；**③ 干净的五段耗时（含 `prefill`）与显存/分辨率极限曲线**。
2. **硬性安全与只读红线**：
   - 兄弟知识库 `c:\Users\ZENGZX\Desktop\MLLM` **严格只读**，严禁写入、修改或跑 Git。
   - `gpu39` 为共享服务器，只读写 `/home/zengzx`（及 `/tmp` 短期临时文件），绝不触碰其他用户文件与进程；启动 GPU 任务前先 `nvidia-smi` 检查实时空卡，严禁强占他人显存。
   - 大体积权重、HF 缓存、虚拟环境与海量原始预测**留在服务器 `/home/zengzx/`**，绝不提交进本地 Git 仓库；本地只沉淀轻量化脚本、配置、汇总结果与可追溯日志摘要。
   - **正交状态与证据纪律**（遵循 `VTC Research/AGENTS.md` §4–§7）：所有未运行命令标 `unverified`；实测数据标 `local-measurement` 并附配置、命令、硬件、后端与原始日志路径；失败或异常运行如实留痕，不粉饰覆盖。

---

## 1. `gpu39` 实测约束、混合拉取策略与并行方向

### 1.1 `gpu39` 实测摸底（2026-12-03 00:12，只读核查）

| 检查项 | 实测现状 | 对执行的直接约束 |
| --- | --- | --- |
| **GPU 与驱动** | 10 × RTX 2080 Ti（11 GiB，Turing `sm_75`），**驱动 `525.105.17`**；00:12 检查时 **10 卡全满**（每卡仅余 `397–409 MiB`，利用率 75%–85%） | 当前资源状态 `blocked`；开跑前须先等至少 1 张空卡做 Smoke，后续并发卡数按实时空卡动态决定 |
| **磁盘** | `/home/zengzx` 可写（`/home` 余 **`245.3 GiB`**，已用 96%）；`/ssd` 不可写；`/` 余 `46.5 GiB`（仅 `/tmp`、`/var/tmp` 可写） | 统一建 `/home/zengzx/vtc-fourier-eval/` 放环境、代码、模型与数据；两套模型分片合计 **`15.02 GB`**，按需拉取三库目标划分约 **`2.31 GB`**，总占用控制在 `≤ 80 GiB` |
| **系统与 Python 候选** | 默认 `python3` 为 `3.6.9`，**`glibc 2.27`**，PATH 中无 Python 3.10–3.12 / conda / uv；交大镜像 `torch 2.5.1+cu118`（`cp311-linux_x86_64`）实测返回 `206` 可读 | **推荐优先候选**：独立安装 **`Python 3.11` + `torch 2.5.1+cu118` + `torchvision 0.20.1`**（适配驱动 525 与 `glibc 2.27`）+ `transformers==4.51.3` + `qwen-vl-utils`；具体装法与 `sm_75` 算子兼容性以 Smoke 实测为准 |
| **HF 下载链路（关键！）** | `gpu39` 直连 `huggingface.co` 超时；经 `hf-mirror.com` **大文件分片**重定向至 `cas-bridge.xethub.hf.co` 返回 `206` 可下，但 **小配置文件（`config.json` / `preprocessor_config.json` / `index.json`）返回 `403`**；本机 PC 直连官方 HF 读上述小文件全为 `200` | **严禁只靠设置 `HF_ENDPOINT` 盲拉整仓！** 采用**混合组装**：① 服务器经 `hf-mirror.com` 拉取大模型分片与目标数据集 parquet；② 本机从官方 HF 固定 revision 拉取全部小文件（config / preprocessor / tokenizer / chat_template / index / generation_config）后 `scp` 合并至 `gpu39` 同一快照目录，核验完整性后再加载 |
| **GitHub 与 PyPI** | `gpu39` 可访问 GitHub 仓库页与 `codeload` 归档，但 **`raw.githubusercontent.com` 多次超时**；PyPI、清华 PyPI、PyTorch cu118 索引及交大镜像均通 | 代码优先取固定 commit 的 `codeload` 归档或 `git clone + checkout`，**不依赖 `raw.githubusercontent.com`** |

### 1.2 2080 Ti（`sm_75`）精度、低到高定容与并行方向

1. **精度与注意力后端**：
   - Turing `sm_75` 无原生 `bf16` Tensor Core，且不支持 FlashAttention-2（需 `sm_80+`）。
   - 统一采用 **`torch.float16`（`fp16`）+ `sdpa`（或 `eager`）**；Smoke 阶段核验 `bf16→fp16` 在 `visual.forward`、`compress.py`（其内部已支持 `fp16` 并转 `fp32` 做 DCT/iDCT）及 LLM logits 中无 `NaN/Inf`，全部对照臂锁死同一 dtype 与 attention 后端。
2. **先由低到高定容，双卡切分列为独立验证项（不盲信 `device_map="auto"`）**：
   - `Fourier` 在完整 ViT + merger 之后压缩，而 `transformers 4.51.3` 的视觉 SDPA 会构造平方级布尔掩码（单图达到 2,304 个 merger 后 token 即 9,216 个 patch 时，仅掩码本身约 `81 MiB`，外加注意力工作区与激活）。
   - **定容顺序**：单卡 11 GiB 先依次测试 `max_pixels` 档 **`256 → 512 → 1024 → 2304 × 28²`**，精确记录若发生 OOM 落在哪个模块。
   - **多卡策略**：
     - **策略 A（默认优先 · 数据并行）**：单卡 11 GiB 可稳跑的分辨率档，按开跑时实际空卡数开 `K` 个独立进程**按样本 ID 切片并发**，合并后按主键断言对齐再统一计分；不硬上 Tensor Parallelism（HF 原生无零改动 TP，且会破坏 monkey-patch 并在 PCIe 上拖慢 3B 模型）。
     - **策略 B（高清图单卡 OOM 时 · 双卡独立验证项）**：若启用 2×2080 Ti（`device_map="auto"`），必须作为**独立验收项**显式记录：① 实际 `hf_device_map` 分布；② 两卡各自峰值显存与是否发生静默 CPU offload；③ **核验 Fourier 原地修改 `grid_thw` 后是否正确传回 M-RoPE / 位置编码路径**。

---

## 2. 锁定资产与 4 臂实验矩阵（只下 2 套权重 + 3 个目标划分）

以下固定 revision 复用自 [04-REPRO-PLAYBOOK.md](../04-REPRO-PLAYBOOK.md)，不重复全网搜寻，也不下载 LLaVA 系列权重：

- **代码与评测参考**：
  - `whyisverysmart/Fourier-Compressor` · commit `3e30ffa8dd24fde54f1326cacf217529344f6a16`
  - `EvolvingLMMs-Lab/lmms-eval` · commit `05842777298da5a9b2e1aea3a50518e79a420786`（若依赖与 `transformers==4.51.3` 冲突，可独立进程推理导出标准化预测 JSONL，再复用其对应 `utils.py` 逻辑统一本地计分）
- **模型权重（仅 2 套，合计 15.02 GB）**：
  - **W0（原版 Dense）**：`Qwen/Qwen2.5-VL-3B-Instruct` · `66285546d2b821cf421d4f5eb2576359d3770cd3`
  - **W1（官方 Fourier 适配）**：`whyisverysmart/Fourier-Qwen2.5-VL-3B-0.67` · `efa34af7f4a8a63503d700e5e8595235960f8a67`
- **三个漏测基准（仅按需拉取目标划分，合计约 2.31 GB）**：
  - **DocVQA**：`lmms-lab-encoder/DocVQA` · `539088ef8a8ada01ac8e2e6d4e372586748a265e` → **只取 `DocVQA/validation-*`**（对应 `docvqa_val`，ANLS 本地算分；不拉 `train`/`test`）
  - **OCRBench**：`echo840/OCRBench` · `92a54bd1384387c178d5a07140a2d85e0a3d12e1` → **`test`**（1000 题，总分 + 子类分）
  - **RefCOCO**：`lmms-lab-encoder/RefCOCO` · `a5dff0b3194715fda69b2d6a0d2aaafb41eaa407` → **`val`**（对应 `refcoco_bbox_rec_val`，IoU / ACC@0.5 / 无效框数；暂不拉 `testA`/`testB`，待首轮验收后按需扩展）

### 四臂核心对比 + 源码幅值诊断 + 二期扩展

| 对比臂 | 权重 | 压缩路径与配置 | 严格归因口径 |
| --- | --- | --- | --- |
| **Arm 0 · Dense** | `W0` | 无压缩（独立进程，严禁打 patch） | 原生能力上限、错例参照、耗时/显存基线 |
| **Arm 1 · Fourier-0.67（适配）** | `W1` | 官方 `apply_to_qwen2_5_vl(..., ratio=2/3)` | 官方发布系统在细粒度基准上的表现；与 Arm 2 之差严格表述为**「同一压缩实现下，两套发布权重的分差」** |
| **Arm 2 · Training-Free DCT** | `W0`（零新增下载） | 官方 `apply_to_qwen2_5_vl(..., ratio=2/3)` | 未适配原版权重套官方 DCT 截断的直接损伤 |
| **Arm 2b · 逐图幅值校正诊断（小切片）** | `W0`（零新增下载） | 同 Arm 2，按每张图实际输入/输出槽数 $(L, K)$ 乘回 $\sqrt{K/L}$ | 检验 `ortho` 截断自带 $\sqrt{L/K}$ 全局幅值放大对免训分数的影响 |
| **Arm 3 · Training-Free Spatial** | `W0`（零新增下载） | 同插点（`visual.forward` 后）、同 `(reserve_h, reserve_w)` 锁定 **`adaptive_avg_pool2d`**，同步改 `grid_thw` 与占位符 | 零训练直比「频域低通 vs 同格空间平均池化」 |
| **Arm 4 · 二期可选（延后）** | `W0`（零新增下载） | `VisionZip`（`8f86b55c...`）或 `DART`（`0c888673...`）原生 Qwen2.5-VL 免训选点 | 前 4 臂验收完结后再决定是否补进同一评测管线 |

---

## 3. 分阶段推进路线与验收门禁

### Phase 0（首轮授权范围 · 上半）：混合拉取资产与搭建环境
- 在 `/home/zengzx/vtc-fourier-eval/` 建立 `Python 3.11 + torch 2.5.1+cu118` 候选环境并装齐固定 commit 的 `Fourier-Compressor` 与依赖。
- 按 §1.1 的**混合组装策略**落盘 `W0`、`W1` 完整本地快照与三库目标划分（约 17.3 GB 总数据），登记每份快照路径、文件清单与字节完整性。

### Phase 1（首轮授权范围 · 下半）：统一处理器核验、由低到高定容与 Smoke
- **强制统一四臂处理器（防分辨率混杂大坑）**：
  - 已核 `W0` 默认 `preprocessor_config.json` 为 `3,136 / 12,845,056`，而 `W1` 为 `200,704 (256×28²) / 1,806,336 (2304×28²)`；作者 demo 默认加载 `W0` 且硬编码 `bfloat16`。
  - **硬性要求**：四臂显式传本地权重路径、统一处理器来源/对话模板/像素上下限与 `fp16`；**同一张测试图上断言四臂压缩前的 `pixel_values` 与 `grid_thw` 完全一致**。
- **严格分进程运行各臂**（`processor_patch.py` 改写类方法 `type(processor).__call__`，防污染 Dense 臂）。
- **单卡 11 GiB 由低到高定容**：依次跑 `max_pixels ∈ {256, 512, 1024, 2304} × 28²`，打印权重路径、dtype、attention 后端、原图 `(W, H)`、压缩前/后 `grid_thw`、实际视觉 token 数、`<|image_pad|>` 数、无 `NaN/Inf`、峰值显存与 OOM 触发模块；若需双卡则按 §1.2 完成双卡三项独立核验。
- **刻意破坏对照**：跑一次视觉特征置零/打乱或极端低 `ratio` 对照，确认输出按预期退化。

### Phase 2（获得单卡定容结果后推进）：每库 30–50 题小切片 → 全量补测与逐题错例包
先跑每库 **30–50 题**实测单题耗时、显存与全部评分红线，确认无误后再按实时空卡数扩展全量：

1. **DocVQA 红线**：仅用 `docvqa_val` 本地算 ANLS，统一短答 prompt 与答案清洗，记录每页原/压缩视觉 token 数。
2. **OCRBench 红线**：`lmms-eval` 的 `ocrbench/utils.py` 含**模块级全局计数器且聚合固定除以 1000**——每臂必须独立进程计分；小切片单独汇报 `命中数 / N` 及各子类分母，全量汇报官方总分与全子类细表。
3. **RefCOCO 红线（先锁单一坐标协议 + IoU=1 回环测试）**：
   - 规范主键为 `image_id + region/question_id + expr_idx`（按原图分组，严禁行号盲 `zip`）。
   - **锁单一协议**：默认先沿用 `lmms-eval` 的 `utils_rec.py` 官方 prompt（明确要求 `[0, 1]` 归一化 `xyxy`）；若实测 Qwen2.5-VL 在该 prompt 下格式失效而需改用像素框 prompt，则单列为另一套显式协议，记录输出对应的输入图像尺寸并做显式归一化，绝不混用两套协议。
   - **回环验收**：**将已知真值框送入完整格式化→解析→计分链，必须断言得到 `IoU == 1.0`**，再核查 Arm 0 Dense 原始输出；解析失败、退化框、越界框全部保留在总分母内并单独计数。
4. **多卡合并断言**：分片合并后自动断言总题数一致、主键零重复/零缺失、真值严格对齐。

- **逐题诊断标准输出（每臂每题一条 JSONL）**：
  `sample_key, image_id, subtask, img_wh, orig_grid_thw, comp_grid_thw, orig_vis_tokens, comp_vis_tokens, prompt, pred_raw, pred_parsed, gt, score, is_correct, gen_tokens`
- **必交诊断分析**：
  - **配对双向转移表**（同有效分母，以 Arm 0 Dense 为参照）：`对→对 / 对→错（压缩打坏） / 错→对（压缩修好） / 错→错`（DocVQA 连续 ANLS 另报逐题分差分布）。
  - **掉分热区拆解**：按任务子类、原图分辨率桶、视觉 token 数桶统计掉分分布；每库导出 Top 20–30 个典型「Dense 对、Fourier 错」错例。
  - **Arm 2b 幅值校正小切片对照**：在三库固定小切片上按每图精确 $(L, K)$ 乘 $\sqrt{K/L}$ 对比 Arm 2 与 Arm 2b。

### Phase 3：干净的固定长度分阶段耗时与 OOM 极限压测
**与 Phase 2 质量评测彻底分离**，在独占空卡上执行（双卡档同步两张参与设备 `torch.cuda.synchronize(dev)`，且与单卡档分表记录）：

1. **强制固定生成长度（防早停 EOS 造假加速）**：测速时强制生成相同 token 数（如 `min_new_tokens = max_new_tokens = 16` 与 `64`，或禁 EOS），并在日志中断言实际生成长度 == 目标长度；质量评测保持自然停止。
2. **每次重复重构输入（防 `grid_thw` 原地修改污染）**：`compress_visual_output(..., update_grid_thw_inplace=True)` 会原地改写 `grid_thw`——**每一次 warm-up 和每一次正式计时重复都必须从原始未修改的 `grid_thw` 重新构造/克隆输入**。
3. **无重叠的五段耗时钩子 + 独立端到端测速**：
   - 分段钩子分别包裹**原始未打补丁的 `original_visual_forward`** 与 **`compress_visual_output`**（防止把压缩耗时重复算进 `vision_encoder`），拆分：**`preprocess` / `vision_encoder` / `compressor` / `llm_prefill` / `llm_decode`（TPOT）** + `peak_vram_allocated / reserved`。
   - **再独立跑一次不插分段钩子的干净 `e2e_latency` 计时**，与五段之和交叉核对。
4. **分辨率 / OOM 极限扫描**：用 DocVQA 真实高清文档图，沿 `max_pixels` 阶梯（`256 / 512 / 1024 / 1536 / 2304 / ... × 28²` 直至 OOM）对比 Dense vs Fourier-0.67 的视觉 token 数、Prefill 加速比、ViT 耗时占比、总延迟与峰值显存。

### Phase 4：轻量终审与按 Skill 规范落盘交付
- 逐项核查 `AGENTS.md` §6–§7（#1 预算口径、#4 权重与免训分组、#5 patch 隔离、#6 ID 对齐与回环测试、#7 计时边界与固定生成长度、#8 双向转移分母），保留早期失误与纠错链。

---

## 4. 目录与文档交付约定（高层按 Skill、细节留 `experiments/`）

```text
topics/fourier-backbone-landscape/
├── BASELINES.md              # [按 vtc-baselines-and-benchmarks] 锁定协议、正交资产状态、4 臂×3 基准主表与硬件实测
├── RESULTS.md                # [按 vtc-search-for-result] 轮次诊断（Arm 2b 幅值校验、双向转移、子类热区、五段耗时与 OOM 曲线）
├── LOG.md                    # [按 skill] 每次阶段跃迁/关键决策追加 1–3 行带日期摘要（同步 STATUS.md 与 topics/README.md）
├── STATUS.md                 # 保留历史 A4 记录，顶部追加最新带日期实验状态块
└── experiments/              # 全部具体实验计划、配置、脚本与明细产出
    ├── GPT-EXP-PLAN.md       # 本文（执行计划书）
    ├── configs/              # 锁定模型/数据 revision、统一处理器配置、分辨率档、prompt、分片与 profiling 配置
    ├── scripts/              # 混合快照拼装、单图 smoke、多卡数据并行调度、三基准计分、错例配对、五段延迟 profiling 脚本
    └── runs/                 # 紧凑的运行摘要、指标 JSON、错例对比表、profiling CSV 与关键日志节选（大文件留 gpu39）
```
