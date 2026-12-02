# GPT 交接执行单：ICCV 2027 VTC Taste 实证验证与选题校准（Astra 主控 + `/goal` 四批次调度版）

> **调度模式**：**GPT-6.2 Astra（主控，开 `/goal`）** 统一调度，交替派发 **Sol / Astra 子代理批次（每批并发上限 ≤ 3）**，通过 **“Python 拉官方整表秒筛 → Sol 批量语义去噪 → Astra 分层深读 → 干净上下文独立终审”** 完成全流程闭环。  
> **工作层级**：Tier 1（Literature & Venue Audit，纯公开元数据抓取、论文核读与只读统计；**严禁**修改只读兄弟库 `MLLM`，**严禁**安装重型 ML 环境、下载模型权重或运行 GPU 实验）。  
> **工作目录**：`c:\Users\ZENGZX\Desktop\VTC Research\iccv-2027-taste\`

---

## 〇、开局即用启动 Prompt（直接复制给新开的 GPT-6.2 Astra + `/goal` 会话）

```text
请先通读以下文件并严格按其中的调度协议与反脑补门禁执行：
1. c:\Users\ZENGZX\Desktop\VTC Research\AGENTS.md
2. c:\Users\ZENGZX\Desktop\VTC Research\framework.md
3. c:\Users\ZENGZX\Desktop\VTC Research\iccv-2027-taste\FORUM-RESEARCH.md
4. c:\Users\ZENGZX\Desktop\VTC Research\iccv-2027-taste\TASTE-FRAMEWORK.md
5. c:\Users\ZENGZX\Desktop\VTC Research\iccv-2027-taste\GPT-HANDOFF.md
6. c:\Users\ZENGZX\Desktop\VTC Research\2026-vtc-landscape.md（重点 §六–§七）

【本次显式授权边界（对应 AGENTS.md §1）】
- 授权你在 Tier 1 只读文献与元数据分析范围内，一次连续跑完 Batch 1 → Batch 2 → Batch 3 → Batch 4，无需在中途检查点暂停等待确认。
- 严格红线：
  1) 兄弟目录 c:\Users\ZENGZX\Desktop\MLLM 全程严格只读（严禁写入、修改、删文件或跑 Git）；
  2) 每批次并发子代理 ≤ 3；子代理只写各自临时分片文件，主 Astra 担任所有正式产物的唯一写者；
  3) 批量采集必须走“Python 脚本拉取官方整表/API + 宽口径正则粗筛 → 语义去噪 → 分层深读”两级漏斗，严禁盲搜偏样，也严禁把仅看摘要的条目冒充已读正文；
  4) Batch 4 必须新派 1 个零对话历史继承、仅读磁盘文件的干净 Astra 子代理做两部独立审查，并完成定点返修后收口。
```

---

## 一、主控与 4 批次交替流水线架构

**核心原则**：主 Astra 绝不下场手工刷几十篇网页，只负责**派发批次、脚本/门禁验收、正式文件唯一写入、跨表综合与最终收口**；重型采集与结构化编码交 Sol 子代理，高信噪比全文深读与负样本审计交 Astra 子代理。

| 批次 | 并发子代理 | 各自职责与独占写入路径（防并发写冲突） | 批次结束硬门禁（主 Astra 亲自执行） |
| :--- | :--- | :--- | :--- |
| **Batch 1**<br>全表漏斗采集与建账<br>（WP1 + WP4 + WP3 前置） | **3 个 Sol 并行** | • `Sol-1`：**ICCV 2025** 脚本拉官方整表 + 正则粗筛 + 语义去噪 + 核实官方 Oral/Highlight/Poster 分层 + arXiv `v1` 批查 → 写 `tmp/iccv2025_slice.jsonl` & `scripts/fetch_iccv2025.py`<br>• `Sol-2`：**ECCV 2026** 脚本拉官方整表 + 正则粗筛 + 语义去噪 + 轻量编码 → 写 `tmp/eccv2026_slice.jsonl` & `scripts/fetch_eccv2026.py`<br>• `Sol-3`：**负样本池采集**——抓取 CVPR 2026 / ICCV 2025 Findings VTC 目录，并调用 OpenReview API 拉取 ICLR 2025–2026 / NeurIPS 2025 公开拒稿/撤稿 VTC 及评审文本 → 写 `tmp/negatives_pool.jsonl` & `scripts/fetch_negatives.py` | 1. 验收抓取脚本可复现、全量分母真实（核对 ICCV 2025 2,698 vs 2,701 微差）；<br>2. 合并写出正式 `data/iccv2025-vtc.jsonl`、`data/eccv2026-vtc.jsonl`、`data/negatives-pool.jsonl`；<br>3. 编写并跑通 `scripts/analyze_taste.py`（只读合并本地 `MLLM/.../papers.jsonl` 473 篇），校验 Schema、去重、确认每条 `Oral/Highlight` 均有 `tier_source_url`，产出 `STATS-REPORT.md` |
| **Batch 2**<br>分层深读与雷区审计<br>（WP2 + WP3） | **2 个 Astra 并行** | • `Astra-1`（WP2）：从 `data/iccv2025-vtc.jsonl` 锁定全部 VTC Oral/Highlight（不足则按规范补齐同域 MLLM/CVPR 2026 高评价并分开统计）+ 分层抽样 Poster，打开一手 PDF 精读核查 M2.2–M3.3 & M4.3，算优势比（Lift）→ 写 `tmp/draft_highlight_vs_poster.md`<br>• `Astra-2`（WP3）：逐篇深读 `data/negatives-pool.jsonl` 中的 Findings 论文与 OpenReview 拒稿原文/AC Meta-Review，按 K01–K10 编码拒稿杀招与主会/Findings 分水岭 → 写 `tmp/draft_rejection_kill_switches.md` | 1. 抽检两份草稿中的页码、图号、OpenReview 链接与原话摘录；<br>2. 严打“把 `abstract-only` 当 `primary-paper`”及“混淆 ML OpenReview 批评与 CV 审稿池批评”；<br>3. 验收合格后由主 Astra 正式落盘 `HIGHLIGHT-VS-POSTER.md` 与 `REJECTION-KILL-SWITCHES.md` |
| **Batch 3**<br>假说裁决与方向校准<br>（WP5 主稿） | **主 Astra 亲写**<br>（不派子代理） | 通读 `STATS-REPORT.md`、`HIGHLIGHT-VS-POSTER.md`、`REJECTION-KILL-SWITCHES.md`、`FORUM-RESEARCH.md` 与 `2026-vtc-landscape.md`，输出 H1–H6 裁决、一页纸画像、可嵌入 `SKILL.md` 的 `Venue Fit (ICCV-27)` 评分卡及 6 大候选方向逐一打分与改造方案 → 写 `ICCV-2027-TASTE-RUBRIC.md` | 自检每条数字均可回溯至脚本输出或原页定位；若推翻 `FORUM-RESEARCH.md` 初判，必须写明纠错链（`初判 → 证据 → 修正`） |
| **Batch 4**<br>干净上下文终审与收口<br>（`AGENTS.md` §6） | **1 个全新干净 Astra** | **严禁传递前序对话总结**，仅传入磁盘正式文件列表，执行两部独立审计：<br>1. Substantive Check：核查口径漂移、抽检 Oral/Highlight 官源、排查幸存者偏差与小样本过度外推；<br>2. Structural Check：验证 `scripts/analyze_taste.py` 复跑结果与正文数字一致、JSONL 无脏值、无遗留草稿。<br>→ 返回分级问题单（`verified / needs-revision / open-disagreement`） | 主 Astra 仅针对 `needs-revision` 定点返修并保留简短纠错链，删除 `tmp/` 可复现临时分片（保留 `scripts/` 与 `data/`），输出最终完工汇报 |

> **只读参考数据入口（`MLLM` 严禁写入）**：
> - `c:\Users\ZENGZX\Desktop\MLLM\maintenance\research\visual-token-compression-research\data\papers.jsonl`（2026 四会 473 篇已核验卡片）
> - `c:\Users\ZENGZX\Desktop\MLLM\maintenance\research\visual-token-compression-research\data\subset-stats.json`

---

## 二、两级批量采集漏斗规范（解决“2,700 篇怎么采、不偏样、不爆 Token”）

### Stage 1：Python 脚本秒级拉全表 + 宽口径粗筛（零 LLM Token 消耗，100% 无偏）

所有批量采集均通过轻量 Python 脚本先获取**完整会议目录**再在本地粗筛，绝不依赖搜索引擎盲搜 Top-10：

1. **ICCV 2025 官方整表（`Sol-1`）**：
   - 主源：`https://openaccess.thecvf.com/ICCV2025?day=all`（单页静态 HTML，一次抓取全部约 2,701 篇标题、作者、HTML/PDF 链接）+ `https://iccv.thecvf.com/virtual/2025/papers.html`（或其背后页面内嵌 JSON / 论文列表页，提取官方 `Oral` / `Highlight` / `Poster` 标签与摘要）。
   - 备选回退源（仅当虚拟会场页面结构变动/不可访问时启用，须记录来源）：`papercopilot` 公开 GitHub 列表 JSON 或 OpenReview ICCV 2025 公开接收列表；**但所有标记为 `Oral` / `Highlight` 的候选必须二次回查官方页面确认**，防二手数据污染（如 `FORUM-RESEARCH.md` 已排雷 PaperCopilot 误标 Oral=2,702 及二手榜误标 *VisPruner* 为 Highlight）。
2. **ECCV 2026 官方整表（`Sol-2`）**：
   - 主源：`https://www.ecva.net/papers.php`（筛选 `ECCV 2026` 条目）及 `eccv.ecva.net` 官方列表；备选回退源：`papercopilot` / `openaccept` 公开 JSON（须标来源）。
3. **OpenReview 公开拒稿池 & CVF Findings（`Sol-3`）**：
   - **轨道 A（CVF Findings，最贴近 CVF 真实边界）**：抓取 `openaccess.thecvf.com` 中 **CVPR 2026 Findings** 与 **ICCV 2025 Findings（若公开）** 的整页目录，跑同一粗筛脚本提取 VTC 论文（目标 10–15 篇）。
   - **轨道 B（OpenReview 公开同行评审拒稿/撤稿）**：调用 OpenReview 官方公开 API v2（`https://api2.openreview.net/notes`），按标题/关键词查询 **ICLR 2025、ICLR 2026、NeurIPS 2025** 中被拒或撤稿的视觉 Token 压缩/剪枝投稿（目标 15–25 篇），直接拉取原始 Reviewer 意见与 AC Meta-Review 文本。*（注意：ICCV 2025 OpenReview 不公开拒稿评审，严禁编造或绕过权限；轨道 B 须在分析中明确标注“ML 顶会公开评审，须区分 CV/ML 共性痛点与 ML 独有挑刺”。）*
4. **arXiv `v1` 转投代理时间戳（`Sol-1`，WP4）**：
   - 对锁定的 ICCV 2025 VTC 全量池，脚本批量调用 arXiv 官方 API（`http://export.arxiv.org/api/query`，注意加 1–3 秒温和限速防触发 429），按标题+第一作者精确匹配获取 `arxiv_id` 与 `v1` 首次提交日期（无匹配填 `null`）。
5. **本地宽口径正则粗筛（高召回，防漏网）**：
   - 在全部标题（及可获取摘要）中匹配：
     - **压缩动作词**：`token.*(prun|compress|merg|drop|reduc|trim|select|budget|schedul|compact|pool|resampl|spars)` OR `visual token` OR `vision token` OR `(kv|cache).*(compress|evict|prun)` OR `(dynamic|adaptive).*(resolution|patch|crop|zoom|frame)`；
     - 同步记录命中总数（预计每届从 ~2,700 篇瞬间压到 **100–200 篇高召回候选**）。

### Stage 2：Sol 语义去噪 + 分层精读（把推理预算花在刀刃上）

1. **Sol 批量语义去噪（只看标题 + 摘要，控制上限）**：
   - 剔除明显假阳性：纯 Diffusion / DiT 图像视频生成加速（不涉及 MLLM/VLM 视觉理解）、纯分类 ViT/CNN 剪枝、纯文本 LLM 剪枝。
   - 得到干净、无偏的 **MLLM/VLM VTC 全量池**（预估 ICCV 2025 约 40–80 篇、ECCV 2026 约 30–60 篇；上限每届 100 篇）。
   - **全量池轻量编码边界**：基于标题 + 摘要（及必要时快速核对 PDF 首页/实验表）填写高确定性字段——`primary_operator_bucket`、`modality_scope`（`M1.4` 严格单选！）、`compression_location`、`training_requirement`、`tier`、`arxiv_v1_date`。**凡未打开 PDF 正文核查的深层指标（如 `theory_level`、`Fig.1` 类型、`hardware_accounting_level`），一律填 `not-inspected`，绝不凭摘要猜！**
2. **Astra 分层深读（Batch 2，只啃最值钱的 60–90 篇一手原文）**：
   - **WP2 顶层配对深读（~30–50 篇，打开一手 PDF）**：
     - 实验组（15–25 篇）：ICCV 2025 全部 VTC `Oral` + `Highlight`；若纯 VTC 不足 10 篇，按顺序同域补齐（① ICCV 2025 邻近 MLLM 视觉表示/效率/解释 `Oral/Highlight`，如已确认 Oral *TAM*；② CVPR 2026 VTC `Oral/Highlight`），**统计时严格拆分“纯 VTC”与“扩展口径”两列**。
     - 对照组（15–25 篇）：从 ICCV 2025 VTC `Poster` 中按模态/桶分层随机抽样（含 *VisPruner* 等代表作）。
   - **WP3 负样本深读（~25–40 篇）**：精读轨道 A（10–15 篇 Findings PDF）+ 轨道 B（15–25 篇 OpenReview 完整审稿与 Meta-Review 文本）。

---

## 三、标准化数据 Schema 与核心统计口径

### 3.1 `data/iccv2025-vtc.jsonl` & `data/eccv2026-vtc.jsonl` 单篇 Schema

```json
{
  "paper_id": "ICCV25-001",
  "title": "...",
  "venue": "ICCV",
  "year": 2025,
  "tier": "Poster | Highlight | Oral | Findings | unverified",
  "tier_source_url": "https://...",
  "official_url": "https://openaccess.thecvf.com/...",
  "arxiv_id": "2412.xxxxx | null",
  "arxiv_v1_date": "YYYY-MM-DD | null",
  "reading_status": "screened | partial | read",
  "primary_operator_bucket": "01-pruning-selection | ... | 08-analysis-benchmark",
  "compression_location": "vision_encoder | pre_projector | projector | post_projector | llm_layers | kv_cache | multi_stage | input_preprocessing | na_non_compressor | not-inspected",
  "contribution_role": "method | mixed | analysis_diagnosis | benchmark_evaluation",
  "training_requirement": "training_free | calibration_only | projector_only_tuning | compressor_training | end_to_end_finetuning | rl_or_post_training | mixed_modes | not-inspected",
  "modality_scope": "image_only | both_image_and_video | video_only | 3d_or_other",
  "vision_structure_explicit": "true | false | not-inspected",
  "vision_structure_detail": "2D grid / quadtree / RoPE / ViT window / none / not-inspected",
  "theory_level": "0 | 1 | 2 | not-inspected",
  "has_counterintuitive_diagnosis": "true | false | not-inspected",
  "module_count_bucket": "1 | 2 | 3+ | not-inspected",
  "teaser_fig1_type": "A_visual_failure | B_pareto | C_pipeline | D_none | not-inspected",
  "has_visual_qualitative_evidence": "true | false | not-inspected",
  "backbones": ["LLaVA-1.5-7B", "Qwen2.5-VL-7B"],
  "backbone_generation": "legacy_fixed | transition | modern_native_res_or_hybrid | not-inspected",
  "task_coverage": ["General-VQA", "OCR-Document", "Grounding-Spatial", "Video", "Reasoning-Math", "Medical-3D-Embodied"],
  "hardware_accounting_level": "0 | 1 | 2 | 3 | not-inspected",
  "flash_attn_compatible_reported": "yes | no | not-reported | not-inspected",
  "evidence_locators": ["PDF p.1 Fig.1", "PDF p.6 Table 2"],
  "evidence_grade": "primary-paper | abstract-only"
}
```

### 3.2 `scripts/analyze_taste.py` 必出报表（写入 `STATS-REPORT.md`）
1. **无偏漏斗日志**：总抓取篇数 → 正则粗筛命中数 → 去噪后 VTC 有效篇数 → 占全会比例。
2. **C2 跨会六会总表**：`ICCV 2025` / `ECCV 2026` / `CVPR 2026`（来自只读 `MLLM`）vs `ICLR / ICML / NeurIPS 2026`（来自只读 `MLLM`）——逐项对比 `M1.1`（前端 vs KV）、`M1.4`（纯图 / 双测 / 纯视频）、`M2.1`（`method` vs `mixed`）、`M2.4`（训练模式）与 `M6.1`（算子桶占比），附卡方/Fisher 检验或效应量。
3. **C4 跨届漂移表（2025.03 → 2025.11 → 2026.03）**：量化 `M4.1`（仅 LLaVA-1.5 占比衰减）、`M4.3`（真机延迟闭环度上升）与 `M1.3`（高分/OCR/多图/视频任务占比变化），外推 **ICCV 2027（2027-03）最低准入底线**。
4. **WP4 arXiv `v1` 转投代理分布**：把 ICCV 2025 VTC 的 `arxiv_v1_date` 分 4 桶（`≤2024-09`、`2024-10~2025-01`[CVPR/ICLR 转投窗]、`2025-02~2025-04`[同期首投]、`≥2025-05`），对比“高概率转投/长打磨组”与“同期首投组”的评测底座数及进 Highlight 比例。

### 3.3 WP3 标准化拒稿理由词表（`REJECTION-KILL-SWITCHES.md`）
逐篇多选编码，每条附 OpenReview URL + Reviewer/AC 原话摘录，并统计**出现频次与致命拒稿率**：
- `K01` 增量打分替换 / 缺乏核心机制洞察
- `K02` 底座过时或评测范围窄（仅 LLaVA-1.5 / 无现代原生分辨率底座）
- `K03` 理论 FLOPs 与真机速度脱节 / 不兼容 FlashAttention
- `K04` 缺少同期最新强基线或对比条件不公平（`AGENTS.md §7` 陷阱）
- `K05` 细粒度视觉任务（OCR/定位/计数）严重退化或回避评测
- `K06` 过度复杂拼凑（多模块堆叠、消融无法隔离真正增益）
- `K07` 视觉中心度不足 / LLM 套壳感强
- `K08` 写作、Fig.1 表达或可复现细节欠缺
- `K09` 理论/数学声明过度包装或证明漏洞
- `K10` 其他（须注明原文）

---

## 四、终极交付物验收标准（`ICCV-2027-TASTE-RUBRIC.md`）

Batch 3 落盘、Batch 4 隔离审计验收通过的 `ICCV-2027-TASTE-RUBRIC.md` 必须包含以下 5 块，缺一不可：

1. **H1–H6 假说裁决表**（对应 [TASTE-FRAMEWORK.md](file:///c:/Users/ZENGZX/Desktop/VTC%20Research/iccv-2027-taste/TASTE-FRAMEWORK.md) §三）：逐条裁定 `支持 / 部分支持 / 证伪 / 证据不足`，列精确样本量与统计指标；凡修正了 [FORUM-RESEARCH.md](file:///c:/Users/ZENGZX/Desktop/VTC%20Research/iccv-2027-taste/FORUM-RESEARCH.md) 初判的条目，保留简短纠错链。
2. **一页纸“ICCV 2027 VTC 审美画像”**：用直白语言给出实证定位——在“纯数学定理 vs 原理型视觉洞察 vs 系统工程”、“纯图高负载 vs 图+视频双测 vs 纯视频”、“简洁单核 vs 多模块系统”等轴上，ICCV 的真实 Sweet Spot 与硬底线。
3. **可嵌入 `SKILL.md` 阶段 5–7 的 `Venue Fit (ICCV-27)` 评分卡**：
   - **5 条硬红线（一票否决 / 强制改造触发器）**，逐条绑定 WP3/WP4 实证；
   - **5 维加权契合度（1.0–5.0 分）**，含 `1 / 3 / 5` 分锚点及权重依据，说明如何作为独立第三列与原科学价值 `V`、冲刺可行性 `T` 并列（不稀释 `V`）。
4. **对 [2026-vtc-landscape.md](file:///c:/Users/ZENGZX/Desktop/VTC%20Research/2026-vtc-landscape.md) 六大候选方向的实证复盘与排序**：
   - 逐一给 **方向 1–6**（及 2 条降级诊断问题）打出 `Venue Fit (ICCV-27)` 分并核检红线；
   - 为 Top-3 方向各给出具体可执行的 **“ICCV 2027 定制改造方案”**（Fig.1 视觉钩子画法、必测 2–3 个现代底座、必打的 2026 强基线、规避 Findings 分流的做法，以及针对 2027-03 截稿的 3 个月倒排可行性判断）。
5. **Batch 4 隔离审计记录（`AGENTS.md §6`）**：简明列出独立 Astra 审计抽检范围、发现的实质/结构问题、返修处置与最终状态（`verified` / `open-disagreement`）。

---

## 五、反脑补与诚实性红线（全批次强制）

1. **绝不凭摘要猜正文指标**：未实际翻开 PDF 的条目，`reading_status` 必须为 `screened`，深层指标必须填 `not-inspected`；统计 Lift 时只用 `reading_status ∈ {partial, read}` 且标明真实分母。
2. **绝不凭二手列表标 Oral/Highlight**：所有顶层标签必须附官方链接（`tier_source_url`）；核实不到一律写 `unverified`。
3. **如实报告“零差异”与“数据不可得”**：若实证表明 ICCV 2025 与 CVPR 2026 在 VTC 上无统计显著 Taste 分化，必须如实写明“两者无显著差异，按 CVF 通用高标准 + 2027 时代底线执行”，**严禁为迎合“每个会 Taste 不同”的前提硬造差异**。
4. **严守 `MLLM` 只读与目录整洁**：只读访问 `MLLM/.../papers.jsonl`；所有新建脚本、数据与报告一律写在 `iccv-2027-taste/`；完工前清理 `tmp/` 临时分片，不把子代理聊天记录存档进正式文档。
