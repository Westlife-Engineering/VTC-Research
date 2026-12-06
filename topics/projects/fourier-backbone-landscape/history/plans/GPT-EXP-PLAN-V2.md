# 实验执行计划书 V2：基于同期官方 `lmms-eval` 的纯净复现与细粒度补测（AutoDL RTX 4090）

> **立项说明（2026-12-03 重来）**：旧版 V1 实验计划 历经 `gpu41 → gpu39 → 4090` 多轮补丁，遗留了 `fp16`、`1024` 分辨率妥协与手写推理脚本，不再沿用。本 V2 计划彻底清空历史包袱，遵循单一原则：**用干净新环境 + 论文同期完整官方 `lmms-eval` CLI，先纯粹复现 Table 4 对齐尺子，再用同一套工具链补测漏测基准**。

---

## 0. 核心原则与工作边界

1. **硬件与目录隔离**：
   - 执行机：**AutoDL 单卡 RTX 4090（24 GiB，原生支持 `bfloat16`）**，历史 SSH 配置见[当时的 AGENTS.md §9](https://github.com/Westlife-Engineering/VTC-Research/blob/a019d3003c98b55e3fe72822db7c3c88ec107839/AGENTS.md#9-autodl-实验服务器)。
   - **新建干净环境（不碰旧 venv）**：在系统盘新建独立虚拟环境 `/root/vtc-lmms-clean/env`（Python 3.12 + PyTorch 2.5.1+cu124 + `transformers==4.51.3` + 完整 `lmms-eval@9a895c44` 依赖 + `Fourier-Compressor@3e30ffa8`），避免被旧环境残留包污染。
   - **仅复用已校验的大权重文件（省去重复下载 15 GB）**：数据盘 `/root/autodl-tmp/vtc-lmms-clean/models/` 下已通过 SHA 校验的两套权重直接只读复用：
     - **W0（Vanilla）**：`Qwen/Qwen2.5-VL-3B-Instruct`（`66285546d2b821cf421d4f5eb2576359d3770cd3`）
     - **W1（Fourier-0.67）**：`whyisverysmart/Fourier-Qwen2.5-VL-3B-0.67`（`efa34af7f4a8a63503d700e5e8595235960f8a67`）
   - 本 V2 的项目源码位于服务器 Git 仓库；上游固定版本源码、数据集缓存与原始日志位于仓外数据盘目录 `/root/autodl-tmp/vtc-lmms-clean/`。
2. **只读、Git 单仓同步与放宽后的运行约束（2026-12-03 修订）**：
   - `c:\Users\ZENGZX\Desktop\MLLM` 严格只读（仅本地存在）。
   - **GitHub 单仓工作流（禁止零散 `scp` 同步回本地）**：将 `Westlife-Engineering/VTC-Research` 仓库直接 `git clone` / `git pull` 至服务器数据盘（推荐 `/root/autodl-tmp/VTC-Research/`）。全部有序代码、脚本、配置、摘要表与 Markdown 记录（`BASELINES.md`、`RESULTS.md`、`LOG.md`、`STATUS.md`）均在**服务器仓库内**按目录生成和维护；模型权重、数据集、虚拟环境、`.tar.gz`、`.log` 及大体积逐题 `.jsonl` 留在仓外 `/root/autodl-tmp/vtc-lmms-clean/` 或由根 `.gitignore` 严格忽略。待实验稳定后，再经用户明确授权通过 `git commit / push -> pull` 有选择地同步，不再使用零散 `scp` 把文件拉回本地。
   - **放宽后的预算与停靠规则**：
     - **取消硬墙钟截断**：按授权任务包完整跑完为止，不再设 3.5 小时之类的紧硬上限（仅在真实报错、进程卡死或异常显存泄漏时中断）。
     - **磁盘仅守剩余底线**：不再卡单轮 `+1/+5 GiB` 增量上限，只须保证运行期间**数据盘余量 ≥ 10 GiB、系统盘余量 ≥ 5 GiB**。
     - **取消过碎的分步强制停靠**：保留开新库前 4–6 题快速冒烟（2–3 分钟防白跑），通过后在单次授权包内连续跑完全部约定任务再统一汇总汇报。
   - **实验严谨性底线（不变）**：各臂独立进程防 monkey-patch 污染；双臂共享 `W0` 处理器、`bf16`、`sdpa`、`256–2304 × 28²`；测速强制等长生成、每次克隆未改写的原始 `grid_thw`、五段与无钩子端到端分开计时；所有实测结果标 `local-measurement` 并保留完整命令与原始路径。

---

## 1. 为什么选用 `lmms-eval@9a895c44`（2025-08-07 同期主线完整工具链）

完整取证见 [EVAL-VERSION-AUDIT.md](../../experiments/E001-qwen-fourier-reproduction/EVAL-VERSION-AUDIT.md)：
- **主线时间匹配**：Fourier-Compressor 首版于 **2025-08-08 05:49:42 UTC** 公布与 ECCV 2026 Table 4 完全相同的 `Qwen2.5-VL-3B` 分数；沿 `main` 第一父节点回溯，该时点前的最后主线提交是 **`9a895c4424b71c65745cf260c6a6b25b25c3e428`**（2025-08-07 UTC，v0.4 系列），避开了 2026 年对 `MME`、`RealWorldQA`、`MMStar`、`POPE` 等评分/聚合的后续改动（此前拟用的 `c5d2e875` 系贡献者分支、8 月 12 日才并入主线，已勘误替换）。
- **数据集 SHA 稳定**：9 个基准对应的 HF 数据集修订从 2025-08 至今全部一致，旧 `lmms-lab/*` 命名空间均正常解析至 `lmms-lab-encoder/*`。
- **依赖干净**：`9a895c44` 不强制 `av>=17.1` 或 `qwen-vl-utils>=0.0.14`，可与 `transformers==4.51.3` 完整运行原生 `lmms-eval` CLI（端到端覆盖数据加载、消息构造、生成、后处理与官方计分）。
- **最小透明接入 Fourier**：不手写评测循环；在 `lmms-eval@9a895c44` 上用极简子类（~20 行）继承默认 **`qwen2_5_vl` Chat 适配器**并注册 `qwen2_5_vl_fourier`，仅在父类初始化后调用官方 `apply_to_qwen2_5_vl(self._model, self.processor, ratio=2/3)`（顺手统计每图原/压视觉 token 数 `#I`），其余 100% 走原版 `lmms-eval` 路径。

---

## 2. 两阶段简洁路线

### Stage 0：新建干净环境 & 5 题 CLI 冒烟（预计 ~15 分钟）
1. 在 `/root/vtc-lmms-clean/env` 完整安装 `lmms-eval@9a895c4424b71c65745cf260c6a6b25b25c3e428`（含 `sacrebleu`、`qwen-vl-utils` 等完整依赖）、`transformers==4.51.3`、`Fourier-Compressor@3e30ffa8dd24fde54f1326cacf217529344f6a16`。
2. 用原生 `lmms-eval` CLI 加 `--limit 5` 在 `mme` 上分别对 `W0`（`--model qwen2_5_vl`）和 `W1`（`--model qwen2_5_vl_fourier`）独立进程各跑一次 5 题冒烟：
   - 显式传参对齐论文 Table 4：**`min_pixels=200704` (`256×28²`)、`max_pixels=1806336` (`2304×28²`)**、`bfloat16`、`attn_implementation=sdpa`、`batch_size=1`、`--log_samples`（显式覆盖 `9a895c44` 默认的 `2048×28²` 上限，并核验静态图实际生效的 `grid_thw` 与处理器行为）。
   - 确认两臂均命中 `9a895c44` 默认 **`Chat` 适配器**、同图压缩前 `grid_thw` 一致、`W1` 的 `#I` 真实发生 ~57% 压缩且无报错。

### Stage 1：纯净复现论文 Table 4（当前唯一授权主目标）
仅跑 **Vanilla (`W0`)** 与 **Fourier-0.67 (`W1`, `ratio=2/3`)** 两臂（独立进程，不跑免训 DCT / Spatial / Arm 2b），用完全相同的原生 `lmms-eval@9a895c44` CLI（默认 Chat 入口）按下列顺序全量对账：

| 顺序 | 任务名 | 论文 Table 4 · Vanilla (`#I=553`) | 论文 Table 4 · Fourier (`#I=236`) | 选它做首轮校准的理由与必须保留的条件 |
| --- | --- | ---: | ---: | --- |
| **1（先跑）** | `mme` | **2138.3** | **2110.8**（`-27.5`） | 六库中评测链归属与总分口径最清晰；使用 `9a895c44` 历史 yes/no 解析，并报 **Perception、Cognition 与总和** |
| **2（再跑）** | `textvqa_val` | **77.6** | **76.1**（`-1.5`） | 六库中默认提示与多参考答案软分跨版本最稳定，且直接衔接后续 OCR/文档线；固定 `validation`、`ocr: false`、EvalAI 软分（×100 对表） |

- **对账与排错规则**：
  - 全量输出官方分数、每库平均原始/压缩视觉 token 数 `#I`、墙钟时间与峰值显存，并保存 `--log_samples` 原始逐题记录。
  - **单一排错分支**：若 `mme` 在默认 `Chat` 入口下相对论文出现明显偏差（如 `> 40` 分或方向异常），先在 `mme` 上单切一次 `9a895c44` 的 `--force_simple`（`Simple` 入口）做 1 次对照并停止汇报，不盲跑 `textvqa_val`；若 `mme` 对齐而仅 `textvqa_val` 明显失配，则按取证报告重点核查论文 §5.1 提及的 LLaVA 脚本例外与 OCR 开关，并停止汇报。
  - **通过门禁**：`mme` 与 `textvqa_val` 分数、方向及 `#I` 压缩幅度与论文 Table 4 对齐 → 尺子校准通过，停止并向用户汇报，等待 Stage 2 授权。

### Stage 2（当前聚焦范围：仅 2 臂，砍掉免训 DCT / 空间池化 / RefCOCO）
- **已完成（Stage 2A 前半）**：`ocrbench` 全量 1,000 题（`W0 783 / W1 719`；HME 大小写修复 `799 / 731`）与 `docvqa_val` `W0` 全量 5,349 题（`92.701`）。
- **本轮收尾包（连续跑完，不中途掐断）**：
  1. **仓库就位与整理**：先在 4090 上 `git clone / pull` 仓库，比对服务器现有脚本/配置与仓库中 `experiments/v2-lmms-clean/` 的差异，将活跃代码、配置、紧凑摘要统一迁入服务器仓库目录内有序管理，检查并完善 `.gitignore`（确保权重、数据、venv、`.tar.gz`、`.log`、大体积逐题 `.jsonl` 全部忽略）。
  2. **补齐 `docvqa_val` `W1` 全量 5,349 题**：在完全同一套 `lmms-eval@9a895c44` + `bf16` + `256–2304 × 28²` 下跑完 `W1` 官方全量分数，与已完 `W0 = 92.701` 正式对表，并更新全量双向转移、分桶热区与 Top 25 错例。
  3. **单页分辨率阶梯与独立五段延迟（2026-12-03 已实测，见 [单页报告](../../experiments/E001-qwen-fourier-reproduction/s2a-profile/SINGLE-PAGE-LATENCY.md)）**
     - 常规档固定同一真实 DocVQA 页和问题，按 256 / 512 / 1024 / 1536 / 2304 × 28² 升档，实际网格封顶即止。各档为处理后输入的像素上限，W1 的 Fourier 压缩参数固定为 ratio=2/3。每次从 RGB 重建输入并克隆原始网格。每臂、每有效档、每种计时模式均预热 5 次、正式测 20 次。常规延迟报告中位数及 Q1–Q3（inclusive 四分位数），加速比取 W0 中位数除以 W1 中位数。
     - 每档额外测无分段钩子的单 token 请求（`clean_one_token_ms`），从 RGB 和问题起算，包含 GPU 同步及 `generate()` 返回开销，作为首 token 延迟的独立近似。与同臂同档 16 / 64 token 的分段 TTFT 核对首 token ID、网格与耗时。单 token 行不计算 TPOT。
     - 16 / 64 token 强制等长 greedy。无钩子的 `clean_e2e_ms` 为端到端主指标。五段为 preprocess、vision_encoder、compressor、llm_prefill、llm_decode。prefill 从语言模型首次完整 prompt 前向到首 logits；分段 TTFT 延伸到首次选出 token，TPOT = decode / (N−1)。报告 prefill、分段 TTFT、单 token 近似与干净端到端的加速比，另列 vision / 分段 TTFT、干净端到端减五段和，以及 allocated / reserved 基线与峰值。
     - 单页结果用于分辨率阶梯分析。实现见 [请求计时](../../experiments/E001-qwen-fourier-reproduction/profile_latency.py)、[配对汇总](../../experiments/E001-qwen-fourier-reproduction/profile_summary.py)、[阶梯调度](../../experiments/E001-qwen-fourier-reproduction/stage2_profile_driver.py)。协议参考 [Braco 附录 J.5](https://arxiv.org/pdf/2609.35232v2#page=22)、[VisionZip 作者的计时说明](https://github.com/JIA-Lab-research/VisionZip/issues/16#issuecomment-2742169813) 和 [公开 Qwen 实现的同步计时](https://github.com/HaojingTONG/VLM-Inference/blob/987a8452f0524ba6b7d9269594c5080e39c296ac/src/evaluation/diagnostics.py#L31-L42)。
- **明确排除项**：本轮**不跑**免训 DCT（Arm 2）、空间池化（Arm 3）与 RefCOCO。

---

## 3. 结果沉淀与仓库同步约定（GitHub 单仓驱动）

- **在服务器仓库内有序生成**：
  - 高层标准件：`topics/fourier-backbone-landscape/{BASELINES.md, RESULTS.md, LOG.md, STATUS.md}` 与 `topics/README.md`；
  - 实验工程文件：`topics/projects/fourier-backbone-landscape/experiments/E001-qwen-fourier-reproduction/` 下有序维护脚本、插件、配置与紧凑结果汇总（`.md`/`.json`/`.csv`）。
- **大文件与原始日志隔离**：权重、数据集、虚拟环境留在 `/root/autodl-tmp/vtc-lmms-clean/` 与 `/root/vtc-lmms-clean/`；仓内若生成临时 `.log`、`.tar.gz` 或大体积逐题/trace `.jsonl`，由根 `.gitignore` 严格忽略，不推上 GitHub。
- **同步机制**：不再零散 `scp` 同步回本地；服务器侧跑完并经审查通过后，经用户明确授权通过 `git commit / push` 推至 GitHub，本地按需 `git pull`。
