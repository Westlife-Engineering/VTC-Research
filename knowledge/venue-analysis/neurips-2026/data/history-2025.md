# NeurIPS 2025 同会对照

## 目录、纳排和展示层级

2026-12-01 获取的 2025 年官方展示数据有 6,002 行。主会来源有 5,364 条常规记录和 51 条 Mexico City 补充记录。以官方 UID 归并，两轨记录合为 5,287 篇，每篇恰有一条 Poster 事件和一个唯一 OpenReview forum。同篇可能另有 Oral 场次，展示层级以 `decision` 为准，去重后分为 Oral 77、Spotlight 687、Poster 4,523。官方主席在决定时报告 21,575 份有效投稿和 5,290 篇录用，高出当前公开展示目录 3 篇，差值未定位到具体作品。［官网元数据复算］[展示 JSON](https://neurips.cc/static/virtual/data/neurips-2025-orals-posters.json) · [主席报告](https://blog.neurips.cc/2025/09/30/reflections-on-the-2025-review-process-from-the-program-committee-chairs/)

以主会题名和官方摘要做候选召回，再按工作处理的对象和范围逐条筛选。核心包括 VLM 理解或 VLA 的图像/视频输入 token、从中派生的潜变量、视觉 KV 条目的压缩。输入端选帧与分辨率请求、复用型加速、任务记忆及视觉诊断单列邻近。纯文本压缩、纯视觉生成、数据筛选和参数压缩排除。含压缩子模块的任务系统仅在显式更改视觉表示预算且构成主要设计之一时列核心。排程题名对当前目录固定，筛选过程保留逐行状态、官方入口与理由。［本地复算］[逐篇候选](history-candidates.jsonl) · [筛选决定](history-screen-decisions.tsv)

| 统计单位 | 总数 | Oral | Spotlight | Poster |
| --- | ---: | ---: | ---: | ---: |
| 主会去重作品 | 5,287 | 77 | 687 | 4,523 |
| 双路正则命中的作品 | 197 | 3 | 20 | 174 |
| 语义筛选核心 | 28 | 0 | 1 | 27 |
| 语义筛选邻近 | 36 | 1 | 4 | 31 |
| 排除 | 133 | 2 | 15 | 116 |

题名命中 172，摘要命中 44，交集 19。题名检索会漏掉 HoloV、AutoPrune、EPIC、FastVID 等核心方法。反例是 Spotlight Vist，它将远端文本先渲染成图再压缩，原始输入单元是文本，因此列为邻近。故以 28/5,287 为本次筛选检出比例，未召回论文仍有遗漏可能。［筛选台账及正文抽检］[HoloV](https://proceedings.neurips.cc/paper_files/paper/2025/hash/38b445e98823a02479582302ee3aa8e4-Abstract-Conference.html) · [Vist 论文集版 PDF p.2 Fig. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/2f8b56543953d60f262fb2c4b85c50b3-Paper-Conference.pdf#page=2)

## 定向正文抽检

以下样本对准三个跨年问题：2025 是否已有现代底座和真机账，结论是否随推理成本边界变化，压缩后按需恢复是否已有前例。抽检以 NeurIPS 2025 论文集版为准，页码为 PDF 页码，仅核对列出的正文与附录，样本由案例价值选择。性能为论文所报，展示层级来自 2025 官表。

| 文献 | 核读定位 | 核对结果 |
| --- | --- | --- |
| CDPruner · Poster · 119383 | PDF pp. 8–10，§4.5 Table 4、§4.7 Table 6 | Qwen2.5-VL-7B 的原始 1,296 token 有专门的压缩表，包括 TextVQA、ChartQA、OCRBench。LLaVA-NeXT-7B 的 POPE A100 测量将 2,880 减到 320，报告 prefill 246→38、decode 29→22（表内单位 ms/token），同时列 KV、峰值显存和 F1。两套结果来自不同宿主。[PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/2433fec2144ccf5fea1c9c5ebdbc3924-Paper-Conference.pdf#page=8) |
| MoB · Poster · 119476 | PDF p.6 Theorem 1、p.9 §4.3 Fig. 3、p.38 App. E.4 | 覆盖正则性等假设之下，定理约束两个 Hausdorff 覆盖误差在固定预算与图文耦合下的乘积。性能–延迟曲线在 A800 80 GB 上实测，并扩展到 Qwen2-VL-7B。适合当作“正式界＋可测机制＋实证”的同届 Poster 对照。［最后一句为研究判断］[PDF](https://papers.nips.cc/paper_files/paper/2025/file/6818dcc65fdf3cbd4b05770fb957803e-Paper-Conference.pdf#page=6) |
| FastVID · Poster · 120084 | PDF p.8 §4.2 Tables 4–5、p.9 §4.3，p.22 App. A.1–A.2 | 展示 LLaVA-OneVision、LLaVA-Video 和 Qwen2/2.5-VL 系列。LLaVA-OneVision 低预算案例的 7.1× 对应 LLM prefill 边界，表内分列分段、压缩和 LLM prefill。FLOPs 的计算范围为视觉 token 相关 LLM 运算。[PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/b2e63e36c57e153b9015fece2352a9f9-Paper-Conference.pdf#page=8) |
| InfiniPot-V · Poster · 116667 | PDF pp.3–4 Fig. 1、p.7 Table 2、p.9 §4.3、p.28 Table A4 | 首先按小块编码视频，接近上限时压缩 KV。Fig. 1 将流中逐步压缩和整段预填充后压缩的峰值区分开，在 A100 80 GB 用同一目标 6K cache 对照。Table 2 比较不同机制在 3K、6K 内存预算下的质量，Table A4 另报峰值和 TTFT。[PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/caef5f5e658aa1f7565f063a2cd99726-Paper-Conference.pdf#page=3) |
| StreamForest · Spotlight · 119513 | PDF p.4 §3.1.2 Fig. 2、p.10 Tables 5–6 | 按时间距离、内容相似度、历史合并次数给事件节点排序，在视觉记忆超限时合并。500 帧成本表将视觉编码、内存更新、LLM 分开，PEMF 更新 0.172 s，对照 Similarity Merge 0.183 s，整段总计 6.784 对 6.769 s。质量和运行时间各有独立对照。[PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/6dd91fec726dbed8915a1fbadd91d1d2-Paper-Conference.pdf#page=10) |
| VisionThink · 邻近 Poster · 118060 | PDF pp.3–4 §3.1 Fig. 2、p.8 Figs. 4–5、p.23 App. B.4、p.28 Table 10 | 低分辨率先编码，按需请求原分辨率。Qwen2.5-VL-7B 下，论文的 vLLM 测量显示 VisionThink 相对 Qwen-RL 在 DocVQA 上用时 1,355 对 3,076 s，在作者复核判分的 ChartQA 上为 746 对 447 s。输入路由的成本随重取率和任务改变。[PDF](https://papers.nips.cc/paper_files/paper/2025/file/88be023075a5a3ff3dc3b5d26623fa22-Paper-Conference.pdf#page=8) |
| Retrv-R1 · Poster · 119582 | PDF pp.4–5 §§3.2–3.3、p.8 Table 6、p.25 Table 10 | 对每条候选保留内容 token 与相对查询的关系 token，需要时追加该候选的全量序列。在 CIRR，3B 模型的 R@5 从去掉细看机制的 62.3 到完整的 67.9，相对推理时间从 0.87 到 1.00。其恢复粒度是整候选，给区域级恢复提供可比较的起点。［最后一句为研究判断］[PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/fac28e6ecee78ddcaa938d10bc90cf50-Paper-Conference.pdf#page=4) |
| EPIC · Poster · 116731 | PDF pp.6–8 Tables 1–4、p.19 App. D.2 | 训练主线使用 LLaVA-v1.5 架构与指令数据，逐步改变压缩率或层位。消融在同一预算移除渐进或蒸馏。Table 2 区分 CUDA 时间实测、用工具估算的 KV 用量以及理论 FLOPs。[PDF](https://papers.nips.cc/paper_files/paper/2025/file/6518f9339196e172fa0ceef48a85543a-Paper-Conference.pdf#page=7) |

## 跨届口径

- 2025 正文截稿为 2025-05-15 AoE，2026 为 2026-05-06 AoE。两份会议版反映最终稿的完成面貌，模型、实验与基线具体在投稿或修改哪个时间点加入，需另核公开版本与评审经过。［当届官源］[2025 Dates](https://neurips.cc/Conferences/2025/Dates) · [2026 Dates](https://neurips.cc/Conferences/2026/Dates)
- 这组反例可约束“到 2026 才出现原生动态分辨率底座或真机延迟”“正式定理论文会取得上层展示”等表述。要估计比例变化，需按相同纳入规则在两届分层抽样，并将 prefill、decode、全链路、显存和估算 FLOPs 分别计数。［研究判断］[逐篇对照见上表](#定向正文抽检)
- 2025 的 Spotlight 比例按当前排程为 687/5,287，解读两届的 VTC 展示时要同时报告各自全会基准。2026 引入作者自报贡献类型，其影响需结合其自身类型与评审数据检查。［复算及当届官源］[2025 展示 JSON](https://neurips.cc/static/virtual/data/neurips-2025-orals-posters.json) · [2026 贡献类型说明](https://blog.neurips.cc/2026/04/16/a-choice-of-contribution-types-at-neurips-2026/)
- 同一套 2025 正则重跑于两届官表，题名与摘要并集分别为 197/5,287（3.73%）和 329/7,892（4.17%）。2026 摘要以官方 CSV 与排程 ID＋题名连接，有 7,891 篇可用。这个表衡量两届对相同关键词的覆盖，核心 VTC 数量以语义筛查为准。［本地复算］[跨届计数](history-crossyear.json) · [2026 摘要导出](https://neurips.cc/Downloads/2026)

## 复算

在 `knowledge/venue-analysis/neurips-2026/` 目录使用 Python 3.9 或更新版本执行。当前官表 SHA-256 为 `73bbfc7fb9fbf4f52eae00cebe9cbc085f27493ee2294f2e29f326ef403986f8`。重新下载后若有目录变化，应核对候选变化与原有筛选决定。正文样本的出处和页码在上表。

```powershell
python -B scripts/history_catalog.py --fetch --snapshot "$env:TEMP/neurips-2025-orals-posters.json" --out data/history-candidates.jsonl --decisions data/history-screen-decisions.tsv
```

获取 2026 年排程 JSON 和官方摘要 CSV 后，传入对应文件路径。脚本采用本项目 2026 目录的去重与摘要连接函数。

```powershell
python -B scripts/history_crossyear.py --schedule-2025 "$env:TEMP/neurips-2025-orals-posters.json" --schedule-2026 "$env:TEMP/neurips-2026-orals-posters.json" --abstracts-2026 "$env:TEMP/neurips-2026-abstracts.csv" --out data/history-crossyear.json
```
