# NeurIPS 2026 主会目录与筛选账

## 目录和判定

2026-12-01 的官方会场快照有 9,275 条展示事件。按 `sourceurl` 取 Main Track 得 8,008 条，再按 OpenReview forum 去重。官方展示 ID 181156 缺 forum，取该条的 `sourceid=-12354` 作为备用身份。去重后有 **7,892 个论文身份**，其中 Oral 114、Spotlight 291、Poster 7,487。展示层级取 `decision`，同篇 Oral 的关联海报也描述为 Poster 展示事件。此分母描述当天会场快照。[展示 JSON](https://neurips.cc/static/virtual/data/neurips-2026-orals-posters.json) · [主会入口](https://openreview.net/group?id=NeurIPS.cc/2026/Conference)

从同日 NeurIPS Downloads 的公开 CSV 导出按展示 ID 连接作者摘要，先校验 Unicode 和标点规范化后的题名。成功连接 7,891 篇。两个响应的原始 SHA-256 与各轨道计数见 [目录漏斗](catalog-funnel.json)。[官方公开导出](https://neurips.cc/Downloads/2026)

| 召回路径 | 篇数 | 复查 |
| --- | ---: | --- |
| 2026 宽标题条件 | 199 | 视觉 token、缓存、帧或分辨率预算、视觉表征和效率 |
| 2026 宽摘要条件 | 759 | 与标题相同的关键词类别。摘要只作范围筛查 |
| 标题、摘要与四会库 133 条种子并集 | 851 | 以 forum 对齐，种子用于补充同义与改名条目 |
| 2025/26 共用标题或摘要条件 | 329 | 标题 279、摘要 97、交集 47。给前一行并集增补 82 篇 |
| 上层的视觉语言和具身领域复核 | 53 | 关键词及官方领域补查带来前两条并集之外的 40 篇，将 Oral 与 Spotlight 分开 |
| 三类路径总并集 | 973 | 核心 47、邻近 142、排除 784 |

核心范围涵盖视觉语言理解或 VLA 中作为主要设计的输入视觉 token 缩减、视觉 KV 压缩、紧凑历史视觉潜变量或按视觉 token 跳过实际计算。邻近范围涵盖在编码前选帧或裁剪、外部记忆检索、视觉语言的表示与诊断、只涉及动作或推理输出的效率工作，以及可与 VTC 作机制比较的几何压缩。跨会比例采用共用门结果，展示层对照采用本届扩展池，所用分母记在各表。共用门的 329 条中有 39 核心、74 邻近、216 排除，扩展补回 8 篇核心。同一研究对象可因候选池宽度不同得出不同篇数。

47 篇核心论文含 **3 篇 Spotlight 和 44 篇 Poster**，其中 25 篇来自原种子。3 篇 Spotlight 是 AdaCodec、Beyond Selection 和 Vision Token Pruning via Query-Vision Interaction Decomposition，视觉预算分别涉及预测编码、变换基截断与结构化剪枝。方法与实验结论由正文表独立核对。[AdaCodec](https://neurips.cc/virtual/2026/poster/148821) · [Beyond Selection](https://openreview.net/forum?id=YySQ07LVAC) · [Query–Vision Interaction Decomposition](https://openreview.net/forum?id=UqphiAp8hm)

973 条筛选由三部分组成。225 条逐篇显式编码，427 条来自冻结的额外宽召回排除表，321 条沿用规则加题名阅览的默认排除。终审前有 342 条沿用默认排除，终审从中增补了 21 条显式判定。按实际查阅记录，证据分为 730 条题名级、222 条题名或作者摘要、19 条另有局部原文定位、2 条另有作者公开答复。联合召回依赖可见题名、摘要中的用词和领域标注，仍有同义术语、纯项目名及摘要忽略支线机制的漏检可能。核心池中 13 条模态及 22 条压缩位置暂记待查。把算量、存储和物理输入序列长度作为不同实验量，抽样和比较时保留这些边界。

独立审查先从默认排除中找出 SPLIT 的 LLaVA 对照，以及 CaC、Vision to Geometry、ActiveZero 和 LTE 的观察取舍。随后回查 136 条带旧库种子或视觉多模态领域标注的原排除项，通过作者公开答复补录 LLaVA 视觉 token 剪枝、RGB–IR 视觉输入路由，并补录选窗、局部取证和视觉表示诊断等邻近工作。SPLIT 和两条以作者答复完成入池的核心均在共用门之外，3 篇 Spotlight 和 39 篇共用门核心的计数保持原值。答复来源保留原始 OpenReview note 与可复核的公开转录入口，正文阅读状态仍为筛查。

## 文件与重放

| 文件 | 内容 |
| --- | --- |
| [catalog-funnel.json](catalog-funnel.json) | 官方响应身份、整表与匹配分母、各条召回路径 |
| [catalog-candidates.jsonl](catalog-candidates.jsonl) | 每篇的官源身份、展示层、作者、检索命中、种子关联与摘要连接状态 |
| [catalog-decisions.tsv](catalog-decisions.tsv) | 核心、邻近和有特别理由的排除，逐篇写机制摘要 |
| [catalog-residual-decisions.tsv](catalog-residual-decisions.tsv) | 额外宽召回条目的排除类别与题名或摘要证据状态 |
| [catalog-screened.jsonl](catalog-screened.jsonl) | 每篇候选的最终范围、证据入口与轻量编码，供分层抽样 |
| [catalog-screening-summary.json](catalog-screening-summary.json) | 共同规则、本届扩展规则与种子的计数 |
| [catalog-aliases.jsonl](catalog-aliases.jsonl) | 七条旧库异名与官方身份的对账，含论文版本和 PDF p.1 |

七条异名均以同一官方展示身份、作者名单和已有 PDF 首页复核。五篇本地固定版本已出现现官表题名。EventPrune 和 TokenPB 的核读 PDF 仍为另一题名。TokenPB 的作者集一致，官表中 Guanlin Li 与 Shifeng Bao 的先后顺序相对 arXiv v2 倒置。

纯离线校验已实跑。重新抓取时，记录源文件哈希。脚本的 CSV 导出经同一官方表单实测，服务器生成导出所需时间可能为数分钟。

```powershell
python -B knowledge/venue-analysis/neurips-2026/scripts/catalog_screen.py --check
python -B knowledge/venue-analysis/neurips-2026/scripts/catalog_fetch.py schedule SCHEDULE.json
python -B knowledge/venue-analysis/neurips-2026/scripts/catalog_fetch.py abstracts ABSTRACTS.csv
python -B knowledge/venue-analysis/neurips-2026/scripts/catalog_build.py SCHEDULE.json --abstracts ABSTRACTS.csv
python -B knowledge/venue-analysis/neurips-2026/scripts/catalog_screen.py
```
