# 数据、来源与复算

采集快照日期为 2026-11-29。统计单位为主会论文、Findings 成文或 OpenReview 投稿事件。跨会同作品可有多次投稿事件。

| 文件 | 一行代表什么 | 回查入口 |
| --- | --- | --- |
| [ICCV](iccv2025-vtc.jsonl)、[ECCV](eccv2026-vtc.jsonl) | 正则召回后按标题、摘要及必要正文判定纳入的一篇主会论文。用途是复现第一批入池与轻量编码。 | 每行的官方页面、PDF、阅读状态与定位 |
| [ICCV 筛选](iccv2025-screen-decisions.jsonl)、[ECCV 筛选](eccv2026_decisions.tsv) | 一项纳排决定及其理由。ICCV 邻近高评价列单独保存。 | [ICCV 漏斗与异名](iccv-funnel.json)、[ECCV 漏斗](eccv-funnel.json) |
| [ICCV 展示分层](iccv2025_tier_evidence.jsonl)、[同会邻近](iccv2025_wp2_adjacent.jsonl)、[CVPR 上层候选](cvpr-high-tiers.jsonl) | 关联官源的分层记录；CVPR 列表来自官方两个展示清单与四会库已收录 71 个狭义题名的交集。 | [ICCV 官表](https://iccv.thecvf.com/Conferences/2025/AcceptedPapers) · [CVPR Highlights](https://cvpr.thecvf.com/virtual/2026/events/Highlights2026) · [CVPR Orals](https://cvpr.thecvf.com/virtual/2026/events/Oral) |
| [arXiv 匹配](arxiv-matches.jsonl)、[异名核验](iccv2025-arxiv-seeds.jsonl) | 通过题名及第一作者核对 v1 日期；改题者回查具体版本。 | 每条 arXiv 来源和匹配证据 |
| [负样本池](negatives-pool.jsonl)、[纳排决定](negative-decisions.jsonl)、[各轨覆盖](negative-coverage.json) | 一项公开投稿或出版事件，`sampled` 指定阅读样本；公开评审保存了 note ID、角色与正文。 | 每条 forum、审稿 note、CVF 论文页 |
| [WP2 抽样](wp2-selection.jsonl)、[C4 抽查](c4-spotchecks.jsonl) | 预先固定的论文 ID 和核读定位。 | [分层抽样脚本](../scripts/select_readings.py)、[跨届统计及正文链接](../archive/STATS-REPORT.md) |
| [WP2 正文](wp2-coding.jsonl)、[WP3 正文与公开意见](wp3-coding.jsonl) | 42 篇分层论文与 40 份负样本事件。WP2/Findings 记录核过的页、图、表；OpenReview 按角色保留 note ID、时间与发表状态。 | [高评价与海报](../archive/HIGHLIGHT-VS-POSTER.md) · [负样本报告](../archive/REJECTION-KILL-SWITCHES.md) |

**官方分母。** ICCV 论文集、录用表与去重后虚拟会场各有 2,701 篇。64 个额外 Oral 展示和 Poster 重复。按规范题名及同首作相似标题作初步连接，仍有 SynCity、Purge-Gate、AlignGuard/SafetyDPO 三组题名差异。逐项核对作者后连接完整。早期机构报道使用的 2,698 的历史取数方法未知。ECCV 的 2,997 个展示事件中有 28 个 Oral、135 个 Spotlight 与 poster 共享论文身份，独立论文 2,834 篇。表中保存 `tier_official=Spotlight`，统一 `tier=Highlight` 仅用于筛选上层展示。 [ICCV 主席声明 p.2](https://media.eventhosts.cc/Conferences/ICCV2025/iccv25_main_program.pdf#page=2) · [ECCV 展示数据](https://eccv.ecva.net/static/virtual/data/eccv-2026-orals-posters.json) · [厦大同期报道](https://pami.xmu.edu.cn/info/1003/3163.htm)

**Negative control。** ICCV 2025 Findings 工作坊同时接受先前 ICCV 撤稿或拒稿、ICML 拒稿。CVPR 2026 由 AC 推荐、组织者邀请、作者选择提交，再由 Findings 委员会审查。ICLR 2026 官方流程报告与公开搜索索引的分母不同。NeurIPS 2025 拒稿公开取决于作者选择。OpenReview 取数使用官方 notes/search，按精确 venue ID 分页，按 invitation 查找可见 review、meta、decision 和 withdrawal。公众关键词索引可能遗漏回复。三对跨来源作品 MaMe、Video Parallel Scaling、Region-Based Representations 有相互指针；选定阅卷样本未同时抽中同作品两条事件。 [ICCV Findings 征稿](https://iccv25-findings.github.io/) · [CVPR 作者指南](https://cvpr.thecvf.com/Conferences/2026/AuthorGuidelines) · [OpenReview API](https://docs.openreview.net/reference/api-v2/openapi-definition)

## 复算命令

从 `knowledge/venue-analysis/iccv-2027/` 运行。统计只需 Python 标准库，并以只读方式打开兄弟项目的 `papers.jsonl`。抓取脚本另使用本机已有的 requests、Beautiful Soup 与 lxml；整表重抓需要网络。下面各目录均为可清理的回放区，官源变动会触发题名、目录规模或筛选决定复查。

```powershell
python scripts/analyze_taste.py --check
New-Item -ItemType Directory -Force tmp | Out-Null
python scripts/select_readings.py --out tmp/wp2-selection-rebuilt.jsonl

python scripts/fetch_iccv2025.py scan --cache tmp/iccv --out tmp/iccv
python scripts/fetch_iccv2025.py arxiv --cache tmp/iccv --out tmp/iccv --decisions data/iccv2025-screen-decisions.jsonl --arxiv-seeds data/iccv2025-arxiv-seeds.jsonl
python scripts/fetch_iccv2025.py build --offline --cache tmp/iccv --out tmp/iccv --decisions data/iccv2025-screen-decisions.jsonl
python scripts/fetch_eccv2026.py --workdir tmp/eccv
python scripts/fetch_cvpr_tiers.py --out tmp/cvpr-high-tiers.jsonl

python scripts/fetch_negatives.py collect --out tmp/negative
python scripts/fetch_negatives.py shortlist --out tmp/negative
python -B scripts/screen_negatives.py --out tmp/negative
python scripts/fetch_negatives.py replies --out tmp/negative
python scripts/fetch_negatives.py build --out tmp/negative
```

筛选决定是冻结的人工输入。复建新抓目录时若候选有增删，先核实来源变化。公开网页的 CSP nonce 可改变整页字节哈希；复现论文数据要对比规范化记录及其 ID。正式产物保留可复算数据与必要证据，官方论文 PDF 按原址获取。
