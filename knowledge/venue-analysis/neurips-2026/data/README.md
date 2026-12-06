# 数据索引与复算

研究范围与阅读入口见[主报告](../NEURIPS-TASTE.md)。资料日期为 2026-12-01。论文、投稿事件、评审 note、展示场次在各表使用不同的标识；同篇论文可能有多个展示场次，也可能经过多次投稿。

| 问题 | 冻结数据 | 证据范围 |
| --- | --- | --- |
| 2026 全会筛选 | [目录漏斗](catalog-funnel.json)、[候选](catalog-candidates.jsonl)、[逐条结果](catalog-screened.jsonl)、[人工判定](catalog-decisions.tsv)、[范围及分层汇总](catalog-screening-summary.json) | 官方 Main Track 的论文身份、召回路由、纳排及来源。题名或摘要仅支持筛选。 |
| 2025 同会参照 | [候选](history-candidates.jsonl)、[纳排](history-screen-decisions.tsv)、[同一正则跨届统计](history-crossyear.json)、[八篇正文核读](history-2025.md) | 官表及会议版 PDF。取数和复算命令见历史报告。 |
| 旧库交叉核对 | [四会统计](cross-venue.json)、[133 条原始映射](seed-crosswalk.jsonl)、[7 个异名复核](catalog-aliases.jsonl)、[53 条首次公开日期](seed-dates.jsonl) | 原始映射保留了初筛当时的 pending；异名表是后续作者与版本核验的结果。 |
| 正文分层 | [抽样框](stratified-frame.json)、[逐篇版本与定位](stratified-readings.jsonl)、[字段判据与比较](stratified-results.md) | 核读范围为列出的章节、附录和图表。PDF 版次与大会决定分别溯源。 |
| 评审与拒稿 | [录用 note 索引](review-accepted-notes.jsonl)、[拒稿索引](review-rejected-index.json)、[案例及复算](review-audit.md)、[独立核读](review-reading-check.md) | 官方目录确认录用层级；评审转载及第三方拒稿标签标为 secondary-relay。 |

## 离线复算

[2026 首份主会目录](schedule-2026.jsonl.gz)为压缩 JSONL，每篇保留 forum 或官方替代键、代表展示 ID、全部原始展示行 ID、题名、决定与摘要匹配状态。它保留了候选集之外的论文，供离线复核全会分母和比较日程更新。使用与[来源哈希](catalog-funnel.json)一致的两份原始文件，可以用 `scripts/schedule_manifest.py <schedule.json> <abstracts.csv>` 重建清单。

在 `knowledge/venue-analysis/neurips-2026/` 下运行。默认从固定的跨项目相对路径只读访问 MLLM 冻结的四会库。

```powershell
python -B scripts/catalog_screen.py --check
python -B scripts/compare_venues.py --check
python -B scripts/stratified_readings.py
python -B scripts/check_study.py
```

## 从官表重建候选

官方目录会更新；比对快照哈希后再比候选 ID。在操作系统临时目录接收抓取结果，正式数据保留研究当日的决定。

```powershell
$replay = Join-Path $env:TEMP 'neurips-taste-replay'
New-Item -ItemType Directory -Force $replay | Out-Null
python -B scripts/catalog_fetch.py schedule "$replay/2026.json"
python -B scripts/catalog_fetch.py abstracts "$replay/2026.csv"
python -B scripts/catalog_build.py "$replay/2026.json" --abstracts "$replay/2026.csv" --out $replay
python -B scripts/history_catalog.py --fetch --snapshot "$replay/2025.json" --out "$replay/history-candidates.jsonl" --decisions data/history-screen-decisions.tsv
python -B scripts/history_crossyear.py --schedule-2025 "$replay/2025.json" --schedule-2026 "$replay/2026.json" --abstracts-2026 "$replay/2026.csv" --out "$replay/history-crossyear.json"
```

公开日使用 arXiv Atom 的 published；作者别名和异名有独立核对说明。评审转载仅归档标识和本项目的归纳，原文本可通过逐条链接回查。网络复算与当日快照离线复算应分别解释。[2026 官方导出](https://neurips.cc/Downloads/2026) · [2025 官方日程 JSON](https://neurips.cc/static/virtual/data/neurips-2025-orals-posters.json)
