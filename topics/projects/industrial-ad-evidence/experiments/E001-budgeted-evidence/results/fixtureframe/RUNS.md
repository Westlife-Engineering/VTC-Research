# RH · 运行登记

[研究问题与结果](REPORT.md) · gpu39 · 2026-12-27 UTC · Tier 3 开发试验。

登记包含执行命令、父运行、分片、修订、硬件、源码和原始证据路径。推理用本地锁定权重，合并评分的模型版本沿两条推理登记追溯。

| 标签 | Run ID | 状态 | 墙钟秒 | GPU·h |
|---|---|---|---:|---:|
| RH00-panel | [20261227T133101Z-gpu39-cd04e25e3a9e42e19023343f4a8c647c](../runs/20261227T133101Z-gpu39-cd04e25e3a9e42e19023343f4a8c647c.json) | passed | 1.33 | 0.000000 |
| RH01-3B | [20261227T133128Z-gpu39-0553f0aacb404f8e9b0d1b624647da4b](../runs/20261227T133128Z-gpu39-0553f0aacb404f8e9b0d1b624647da4b.json) | passed | 139.52 | 0.038756 |
| RH01-check3 | [20261227T133352Z-gpu39-f617225ac3c34320a0e0572d32afc778](../runs/20261227T133352Z-gpu39-f617225ac3c34320a0e0572d32afc778.json) | passed | 1.42 | 0.000000 |
| RH01-7B | [20261227T133406Z-gpu39-33f331b2ac8e4f448200d015c8dee7b6](../runs/20261227T133406Z-gpu39-33f331b2ac8e4f448200d015c8dee7b6.json) | passed | 237.75 | 0.132085 |
| RH01-scores | [20261227T133805Z-gpu39-da1acedfe65b43beb230765511662da7](../runs/20261227T133805Z-gpu39-da1acedfe65b43beb230765511662da7.json) | passed | 1.51 | 0.000000 |
| RH01b-cross | [20261227T133807Z-gpu39-72a8688d18094d2abeddebe9aa51d753](../runs/20261227T133807Z-gpu39-72a8688d18094d2abeddebe9aa51d753.json) | passed | 1.29 | 0.000000 |

原始证据位于 `~/vtc-runs/industrial-ad-evidence/E001-budgeted-evidence/runs/<Run ID>/`。RH00 的 `panel.json` 与 `prompts.json` 锁定图片、标注、配对和题面。RH01 的两个模型各留 `read.jsonl` 与 `text.json`，包括逐题生成、停止标记与 A/B 首词分数。RH01-check3 是首轮 3B 校核，RH01-scores 回读两模型，RH01b-cross 另核交叉比较。

逐条核对登记与仓外 run.json、evidence 及 artifacts.json 内文件字节数和 SHA-256。报告所列 CSV 从 RH00-panel、RH01-scores、RH01b-cross 同名文件原样导出，回读摘要一致。核验限本机同盘。
