# OZ · gpu39 运行登记

2026-12-27。所有原始文件在 gpu39 的 `~/vtc-runs/industrial-ad-evidence/E001-budgeted-evidence/runs/<Run ID>/`。以下链接记录实际启动命令、源码指纹、权重与数据版本、父运行、资源和证据位置。逐条记录本机回读 artifacts.json 列出的原始产物并核验 SHA-256。逐题输出 runs.jsonl 留在仓外。

| 标签 | Run ID · UTC | 状态 | 秒 | GPU·h |
|---|---|---|---:|---:|
| OZ00-pilot3 | [20261227T114620Z-gpu39-7fff12424f1f4481a1deb88266c00b97](../runs/20261227T114620Z-gpu39-7fff12424f1f4481a1deb88266c00b97.json) | passed | 26.59 | 0.007385 |
| OZ01-cue3 | [20261227T114708Z-gpu39-f9f5b66eb0fd42a6b6548aab243c0271](../runs/20261227T114708Z-gpu39-f9f5b66eb0fd42a6b6548aab243c0271.json) | passed | 26.46 | 0.007349 |
| OZ01-score3 | [20261227T114807Z-gpu39-89ab9a0248954b4d97d490a9dd4813c5](../runs/20261227T114807Z-gpu39-89ab9a0248954b4d97d490a9dd4813c5.json) | passed | 6.43 | 0.000000 |
| OZ02-panel | [20261227T114844Z-gpu39-5d9b3d852efe479bba96b0a9651dcab8](../runs/20261227T114844Z-gpu39-5d9b3d852efe479bba96b0a9651dcab8.json) | passed | 1.11 | 0.000000 |
| OZ02-swap3 | [20261227T114903Z-gpu39-b3ddcce31cac4cd3a22f884fa92bab17](../runs/20261227T114903Z-gpu39-b3ddcce31cac4cd3a22f884fa92bab17.json) | passed | 105.72 | 0.029368 |
| OZ02-tests | [20261227T114926Z-gpu39-5117fa7cc99749398e53571fdf86daeb](../runs/20261227T114926Z-gpu39-5117fa7cc99749398e53571fdf86daeb.json) | passed | 6.27 | 0.000000 |
| OZ02-score3 | [20261227T115052Z-gpu39-1640ba01ae174996a29ab75d32d3c19e](../runs/20261227T115052Z-gpu39-1640ba01ae174996a29ab75d32d3c19e.json) | passed | 7.28 | 0.000000 |

共 7 条，全部通过，累计 0.044102 GPU·h。仅用于质量分析。OZ00 的父运行是 [NK00](../runs/20261227T080520Z-gpu39-47bd55a57d524bfdb9ae19a7f17555d2.json)。OZ01-score3 提供 pilot.csv 与先导可读子组的 cue.csv，后者留在仓外。OZ02-panel 提供 counts.csv（仅取字号 14 的冲突和同码图用于复查）。OZ02-score3 提供本目录其余 CSV。
