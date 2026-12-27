# PQ · 运行登记

2026-12-27 UTC · gpu39 · [报告](REPORT.md) · [局部树](TREE.md)。命令、版本、父运行、硬件和工作树指纹见各登记。原件在仓外对应编号目录，文件摘要见同目录 `artifacts.json`。PQ00 使用调度默认模型字段，实际仅 CPU 核数据。

| 标签 | Run | 状态 | 秒 | GPU·h | 仓外汇总表 |
|---|---|---|---:|---:|---|
| PQ00-panel | [20261227T124015Z-gpu39-87acc62014cc4c148c61f89ecca3d675](../runs/20261227T124015Z-gpu39-87acc62014cc4c148c61f89ecca3d675.json) | passed | 9.49 | 0.000000 | `scope.csv` |
| PQ01-read7 | [20261227T124109Z-gpu39-525654dcd4924849b4ec501059fe93c1](../runs/20261227T124109Z-gpu39-525654dcd4924849b4ec501059fe93c1.json) | passed | 179.44 | 0.099690 | 逐问预测 |
| PQ01-score7 | [20261227T124410Z-gpu39-49cec75fd55f49f3b2759d36cf47cb4d](../runs/20261227T124410Z-gpu39-49cec75fd55f49f3b2759d36cf47cb4d.json) | passed | 9.40 | 0.000000 | `changes.csv` `scores.csv` `upstream.csv` |
| PQ01-retained7 | [20261227T124457Z-gpu39-dbc186d3bf7143c68f356e36046a1672](../runs/20261227T124457Z-gpu39-dbc186d3bf7143c68f356e36046a1672.json) | passed | 9.13 | 0.000000 | `retained.csv` |

单元测试用执行环境运行 `python -B -m unittest discover -s tests -p test_effectqa.py`，3 项通过。初次手动选到调度环境，缺 huggingface_hub，换回执行环境后通过。
