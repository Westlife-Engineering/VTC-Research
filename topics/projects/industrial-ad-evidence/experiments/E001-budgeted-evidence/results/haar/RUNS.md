# HAAR · 运行记录

[报告](REPORT.md) · [树](TREE.md) · [实现](../../haar/README.md)

所有记录均含启动命令、程序快照、父依赖和仓外证据路径。CPU 离线分析。HAAR2 保留写 JSON 的失败，修复后重跑五表逐字节同值。

| 入口 | 结果 | 用时秒 | GPU 小时 |
| --- | --- | ---: | ---: |
| [HAAR1](../runs/20261226T235800Z-gpu39-24cce110c89749f2be7db7477ec460b7.json) | passed | 77.94 | 0.0000 |
| [HAAR2](../runs/20261226T235925Z-gpu39-e2725b902f9942929b53aec609846b79.json) | failed | 15.85 | 0.0000 |
| [HAAR2-r1](../runs/20261226T235947Z-gpu39-ac7ca8a065c94c83b07d362d469cf4bf.json) | passed | 15.76 | 0.0000 |
| [HAAR3](../runs/20261227T000108Z-gpu39-9d746d6fa3ad4eb99874214783e8694c.json) | passed | 12.26 | 0.0000 |
| [HAAR4a](../runs/20261227T000254Z-gpu39-6ba67e4a8c724379aa3acf5b96d854cd.json) | passed | 30.17 | 0.0000 |
| [HAAR4b](../runs/20261227T000348Z-gpu39-fdedf238ef454063a381df4b67486bc8.json) | passed | 12.12 | 0.0000 |
| 合计 | 5/6 | 最长 77.94 | 0.0000 |
