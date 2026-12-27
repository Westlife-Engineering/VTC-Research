# P1 · 进一步开发与整产品留出

2026-12-27 · gpu39 CPU · Tier 3 · local-measurement · [Run](../runs/20261226T195756Z-gpu39-6e4e603c91634dfe9d5bcfc02e956f14.json) · [逐类分母](extension.json) · [代码](../../roles/extension.py) · [配置](../../roles/extension.json)

在 [P0](README.md) 外另建 `~/vtc-runs/industrial-ad-evidence/E001-budgeted-evidence/roles/extension.jsonl`。开发只选 `cohort=expand`，查询用 `role=dev`。首批 manifest.jsonl 原封保留。两份清单的工件、ID 和文件摘要无交集。

| 范围 | 参考 | 拟合 | 校准 | 查询正常 | 查询异常 | 其中微小 |
|---|---:|---:|---:|---:|---:|---:|
| 进一步开发，4 类 | 11 | 64 | 121 | 200 | 220 | 159 |
| 整产品留出，6 类 | 14 | 0 | 179 | 300 | 345 | 209 |

**toy_brick 无可用参考。** 三件预留参考中，两件是旧封存复核，一件是旧校准。首次建表假定各类至少一件参考，断言失败。修正验收，记录零分母，保留原样本和筛除规则。未来可比较不依赖参考的六类，需参考的臂在有参考的五类同件配对。不能以校准或查询补齐。产品迁移整组（cohort=transfer，查询为 holdout）尚未解码，参考和校准也未开放。只在冻结方法后用于迁移验证。

## 锁与核查

- 按[已同步的 E002 数据批次](https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/results/runs/20261226T140322Z-gpu39-8efdfe737bb344eab73aec00023fce2b.json)校验输入元数据与逐类原件摘要表，无需检测器输出。只取 Real-IAD 1024 普通 JSON 的 A 组，剔除工业质检留出的 usb 和存在跨产品重复的 phone_battery。按 SHA-256(`IED/E001/P1/42/{product}`) 从小到大，前四类 end_cap、tape、plastic_plug、audiojack 开发，其余 toothbrush、pcb、woodstick、toy、toy_brick、switch 留出。它们曾用于 E002 开发，迁移只表示本项目未参与选型。
- [原取数代码](https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/transfer/cohort.py)预留正常训练前 3 件，取随后 32 校准，测试按标签各取 64。重算 SHA 排名并匹配冻结记录。全量 50,260 个视角的元数据排重，按[工业质检旧规则](../../../../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/realiad/freeze.py)重建实物角色。全剔旧 confirmation，查询另剔旧 calibration、bank，参考另剔旧 calibration。排除[宽松近重复](https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/transfer/SCREEN_REAL.md)两端，涉及 tape 的一对校准与查询、end_cap 的一对校准。该筛查只覆盖旧实际校准和查询，不覆盖新增拟合及参考。1,630 候选共剔 240。每一开发类另取未占用的官方 train 正常与旧 E003 train 的交集，按 SHA-256(`IED/E001/P1/42/fit/{group}`) 升序取 16 件，最终 1,454 件。
- [读取器](../../roles/data.py)同时兼容 P0 带尺寸前缀摘要及 P1 的 rgb_schema=rgb_bytes。P1 的 p0_rank 为统一排序接口，等于原 transfer_rank。仅回读扩展开发 616 件 RGB、异常掩码文件摘要及一件 P0 主参考，留出信息来自已验元数据。没有复验 ZIP 压缩字节或全面排除近重复。新旧项目之间不保证从未见过。校准和留出不得参与拟合选型。
