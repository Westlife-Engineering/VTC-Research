# E003 运行证据与回读

gpu39 证据归档保存于 `/home/zengzx/vtc-evidence/fourier-backbone-landscape/20261207-gpu39/`，位于实验 Git 工作树及日常 Run 输出目录之外的 `/home` 持久磁盘。E002–E005 各有独立压缩包和成员索引。四包共回读核验 5,682 个成员。每个 Run 保存对应 archive 的 URI、大小和 SHA-256。

| 快照 | 核对范围 | 成员数 |
| --- | --- | ---: |
| E002 | 五臂校准、补测、计时、RefCOCO 和 CQM-A 对照 | 2,755 |
| E003 | 四基线各任务、测速、评测与导出验收 | 1,378 |
| E004 | RefCOCO 位置诊断、复跑、样本清单及执行计划 | 1,181 |
| E005 | ScienceQA 裁剪、题面、后端与方形对照 | 368 |

使用 Run 的 `persistent_uri` 和 `sha256` 核对压缩包，再以原始 `artifact_uri` 去掉前缀 `ssh://gpu39/home/zengzx/vtc-runs/` 得到成员目录。可在 gpu39 用 `tar -tzf <archive>` 查看成员，或用 `tar -xOf <archive> <member>` 回读单个记录。成员索引 JSON 保存各文件的大小及 SHA-256。大体积 Parquet、模型和运行环境由原协议的版本与源路径定位。锁定的评分与验收脚本可从原提交复查。 [诊断前的科研基线](https://github.com/Westlife-Engineering/VTC-Research/tree/ba82ee2aa486f528ab5eedb62bfd107304d85789)

DocVQA 从 E003 持久化压缩包回读六臂各 5,349 条预测和参考答案，逐题用已锁定 ANLS 实现重算，与逐题原值和汇总均一致。Vanilla 分数型 ANLS 为 21.4467%，用历史二值聚合重放同一批预测得到 28.0052%。RefCOCO 在 gpu39 从原始 trace 和样本文件重放六臂的 25,080 条混合 val 和经成员哈希核验的 10,834 条 UNC val。范围和坐标口径以各指标行的 split 为准。 [基线审计](../BENCHMARK-AUDIT-GPU39.md) · [重评分脚本](../replay_refcoco_audit.py)

