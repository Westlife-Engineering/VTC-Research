# 实验索引

<!-- BEGIN GENERATED INDEX -->

| ID | 实验 | 状态 | 核心结论 | 下一步 |
| --- | --- | --- | --- | --- |
| E001 | [工业微小缺陷需要多少分辨率？](E001-resolution-sensitivity/README.md) | P0–P3 已完成 | 保留 M 档。高清直接取样相对放大对照提升像素 AP，微小图召回未可靠提高 | 按计划停止，保留完整曲线和误报边界 |
| E002 | [哪些频域方法能定位工业微小缺陷？](E002-signal-localization/README.md) | gpu41 P0–P3、gpu39 迁移与跨产品复核完成 | M 档固定双窗在旧 P3 仅白化胜梯度，在新 C 仅倍频胜空间残差。未证实优于全部低成本方法或能改善模型报警。 | 停止本批机制搜索。保留简单对照，后续优先评估模型在同预算下缺少的证据 |
| E003 | [工业异常检测的弹性视觉压缩与计算分配](E003-recursive-routing/README.md) | gpu41 开发 A 和机制复核已收束，B 未打开 | R69 对 ag16 等权全异常召回高 3.92 点，提前调度后同场 P50 比 Full 低 11.22%，比 ag16 高 7.01% | 自主执行结束，保留简单与精简对照，跨产品效果待独立验证 |

<!-- END GENERATED INDEX -->

## gpu39

**跨产品复核与方法选择。** [分组、条件迭代与停止规则](E002-signal-localization/transfer/DESIGN.md) · [两项正式判断](E002-signal-localization/TRANSFER.md) · [全局研究审查](E002-signal-localization/VALUE.md) · [离线查看](E002-signal-localization/results/value-review.html) · [原始记录与命令](E002-signal-localization/transfer/RUNBOOK.md)

**gpu39 已在独立工作树上完成 2080 Ti 迁移。** [执行与精度核对](E002-signal-localization/GPU39.md) · [开发结果](E002-signal-localization/README.md) · [离线表](E002-signal-localization/results/gpu39.html) · [命令与恢复](E002-signal-localization/redistribution/RUNBOOK.md)

**原接手步骤。** 2026-12-26 从合并后的 `origin/main` 版本 `970d749d34b866815169cec7f4c70072fa2914c6` 新建 `codex/e002-gpu39`。[E001](E001-resolution-sensitivity/README.md) 和 [E002](E002-signal-localization/README.md) 已在同一基线上。原始 [HANDOFF.md](E002-signal-localization/HANDOFF.md) 关于旧分支和缺少 E001 源码的说明只适用于合并前的提交。下列命令为历史交接记录。当前 E002 结果见 [实验入口](E002-signal-localization/README.md)。

~~~bash
git status --short --branch
git fetch origin refs/heads/main:refs/remotes/origin/main
git worktree add --no-track -b codex/e002-gpu39 ../VTC-Research-e002-gpu39 origin/main
cd ../VTC-Research-e002-gpu39
git rev-parse HEAD
cd topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization
python3 -B additional/verify_handoff.py
~~~

- **输入核对。** [E001 的划分规则](E001-resolution-sensitivity/P0.md)、[数据准备代码](E001-resolution-sensitivity/fad/audit.py)和[冻结摘要](E001-resolution-sensitivity/results/p0.lock.json)已合入。E002 引用的 `data.py`、`geometry.py`、`protocol.py` 和 `audit.py` 四份源码哈希一致。本机用已解压数据复核清单、[开发输入指纹](E002-signal-localization/results/migration/dev-inputs.csv)、掩码和参考顺序。RGB 算子无需 Qwen 权重或 E001 推理。
- **首批执行范围。** 按[原迁移评估](E002-signal-localization/MIGRATION.md)适配 `sm_75`、路径和调度，保留 FP32 和原有高精度归约，分卡查询与整类像素评分。首批五项研究仅在 P2b 开发组做新增比较，保留 gpu41 历史证据与 P3 冻结结论。
- **后续独立批次。** Real-IAD 另 27 个产品分为开发 A、筛查 B、冻结复核 C。VisA 随 C 一次评估，MVTec AD 和 KSDD2 仅作压力检查。MVTec AD 2 在此批仅用于排重。后续分析从过往汇总表取数，新增逐图诊断只用 A0 的中档开发数据。下次探索前先做[研究价值审查](E002-signal-localization/value/README.md)，保留停止选项。
