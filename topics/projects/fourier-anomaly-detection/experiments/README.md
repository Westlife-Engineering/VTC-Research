# 实验索引

<!-- BEGIN GENERATED INDEX -->

| ID | 实验 | 状态 | 核心结论 | 下一步 |
| --- | --- | --- | --- | --- |
| E001 | [工业微小缺陷需要多少分辨率？](E001-resolution-sensitivity/README.md) | P0–P3 已完成 | 保留 M 档。高清直接取样相对放大对照提升像素 AP，微小图召回未可靠提高 | 按计划停止，保留完整曲线和误报边界 |
| E002 | [哪些频域方法能定位工业微小缺陷？](E002-signal-localization/README.md) | gpu41 已收尾，P0–P3 与扩展已验收 | 固定双窗仅 M 档幅谱白化对梯度通过确认，覆盖提高 7.08 个百分点。按需开窗 0/8 通过。 | 在 gpu39 核验 FP32 与显存，再用开发组检查局部谱和条件正常谱 |
| E003 | [工业异常检测的弹性视觉压缩与计算分配](E003-recursive-routing/README.md) | gpu41 开发 A 和机制复核已收束，B 未打开 | R69 对 ag16 等权全异常召回高 3.92 点，提前调度后同场 P50 比 Full 低 11.22%，比 ag16 高 7.01% | 自主执行结束，保留简单与精简对照，跨产品效果待独立验证 |

<!-- END GENERATED INDEX -->

## gpu39

**从合并后的 `origin/main` 新建独立分支和工作树。** [E001](E001-resolution-sensitivity/README.md) 和 [E002](E002-signal-localization/README.md) 已在同一基线上。保留原始 [HANDOFF.md](E002-signal-localization/HANDOFF.md) 供查阅设计和参考文献。文中关于从旧分支接手和缺少 E001 源码的说明只适用于合并前的提交。

在 gpu39 的仓库根目录确认分支名和路径可用后执行下列命令。目标机尚未实跑。

~~~bash
git status --short --branch
git fetch origin refs/heads/main:refs/remotes/origin/main
git worktree add --no-track -b codex/e002-gpu39 ../VTC-Research-e002-gpu39 origin/main
cd ../VTC-Research-e002-gpu39
git rev-parse HEAD
cd topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization
python3 -B additional/verify_handoff.py
~~~

- **输入。** [E001 的划分规则](E001-resolution-sensitivity/P0.md)、[数据准备代码](E001-resolution-sensitivity/fad/audit.py)和[冻结摘要](E001-resolution-sensitivity/results/p0.lock.json)已合入。E002 引用的 `data.py`、`geometry.py`、`protocol.py` 和 `audit.py` 四份源码哈希一致。原图、掩码、逐图清单和运行缓存仍须在目标机准备。核对[开发输入指纹](E002-signal-localization/results/migration/dev-inputs.csv)及参考顺序，另验掩码。下一轮 RGB 算子不需 Qwen 权重或 E001 推理。
- **开跑条件。** 上述检查只验证交付文件。按[迁移评估](E002-signal-localization/MIGRATION.md)适配 `sm_75`、路径和调度，保留 FP32 和原有高精度归约，分开查询与像素评分。为[待测候选](E002-signal-localization/redistribution/)补齐调度、评分和验收，建立新的运行记录。保留 gpu41 历史证据与 P3 冻结结论。
