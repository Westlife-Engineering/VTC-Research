# E006 表格索引与读数约定

[研究结论](../REPORT.md) · [三库 64 项并排阅读](MATRIX.md) · [执行与复验](../RUNBOOK.md) · [单宿主配置](../matrix.csv) · [工业对照](../industrial.csv)

## 从配置查到一次决策

1. 以 `dataset,arm` 在 [完整对照表](comparison.csv) 查到该配置的校准与测试 Run、预算、分母、点估计、区间、与五个参照的差以及微小目标覆盖。校准和测试记录的来源分开列示。`reuse_verified` 表示 E005 的逐图记录经同图回放及本轮全量身份核对后复用。
2. [主表](quality.csv) 按库汇总，[产品表](statistics/by_product.csv) 加上 `category`。[产品阈值表](statistics/thresholds.csv) 按同样三个键连接。严格报警条件为 `score > cutoff`。`rank` 从 1 起算，`ties` 为落在阈值上的校准样本数。`cal_fp` 统计校准集，`fp` 统计测试集。
3. [配置差值区间](paired_intervals.csv) 的 `left,right` 表示左减右。用 [配对报警转移](statistics/transitions.csv) 的 `subset` 区分微小、全体异常和正常图。两类异常中 `rescued` 是多检出的图，`lost` 是原来检出而本次漏掉的图。正常图中二者分别是消除的误报和新增的误报。因此 `rescued − lost` 在异常图上等于检出差，在正常图上等于误报差的相反数。
4. [逐例定位](mechanisms/cases.csv) 用不可逆摘要定位预设事件中排序最前的图，`population` 是同类事件总数。用 [case6.py](../case6.py) 检查入选顺序、位置哈希、两个词的对数概率、阈值和旧分片原始行号。图像、原始逐图文本和全量 token 序列留在执行机。

## 主要估计和筛查

| 文件 | 口径 |
|---|---|
| [质量](quality.csv) · [开发集](development.csv) | `normal,positive,micro` 为各自分母，微小图是阳性子集。`micro_tp,tp,fp` 为整数。各类召回及 FPR 先合计分子、分母，带 `macro_` 的字段及 AUROC、AP 按产品等权。表中比例使用 0–1。开发集只作诊断 |
| [单项区间](statistics/arm_intervals.csv) · [产品差值区间](statistics/product_paired_intervals.csv) | 产品内按组的标签组成分层，同次抽样跨配置配对，独立重抽校准组并重定阈值。`valid` 是有效重复次数。区间为逐项百分位区间，不能当作多重比较校正 |
| [筛查](screening.csv) · [逐一移除产品](statistics/leave_one_product.csv) | 仅 VisA 用双参照规则。`omitted=ALL` 表示保留全部产品，其余值表示删去指定产品。`pass` 同时过 ST、AN 两关，`st_only` 只过 ST，`fail` 未过 ST。门槛在 [PLAN §3](../PLAN.md) 固定 |
| [参数曲线数据](curves.csv) · [相邻性](stability.csv) | 11 个方法分成 12 条轴。进度组按终值和指数分开，B4 同时是两轴的一个点。`endpoint` 是借用的端点。同一配置只计一次筛查，检查相邻通过时排除借用的端点 |
| [逐对新对照](anchor_controls.csv) | 11 个代表值和 VisA 通过项取并集，逐一对 8 个新单宿主与 5 个工业对照，同一名单用于三库。`right_external_encode_search_s` 是该测试集外部编码与查询的进程耗时之和。跨系统差含额外编码器、像素和聚合的影响 |
| [5% FPR 插值](statistics/interpolation.csv) · [阈值附近](statistics/threshold_sensitivity.csv) | 逐产品在测试集正常分上对并列块作分数化插值，期望检出可为小数，仅用于描述相同 FPR。部署式结果使用正常校准分位数，未用插值替换 |
| [读出分解](mechanisms/readout_attribution.csv) · [扰动配对](mechanisms/readout_epsilon.csv) · [扰动筛查](mechanisms/readout_stability.csv) | 交换分数与阈值只用于读出诊断。±10⁻⁶ 同步扰动共三组，候选、ST、AN 分别扰动共 27 组。`adverse_status` 抬高候选阈值并降低两个参照阈值，`favorable_status` 反向。前者不利于相对检出数，同时有利于相对误报数。两者均不代表全指标最坏或最好情形 |

## 分开读定位、保留和报警

- [定位](mechanisms/localization.csv) · [产品定位](mechanisms/map_by_product.csv) · [定位与报警](mechanisms/localization_to_alarm.csv)。`cell_auroc` 是先在单张异常图上对 576 格排序，再对正负格齐全的图等权平均。`max_auroc_all_classes` 对每张图的最高原始分计算产品内图级 AUROC，包含正常图。`signal` 标识原始图，多个配置可共用同一图。它与最后的 Yes/No 报警分各自独立。
- [前缀与覆盖](mechanisms/coverage.csv) · [逐产品覆盖](mechanisms/coverage_by_product.csv) · [覆盖改变与转移](mechanisms/coverage_transitions.csv) · [选序](mechanisms/selection_order.csv)。`area` 是每图保留掩码面积比例的平均，`any_hit,all_cells,full_but_missed` 是图数。32、64 步只观察轨迹。D3 前缀按配额交织。`first_in_block` 是首次分歧落在 1–32、33–64 或 65–192 步的图数。最终入口按原行序排列，选序不同也可能得到相同集合。
- [同入口核对](mechanisms/entry_equivalence.csv) · [MMR 首点与尺度](mechanisms/mmr_scaling.csv) · [回退检查](mechanisms/selector_checks.csv)。同图相同 192 格的入口核对位置、输出及读出。`same_input_comparisons` 每组以首项为基准，计其余项的数量。
- [空间分组](mechanisms/spatial.csv) · [工位分组](mechanisms/layouts.csv) · [分组质量](mechanisms/layout_quality.csv)。工位分组只使用正常参考图。边界指外侧一圈网格。亮度、纹理和布局都是描述性代理，不能给出反光或真实位移的因果效应。
- [β 空间](mechanisms/beta_spatial.csv) · [分阶段](mechanisms/beta_stages.csv) · [微小图逐步曲线](mechanisms/beta_timing_micro.csv) · [对 DY](mechanisms/beta_vs_dy.csv)。`candidates` 按每一步当时未选的格计数，`selected` 只统计最终被该步选到的格。扣分为 `4 × min(A⁰, βC)`，触顶指 β 达到 1，截断指剩余异常项降至零。完整的全图、微小图和正常图逐步表在三份分析 Run 的 `beta_timing.csv`。

## 资源与追溯

| 文件 | 要点 |
|---|---|
| [样本账](population.csv) · [阈值交接](calibration_gates.csv) · [回放](replays.csv) · [小试](smoke_checks.csv) | 区分新增判分、历史复用、回放和额外诊断。小试的 16 张在开发集中只计一次。测试阶段启动时间须晚于该库全部阈值封存 |
| [逻辑输入](statistics/logical_inputs.csv) · [正常特征库](banks.csv) | `dataset_reference_images` 为跨产品参考图总数，`product_reference_min,max` 为单产品库大小范围。参考图已缓存，无须逐查询重新编码。入口 KV 仅计 prefill 完成时 28 层的 Key 和 Value 张量 |
| [阶段](resources.csv) · [设备](gpus.csv) · [进程](gpu_sessions.csv) · [总计](gpu_summary.csv) | 三个不同分解汇总到同一笔 GPU·h。由子进程预启动至回收计时，首次装载归首任务，交接等待和退出归前一任务。监控采样的峰值、框架分配和保留峰值分列。无采样留空。`observed_no_clients` 表示采样时无计算 PID，启动前还要验证空闲显存 |
| [共享环节](shared_components.csv) · [逐配置读出](measurements.csv) | 同图共用视觉前向、检索和选择器计算，随后各配置单独 prefill 与生成。计时用于本轮开销核算。无匹配预热与交错计时的速度结论 |
| [外部资产](experts/expert_assets.csv) · [上游回归](experts/expert_regression.csv) · [实际消耗](experts/expert_phase_cost.csv) · [骨干](experts/expert_backbone_cost.csv) · [系统](experts/expert_system_cost.csv) | 上游回归只做两例，各阶段复核相同原件。合计 CPU 成本取阶段表 `category=ALL` 的含小试字段。按系统展开时会反复展示共用计算，不可相加。未采集实际 CPU 核时 |
| [运行索引](run_index.csv) · [执行清单](execution.json) | 运行链、配置、环境、代码和逐文件清单。时间字段标 UTC 或 Unix 秒。每个运行的完整原始证据位于 gpu41 私有根。空单元格表示不适用或无有效分母，零值如实保留 |
