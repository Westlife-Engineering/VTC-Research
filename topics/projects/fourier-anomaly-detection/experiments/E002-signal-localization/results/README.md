# E002 结果入口

[全局判断与取舍](../VALUE.md) · [跨产品确认报告](../TRANSFER.md) · [离线交互表](value-review.html) · [每轮审查要求](../value/README.md)

## gpu39 跨产品迁移与全局判断

| 要回答的问题 | 实测与复核 |
|---|---|
| 换产品后能否复现 | [两项正式比较](transfer/primary.csv) · [完整分母与敏感性表](transfer/README.md) · [锁定方案](../transfer/DESIGN.md) · [执行记录](../transfer/RUNBOOK.md) |
| 旧方法、空间和色度对照是否已够用 | [历史方法与几何参照](value/README.md) · [新产品分库计时](transfer/timing.csv) · [同预算融合的得失](value/fusion_changes.csv) |
| 哪些缺口值得解决 | [模型与信号](value/model.csv) · [遗漏分层](value/missed.csv) · [无损乐观估计](value/exclusive.csv) · [多方法共同遗漏](value/structure.csv) · [无标签信息的排序能力](value/concordance.csv) · [复核顺序](../value/RUNBOOK.md) |

跨产品批次只在 A 组开发。B 做一次筛查，C 中两库用于预设比较，另外两库只作压力检查。全局汇总没有新增确认比较。离线表可在本地打开，查看不同输入和成本，不能把切换条件后的结果当作独立确认。

[gpu39 开发交互表](gpu39.html) · [gpu41 综合判断](../EXPLORATION.md) · [gpu41 补充交互表](frequency-study.html) · [E001 最终对账](../LATE-CROSS.md) · [原迁移评估](../MIGRATION.md) · [交接](../HANDOFF.md)

## gpu39 的 2080 Ti 开发复核

以下五项简写限于 gpu39 的首批开发研究。跨机检索请用目录名或 Run ID。历史 gpu41 文档中的 D 指 E001 后补对照，H 指相位交叉与对应研究。两机结果分别登记。这里只复用 P2b 开发组，原确认结果见 [P3](P3/DETAILS.md)。

| 问题 | 方法与边界 | 汇总与反例 | 统计复查 | 证据与命令 |
|---|---|---|---|---|
| 2080 Ti 能否保持原精度 | [迁移核对](../GPU39.md) | [10 卡测试](redistribution/hardware.csv) · [CPU 对账](redistribution/backend.json) | [跨机汇总](redistribution/all-controls.csv) · [显存](redistribution/memory.csv) | [执行顺序](../redistribution/RUNBOOK.md) |
| D 局部低频与条件正常谱 | [结论](../REDISTRIBUTION.md) | [主表](redistribution/main.csv) · [背景排序](redistribution/ranking_macro.csv) · [选窗](redistribution/readout-total.csv) | [比较](redistribution/contrasts.csv) · [判定](redistribution/decision.csv) · [计时](redistribution/timing.csv) | [回执](redistribution/evidence.json) · [复查](../redistribution/recheck.py) |
| H 倍频相位与正常块变化 | [结论](../HARMONICS.md) | [主表](harmonics/main.csv) · [背景排序](harmonics/ranking_macro.csv) · [与 D 比较](harmonics/tables/prior_comparisons.csv.gz) | [比较](harmonics/contrasts.csv) · [判定](harmonics/decision.csv) · [计时](harmonics/timing.csv) | [回执](harmonics/evidence.json) · [复查](../redistribution/recheck.py) |
| R 固定热点改选窗 | [结论](../AGGREGATION.md) | [主表](aggregation/main.csv) · [行列结构](aggregation/spatial.csv) | [比较](aggregation/contrasts.csv) · [判定](aggregation/decision.csv) | [回执](aggregation/evidence.json) · [复查](../aggregation/recheck.py) |
| T 同分期望和几何上界 | [结论](../TIES.md) | [主表](ties/main.csv) · [择峰附表](ties/peak_effects.csv) | [比较](ties/contrasts.csv) · [决定有无变化](ties/decision.csv) | [回执](ties/evidence.json) · [复查](../ties/recheck.py) |
| I 同场景光照与门控 | [结论](../ILLUMINATION.md) | [A2 四类汇总](illumination/main.csv) · [分项](illumination/tables/classes.csv.gz) | [各光照](illumination/contrasts.csv) · [区间与去类](illumination/decision.csv) | [回执](illumination/evidence.json) · [复查](../illumination/recheck.py) |

[离线表](gpu39.html)可在浏览器本地选择研究、输入权限或响应图、候选、对照和分辨率。收录 D、H、R 的同轮配对，另展示 T 中对应的贪心同分期望和双窗几何上界。光照折叠表可另选方法和类别，查看各光照的开关进退和按需覆盖分解。跨轮 K16 比较另查压缩表。T 的上下界是枚举选择的范围。I 的区间只对 A2 的场景平均差计算。三项追加评分未重新推理。所有逐图输出、掩码和密钥留在执行端。[Run 登记](runs)给出命令、物理路径、数据、源码及证据摘要。

## gpu41 四档主实验

[原实验结论](../REPORT.md) · [主实验交互表](explore.html) · [开发矩阵与逐方法曲线](DEVELOPMENT.md) · [复核差值图](P3/confirmation.svg) · [运行与复算](../RUNBOOK.md)

[首轮三类原始计数](P2a/DETAILS.md) · [开发分类对照](P2b/DETAILS.md) · [机制和参数复核](DIAGNOSTICS.md) · [确认分类与门控](P3/DETAILS.md) · [E001 交叉结果](CROSS-RESULTS.md)

下载交互表后可直接用浏览器打开，无需联网。可切换开发阶段、单图或单参考、库、类别、固定窗与按需开窗。排序和分组只改变展示。同档简单对手按相应阶段的完整支持集选择。P3 页面只呈现冻结的比较。

| 范围 | 基础指标 | 分类明细 | 成对比较 | 机制 | 几何参照 |
|---|---|---|---|---|---|
| 三类首轮，仅描述 | [P2a](P2a/base.csv) | [各类](P2a/by-class.csv) | [八项](P2a/comparisons.csv) | [机制](P2a/mechanisms.csv) | [固定、随机与 GT](P2a/geometry.csv) |
| 七类开发，含首轮 | [P2b](P2b/base.csv) | [各类](P2b/by-class.csv) | [八项](P2b/comparisons.csv) | [机制](P2b/mechanisms.csv) | [固定、随机与 GT](P2b/geometry.csv) |
| 互斥组复核 | [P3](P3/base.csv) | [各类](P3/by-class.csv) | [八项](P3/comparisons.csv) | [随候选复核](P3/mechanisms.csv) | [固定、随机与 GT](P3/geometry.csv) |

- [逐类有效尺寸](geometry.csv) 保留画布、倍率和有效宽高。算子只读取有效像素。N 不缩放。阶段子目录的同名表记录几何参照，四档复用同一批原图窗，展示一份。
- [开发排名](P2b/rankings.csv) 含有理数权重下的精确分值、简单对手差与同权限完整排名差。[替换参考](P2b/alternate_reference_comparisons.csv) 报告同一支持集上优势是否反向。[锁定摘要](P3/lock-summary.json) 不含逐图 ID。
- [开发弱类复算](P2b/weak_class_sensitivity.csv) 与[确认弱类复算](P3/weak_class_sensitivity.csv) 每次只剔除一个支持不足五组的类别。[确认正常组](P3/new-false-opens.csv) 按类列正常图数和独立正常组新增误开数。零新增时的单侧上界按该类全部可配对正常组计算。
- 各阶段的 `tables/` 保存从完整汇总表无损压缩的 CSV。使用 `gzip -dc` 或 pandas 读取。完整列解释见[统计说明](../STATISTICS.md)。`paired_metrics` 包括图和组的增减、持平、变化组数、区间及有效重抽数。`macro_metrics` 与 `class_metrics` 覆盖主值、辅助算子、机制、不同面积，以及 P2b 的热点、参数和替换参考。通道级诊断单列。
- `tables/costs.csv.gz` 按类给出首调用、暖机、参考预计算、驻留、峰值和查询增量。显存为 PyTorch 分配字节数，保留池另列。`tables/calibration.csv.gz` 记录正常校准数、次序统计量和门限。开发与复核按各自抽样单独汇总 P50 和 P95，单位毫秒。未给 GT 几何参照计时。
- [进程与后端冷启动](startup.csv) 的 `timer` 行按会话和物理卡去重。`backend_ms` 从 Python 库导入完成计到 CUDA 后端设置返回。`standalone` 行在独立进程中增加 CUDA 同步，`backend_synced_ms` 包含同步，`process_synced_ms` 还包含拉起 Python 和导入库。单位为毫秒，不含样本与算子。
- [原图重算](backend-check.csv) 对 M 档 Q01、Q11 的每张查询做 CPU 与 GPU 的数值核对。图分最大绝对和相对误差为 `abs_error`、`rel_error`，窗分最大绝对差为 `max_density_delta`。`same_first` 和 `same_both` 分别统计第一窗和两个有序窗坐标完全一致的图数。
- `diagnostics/` 汇总实际可用的光照和排序、厚度、短边、贴边、区域数、大缺陷图上的小区域、配准位移及失败、频带选择和旋转周期对照。厚度定义为两倍最大内部像素中心距离减一。光照排名只在标准光和目标光共有的场景上计算。微小组不足五组的光照分层仅看计数。
- `E001/` 只在父阶段验收通过后生成，读法见[交叉说明](../CROSS.md)。`tiny-counts.csv` 是首张 M 参考、块 16、共同成功且有热图的微小图区域计数。每个区域在两套方法中各自达到 50% 才算共同覆盖。缺读出的单元留空。阶段状态、源收据和导出校验见[证据索引](evidence.json)。

## 补充研究

[第二份交互表](frequency-study.html)只用开发组数据。下载 HTML 后可独立查看，报告和来源链接需要保留目录。按研究、分辨率、面积与开窗方式查看同档比较。多数研究的 10% 主表附时间、正常误开和漏窗。5%、20% 只作敏感性复核。不同输入或参考权限分开读。没有达到区间支持条件的配对只显示计数。

| 开发问题 | 报告 | 10% 主表 | 配对原表 | 专项证据 |
|---|---|---|---|---|
| X 独立扩展 | [分解与正常参考](../EXTENSION.md) | [总表](extension/main.csv) | [配对](extension/tables/paired.csv.gz) | [各分量](extension/responses.csv) |
| Y 选带和位置 | [频带、白化、融合](../FREQUENCY.md) | [总表](frequency/main.csv) | [配对](frequency/tables/paired.csv.gz) | [融合双差](fusion-check/interactions.csv) |
| U 方向与正常相关 | [方向、拟合与定位](../MECHANISM.md) | [总表](mechanism/main.csv) | [配对](mechanism/tables/paired.csv.gz) | [正常留一](mechanism/normal_loss.csv) |
| V 筛分 | [BEMD 复核](../SIFTING.md) | [总表](sifting/main.csv) | [配对](sifting/tables/paired.csv.gz) | [去掉已见组](sifting/remaining.csv) |
| J 整图读出 | [分散度与开窗](../DISPERSION.md) | [总表](dispersion/main.csv) | [配对](dispersion/tables/paired.csv.gz) | [门控](dispersion/gates.csv) · [同分纠正](readout-check/lights_verified.csv.gz) |
| H 对应与相位 | [位置轮换与交叉项](../BINDING.md) | [总表](binding/main.csv) | [配对](binding/tables/paired.csv.gz) | [拆解图](binding-decomposition.svg) · [双差](binding/diagnostics/effects.csv.gz) |
| Z 模型后处理 | [分数格排序](../POSTMAP.md) | [总表](postmap/main.csv) | [配对](postmap/tables/paired.csv.gz) | [网格排序](postmap/grid_rank.csv) |
| G 同格频带重排 | [重排与热点](../REGRID.md) | [总表](regrid/main.csv) | [配对](regrid/tables/paired.csv.gz) | [同图背景配对](grid-loss/gridloss_pairs.csv.gz) |

每个开发目录的 `methods.csv` 表明方法和对照角色，`contrasts.csv` 列出逐项比较，`focal.csv` 限定各自主问题。H 的 54 种循环轮换归入辅助读出，不参与择优。V、J、G 有各自的完整判据，不能仅凭统一筛查标记判断。基础配对表的 `gated_support` 合并固定窗规则和门控点值条件，门控变化数及区间另读[支持表](paired-support.csv.gz)。[页面与图件摘要](frequency-view.json)和[逐 Run 证据](../ADDITIONAL-RUNS.md)可回查来源。

D 是[原冻结比较的 E001 对照](late-cross/spatial.csv)，另列[身份与缺项](late-cross/tables/audit.csv.gz)、[最终阶段可用性](parent-final/availability.csv)、[转移层权重复核](cross-weights/P3-transitions.csv.gz)。它不属于上述开发筛选。设备移交核对[显存](migration/memory.csv)与[输入指纹](migration/dev-inputs.csv)。

## 计量约定

表中分数与变化用 0–1 比例，`area`、`hot` 用百分数，`saved_windows` 是每图平均节省的窗数。正文与图件把比例换为百分数，差值为百分点。生成的 Run 指标带独立单位。`miss` 是微小图所有区域都未碰到，`region_miss` 是区域级完全未碰到。`first` 只计算第一窗。`weighted` 是微小图的缺陷像素覆盖比，仍先按图计。

强制双窗和按需开窗分开读。前者会对每张图选两个窗，`false_open` 来自独立校准的后者。gpu41 主实验的随机对照先在图内平均 20 次。带 `draws` 的整数分子与分母包含全部抽签。固定对照和 GT 各只有一次。该 GT 采用同一贪心规则，不保证全局最优。gpu39 的 [T 几何上界](../ties/GEOMETRY.md)另行枚举所有合法窗对，在每图中用标注求可同时覆盖的最大域数，仅供诊断。

图级微小标签由原始 GT 并集定义。主覆盖在每图内对 8 连通区域等权，再对同一场景或工件的图、同类的组、同库的类和两个库逐层等权。由整表累计区域或图数相除得到的比例通常与主指标不同。像素 AP 逐类合并正常与所有异常的原坐标连续分数后计算，I-AUROC 取整幅图分。两项均在类内以原始观察为单位。空白包括不适用、支持不足或未运行，不能当零填写。
