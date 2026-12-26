# E002 结果入口

[综合判断](../EXPLORATION.md) · [补充交互表](frequency-study.html) · [E001 最终对账](../LATE-CROSS.md) · [迁移评估](../MIGRATION.md) · [交接](../HANDOFF.md)

## 四档主实验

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

强制双窗和按需开窗分开读。前者会对每张图选两个窗，`false_open` 来自独立校准的后者。随机对照先在图内平均 20 次。带 `draws` 的整数分子与分母包含全部抽签。固定对照和 GT 各只有一次。GT 采用同一贪心规则，不保证全局最优。

图级微小标签由原始 GT 并集定义。主覆盖在每图内对 8 连通区域等权，再对同一场景或工件的图、同类的组、同库的类和两个库逐层等权。由整表累计区域或图数相除得到的比例通常与主指标不同。像素 AP 逐类合并正常与所有异常的原坐标连续分数后计算，I-AUROC 取整幅图分。两项均在类内以原始观察为单位。空白包括不适用、支持不足或未运行，不能当零填写。
