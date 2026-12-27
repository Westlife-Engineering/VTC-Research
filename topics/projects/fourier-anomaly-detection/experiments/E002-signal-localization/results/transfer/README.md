# 跨产品实测表

[交互比较](../value-review.html) · [全局判断](../../VALUE.md)

[实验报告](../../TRANSFER.md) · [冻结方案](../../transfer/DESIGN.md) · [字段口径](../../transfer/READOUT.md) · [命令与原件](../../transfer/RUNBOOK.md) · [离线重算](../../transfer/recheck.py)

均为 gpu39 RTX 2080 Ti 上的本机测量（local-measurement）。比例按 0 至 1 存储。差值为 method 减 control，正的 miss 差和 false_open 差意味着恶化。空单元格是无支持或不适用。只有 [primary.csv](primary.csv) 的 C、main、M、coverage 纳入本次确认。算子不使用参考图，每类 32 个正常校准组只影响按需开窗。A 是开发，B 是筛查，C 的 Real-IAD 和 VisA 两库等权。MVTec AD 与 KSDD2 各自单报，不进入主比较。

| 文件 | 读法 |
|---|---|
| [inventory](inventory.json) · [support](support.csv) | 排重、公开库划分、Real 审计、锁后补查。每类的校准、查询、同源组和微小支持。这里 positive 是异常图数。 |
| [decisions](decisions.json) · [primary](primary.csv) | A0 触发、A 和 B 逐门槛结果、C 预设比较、空位与通过标志。保留四项校正。 |
| [means](means.csv) · [classes](classes.csv.gz) | 每个阶段、库、类、分辨率和方法的覆盖、完全漏窗、同图排序、整类 AP、门控和面积。classes 的 positive 是前景像素数，anomaly_images 才是异常图数。全查询面积、正常误开、微小覆盖和全异常覆盖使用不同分母。 |
| [paired](paired.csv.gz) · [omission](omission.csv.gz) | 冻结的配对差、变化组和区间。逐组、逐类删除及支持检查见后表。普通区间只作探索。 |
| [products](products.csv) | [产品构成敏感性](../../transfer/PRODUCTS.md)。按类重抽，保留原类均值，不替换主区间。BC 和 ABC 仅作汇总，未经重复计权。 |
| [transitions](transitions.csv) · [high](high.csv) · [high_classes](high_classes.csv.gz) · [conditional](conditional.csv) | 微小域原计数和 M 档双向进退。high 指同图背景前 1% 上域内召回至少一半。conditional 的分母由 reference 指定，交换两法后子集也会变。 |
| [strata](strata.csv.gz) · [interactions](interactions.csv.gz) | M 档[原始形态和全图纹理](../../transfer/SHAPE.md)分层。按域属性分层时同图可进入多层。interactions 只含 A2 的开发双差。 |
| [ties](ties.csv) · [tie_classes](tie_classes.csv.gz) · [tie_comparisons](tie_comparisons.csv.gz) | M 档[平分随机全序期望与可达范围](../../transfer/TIE_AUDIT.md)，不替换固定匿名键的主结果。 |
| [timing](timing.csv) · [sessions](sessions.csv) | 每库方法的首次、预热、正式调用数与稳态毫秒分位。进程启动、等待和退出均在 GPU 小时之内。设备探针另记。 |
| [evidence](evidence.json) | 运行 ID、锁定协议、代码与原件收据摘要、表格指纹、CPU 排序复核和各轮实算量。数据、匿名标识、校准与查询逐图记录保留在执行端。 |

`classes`、`paired` 等压缩表使用 gzip 封装 UTF-8 CSV。Python 可直接使用 `pandas.read_csv`。研究问题的综合判断见[全局审查](../../VALUE.md)。
