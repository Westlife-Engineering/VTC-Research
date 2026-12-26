# E002 交接给 gpu39

2026-12-26 · 目标 RTX 2080 Ti · 后续仍属于 E002。gpu41 到本批结束，未派发下一轮。下列计划均未在真实图或 GPU 上执行。

**先读** [整体判断与分项索引](EXPLORATION.md)、[原协议](PLAN.md)、[迁移评估](MIGRATION.md)。需要看最终确认时查[原报告](REPORT.md)和[E001 后补对照](LATE-CROSS.md)。按问题查[全图排序](DISPERSION.md)、[空间格上的频率比例](REGRID.md)、[正常参考](MECHANISM.md)和[对应关系](BINDING.md)。[离线表](results/frequency-study.html)下载后可按研究、档位和方法查开发结果，展开分类表可选配对项逐类比较。

## 接手边界

- 从 GitHub 的 `codex/e002-signal-localization` 建独立工作树，记下实际提交。改动前在本目录执行 `python3 -B additional/verify_handoff.py`，仅需 Python 3.8+ 标准库，用于核查本次交付的文件、分母与登记。保留已封存 Run，目标机使用新 Run ID 和证据锁。gpu41 原始数据、缓存、密钥、二进制和父实验目录都未随 Git 分发。[执行记录](ADDITIONAL-RUNS.md)中的绝对路径用于定位历史证据。
- **建议保留原精度迁移，目标机尚待验证。** 先核实 gpu39 的磁盘、数据、驱动和可用卡，重建 `sm_75` 辅助库并更新设备绑定。查询和整类 AP 分开，先验最重的 Fabric 原图。沿用 FP32 和原有高精度归约，禁止通过减分辨率、缩参考库、混合精度或分片 AP 均值来适配。目标机实跑和跨后端复核留待接手后完成。
- 仅在 P2b 开发组做探索和选优。L、M、H、N 四档各自从原图生成，逐档独立处理，不跨档选择或融合。Q 单图与 K16 正常参考分列。暂不研究路由。P3 已用，冻结结论不改，不得把它当新方法的验证集或调参来源。
- 新候选不需 E001 模型分数或权重。仍需相同的**数据划分、几何和评估依赖**。本分支的 E001 目录只有计划与入口。核对目标机已有授权资源或经 GitHub 同步的 E001 版本，按[原始依赖锁](signalops/prepare.py)中的 `CODE` 核对 `fad/data.py`、`geometry.py`、`protocol.py`，按[参考库构造](expansion/prepare.py)中的 `AUDIT` 核对 `fad/audit.py`，再按[数据接入记录](P0-P1.md)重建开发输入。缺少同源数据时先解决来源，不把重新抽样的数据称为原配对。

## 接下来原本准备检验的三个问题

[候选表](redistribution/catalog.py)列有 18 个新读出和 14 个对照，每档 157 对。[前端](redistribution/worker.py)与[合成测试](redistribution/tests)是开发草稿。未锁运行协议、未完成调度、评分接线和汇总验收，没有待恢复的 GPU 任务。建议先固定比较、失败判据和计时口径，再接通同一轮的三部分。

1. **局部频谱是否比局部强度更有用？** [单图方案](redistribution/LOCAL.md)在 Q11 与同平滑的曲率能量图上，用 32×32、步长 16 的窗比较低频功率占比乘 RMS、仅 RMS、仅比例、只含 DC 的版本及同点数乱带。先看响应是否几乎等同 RMS，再看是否真正换窗、找回和丢失哪些区域。若不胜 DC 和乱带，不归因于频率顺序。
2. **离差和梯度相近时，功率在谱上重新分布还有信息吗？** [多参考方案](redistribution/CROSSING.md)对 16×16 DCT 窗，从每张正常图各找一个总交流能量和一阶差能量相近的窗，比较累积尾谱双向交叉并扣除正常间波动。保留单向变化、去掉扣除、乱序、标量、拉普拉斯和 K16Near 都要比较。先查训练正常组留一残差及匹配支持，防止把找不到对应块解释为异常。
3. **信号在像素排序还是在选两窗时丢失？** [评分端诊断](redistribution/PIXEL.md)在盲预测封存后，计算每个微小域对同图全部背景的胜率和背景最高 1% 处的召回。同分按定义分摊。与固定窗、门控、整类 AP 一起逐域查进退。只作诊断，不把掩码引入算子。

主判断沿用 10% 固定双窗、域内至少一半入窗、完全漏窗和两库等权。另列首窗、5% 与 20%、正常误开和门控覆盖。先锁同权限最强对照，保留所有比较、失败和代价。按场景或工件重抽，复查两库分歧、剔除 Vial、同分换窗和有效变化组数。重复使用开发组的区间只作探索解释。

## 输入复核

MVTec AD 2 用 Fabric、Rice、Sheet Metal、Vial。Real-IAD 用 [1024 版](https://huggingface.co/datasets/Real-IAD/Real-IAD/tree/6713deac4c5fb286c2139b2d674258a25af5ddde)的 bottle_cap、mint、usb_adaptor，限 C1。同场景各光照和同工件各视角保持整组隔离。开发 926 图、471 组，微小图 388 张、212 组、784 域。校准 234 张，训练正常参考 112 张，计时 104 张为开发子集。

- E001 `manifest.jsonl` 的 SHA-256 为 `1e6036696de82592c79fb371f28b7bfb4a45df0123e3726b4da4dc6413180ab8`。另核对来源、掩码、分组、参考顺序和[几何](results/geometry.csv)。
- [28 行图像指纹](results/migration/dev-inputs.csv)按类和角色分列。每图取 [rgb_hash](signalops/frontend.py)，对原尺寸哈希排序后调用 [digest](signalops/provenance.py) 得 `set_sha256`。四档列按锁内顺序对各自有效图哈希列表直接调用 `digest`。这可分别发现取样、排序和缩放差异，不能验证掩码。
- 新生成的匿名键会影响[精确同分的选窗](signalops/windows.py)。同一次目标机研究共用同一把本地键，重新配对全部对照，并分列同分改变。不要转移旧私钥或预设跨机逐图一致。

## 以上完成后再考虑

| 何时值得继续 | 可以检验的下一问 | 参考 |
|---|---|---|
| 局部频率响应与强度高度重合 | 从[已有 LogGabor](expansion/MODES.md)出发，固定各带能量，打乱跨尺度相位对应。与普通边缘配对检查细线、孤立点与边界 | [S1 相位](../../literature/LITERATURE.md#s1) · [S2 尺度](../../literature/LITERATURE.md#s2) |
| 正常误报主要集中在重复花纹或匹配无支持处 | 沿用[单图晶格](expansion/STRUCTURES.md)作对照，另用训练正常图估计周期和背景谱。同参考数内固定位置与候选数，对比白化、周期预测残差和普通块差 | [S3 杂波](../../literature/LITERATURE.md#s3) · [S5 参考](../../literature/LITERATURE.md#s5) · [S7 周期](../../literature/LITERATURE.md#s7) |
| 同图像素有优势但双窗无改善 | 冻结连续响应图和面积，单独检验热点连通性、邻域聚合与重复覆盖。保留[原双窗](signalops/windows.py)读出，单列选窗规则的贡献 | [S6 图邻域](../../literature/LITERATURE.md#s6) · [S8 定位](../../literature/LITERATURE.md#s8) |

这些是可证伪的备选假设。若改进只来自单一场景、不同信息权限或更大的搜索范围，记录反证后停止该线。
