---
experiment_id: E001
topic_id: industrial-ad-evidence
title: 哪些工件值得多算，哪些视觉证据值得保留？
stage: 工业 MLLM 视觉压缩初探已收口
finding: 描述、定位和按规则行动需要不同证据。按字段补读能救回部分定位，读图层段依赖架构
next_step: 暂停新实验。保留跨问复用、证据归属与复查成本问题
---

# E001 · 哪些工件值得多算，哪些视觉证据值得保留？

[阶段结论与开放问题](../../FINDINGS.md) · [全局研究拓扑](../../TOPOLOGY.md) · [当前状态](../../STATUS.md) · [决策树](TREE.md) · [分支证据](REPORT.md)

**E001 已结束本轮实验。** 先按[全部分支回顾](results/review/README.md)阅读观察、反例和迁移判断。查具体结果可从[编号索引](results/review/COVERAGE.md)、[汇总表](results/overview/README.md)或[终查记录](results/integrity/README.md)进入。以下实现与预算规则说明本阶段怎样开展探索。

<details>
<summary>展开查找各组实验、对照与实现</summary>

**交付与更新**　[跨模型复查](results/referral/REPORT.md) · [过期撤回](results/retakeupdate/REPORT.md) · [夹具坐标](results/fixtureframe/REPORT.md) · [改签规则](results/juicerule/REPORT.md) · [问哪一项](results/askfield/REPORT.md) · [调拨](results/traybalance/REPORT.md)

**迁移与失效**　[跨模型投影](results/claimkey/REPORT.md) · [技术术语与语种](results/languageshift/REPORT.md) · [键值压缩](results/localresponse/REPORT.md) · [换光选区](results/lightroute/REPORT.md)

**回答的依据和复查**　[缺项拒选](results/absentchoice/REPORT.md) · [置信度与重读价值](results/choiceconfidence/REPORT.md) · [可见标尺](results/gaugeqa/REPORT.md) · [候选与答码](results/valuebind/REPORT.md)

**什么时候需要看图**　[按词读图](results/latejoin/REPORT.md) · [末步读取文字](results/latejoin/RELAY.md) · [工单实测](results/latecost/REPORT.md) · [平移自查](results/framecheck/REPORT.md)

**语义与组装**　[使用影响](results/effectqa/REPORT.md) · [同品两种属性组合](results/composefields/REPORT.md) · [跨件码牌](results/codifference/REPORT.md)

**定位与外观**　[分字段恢复视觉行](results/reportbank/REPORT.md) · [自述能否定位](results/phrasebox/REPORT.md) · [沿线复查](results/traceqa/REPORT.md) · [重读时机](results/reporttime/REPORT.md) · [初检单与纠错](results/priordraft/REPORT.md)

**保留哪一层哪一行**　[读图层段](results/layerbudget/REPORT.md) · [换架构](results/llavadepth/REPORT.md) · [分头取样](results/headphase/REPORT.md) · [语言层实测停算](results/layerexit/REPORT.md) · [正常参考编码](results/referencecodec/REPORT.md)

**两件比较与学习目标**　[隔开多图](results/batchisolate/REPORT.md) · [图间注意力与面积](results/extentmass/REPORT.md) · [大小比较](results/extentqa/REPORT.md) · [按名清点](results/batchname/REPORT.md) · [学习属性分离](results/attributelearn/REPORT.md) · [局部与外围](results/contextinteraction/REPORT.md) · [正常点预测](results/normalside/REPORT.md)

**说明和布局**　[跨架构相反布局](results/leanlayout/REPORT.md) · [手册布局迁移](results/semantictransfer/REPORT.md) · [跨件自述](results/captiontransfer/REPORT.md) · [质量提示](results/qualitycue/REPORT.md)

**操作与共享**　[识别批次规则](results/batchrule/REPORT.md) · [量词核单](results/batchlogic/REPORT.md) · [模拟返修](results/trayproof/REPORT.md) · [位置与通道存储](results/rankwidth/REPORT.md)

**手册和多件归属**　[手册与上下文](results/handbook/REPORT.md) · [选区与图文分差](results/semanticbudget/REPORT.md) · [序列中的工件](results/temporalqa/REPORT.md) · [真实图间边界](results/viewboundary/REPORT.md)

**表达、匹配和补读**　[无选项描述](results/unprompted/REPORT.md) · [可变参照](results/gauge/REPORT.md) · [三图匹配](results/matchref/REPORT.md) · [查询次序](results/queryfields/REPORT.md) · [频域适配](results/spectrumqa/REPORT.md) · [申请补拍](results/retake/REPORT.md)

**属性、核对与对话**　[报告核对](results/amend/REPORT.md) · [同品预报](results/anticipate/REPORT.md) · [正常盘校正](results/normaltray/REPORT.md) · [真实连线](results/wirepath/REPORT.md) · [双槽](results/slotqa/REPORT.md) · [MQT](results/mqtqa/REPORT.md) · [对话删图](results/dialogue/REPORT.md) · [预读](results/firstlook/REPORT.md)

**证据作用范围**　[图间比较](results/specqa/REPORT.md) · [局部明细](results/transplant/REPORT.md) · [仅看重点](results/surround/REPORT.md) · [跨语](results/linguaqa/REPORT.md) · [整盘](results/trayread/REPORT.md) · [正常图学习](results/learnmerge/REPORT.md)

**从读图到工单**　[跨视角选边](results/viewchoice/REPORT.md) · [计数与比较](results/fruitqa/REPORT.md) · [液位](results/liquidqa/REPORT.md) · [补件与取件](results/repairqa/CONTROL.md) · [多问缓存](results/kvreduce/REPORT.md) · [跨模型选择](results/askbudget/LAYOUT.md)

**近期判断**　[输入尺度](results/scalespaceqa/REPORT.md) · [实测代价](results/scaleclock/REPORT.md) · [无框选区](results/reallocateqa/AUTOMATIC.md) · [直接指框](results/pointqa/REPORT.md) · [跨架构](results/crossdensity/REPORT.md) · [图文间距](results/crossdensity/NUMBERING.md) · [批号与工单](results/batchcode/REPORT.md)

**分清读出和内容**　[按题取证或五问共享](results/responsefield/REPORT.md) · [连续与离散干预](results/responsefield/DIFFERENTIAL.md) · [文字读图权重](results/attentionqa/REPORT.md) · [LLaVA 对照](results/crossmass/REPORT.md) · [向量范数](results/normqa/REPORT.md) · [扣除共同偏好](results/offsetqa/REPORT.md) · [双图指配](results/pairingqa/REPORT.md) · [题前缓存](results/prequestion/REPORT.md) · [题在图前](results/causalqa/REPORT.md)

**压缩在哪里发生**　[塔内时机](results/stageqa/REPORT.md) · [两行保留的细节](results/detailqa/REPORT.md) · [正常参照](results/referenceqa/REPORT.md) · [视觉前缀](results/prefixreuse/REPORT.md) · [题面读图](results/textaccess/REPORT.md) · [对话带错](results/carryqa/REPORT.md) · [追加计算](results/revisitqa/REPORT.md)

**多模态入口**　[同图多问](results/multitask/README.md) · [真实位置](results/mirrorqa/REPORT.md) · [无候选描述](results/describepair/REPORT.md) · [跨架构属性](results/binding/REPORT.md) · [两排关系](results/rowlink/REPORT.md) · [局部词](results/localwords/REPORT.md) · [后续工单](results/workorder/REPORT.md) · [证据传播](results/spillover/NATURAL.md) · [双图干扰](results/sharedpair/BOUND.md)

</details>

从受控编辑和真实工件出发，考察工业 MLLM 对不同问题的证据需求。独立视觉路线保留[换库与宽度核查](results/reexpand/AFTER.md)和[入口限制](results/aperture/REPORT.md)等机制线索。单个原子实验最多 30 分钟，一次研究尝试可跨任意多次原子实验，累计时长不限。

1. [阶段报告](REPORT.md) · [复核表与运行来源](results/overview/README.md) · [探索树与回溯记录](TREE.md) · [gpu39 海量探索计划](PLAN.md)
2. [四个核心想法](../../IDEAS.md)解释研究动机、可组合的对照和目标函数。
3. [论文与可借鉴的对照](../../literature/visual-evidence.md)标明哪些结论来自其他任务，哪些有工业数据支持。
4. [单件升级、真实耗时与定位](results/multiscale/REPORT.md) · [小塔实现](smalltower/README.md) · [确认前的角色审计](results/stability/READINESS.md)
5. [报警与报告位置](results/mapfusion/REPORT.md) · [缩小后不可见的变化](results/samplingnull/REPORT.md) · [编辑剂量](results/dose/REPORT.md) · [记录完整性](results/integrity/README.md)
6. [正常库与独立门槛](results/reservoir/REPORT.md) · [复核像素与时延](results/reviewpath/REPORT.md) · [位置与报警的反事实](results/intervention/REPORT.md) · [跨域形状对照](results/transfergeometry/SIGNALS.md)
7. [高清分层选区](results/reexpand/REPORT.md) · [换库与误报](results/reexpand/CALIBRATION.md) · [只查代表](results/reexpand/COMPACT.md) · [扩大参考](results/reexpand/LARGE.md) · [运行链](reexpand/README.md)
8. [跨层复用](results/mergeheads/REPORT.md) · [按品选档](results/prodmapping/REPORT.md) · [学习逐件收益](results/learnallocation/REPORT.md) · [同位选择对照](results/structuretest/REPORT.md) · [照明反例](results/shiftlight/REPORT.md)

## 初探时的对照与动作范围

- **最小校验。** gpu39 单张 RTX 2080 Ti 先试原版 Qwen2.5-VL-3B-Instruct、FP16、SDPA、B1、672²。核对原生 Full 与全行重放的首层长度、位置、有限值和首位 Yes、No 的 FP32 对数概率差。实测完整视觉塔作为参照。可按层分卡测质量、拆视觉编码与语言重放或另测 7B。各自重建基线。
- **工件与产品。** 先核 Real-IAD C1 的 bottle_cap、usb_adaptor 开发工件，排除 mint、usb 等整类留出。按[跨项目角色检查](../../designs/assumptions.md)排除冲突，扩展时另留部分合格产品。正常库、拟合底图、选型、独立校准与复测按工件隔离，同底图衍生样本同组。VisA、MVTec AD 仅用核对过的开发清单。测试掩码只用于事后评分。
- **预算。** 记完整网格行数 N 和语言模型实际接收的视觉行数 K。672² 单图的 N 为 576，保留 1/8 和 1/3 时为 72、192 行。用作可复用对照，允许别的比例和逐图决策。比较不同输入时分开测固定比例、按内容选量和按阶段追加。多图计入参考，提前结束时记录跳过的阶段，层内压缩记录各层行数。
- **分配。** 等量诊断可比较均匀中心、同格均值、正常距离 Top-K。192 行可用 3×1 分区，换网格时重算配额和坐标。视觉直接判分可比较中间层与 merger、固定峰数与固定面积比例、同尺度与异尺度正常参考。按最高两格距离判分时，同距离 Top-K 在 K≥2 时保住分数只是一致性检查。
- **轻量模型。** 对照旧[逐格、局部与全局残差头](../../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/s0/head.py#L26-L54)，按本机特征维度重建。可用同一批合成编辑位置学“缺陷在哪”，对照用响应学“给这里计算有多少用”。匹配样本、容量、更新量，单列实际用过的标注和离线造标代价。分段存验证最佳与末段，研究尝试可继续。

## 比较弹性收益

- **区分选量和选点。** 同一输入规模内比较固定量或逐图选量，分别与均匀或按内容选点交叉。再比较只按产品和尺寸选量、同产品同原始尺寸内置换预算、仅凭预算判分。策略能改分辨率时按决策前信息分层，避免按选择后的网格锁死变化。多步策略可在相同决策状态下置换下一步。分开看动作互补性、事前可预测性与实际净收益。批量统一排序选图和逐张在线决策分列。
- **校准。** 默认沿用路由协议，各产品独立正常分第 ceil(0.95n) 小值，严格超过才报警。冻结整个策略后校准，检查各预算和来源的分数漂移。与分辨率研究比较时另算其 ceil(0.95(n+1)) 口径，n<19 时该口径留缺。n=32 时分别为第 31、32 小，报告实际误报、并列、分母和固定阈值下的双向变化。两种口径都不承诺实测误报为 5%。
- **质量。** 微小为原始非空掩码并集占比小于 0.25%。按产品报微小与全异常检出、误报、救回和丢失，扩大复测再做工件配对区间。合成结果、同产品新件、未参与选型的产品分别报告。掩码覆盖、定位、首分报警单列。若有直接视觉读出，比较同信息下语言模型多解决了哪些错误。
- **成本。** 小批先查视觉塔、检索、路由和读出耗时，测全量和预置选点的节省空间。392² 的 196 行只作近行数参照。用独立开发批找实测平均耗时最接近的固定方案及保形缩图，冻结后复测。差距较大时给相邻点与曲线。逐图记录输入像素、N、K、K/N、各层工作量、参考与调用次数、实际回退，汇总分布和范围。
- **正式计时。** 按[计时协议](../../../../../protocols/latency-measurement.md)同卡独占 B1 测相同工件。统一末位或全序列投影，核对内核。每臂预热 10 次，正反序各一遍。内存 RGB 重新编码到主机首分，含探测、门控、查库、追加、被放弃路径和同步。报总时间、算术均值、P50、P95、峰值显存。成本不等时保留实际差值。测速 OOM 留缺，改配置另列。

## 调度与复现

一条研究尝试可跨多个 Run。按[复现协议](../../../../../protocols/reproducibility.md)保存研究尝试、原子实验、Run、输入和完成范围的对应关系。同一 Run 分段续跑沿用 `run_id`，各段单存日志。独立复验、重评分或研究分叉另建关联 Run。

调度器从每个原子实验启动起设置 1,800 秒截止，按实测写盘时间提前保存并退出。到限只结束该原子实验，未完项从最近检查点缩片续排，记为未完成，保留所属研究尝试。训练分段续接模型、优化器、随机状态和样本游标。

同一底图和编辑版本可以供易损性与分配学习共用。缓存以模型、输入、预处理和获取层区分。重放时把内容索引、视觉坐标、每行代表面积和读出方式分开传递，便于交叉试验。旧 [Engine.readout](../../../fourier-backbone-landscape/experiments/E009-industrial-ad/routing.py#L342-L364) 用同一组索引截取向量和坐标，做布局实验时拆开这两项，锁住文字位置与掩码。注意力干预先做等权回归。仅在输入与完整计算路径一致时复用预测。

## 可复用入口

下表所引本地源码与资料均见本实验的起点 `97e377afaa98635fcd0a0c9694c2cdb6bda0baeb`。借用具体函数前先核接口和配置。

| 需要的能力 | 已有材料 | 移植要点 |
|---|---|---|
| 模型与位置 | [3B 权重锁](../../../fourier-backbone-landscape/experiments/E008-qwen25vl-3b-fourier-finetune/models.lock.json) 的 training_base、[原生加载](../../../fourier-backbone-landscape/experiments/E009-industrial-ad/mmad/engine.py)、[单图路径](../../../fourier-backbone-landscape/experiments/E009-industrial-ad/routing.py) 的 Engine.prepare、readout 和 token_positions | 选原版 Instruct。解除旧路径的 BF16、固定 256 行与外部仓库依赖，按 3B 维度和实际网格构造位置。 |
| 输入与角色 | [Fourier 项目 E001 的 P0 划分](../../../fourier-anomaly-detection/experiments/E001-resolution-sensitivity/P0.md)、[固定摘要](../../../fourier-anomaly-detection/experiments/E001-resolution-sensitivity/results/p0.lock.json)、[数据校验](../../../fourier-anomaly-detection/experiments/E001-resolution-sensitivity/fad/data.py) 和 [分组](../../../industrial-visual-routing/experiments/E003-industrial-quality/defects.py) | 在本机解析资产根目录，按工件核对角色和身份。扩展前交叉核对 [Fourier 项目 E002 的跨产品开发分组](https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/transfer/DESIGN.md)。 |
| 固定对照和评分 | [均匀与多样性](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/ivt/route.py) 的 uniform、diversity，[提示](../../../industrial-visual-routing/experiments/E005-divprune-anomaly-routing/protocol.py) 和 [判分](../../../industrial-visual-routing/experiments/E005-divprune-anomaly-routing/evaluate.py) | 先移植最小可用片段。旧实验的清单、参数和得分不直接作为本机对照。 |

**本机重建开发清单。** P0 锁中记录了执行端路径。gpu39 若无核验过的清单，按 [real_annotations](../../../fourier-anomaly-detection/experiments/E001-resolution-sensitivity/fad/audit_sources.py) 和 [eligible_groups、ranked_groups、assignments](../../../fourier-anomaly-detection/experiments/E001-resolution-sensitivity/fad/audit.py) 在本机重建。3 参考、32 校准、64 开发正常和 64 开发可见异常为 P0 原始角色数。逐项核对工件、同件其他视角、文件和 RGB 摘要后，另存本项目筛除记录、实际分母、角色表及哈希。

2026-12-27 · 用户授权 Tier 3，gpu39 工作树与同名远端跟踪分支起点均为 `a387cf4028baafab2f3628a5e2b438a6919a00f6`。执行动态见[研究树](TREE.md)，仓外证据根目录为 `~/vtc-runs/industrial-ad-evidence/E001-budgeted-evidence`。每个原子实验用 [run](run) 启动，读取 [dispatch.py](dispatch.py) 中的锁和本机环境配置。按[评测协议](../../../../../protocols/benchmark-evaluation.md)和[登记说明](../../../../../tools/README.md)维护。
