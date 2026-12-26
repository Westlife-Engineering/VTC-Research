---
experiment_id: E001
topic_id: industrial-ad-evidence
title: 哪些工件值得多算，哪些视觉证据值得保留？
stage: gpu39 海量探索计划已登记
finding: 待测。考察压缩易损性、正常参照、布局与读出、缺陷可辨别性
next_step: 并行测同图跨预算收益和等量替换，单个原子实验不超过 30 分钟
---

# E001 · 哪些工件值得多算，哪些视觉证据值得保留？

把同一正常工件分别改成有缺陷和有正常扰动的版本，研究压缩改变了哪种响应。再用真实工件检验参照、选点布局和读出方式对报警的影响。单个原子实验最多 30 分钟，一次研究尝试可跨任意多次原子实验，累计时长不限。

1. [gpu39 海量探索计划](PLAN.md)给出尝试的起点和并行方式。执行与复核先看[探索树与回溯记录](TREE.md)。
2. [四个核心想法](../../IDEAS.md)解释研究动机、可组合的对照和目标函数。
3. [论文与可借鉴的对照](../../literature/visual-evidence.md)标明哪些结论来自其他任务，哪些有工业数据支持。

## 先选对照，再确定动作范围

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

## 支持大量尝试的实现建议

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

2026-12-27 · Tier 2 设计。文献 partial，代码入口 docs-browsed，资源 requirements-listed，执行 not-run，最近运行 n/a。实验编号与计划经 GitHub 进入共享基线、gpu39 核对同步且收到启动指令后，在独立工作树开始。按[评测协议](../../../../../protocols/benchmark-evaluation.md)固定各次比较的样本、配置和判分路径，用[仓库工具](../../../../../tools/README.md)登记。源码、配置和精简报告归本目录，大文件留在执行端。
