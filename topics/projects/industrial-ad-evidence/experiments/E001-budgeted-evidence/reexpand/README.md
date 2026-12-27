# 一张图里的细节名额

[方法和结果](../results/reexpand/REPORT.md) · [换支持和门槛](../results/reexpand/CALIBRATION.md) · [只查代表](../results/reexpand/COMPACT.md) · [扩大参考](../results/reexpand/LARGE.md) · [运行汇总索引](../results/overview/README.md)

这些文件由 [E001 调度](../run)从源码快照执行。每次真实推理、评分、审计均用独立 Run。参数、父本、数据与源码摘要、实际 GPU UUID 和命令见各登记的 JSON。复现须按父本读仓外证据并核回执，不能只用六品均值反推。失败登记保留，重跑另开 ID，父本中的失败项仅作失败链关联。不要用当前代码直接代替历史快照。

| 节点 | 输入与实现 | 运行证据 |
|---|---|---|
| D37a/b | [合并与更新](core.py)、[提取](extract.py)、[评分](score.py)。低图选择，分查询与库，面积偏置与重复键。 | [残差](../results/overview/DINO37a-delta.csv) · [相位](../results/overview/DINO37b-massPhase.csv) |
| D37c/d | [各层提名](propose.py)、[保留诊断](rank.py)、[共用浅层](inside.py)。比较同位、整库、局部结构、他图。 | [B3](../results/overview/DINO37c-3.csv) · [真前向](../results/overview/DINO37d-quota3.csv) |
| D37e/f | [序列](stage.py)、[密算](dense.py)、[几何与评分](evaluate.py)、[形状误差](numerics.py)、[计时](service.py)、[验收](audit.py)。 | [74 路密算评分](../results/runs/20261227T025150Z-gpu39-e995d81f8acc49848ab2e83cbaaf793a.json) · [误差](../results/overview/DINO37e1.csv) · [首批同卡参照](../results/overview/DINO37live-b-macro.csv) |
| D37g–i | [定额计数](allocation.py)、[单次前段](router.py)、[实测复算](audit_router.py)、[同卡固定菜单](menu.py)。同额均匀分派的精确期望与一次实际错派分开。 | [选档](../results/runs/20261227T030214Z-gpu39-1d547e2f1e62425ca435b908a9eb264f.json) · [实测验收](../results/runs/20261227T031731Z-gpu39-33912bd2c3f146299ff6c1007e7b23cd.json) · [菜单](../results/runs/20261227T032249Z-gpu39-53c41188fab74734b3a2a71e24fbca81.json) |
| D43 | [八组提取](folds.py)、[分组评分](robust.py)、[选量](budget.py)、[重排积分](cutoffs.py)、[同抽分解](sensitivity.py)。 | [汇合](../results/runs/20261227T031551Z-gpu39-3750464f47dc4d26bf89e594fea4549d.json) · [固定](../results/overview/DINO43d-fixed.csv) · [配对](../results/overview/DINO43d-pairs.csv) |
| D44 | [压缩读出](compact.py)、[交叉评分](compact_score.py)、[计时与次序](../results/compactlive/REPORT.md)。 | [98 相位](../results/runs/20261227T031708Z-gpu39-606a1f79e27e4ed8b9f67cbf257561df.json) · [392 均值](../results/runs/20261227T031708Z-gpu39-8b54e6429f9d4960a466877274d848b3.json) |
| D48a–c | [前后库量](large.py)、[两半互换](large_score.py)、[共同门槛和配对](large_pair.py)。原生密算复用 D41，原始第 11 层分和末层标准分用于双层融合的 T16 回归。 | [分半汇合](../results/runs/20261227T032845Z-gpu39-a2c03285165b4ec093a192380b68d94d.json) · [原生母本](../results/runs/20261227T025218Z-gpu39-c4bd28ea5f1e44d796cbc292f4502034.json) |
| D48d/e | [扩大库量实测](large_live.py)、[逐请求核对](large_audit.py)。 | [32](../results/runs/20261227T033613Z-gpu39-69260c8194254590841bd8d171f41b1e.json) · [64](../results/runs/20261227T033800Z-gpu39-51c70269c30f49bbb7eaacf7b8d693f3.json) |
| D52a/b | [分阶段选量](timing_split.py)、[对调与重折叠](split_score.py)。按同位置总数和相同注意力对数分开比较。 | [均值先导](../results/runs/20261227T033908Z-gpu39-4964a5f9cfb14add9561eddfeed29415.json) · [相位先导](../results/runs/20261227T033908Z-gpu39-72104b214a564998b199578372e386f4.json) |

## 核验范围

- 真实推理用 DINOv2-S/14，模型修订 ed25f3a31f01632728cabb09d1542f84ab7b0056。所有材料限定开发六品，extra、trainfit 及 [D29 登记的训练正常](../results/runs/20261227T011707Z-gpu39-1fbca6f4baef4dbd83831afe3bc5f750.json)。VH 训练来源单列原 fit。其他视角有异常的 C1 无标注工件只用于可见性对照。
- 紧凑读出核对到两个邻域和位移。服务交付按真阳性、假阳性统一保存像素编号的摘要和去重数组，验收用独立实现重建顺序。计时不含事后核验、加载权重、捕获程序及建库。
- D48 初次把 4k 个选定 patch 写成 k 个的断言导致 [32](../results/runs/20261227T033128Z-gpu39-82da0af04d0b489b8a0fa7ef8b08ddc4.json) 和 [64](../results/runs/20261227T033128Z-gpu39-042fc9b3e38a4dc49ec68220758d15b3.json) 先导失败。改正后 [32](../results/runs/20261227T033202Z-gpu39-1a58f8cf0f3e4006ad95dc3376ab7944.json) 通过，[64 训练全查分配失败](../results/runs/20261227T033202Z-gpu39-6aed2a723a36438cbb0cc6c268fe9894.json)后仅对 784 的长查询按 256 行分块，[重试](../results/runs/20261227T033250Z-gpu39-6610af0db4774e4ba042fbdc284287cb.json)通过。三次均未纳入时延汇总。
- [测试 1](../tests/test_allocations.py)核对固定名额分配和 14 个正常的联合积分。[测试 2](../tests/test_cutoff_budget.py)核对独立训练正常门槛与名额重派。交叉核验另见[完整性审计](../results/integrity/README.md)。
