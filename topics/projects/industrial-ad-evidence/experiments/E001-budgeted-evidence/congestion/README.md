# DINO32 · 已知积压能否指导当前计算？

[分树](../results/congestion/TREE.md) · [运行清单](../results/congestion/runs.md) · [结果与解释](../results/congestion/REPORT.md)

执行使用实验目录的 [统一入口](../run) 和 [PLAN](../PLAN.md)。各登记文件中 command 记录入口、父本、模型与角色。只使用指定六品 extra 8 参考、trainfit 16 训练正常和 506 个开发件。D32 的时间与误差均使用原报警，关闭反馈也不重估阈值。仅作反馈比较，不训练新分类器。D32 的主任务为按时交报警，报警时实际服务仍会交付两个校正中心。不另行评价位置。

- [freeze.py](freeze.py) 从已审计 C17d 计时抽取每件正反两遍的首分、报警、高清需求和各模板服务耗时。核对 D19a 原序 SHA-256，复用其订单矩阵。第一遍与第二遍是同一工件。
- [schedule.py](schedule.py) 定义所有在线动作可见的信息、等待递推和同品配额对照。[replay.py](replay.py) 算 D32b。主时限 50 ms，另独立重排 25 ms 时限的动作。时延包含前件拖累。各臂从空队列开始，同一到达矩阵、同一工件与遍次。在 1% / 5% 场景有放回抽样，质量报告使用所有复放的总分子和总分母，时长取各复放统计量的均值。
- [service.py](service.py) 从内存中当前 RGB 开始实时执行。时钟为 perf_counter_ns，相对于每次独立重放起点的纳秒保存于 start/end。wall 仅为重放起点前约 2 ms 的墙钟，用于对齐外部监测。带标签的上一批输出只在整条服务序列完成后逐件核查，服务实例从未使用它们做在线动作。shuffle 是例外，其预分配使用已执行反馈的配额和已存候选身份，单独列为离线对照。[audit.py](audit.py) 复核派发、报警、重复观测和时序，将当前动作固定重放以及按模板重推积压分开。
- [direction.py](direction.py) 在预设积压区间用首读是否已过阈值做分向准入。主反馈全部允许，keepAbove 只准首分超过门槛，keepBelow 只准首分未超过门槛，half 取固定伪随机数小于 .5，strict 全拒。empirical 单独用当前模板中高读服务最大值替代 24 ms。实时服务未采用这些变体。
- [switch.py](switch.py) 测开工时已知积压能否直接改派固定 588。[adjacent.py](adjacent.py) 换成 DINO26b6 的独立同卡时长测另外三档固定对照。[smooth.py](smooth.py) 在每品内固定反馈接受的高清总数，将其分摊到所有到达时刻或候选序号，另按候选序号循环平移。它们依赖未来配额，不能作为在线操作。
- [test_cpu.py](test_cpu.py) 覆盖时限边界、因果前缀、条件充分性及反例、同配额与切换。可执行 `python -m unittest congestion.test_cpu`。按 [index.txt](../results/congestion/index.txt) 的 ID 执行 `python3 -B -m congestion.export` 可核验归档、代码副本和哈希并重建摘要，完整逐请求原始记录存于 Run 目录。

## 表字段

time 与 service 均以 ms 为单位。size 是每次复放的请求数。tiny 与 neg 分别是微小异常与正常分母。on_time、tiny_hit、late_tiny_hit 分别计按时报警、所有报警和逾期报警的微小异常。on_rate 和 tpr 是前两者除以 tiny。fp 与 fpr 计全部正常误报，fp_time 只计按时误报。late 计所有超时，另列正常、异常、微小。平均单件执行时间为 mean，P95 响应为 p95。p95lo / p95hi 取各次复放 P95 的 5% / 95% 分位。反复抽样未增加独立工件数。

eligible 是原需高清数，paid 是实际高清数，skipped 只统计在原判决上省掉高清，不含改派固定服务。switch 的 fixed 记录事前交给固定服务的件数，fixed_called 是这些件中原会升级的数量。mismatch 或 legacy_flag_diff 计被退化的首读判决与固定 280 判决不同的数量，旧模板在这些请求上可能用错显示时间。新时钟已直接取得退化路径，不借用固定 280。by 摘要在仓内只保留主例长段，其他分品数据和各复放原始表保存在对应运行目录。

## 复核范围

同品训练集合以原协议固定。人工到达时间不是真实产线数据。重放用到的类别标签只用于组装事先固定的合成压力流及评分。先导和全量分别是独立进程。计时以模型和各品正常库已驻留为条件，排除解码、渲染、外部传输及人工复核。独立模板批的 GPU 不是同一块，耗时只在各自批内配对。
