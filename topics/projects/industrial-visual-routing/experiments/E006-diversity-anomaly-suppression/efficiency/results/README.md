# E006 Efficiency · 结果索引

[报告](../REPORT.md) · [补充表](DETAILS.md) · [复验说明](../RUNBOOK.md) · [冻结计划](../PLAN.md) · [运行登记](execution.json)

本阶段限于 gpu41、RTX 3090 单卡 B1、Qwen2.5-VL-7B、672×672 单图、BF16 SDPA 和分产品正常参考库。标识为 `experiment_id=E006`、`phase=efficiency`。下列轻量表由签过哈希的原件生成，原始图像、逐题选序、生成、日志和性能轨迹只保留在执行机。

**执行状态**　Tier 3 的 20 个测量配对已全部尝试，18 个合格。P53-72463 自然主测和 P24b 固定 1 ID 用尽重试，留空。主策略和四组分段完整。[计划](../PLAN.md)保留执行前状态。[归档入口](../README.md)提供仅用仓库核对结果的命令。

## 读取顺序

| 回答的问题 | 数据与定义 |
|---|---|
| 实际快慢 | [主判分表](decision.csv) 和 [区间图](decision.png)。每组 Full 在自己的物理卡和进程重测。倍数等于 Full P50 除以候选 P50，大于 1 表示加速。节省毫秒、降幅均以正数表示改善 |
| 图池与轮次 | [自然请求](natural.csv) 含 decision、TTFT 和自然 E2E 的 P50、P95、均值、样本量、正反轮和成对胜负。[固定请求](fixed.csv) 另含 TPOT，1 ID 的 TPOT 无定义。固定图无抽样区间 |
| 跨策略对照 | [归一化差值](normalized_comparison.csv) 只比较各自同卡 Full 归一化的判分比。difference 为候选倍数减主策略倍数，relative 为两者相除。共用图像抽样，区间不包含换卡、并发或时段带来的系统变化 |
| 输出与吞吐 | [串行吞吐](throughput.csv) 按判分时长或完整生成时长分别计算。ID 数包含 EOS。固定长度忽略 EOS，区分末 ID 为 EOS 和曾出现过 EOS |
| 成本落在哪里 | [分段账](ledger.csv) 与 [成本图](routing.png)。判分净节省等于语言节省减额外路由，加 Full 相对候选的预处理差、视觉差和其余差。[细项](parts.csv) 中 additive=1 的项互斥，父段和聚合列不可再相加 |
| 分支是否值得 | [命中率](frequency.csv)、[共同 U 图](common_u.csv)、[共同 U 图的动作变化与得失](common_u_changes.csv) 和 [全部同图转移](transitions.csv)。正常组的 gain 表示消除误报，loss 为新增误报。微小组属于全部异常组 |
| 质量与效率 | [共同候选表](quality_speed.csv)、[历史回放](quality.csv)、[相对 Full 和主策略的差值](quality_delta.csv)、[产品阈值](calibration.csv)。frontier 使用判分中位数比、三库微小检出与误报、前两库宏 AUROC 和 KSDD2 AP，逐维比较，不设容忍线。缺少合格判分配对的策略在速度和 frontier 栏留空 |
| 内存与算量 | [请求与进程内存](memory.csv)、[正常库](banks.csv)、[既有库规模分组](bank_groups.csv)、[一次性成本](offline.csv)、[算量估计](flops.csv)、[实测矩阵与注意力形状](shapes.csv)、[内核](kernels.csv)。算量按首次前向计，分布的单位为 FLOPs |
| 通过与剔除 | [20 个配对的覆盖情况](coverage.csv)、[阶段回执](stages.csv)、[逐动作验收计数](checks.csv)、[进程](runs.csv)、[逐配对筛选](health.csv)、[剔除](excluded.csv)、[告警定位](alerts.csv)和[非测速进程的设备采样](non_timing_health.csv)。热限与制动累计计数归属于整个进程，跨长度重复展示，不得相加 |
| 卡与预算 | [实际负载](load.csv) 汇总正式请求两端的并发任务、SM 频率、功率、温度与软件限功率。[分阶段占用](gpu.csv) 以进程起止计，活动墙钟取区间并集。[余额快照](budget.csv) 包含所有当时并发任务 |
| 追溯 | [解析配置](config.json)、[源码指纹](source.csv)、[证据路径、字节和哈希](evidence.csv)。原件根路径和各表校验值见 [execution.json](execution.json) |

## 约定

- `coverage.csv` 每行对应一个候选 × 测量类型 × 长度。只采纳按时间第一个合格的完整配对。耗尽重试的项目标为 `exhausted`，保留所有尝试和告警，正式分母为零。主测、分段和独立算量各用自己的证据。
- `fixed=0` 表示自然生成，`1/16/64` 为固定生成数。主测每组正反两轮，按相同图 ID 配对。分段另有同卡 Full，仅一轮。预热不并入延迟分布。`images` 计不同图，`n_each` 计每臂正式请求。
- `pool` 为 100 图固定混合池。`all` 为所属图池内所有分支或动作。P24b 用 low、high，另三项用 L、B、U。分支条件总取候选实际决策，再回连相同输入的 Full。分支样本可能很小，按动作分组的空格没有时长估计。
- `both` 合并两轮，`forward` 和 `reverse` 各计一轮。`reverse_minus_forward` 以 ms 计。`ratio` 为 Full 除以候选，`ms_saved` 为 Full 减候选，`reduction` 为 1 减候选与 Full 的比值。`paired_median_ms` 是逐图差的中位数，只用于补充描述。
- CSV 中时间均为 ms，另标 `s`、`us`、`h` 的字段按各自单位。绝对 AUROC、AP 及其差值使用 0–1 尺度，报告以百分数或百分点展示。字节按 B 记录，MiB 和 GiB 使用 1024 进制。
- 质量来自 4,891 张已见测试图及 11,508 张独立正常校准图。验收原分和报警完全匹配后才与效率配对。100 图不承担全库质量估计，计时中的 Yes / No 直接生成文本不充当阈值报警。
