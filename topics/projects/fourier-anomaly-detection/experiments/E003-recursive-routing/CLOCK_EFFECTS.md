# TC03 间歇请求的计时交互与顺序敏感性

本项为 [TC03](records/TC00.md) 的 CPU 后处理，对应 [T02](records/T02.md) 的 2×2 问题。只解释 [500 ms 固定间歇](records/T-cadence.md) 下、已加载模型和主机参考库的单张请求。主单位为毫秒。下列为事前分析约定（workspace-inference）。实现与合成测试尚未执行（unverified）。

## 配对与方向

只接受通过整轮验收并登记的 TC03 或同设计完整重试，以及直接使用该次时延的 STC03 评分。要求 `round=TC03` 和相同的 `latency_A` 清单、质量来源、评分器与健康核验代码哈希。在读取结果前先核对来源 Run 和接收凭据。按 [paired.py](paired.py) 复算全部臂的合并 P50、P95 和全部预登记比值，逐项核对点值、区间、有效次数。只有核对一致才输出新表。该步骤不增加质量样本。

- 逐库按产品和正常、异常组标签组合分层，整组配对重抽 2,000 次，seed 42。按主评分相同的排序和随机流取样。固定混合池拼接两库在同一次重抽的结果。组内每张图的正反两次时延使用相同权重。
- 合并统计将两次实测都纳入线性分位数。分轮分别用同一组权重对单次观察计算分位数。每次先求各臂分位数，再作差。所有区间取该配对差的 2.5%、97.5% 线性分位数。正反轮是同一批图的一次顺序复核，共享设备与时间环境。区间只反映图组重抽，未涵盖设备或会话间波动。
- 各表 `both` 为主结果，`forward` 为 pass 0，`reverse` 为 pass 1，`reverse_minus_forward` 为同次重抽的反向减正向。后缀为 `point, lo, hi, valid`。`opposite_sign` 表示前后两次点差严格异号，任一为零时不标记。轮次与时间漂移、前序臂及调频共同变化，分轮差不能单独识别某项因果机制。

## 四格和效应

下表的 a、b、c、d 各代表同一库、同一方向、同一分位数、同次重抽下的毫秒数。P50 和 P95 分别计算。四臂均实际执行，低侧动作 LF 固定。PKB 门的全库基准用 U09 实测，其余三臂来自 R19。J 代替 UB 时高侧仍有一个实际动作。

| 门 | 高侧 UB | 高侧 J |
|---|---|---|
| PKB | a · `u09_full` | c · `m15_p_lf_j` |
| 去均值 | b · `e17_p_no_mean` | d · `c18_p_j` |

| `effects.csv` 的效应 | 毫秒差 |
|---|---|
| `remove_mean_UB`、`remove_mean_J` | b−a、d−c |
| `replace_UB_with_J_PKB`、`replace_UB_with_J_no_mean` | c−a、d−b |
| `joint` | d−a |
| `mean_removal` | ((b−a)+(d−c))/2 |
| `high_action` | ((c−a)+(d−b))/2 |
| `interaction` | (d−c)−(b−a) |

前七项负值表示减少时延。交互为负表示换用 J 后去均值的时延差更负，包含门改变高侧到达比例的影响。两项平均主效应之和为联合差。时间守门仍用主评分中按次配对计算的比值。

## 产物

- `orders.csv` 覆盖全部实测臂及预登记方法对。参考列为空时给出该臂的毫秒数，否则给出候选减参考的毫秒差。四格本身也在此表。
- `health.csv` 按臂、库、方向记录请求数、窗前和窗后 NVML 的 SM 时钟（MHz）、核心温度（°C）、功耗（W）及相邻间隔的最小值、中位数、最大值。混合池另列，预热单列。采样只描述边界，不能反推窗内持续时钟或具体发热部件。
- `gap_ms` 从前一个后读数到本请求前读数，首个预热从初始读数起算。`between_requests_ms` 从紧邻上一请求的计时终点到本请求起点，首个预热无此前请求，计数见 `between_requests`。相邻请求遵循整个执行次序，可以跨臂、换图或换轮。二者包含窗外开销，均须与预设空档以及 `request_ms` 分开解释。
- `bank_h2d_bytes` 只计参考库上传。按臂保留可用的 `host_scan_min, host_query_bytes, saved_bytes, suffix_bytes` 等字节字段和 `early_exit, suffix_uploaded, fallback` 标志。后缀 `_sum` 分别为字节总量或事件数。空白表示该臂未给此项。主机补查回退可同时产生 CPU 扫描和 H2D，不能将库上传减少当作总通信节省。
- `summary.json` 保留整组健康与间隔、四格效应、初始化和准备时间、计时边界。`health_span_ms` 从初始读数到最终读数，含预热和间歇。`prescribed_idle_ms` 仅为请求数乘预定空档。`warm`、`measured` 分列首请求起点到末请求终点的跨度与同步请求窗内的毫秒数之和。窗内为内存 RGB 到主机首位分差，包含真实预处理、搬库、选格、前向和同步。窗内总和无法给出 GPU 忙碌率。结果不外推连续推理或吞吐量。
- `audit.json` 记录来源和新表的文件摘要。CSV 沿用 [tables.py](tables.py) 的展示精度，核验用未舍入数据。

## 接入

在计时与其主评分均通过验收及登记后，由调度者使用下列配置，按 `study.py` 的 `analysis` 契约独立登记。若为重试，将两个参数替换成实际配套的标签。

```python
import clock_effects
from designs import write

cfg = clock_effects.config("TC03", "STC03")
write(cfg["name"], cfg)
```

[合成测试](test_clock_effects.py) 仅构造内存记录，覆盖配对区间、单轮样本展开、交互符号反转、固定混合、健康边界和错误来源。测试入口为 `"$PY" -B -m unittest -v test_clock_effects`，须遵循本实验计时隔离约定。
