# R76 按已选格的异常度更新候选上界

## 选择路径

[决策记录](records/R76.md) 固定 576 格 merger、原始 A 和 FP32 查询 Gram。首格 p 取最大 A，随后每次取当前上界最大的未选格，严格同分按原号小者优先。距离沿 R12 取 G[p,i]，先夹到 [−1,1] 再用 FP32 的 1 相减。上界初值为 Aᵢ，每次更新取原上界和新提议的较小者。新提议为距离减去本步偏置，负数保留。选择 192 个原格，按原位置升序送入 LM。无显式风险门、残差 Gram 和中层检索。

| 臂 | 偏置 | 更新 |
| --- | --- | --- |
| `r76_source` | 当前已选 Aₚ | 随选序更新 |
| `r76_peak` | 最大 A | 同一常数 |
| `r76_target` | 未选格自身 Aᵢ | 每格独立 |
| `r76_frozen` | 首格 A | 只更新一次 |
| `r76_rotate` | 同图 source 产生的偏置序列，首项固定、余下 190 项循环平移 95 位 | 重走一条轨迹 |
| `r76_joint` | 0 | 小批核对 R12 的 J |

`source_router.needs/pick/audit` 接入质量流程。6、72 图使用 `ALL`，包含小批 J 校验臂，全部独立前向。12,221 图使用 `ARMS`，只含五臂。全量具有签名的 R01 查询缓存以及 D01x 同图同输入首分复用。任何新选集都需要实际读出。三波使用 R01、R12、R19 及上一波作父。核心共享库为 `build/source_penalty_v1.so`。本路径不测时延。

## 数值见证

- 每图逐臂使用 `source_penalty.trace`。刻意放大错配的 rotate 在核内额外执行一次 source。外层按主臂实际前 191 个入选位置重建偏置，要求首项相同、整个多重集相同、指定轮换逐项相同。source、peak、frozen 和 rotate 前两格必须相同。偏置碰巧全序相同时，rotate 与 source 所有选择和读出证据必须相同。
- 对每个入选格，从全部更早的格构造三角矩阵，复算原始最近距离、有效更新来源中的最近距离、最低提议及最早达到它的格号和步骤。另算所有最近有效来源中最低的提议，核对限幅、真贡献和严格更远事件。实际决策只有 191 个可影响后续选择的更新槽，frozen 仅第一个有效。检查未选 384 格的终态及以全部 192 个格为参照的共同 J 终态。所有初始 A 之和应等于所有入选时的得分、未选终态总和及更新总减量之和，FP64 复核绝对误差要求小于 1e−9。
- 小批由 `source_penalty.trace(..., oracle=True)` 逐步从完整前缀重算候选。六条选序和每个过程数组均要求精确相同。小批 J 的选择顺序、位置、首分、掩码命中、三项限幅计数和首末得分逐项核 R12。重复样本仅允许首分来源变化。
- 逐行 `penalty.trace_sha` 绑定完整选序、逐步数组和两种终态。`offset_sha` 对 target 绑定整图 A，其余绑定 191 个更新槽，frozen 无更新处以 −1 标记。`schedule_sha` 与其独立核对，`multiset_sha` 绑定排序后的同一向量。`trace_binding` 绑定选序、地图和 Gram 摘要、A192 顺序摘要、偏置与轨迹摘要及逐图汇总。实际数组只在单图核查期间保留。

## 分母和对照

`arm_checks.json` 的 summary、history、pairs 均按 dataset、product、role、size、c18 分层。c18 是验收时读出的 R19 原分支，选择器始终覆盖所有查询。每个分层保存累加值。

- history 为 R12 原有 J、冻结 J、纯距离选择，按原版本各自的距离范围报告。纯距离臂的 A 与 d 比较只描述如果有上界会发生什么。每图 191 次比较，分母 decisions。与 A192 的交集分母 selected，每图 192。
- summary 用 a_lt_d、a_eq_d、a_gt_d 表示 A 与**减偏置后的最低提议**的大小关系。own_j_lt、own_j_eq、own_j_gt 在本臂同一选序下以全部前缀原距离代替提议，active_j 系列只看发生过更新的格。frozen 的有效来源只有首格。历史 J 的实际决策应读取 history。
- 在提议严格限制胜者时，farther_all 统计主导格比全部前缀的最近格更远。farther 要求主导格比最近有效格更远，且严格胜过所有最近有效格的提议。farther_tie 记录原距离更远、提议却与最近有效格相同的情形。strict_excess 与 strict_advantage 分别累计严格事件的原距离差与提议优势，除以 farther 得均值。first_binds 和 newest_binds 可以重叠。
- negative 和 nonpositive 各为完整 192 步中负分与非正分后缀长度。neg_first 和 first_nonpositive 采用 1 起始的首次位置，有事件才计入，分别除以 negative_images 和 nonpositive_images。discounted 和 discount_sum 只比较同一有效前缀上的入选胜者与无减量的 J 得分。affected 累计所有被更新严格压低的候选行次，decrease 累计实际下降量，包含最终未选的格。
- final_cost 使用更新槽后的实际终态，joint_cost 使用全部已选格的无减量 J 终态。选集变化按各父与主臂分别记录交集、同集和同序。pairs 给五臂间的十对同图结果，首次分歧步仅除以 order_changed。steps 对 frozen 记 2，其余记 192，rotate 的额外 source 另记 source_steps。各臂共享查询，同图比较不增加样本量。

合成测试覆盖严格更远、同分、负分后缀、全零并列、轮换及轨迹篡改。命令 `"$PY" -B -m unittest test_source_router` 依赖已构建的 CPU 核，在本次 Tier 2 静态准备中为 `unverified`。
