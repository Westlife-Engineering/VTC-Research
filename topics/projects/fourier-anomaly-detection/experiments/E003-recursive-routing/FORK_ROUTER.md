# R40 三分支路由的实际请求路径

实现约定，执行状态见[进度](records/PROGRESS.md)。本模块复现 G34、G35 已登记组合。以下依据源码和张量形状，未给出质量或速度结论。

## 动作映射

| 实际臂与同名回放臂 | 来源 | L | U | B |
| --- | --- | --- | --- | --- |
| `r34_p_111` | G34 | LF | UB | 局部 λ=4 |
| `r35_j_local` | G35 | LF | J | 局部 λ=4 |
| `r35_j_plain` | G35 | LF | J | 原始 λ=4 |

臂名取自 [G34 的 cells 和 dispatch](component_replay.py) 与 [G35 的 SPECS 和 dispatch](diffuse_replay.py)。B 表示单图分散分支。G35 为原始 λ=4 动作登记的名称是 `plain_4`。

[在线实现](fork_router.py) 先从完整 merger 和中层 8、16、24 的 BF16 正常库构造四张 FP32 距离图。使用 [binary_gate.classify](binary_gate.py) 的 `b6_p_l` 门，完全保留 P61 对四图标准化、跨图均值和 PKB0131 的 FP64 运算顺序。风险低于 1.255 时直接进 L，省去 MS0297。其余请求才在三个中层标准化均值的正部求 CP31，沿用 P61 的排序和累计和。预算 192 时取前 48 项与前 192 项之比，分母为零则置零。比值达到 0.435696935861624 时进 U，余者进 B。预算 72 时沿用原有 `carried` 计数映射。

- L 使用 `X_RO_2_FO`。仅此分支对各块相似度作稳定近邻排序，取十近邻构造残差 Gram。
- U 执行 `X_OO_8_FO` 或 [joint.select](joint.py) 的 `joint`，仅运行目标动作。
- B 复用 `A5_side_3` 的原生选择器，λ=4、扣分日程关闭。局部版调用 [Fields.local](frontend.py)，上传 `window3` 后按局部标准化结果稳定重排到原尺度。原始版直接传 merger A，与 R05 的 `sp_local` 在 B 上一致。两版都不算残差。

每请求每臂只有一条长度 k 的真实轨迹。质量接口 `pick(f, arm, k=192)` 在产品内复用主机支持张量，逐臂重新从塔输出建 `Fields`，不读历史查询图、动作或分数。正式计时用 `bind(shared, arm)` 或 `preload(name, arm, pin=True)` 预装后调用 `host.pick(p, k)`。沿用已备的原生轨迹库和 `build/joint_v1.so`，没有新增 C++ 或编译入口。

## 统计与载荷

下列字节均为单产品的有效张量载荷估算。对 n 张支持图，固定部分为完整 merger 的 `2 × n × 576 × 3584` 字节和三个中层的 `2 × 3 × n × 2304 × 1280` 字节。全部分支都需要这两项。门只需四个位置、四个尺度和风险位置与尺度，共十个 FP64 值，合计 80 字节。

| 字段 | 计量范围 |
| --- | --- |
| `merger_bytes`、`middle_bytes` | 固定 BF16 张量的主机字节，也是每次传输的固定部分 |
| `window_resident_bytes` | 两条局部臂始终保留 2 × 576 个 FP32 值，共 4,608 字节。原始臂为零 |
| `window_bytes` | 当次局部 B 请求上传 4,608 字节，其他请求为零 |
| `bank_bytes` | 当次真实上传计数，逐项核对已上传字段与字节和 |
| `statistic_bytes` | 仅门的 80 字节，局部统计作为原始张量单独计入 |
| `resident_bytes` | 单臂可部署载荷，含固定部分、所需局部统计和门常数 |

在 [online.Online](online.py) 里，同一产品的多个方法共用 `Product`。原始张量取字段并集，已包含局部方法请求的窗口张量，并保留公共加载器的旧留一数组、分布和拟合。R40 的门常数直接引用其中两组参数，故 `new_statistic_bytes=0`。公共进程的 `execution_payload_bytes` 对共享数据只计一次，可与各臂的独立有效载荷分别报告。单独 `preload` 返回的对象仅持有所需张量和拟合项。载荷不含模型、Python 元数据、临时计算、分配器与文件页缓存，不能代替进程内存和设备峰值实测。

## 验收建议

1. `audit` 委托 `fork_verify.audit`。按来源、图号和臂名对齐 G34、G35。核对视觉输入、最终分支和动作、完整优先序、原行号排序后的选集、位置、Yes/No 和差值。核对 `readout_arm` 对应真实输入和结果，允许同图等选集的读出拥有者随执行顺序变化。
2. G34 的组合记录没有信号与地图摘要，使用 R01 的 P61 同图记录核对 `maps_sha` 和删去 MS0297 的 `signals`。G35 两臂也可直接核同名记录。三臂 `gate_arm` 固定为 `b6_p_l`，`signals` 仅含 PKB0131 和非 L 的 CP31。
3. 质量额外记录 `maps_sha`、`merger_sha`、`gram_sha` 和 `anomaly_sha`，最后一项对应实际传入动作的异常度。局部 B 的两个输入摘要应彼此一致，常数或同序时也允许等于原始摘要。其余路径应等于 `merger_sha`。可另对照 R19 的四图、merger 和 Gram 摘要。
4. 所有路径 `dual=False`、`x=None`、`steps=k`、`tracks={action: k}`。原始 B 的 `action=plain_4`，`selector_action=A5_side_3`。其他动作的两字段相同。逐图核 `local_used`、`residual_used`、`references` 及表内字节，计时同样保留这些字段。

[test_fork_router.py](test_fork_router.py) 使用合成 CPU 输入，覆盖 P61 与回放等价性、阈值附近、CP31 的零质量和两侧、两种预算、可区分的局部与原始输入、独立检索和共享载荷。命令 `"$PY" -B -m unittest test_fork_router test_fork_verify`，由已授权执行流程在既有选择器就绪和计时隔离下验证。
