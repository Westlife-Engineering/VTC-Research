# R94　同请求调度的等价性核对

[核验实现](overlap_verify.py) · [独立合成记录](test_overlap_verify.py) · [执行逻辑](overlap_path.py) · [R69 原方法](simple_medoid.py)。Tier 2 静态准备，未运行。下列约束按源码推导，属 workspace-inference。真实设备等价、清理、并发及时间结果均为 unverified。

## 入口

核验器仅用 Python 标准库，从调用者接收记录，不读运行目录，不导入路由或模型。以下操作均在计时边界外，成功无返回，违反约束立即失败。运行需启用 Python 断言。

- `check_library(arm, product, metadata)` 的 product 取清单中的完整数据集和产品名，metadata 为 `Online.meta[arm][product]`。核载荷、统计、主机锁页、签名格式、冷启动分量和两项调度开关。
- `check_fit(product, row, metadata)` 将该产品、normal 签名、G66 拟合文件 SHA、门名和 `signals.cut / 8` 重新打包计算 fit_sha。请求行不含产品，元数据没有门槛数值，所以该检查需要外层从受信清单提供产品。外层还须核实际 D22、G66 来源和登记的父收据。
- `check_request(row, metadata, audit=True)` 核 inspect=True 的完整质量行。所有质量批次都要求这份证据。计时、预热和独立的未插桩路径省略 audit，必须没有质量专有字段。两者都应先补齐 id、role、sha256 和 arm。
- `check_group(records, r69_reference, metadata, audit=...)` 的 records 为同图四条完整质量行构成的列表或按臂索引的字典，metadata 为同一产品按四臂索引的元数据字典，r69_reference 是已验收的单条 r69_mad 质量行。此处 audit 区分外层是否另跑独立入口，不放宽全量质量约束。四条记录均需以本臂实际读出。R69 的第一臂 r69_mad 同样要求自身读出。
- `match_path(timed, reference)` 在首遍计时后对同臂真实 R94 质量记录核对。复测时传 `repeat=True`，第二遍对第一遍。无 pass_id 时可核小批独立入口或离线投影的字段契约。原 r69_mad 的计时路径验收仍由 [timing_path_more.py](timing_path_more.py) 负责。顺序、时间戳、进程、监控和计时区间另由 [timing_verify.py](timing_verify.py) 负责。

## 调度和清理

固定 E 为 layer8、layer16、layer24、merger，D 为 merger、layer8、layer16、layer24。每行必须恰有四次上传、一次 merger 查询、依次三次中层查找。只看最终分数无法区分以下路径。

|臂|上传序|消费序|四次等待上传事件|中层查询提交|主流等查询流|
|---|---|---|---|---|---|
|r94_00|D|D|否|准备完成且 merger 已提交后|否|
|r94_10|E|D|是|准备完成且 merger 已提交后|否|
|r94_01|E|E|否|对应层输出的钩子内|是|
|r94_11|E|E|是|对应层输出的钩子内|是|

先上传时四次 send 都早于 prepare。否则每次 send 紧邻对应 take。早查时 hook、take 和 search 均在 prepare 与 prepared 之间，主流在提交 merger 后 join。其余路径没有这三次钩子或 join。完整 timeline 最后为 maps_host、selected。严格逐事件匹配并检查 remaining_uploads、remaining_maps、remaining_blocks、remaining_hooks 均为整数零，remaining_similarity 为布尔假。计时中只留请求执行的顺序、次数和合流标记。

这些记录能检验主机提交次序，只描述成功请求报告的清理状态。失败排空、事件等待对象和钩子卸载另见 [执行层合成夹具](test_overlap_path.py)。主机日志不能证明设备核重叠、分配器安全或设备内存已归还。00 仍有调度包装开销，应保留原 R69 时间锚点。

## 成本和同图证据

令 n 为支持图数，MVTec/toothbrush 取 12，其他产品取 32。每请求的 merger 传输为 n×576×3584×2 字节，三层典型行合计 n×576×1280×2×3 字节。四臂都付全部传输。pair_count 只计三层各 2304 查询行乘 n×576 个支持行，merger 查询另计一次。每产品单臂驻留加一个 FP64 截断的 8 字节。四臂共享同一个 Product 时，只计一次 merger、典型行和截断，另加原 normal、dist 及两套旧统计。旧统计含 2×[(4+2)+(1+2)] 个 FP64 数，即 144 字节。冷启动的整层映射量、局部行号与拟合文件长度单列，不能把这些逻辑输入再全部计为长期驻留。

门值和截断按 G66 原单位核对。pool 严格小于 cut 时用低侧 X_RO_2_FO，相等走高侧 X_OO_8_FO。均为单轨 192 步，不用局部标定。核参考签名、四场、merger、Gram、动作、顺序、实际选集、提示签名、位置、Yes、No、分差、接触格和掩码份额。低侧四臂互核十近邻索引、方向、残差 Gram 签名和回退行数。若全部 576 行回退到原单位行，残差 Gram 必须恢复原 Gram。高侧四个残差字段均为空。R69 原记录没有这些残差字段，无法单独据此证明其逐项相同。计时只比对实际在线产生的字段，包括完整选集；优先顺序仅在质量路径保存。

合成例独立列出四种完整时间线，覆盖两种产品规模、门槛相等和相邻浮点数、正常与残差分支、计时两遍及无计时戳核对。注入时间线逐邻交换、字节或统计错误、引用其他臂、父分变动、签名冲突、残留资源及质量字段混入。测试待运行。
