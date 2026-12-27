# R69 典型行库与单截断门

本页记录静态实现。实验状态与资源验收由独立运行记录给出。

## 选择与拟合

| 实际路径 | G66 对照 | 终端尺度 |
| --- | --- | --- |
| `r69_mad` | `r66_typical_uen_mad` | 支持池分数的 MAD |
| `r69_pair` | `r66_typical_uen_pair` | 所有无序支持对分差绝对值的中位数除以 √2 |

`simple_medoid.needs` 请求 8、16、24 层及原 merger 库。复用 [R39](MEDOID_ROUTER.md) 的 `medoid_router._description`、`_compact`、`_maps`。每个中层每支持图每格取一个 D22 典型原行，逐层核对索引、顺序、原库签名与压缩行内容摘要。保留所有查询子行与全部支持图。每臂单独重建四张 FP32 距离图。

`classify(maps, cut)` 将 merger 转 FP64，按 8、16、24 顺序逐张相加。取最高两格之和 F，平峰按两格计。F 达到产品截断即走 H，执行 UB 的 `X_OO_8_FO`，否则走 L，执行 LF 的 `X_RO_2_FO`。两支均使用原查询 Gram 和 merger 距离，只有 L 执行十近邻和残差 Gram。无双轨和局部校准。开发验收每图 192 格。

截断来自已验签的 `G66/out/fits.json`，按 `[product]["typical"]["rules"]["uen"][scale]["cut"] / 8` 得到。加载时核对支持图数、正常图摘要格式、尺度及截断公式，保留一项 FP64 常数。逐图 `signals.pool` 和 `signals.cut` 还原到 G66 的八倍单位。两项均以二的幂缩放，验收要求严格相等。G66 负责留一与拟合证据。此路径不从 A 或校准图计算常数，也不重复提取支持图。G66 记录的 `normal` 标识典型行留一图，D22 的 `normal` 标识全库留一图，两者分别绑定。每臂 `fits_sha` 是原 JSON 字节的 SHA256，`fit_sha` 绑定文件、产品、典型行留一图摘要、门名与缩放后的截断。

## 载荷口径

以下数值由张量形状推导。每产品 n 张支持图，每臂逻辑 merger 载荷为 `2 × n × 576 × 3584` 字节，中层为 `2 × 3 × n × 576 × 1280` 字节。一次请求检查四个键均实际上传，`bank_bytes` 必须等于上述两项之和。中层行对数 `pair_count = 3 × 2304 × n × 576`。两臂即便共用 LM 读出，也各自执行上传、距离搜索和选择。

- `preload(name, arm, pin=True)` 返回单臂主机对象，`resident_bytes = bank_bytes + 8`。对象只持有四张主机张量、截断与代码及审计元数据。统计字节不含 Python 容器、模型、分配器和临时工作区。
- `bind(shared, arm)` 与质量路径共享同一产品的紧凑中层。公共 `Product` 持有 merger、原始留一数组、分布和旧拟合。计时器另计这些公共载荷。首个门的 `new_statistic_bytes` 为紧凑中层加 8，另一个门新增 8，重复绑定同门新增 0。两门的部署量不能简单相加当作进程载荷。
- `cold` 在主机元数据和质量逐图证据中分列载入组件。原 merger、三层映射跨度、实际汇集张量分别为 `merger`、`mapped_middle`、`gathered_middle`。D22 全方法索引张量和每门读取的 G66 完整 JSON 字节为 `local_indices`、`fits_json`。公共构造另有 `normal`、`dist`、`legacy_stats`。映射与汇集存在重叠，哈希校验还可能重读文件。这里未统计文件页、预读、验证日志、控制文件和其他元数据，不能由各项求和推断磁盘 I/O、峰值或时延。

## 复核

由 `simple_medoid_verify.audit` 调用 `online_equivalence.audit_physical`。父含 R01、R00a1、R19、R39 及上一批次，CPU 父 D22、G66。冻结 D22 汇总和各产品索引，以及 G66 原拟合文件。关闭缓存与外部读出索引，6、72 图各自真实读出，12221 图允许同一张图相同选集复用首臂读出。重复子集只允许 `readout_arm` 变化。

验收按图向 R39 的 `r39_typical_pkb` 核四图、merger、Gram、库签名和实际上传量，向 R19 的 `c18_p_j` 核 merger 与 Gram，向 G66 对应臂核输入、阈值、分数、动作、优先序、选集、位置、掩码命中及读出。相同行动要求证据一致，任意相同选集要求相同位置与读出。每个产品的 `arm_checks.json` 条目记录冷启动各项，旧拟合字节由公共构造报告并跨图核对。按库、角色、臂和分支汇总切换、临界同分、实际传输与主读出数。

`test_simple_medoid.py` 复用 R39 的合成 CPU 库，保留 576 格、四子行和两种支持数，缩小特征宽度。覆盖 G60 计算顺序、截断相等与相邻浮点数、支持共享、拟合篡改、两条实际路径和证据错配。测试依赖已准备的 CPU 选择器。命令 `"$PY" -B -m unittest test_simple_medoid` 在本次静态准备中为 `unverified`。
