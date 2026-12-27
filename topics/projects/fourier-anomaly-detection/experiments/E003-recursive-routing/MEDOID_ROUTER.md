# R39 单格单行中层库的实际路由

本节记录实现约定。下列字节和点积数来自张量形状推导。执行与验收见[进度](records/PROGRESS.md)。

## 干预范围

| 实际臂 | 沿用的 G22 门 | 信号键 | 低侧 | 高侧 |
| --- | --- | --- | --- | --- |
| `r39_typical_pkb` | `r22_typical_pkb` | `PKB0131` | LF | UB |
| `r39_typical_no_mean` | `r22_typical_no_mean` | `gate_value` | LF | UB |
| `r39_typical_j` | `r22_typical_no_mean` | `gate_value` | LF | J |

三臂共用同一批正常支持图，保留完整 merger。每层每图每格按 D22 选一个原始 BF16 子行。D22 的 `row_subset._choose` 对格内四行做 FP32 单位化，求各行与另三行的截断余弦和，最大者入库，相同分数选较小的局部行号。各层独立选行。这个干预保留支持图数，研究的是每格参考行的冗余。视觉塔、查询端三个完整中层、四子格聚合、路由的选格预算及后续 LM 读出协议均不变。

## 冷启动

`needs(arm)` 返回 `((8, 16, 24), ("merger",))`。公共 `Product` 为 R39 装入完整 merger。质量由 `pick(f, arm, k=192)` 在当前产品首次使用时建库。计时由 `bind(shared, arm)` 预装。单独部署可用 `preload(name, arm, pin=True)`。三者构造相同的 `_Host`。

1. 用 `study.path_for` 验签 D22 的 `out/summary.json` 与 `out/<product>.npy`。校验产品、支持图号顺序、原库和原留一摘要、层和方法顺序、索引文件及张量哈希。用 `row_memory.indices` 构造严格递增的原行号，校验每层的行位置摘要、数量与象限直方图。
2. 启动时临时映射原 `bank.safetensors`，逐层对照 R00 回执的来源摘要、形状、字节和类型。直接把所选原行写入独立连续主机张量，核验其物理存储长度与 D22 选行内容摘要。关闭映射，释放索引，不生成新磁盘库。原始中层的未选行沿用上游验签，启动时无需重算未选行哈希。由于文件页粒度和预读，不能把按行压缩比解释成冷启动磁盘读取比。
3. 首次绑定每种门时经 `study.path_for` 读取 G22 的 `out/fits.json`。核对产品、图号顺序、样本数与 D22 同源记录，只取 `models.typical` 的四层位置及尺度、对应门的位置及尺度，要求有限和正尺度。每产品仅存所需 FP64 数组，跨门共享层参数。两条去均值臂共享同一门的参数和签名。`bank_signature(desc)` 与 `fit_signature(report, arm)` 的输入分别为 D22 单产品记录与 G22 单产品的 `models.typical`。G22 的 `normal_sha` 标识同库留一拟合源，和原始全行留一摘要分开记录。

## 请求和验收

每个请求每臂从塔输出重新构造 `binary_gate._online_fields`，独立上传一次完整 merger 及三个已选行中层库。按 `row_probe.measure` 的查询光栅顺序和输入类型把原始 BF16 张量传给 `e007.features.patch_scores`，沿用其分块、FP32 归一化和 GEMM。各查询子行先在所有保留参考行中找最大相似度，截断后转成距离，再在每四行取最大值。全程不读历史查询图和预测，不回退到未选中层行。

PKB 调用 `binary_gate.classify`。去均值门调用 `live_cuts.classify`，保持 G22 公式的 FP64 运算顺序。仅低侧做十近邻及残差 Gram，执行 LF 的 `X_RO_2_FO`。高侧释放相似度分块并执行 UB 的 `X_OO_8_FO` 或 `joint.select` 的 `joint`。J 使用现有 `build/joint_v1.so`。各臂只执行一条轨迹。

`_Host.pick(p, k=192)` 返回优先序和逐图信息。质量另带 `maps_sha`、`merger_sha`、`gram_sha`。前两臂可对 G22 核四图摘要、信号、分支、动作、优先序、选格、位置和读出。第三臂和去均值臂的地图、信号和分支应逐图相同，低侧全程相同，高侧需对照独立 J 证据。验收由 `medoid_verify.audit` 负责。若公共 `worker.infer_one` 按相同选格复用了 LM 读出，`readout_arm` 会随臂序变化。验收需检查实际来源和读出值，按图、按臂对齐。真实复算应关闭 `cache_run`、`write_cache` 与历史读出复用。公共计时的常规比对之外还应核对拟合签名、分支所需计算和字节。

## 载荷口径

设支持图数为 n，每层参考行 `middle_rows = n × 576`，每次请求的实际中层距离行对 `pair_count = 3 × 2304 × middle_rows`。完整中层同口径为其四倍。该数不含 merger 的点积。逐图 `bank_bytes` 取实际上传计数，要求四个键各传一次，并对齐 `merger_bytes = 2 × n × 576 × 3584` 与 `middle_bytes = 2 × 3 × n × 576 × 1280` 的和。

单产品单臂有效 `resident_bytes` 为上述两个主机张量载荷之和加 `statistic_bytes = 80`。其中共享四层参数 64 字节，每个不同门另需 16 字节。多臂共用一个 `Product` 时，`new_statistic_bytes` 按 `online.Online` 约定为相对公共载荷的新增量，首次加入三个紧凑中层及层参数，各门首次加入对应常数。公共 merger、历史留一数组、分布和已有拟合，以及其他方法要求的全量张量，均由公共加载器记入 `execution_payload_bytes`。这些张量的存在不授权 R39 读取它们作后备。单独 `preload` 返回的主机对象不保留公共产品。载荷不含模型、Python 对象、签名元数据、分配器、文件页缓存和临时计算张量，实际进程内存与峰值需另测。

## 合成测试

`test_medoid_router.py` 使用临时合成 CPU 支持库，缩小特征宽度，保留 n 为 12 或 32、576 格及原始分块尾段。验证 D22 选行与紧凑存储、损坏拒收、参数共享、G22 公式、三臂物理查询与动作、热路径不再取文件和质量与在线字段。测试依赖 E003 环境和已备 CPU 选择器。命令 `"$PY" -B -m unittest test_medoid_router test_medoid_verify` 覆盖构造、对接与篡改拒收，执行需遵守实验计时隔离。
