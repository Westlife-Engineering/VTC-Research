# Real-IAD 672² 的 32 图正常库对照

2026-12-28 · gpu41 · [E001 计划](../PLAN.md) · [请求面板](TIMING-PANEL.md) · [封装](../lt/timing_bank.py) · [CPU 测试](../tests/test_timing_bank.py)

**单独报告多图检索。** 每个产品有 32 张正常照片，来自不同实物，C1 至 C5 各 7、7、6、6、6 张。每次全库检索，不按查询机位删图。待检图经完整视觉塔后，在合并后的 24×24 个视觉token 中选择 192 个，入口另支持 72 个。按升序返回原栅格索引，语言端参考、Adapter 和提示由调用者固定。若再输入开发首参考，须单列总曝光。按现有面板，16 次预热有 3 次首参考在库内，192 次正式请求有 36 次在库内。T14 的两个旧系统在这 36 个工件上每次使用 32 张不同的正常图，其余 156 个工件每次各用 33 张。正式面板的 107 张不同首参考中有 21 张在库内。上述交集为本地清单核验。

## 数据边界与版本

[上游基线 7da12db7a8b0bb7196bf786b8d3208bfc1d35961](https://github.com/Westlife-Engineering/VTC-Research/tree/7da12db7a8b0bb7196bf786b8d3208bfc1d35961) 的 [Real-IAD 建库记录](../../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/REALBANK.md) 锁定 Real-IAD `6713deac4c5fb286c2139b2d674258a25af5ddde` 与 Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5`。默认沿用该记录的 `$IVT_RUNS/E001/realbank/v1`。存储迁移时可在导入前指定 `LT_REAL_BANK_ROOT`，仍核对同一摘要。24 类名到 bank.json 文件摘要的紧凑有序 JSON 摘要为 `88251e52e2e28240ba4c6dc11f75cf4e80eed6658ab8bee084796bb88cca5007`。目录中的 `partition=train-bank` 是旧封装的分区名。逐图 `role=bank` 由 [assign_roles](../../../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/realiad/freeze.py#L143) 在合并重复组后从全正常工件中独立保留。已见产品封存和整类留出按此锁排除。本次未读封存图、外部图或额外标定图。

`local-measurement`，CPU 只读复核。24 份 bank.safetensors 共 16,760,561,856 字节，逐文件 SHA-256 和 24 份 bank-p61-maps.npy 均与清单一致。按 [load_product](../../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/realbank/asset.py) 验证正常参考次序、逐图张量及 window3 摘要，并从 P61 留一距离重算三组统计，全部相同。768 条库记录的 group_id、object_id、view_id、JPEG 和 RGB 摘要各自唯一，与下述查询均无交集。训练、选步和复查支持另按 group_id、view_id 和 JPEG 摘要检查无交集。开发支持同属 bank，可重合。

核对的清单包括 warm、route、tune、a2_original_3072、scale_camera_2304、large_camera_3840、tune_mixed_1536、a6_select、a6_recheck、a13_anchor192、fit_anchor192、dev1、dev2。按 name 到文件 SHA-256 的字典计算 [`_digest`](../lt/routes_r69.py) 得 `0c33aa626d7e99437f6e3259db34b9df0366a0aafc29da1a7794f0bc57c8a823`。核验仅覆盖上述身份和精确摘要，未新增近重复检索。

## 原规则与移植

- **P61-160510** 直接调用 [BankRouter.route](../../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/router.py)，产品内 32 张参考整图留一拟合，使用完整三层和 merger。只用 P61 统计，独立 merger-only 标定不进入该臂。按原 L、U、B 分支运行，只有 B 额外传输 window3。
- **R69-MAD** 在相同 32 张参考上重建 [典型子块](../../../../fourier-anomaly-detection/experiments/E003-recursive-routing/row_subset.py) 和 [产品门限](../../../../fourier-anomaly-detection/experiments/E003-recursive-routing/SIMPLE_MEDOID.md)。每张参考在 8、16、24 块的每格保留一个原始子块。merger 全留。沿用 P61 的 merger 留一图，按 [Q22](../../../../fourier-anomaly-detection/experiments/E003-recursive-routing/row_probe.py) 让每张完整查询的三层各 2,304 个子块仅搜索另外 31 张的典型子块。沿 [G66](../../../../fourier-anomaly-detection/experiments/E003-recursive-routing/spread_gate.py) 的 typical / uen / mad 定义，不套用其他产品拟合。merger、8、16、24 偏离图按序 FP64 相加，最高两格之和 F 达到 median(F) + 1.255 × 1.4826 × MAD(F) 就走 UB，否则走 LF。只在 LF 计算十近邻残差。记录的 pool 和 cut 按原 G66 单位乘 8。
- 两臂都用 BF16 原始库、FP32 检索、关闭 TF32。Host.visual 已做逆窗口，无第二次重排。R69 复用已有检索和原生选择器，按 [simple_medoid._Host.pick](../../../../fourier-anomaly-detection/experiments/E003-recursive-routing/simple_medoid.py) 实现分支和延迟近邻计算。P61 的原入口返回设备索引，封装将其转为主机列表。两臂都在请求内从锁页主机内存向设备搬运特征，不复用上次的搜索或 GPU 副本。
- `workspace-inference`，按张量形状计算。P61 每请求 698,351,616 字节，B 另加 4,608 字节。R69 每请求 273,678,336 字节。两臂共享每产品 132,120,576 字节的主机 merger。24 产品的唯一常驻主机张量共 20,157,935,616 字节，另有统计、容器与临时工作区。按需与预取组中，`bank_bytes` 对应路由库张量 H2D 的字节数，不含 PCIe 协议、查询、索引、回传或语言端开销。T24 命中时它表示算法使用的逻辑库大小，正常特征的在线上传量单看 `transfer_bytes`。时延须按真实请求测量。

## 使用与验收

由获授权的单卡作业调用 `build(categories, device, cache_dir, stop=...)`。在运行目录逐产品原子发布 NPZ，保留典型子块索引、留一图、门限、源清单和摘要。可按相同配置接续，stop 在每产品前可抛异常中止。完整准备回执单独保存，elapsed_ns 包括载入、拟合或复验，created 标记本次新建。跨尝试用各自记录计费。计时进程在预热前用 `prepare(categories, device, cache_dir, expected_sha256=receipt["cache_sha256"])` 对同一产品集合只读加载。预热与正式请求均调用 `bank.select(q, category, route, k)`，保留有序索引、门值、分支、动作和 bank_bytes。缓存缺失、摘要错配或门限失效均中止。按需与预取组都将实际传输计入请求。另设 [T24 当前产品库已驻留的对照](TIMING-REQUESTS.md#如果生产线只看一个产品)，单独核算切换成本。

CPU 核验从 E001 目录运行。原始输出仅在本次终端，未另存。四项合成测试通过，覆盖整图留一、与原门同判及临界相等、两支轨迹和索引、缓存与接口拒绝。该核验未测 GPU、质量或时延，GPU 准备与计时以各自 Run 为准。

```bash
source env.sh
CUDA_VISIBLE_DEVICES="" "$LT_PY" -B -m unittest discover -s tests -p test_timing_bank.py -v
```

## GPU 实测与成本边界

`local-measurement`，T13b。24 类留一结果完整复算，按产品缓存摘要合并得到 `49ff1e47af890caa38920203ff14a44e141326c5027d08c9d4711ff35abbd97c`。原 P61 与 R69 的特征张量分别占 15.61、6.12 GiB，合并时共享 2.95 GiB，两者共需 18.77 GiB 的主机特征空间。此数不含模型、锁页分配器开销和加载时的临时副本。

从读取既有库和校验依赖开始，到完成 R69 的标定和缓存，单次耗时 64.14 秒。其中逐产品正常图库载入与核验共 19.33 秒，逐产品推导、验收及写缓存共 36.44 秒，其余含首次依赖初始化和清单核对。全作业连模型加载和退出为 78.79 秒。原始 P61 提特征及建库发生在更早的实验，这里没有重新计入。不能把 64.14 秒当成两种方法从原始照片开始的建库耗时。
