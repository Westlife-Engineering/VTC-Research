# E001 历史有库对照

[E001 计划](../PLAN.md) · [共用评测](../../MLLM-EVALUATION.md)

2026-12-20 · gpu41 · Tier 3。Real-IAD 数据获取见[访问记录](../../../assets/REAL-IAD.md)。本目录仅使用冻结的 E006 单图二元报警任务与已有正常库。旧实验的样本、提示、模型和结果保留原件。

## 选格与接口

输入为完整视觉塔输出的 BF16 merger 行 `[N,3584]` 和需要的视觉块激活。离线按产品从冻结参考库取原始 BF16 张量，逐个核对形状、精度、字节数和 SHA-256，再复制到页锁定 CPU 内存。请求内只搬本臂、本产品所需张量。检索用 FP32 且关闭 TF32，返回按原空间顺序排列的恰好 K 个索引，供上游同时收紧嵌入和原 M-RoPE 位置。加载、搬运和计算的边界交给调用方记录。

| 方法 | 查询视觉块 | 库中读取 | 选择规则 |
|---|---|---|---|
| AP192 | 16 | 第 16 块全部参考格及首张模板 | 每个单元取四个 patch 中最大的近邻余弦距离，乘以 `0.5 + 0.5 × 首图相似度`，取前 K，并列按原索引 |
| P61-160510 | 8、16、24 | merger、三个块、低集中分支使用 `window3` | merger 与三层的四层风险，三层正部质量的集中度，沿用 E006 的五个动作及门限 |
| merger-only | 无 | merger、低集中分支使用 `window3` | 用 merger 近邻距离图替代两条判路的输入。风险位置与尺度从原 E006 库的留一正常图拟合，沿用同一数值门限和动作 |

[AP192 参考实现](../../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007/select.py) · [E006 在线路径](../../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/online.py) · [E008 预算映射](../../../../industrial-visual-routing/experiments/E008-native-compression-ratios/e008/sweep.py)

P61 主风险阈值为 `1.255`，低风险分支用 `MS0297 ≥ 0.75` 选择固定抑制，集中度阈值为 `0.435696935861624`。两档的集中度分子、分母、比较前缀和分歧阈值按保留行数作半向上取整。只在高风险、高集中分支并行推进两条前缀，决定后续走哪条；已算的取点状态直接接续。

| K | 集中度质量分子 / 分母的行数 | 比较前缀长度 | 达到该分歧数时选择基础覆盖 |
|---:|---:|---:|---:|
| 192 | 48 / 192 | 178 | 4 |
| 72 | 18 / 72 | 67 | 2 |

一次载入一个方法所需产品。`BankRouter.legacy_many(method, products)` 返回以 `(dataset, category)` 为键的实例。用 `capture_blocks(model.visual, method)` 在完整视觉前向期间捕捉原窗口序。调用 `route(visual, shape=(h,w), k=k, blocks=blocks, inverse_window=inv)`，其中 `inv` 为视觉塔窗口单元排列的逆置换。已在栅格序的激活可省略 `inverse_window`。`trace=True` 返回优先选序和校验信息。接口实现见 [router.py](router.py)。

## 历史质量复算

同一 E006 冻结划分，672² 输入，Qwen2.5-VL-7B BF16 SDPA，Full 为 576 行，AP192 与 P61 为 192 行。图级判分为首位 FP32 对数概率差 `logP(Yes) − logP(No)`，逐产品逐臂用 11,508 张正常校准图分别取第 `ceil(0.95 × n)` 个分数，严格超过才报警。CPU [audit.py](audit.py) 对照 4,891 张原测试样本，逐产品重算并校验所有阈值、各臂召回与误报、宏 AUROC 与 AP。结果为旧测量的复算，P61 路由曾在这些图的反馈上选择。

| 数据 | Full 微小检出 / 误报 | AP192 微小检出 / 误报 | P61 微小检出 / 误报 | Full / AP192 / P61 全异常 AP |
|---|---:|---:|---:|---:|
| VisA | 287 / 47 | 299 / 55 | 337 / 33 | 81.00% / 81.82% / 85.18% |
| MVTec AD | 73 / 18 | 69 / 17 | 87 / 7 | 95.34% / 95.20% / 96.17% |
| KSDD2 | 1 / 45 | 1 / 38 | 1 / 40 | 53.04% / 45.51% / 53.85% |

VisA 的 722 张微小缺陷中，P61 相对 AP192 救回 66 张、丢失 28 张，962 张正常图上新增 12 次报警、消除 34 次。MVTec AD 的 123 张微小缺陷中救回 20 张、丢失 2 张，467 张正常图上新增 2 次、消除 12 次。KSDD2 的 8 张微小图分别救回、丢失 1 张。K=72 和 merger-only 缺少旧独立校准阈值。`historical_cutoff` 仅提供旧配置对应的阈值。 [E006 AP192 原表](../../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/results/quality.csv) · [P61 原判分回放](../../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/results/quality.csv)

原分辨率另有 E007、E008 同批旧图的实验。VisA 在 1/3 与 1/8 的 AP192 为 323 / 59、341 / 44，P61 为 350 / 43、356 / 48；MVTec AD 的 AP192 为 65 / 18、64 / 19，P61 为 77 / 23、81 / 28。各格为微小检出 / 误报，预算按原分辨率实际行数计算。KSDD2 缺原分辨率扫描。 [E007 原分辨率报告](../../../../industrial-visual-routing/experiments/E007-native-resolution-routing/results/REPORT.md) · [E008 原始比率表](../../../../industrial-visual-routing/experiments/E008-native-compression-ratios/results/curve.csv)

## 110 图在线选格复验

使用 E006 效率清单的全部 110 张图，包括 100 张计时图和 10 张预热图。样本由 VisA 38、MVTec AD 38、KSDD2 34 张组成。对每张图实跑视觉塔，核对图像字节、解码 RGB、处理后输入、视觉输出、提示 ID 和全量位置哈希。AP192 在 K=192 的完整选序及 K=72 的前缀均为 110/110 与旧选序一致。P61 在 K=192 的异常图指纹、活动门限数值、分支、动作、前缀和完整选序均为 110/110 与旧记录一致。三臂各跑两档，共 660 次选格，均得到恰好 K 个互异、升序原空间索引。

本次同图 P61 在 K=192 的低风险、高风险高集中、高风险低集中分支为 50、38、22 张，K=72 为 50、10、50 张。merger-only 两档依次为 63、29、18 张，以及 63、4、43 张。分支计数说明选集实际经过动态门限，三个分支的问答得分待正式运行。

| CPU 预载臂 | 页锁定内存，28 个产品 | 单个最大产品 | 加载及校验时间 |
|---|---:|---:|---:|
| AP192 | 4.812 GiB | 180.0 MiB | 6.49 s |
| P61-160510 | 17.805 GiB | 666.0 MiB | 23.20 s |
| merger-only | 3.369 GiB | 126.0 MiB | 4.02 s |

上述时间含旧库张量读取、SHA-256 与页锁定复制，在请求前测量。AP192 只加载第 16 块，同图请求内上传该库。P61 上传 merger 与三个块，merger-only 上传 merger。后两臂仅在低集中分支多传对应的 `window3`。GPU 卡 6（RTX 3090，UUID `GPU-a757517c-3c80-566b-f574-4f8d6d4e8ce4`）的峰值 allocated / reserved 为 17.07 / 17.97 GiB，检查阶段墙钟 71.29 s，全部运行约 119.20 s，按单卡全程计上界约 0.0331 GPU·h。运行目录增量 1,066,025 字节。旧库原地读取，权重、库及数据未复制。以上为选格核验的测量，正式延迟需按同一请求边界成对计算。

## 证据与状态

- **来源。** E006 归档 `f223ad9d2430ef4d6be8172a25ce22963d31f01d`，在线补测归档 `d0a698f44fdf508881d122c79b4e2b2508af3b07`。模型 `cc594898137f460bfe9f0759e9844b3ce807cfb5`，S²Prune 源 `de3e6d497bc03e286c29fd79a3e443d76864a140` 加历史工作树补丁。公开报告与 gpu41 私有资产文件的定位见 [E006 RUNBOOK](../../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/RUNBOOK.md)。
- **CPU 历史复算。** `~/vtc-runs/efficient-industrial-vtc/bank/20261219T195348Z-gpu41-36a4b16ff287467bbde49e44fdc55bd7/derived/` 下的 `historical_quality.csv` 为 `2e822fe886f59eb7736cc6f84e68567ecc0f8441d389f0fcd142063788107093`，`historical_pairs.csv` 为 `ab118e6e301e6db5c4b109960109a7bfdbef340f260649d4d6bfa922c7ceef85`，`merger_only_frozen.json` 为 `663061aa2cdead81ed40cb7c6774fec8788a9b51f425e817d58c064450a5237f`。后者登记所有 28 个产品所用正常图数、原 LOO SHA-256 以及新风险标准化常量。
- **选择器核对。** [test_bank.py](test_bank.py) 的三项单测通过。轨迹核对照 E007，比较 K=192 的 24×24 网格、K=72 的 10×13 网格、五个固定动作及同一前缀的继续选格。第一轮 GPU 检查覆盖三库 7 张图与五种 P61 动作，见 `~/vtc-runs/efficient-industrial-vtc/bank/20261219T195133Z-gpu41-3e6be996642c4273af2b9ddae7588c58/observations.jsonl`，SHA-256 `0ca30a8d5ea6b7f1760354018fe1627b1a97df72f8e402357db709c3e7880307`。
- **110 图复验。** 私有运行 `~/vtc-runs/efficient-industrial-vtc/bank/20261219T195603Z-gpu41-29d6c970e3864a46929f7de058c4f70e/`，启动时 HEAD `6c0834a09b978bc94ee5baca094a2b1f538c3dd8`。入口 `run.sh`，退出码 0。源码快照 `bank-source.tar` SHA-256 `49fd725f00a18b99df1d3206ebfe27fcf2c0675037e846e40771a6db9aa17868`，逐图 `observations.jsonl` SHA-256 `f2d98c4227d22f37401f98607a01314a79ae8c42b78e58c8431eb1782388aeb3`，设备和计量 `observations.meta.json` SHA-256 `59c69037ce993fed44aa89ee6c15114e81ca82f2ac880b161452a00655c6a72a`。同目录存 PyTorch 环境、上游补丁、卡占用检查与启动命令。

代码已核至真实视觉输入和选格，资源在本机冻结旧任务范围内可用。需以 E001 正式下游生成及独占卡计时判定当前进展。本页选格检查未运行语言模型前向或自然生成，压缩质量与时间见 E001 的正式结果。
