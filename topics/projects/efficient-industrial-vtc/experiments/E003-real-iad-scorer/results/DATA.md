# Real-IAD 1024 数据准备结果

2026-12-20 · gpu41 CPU · `local-measurement` · [清单接口、版本与复跑命令](../DATA.md)

独立校验 31 个 ZIP 共 57,849,698,882 字节。完整官方索引的 30 个类别与 ZIP 中的 151,050 张 JPEG 和 51,329 张同视角 PNG 一一对应。30,210 个实物目录均含 C1–C5 五个相机视角，且同目录五张图的时间戳一致。没有额外或缺失的归档文件。全量读取的 SHA-256 与 CRC 记录、逐图 PNG 审计和原件留在服务器。

51,294 张 PNG 含灰度中间值，另有 1 张严格二值且非空、34 张全零。按官方像素评估规则 `>0` 解码，51,295 张掩码有前景，后续再做实物隔离，34 张带异常标签的全零掩码剔除。另剔除 4 张所在异常件缺少有效阳性兄弟视角的 `OK` 图。初审沿用了严格二值假定，导致 51,294 张灰度掩码被标成不可用。根据官方实现修订后，30 类均重新读取并通过。初审日志 `audit.log`、`audit-fire-hood.log` 保留此次纠正记录。[官方 `EvalPerPixelAUC`](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/utils/eval_helper.py#L264-L274)

检测到一对原始字节与 RGB 指纹均完全相同、标签相冲突的图，来自 `button_battery/OK/S0183` 和 `phone_battery/NG/HS/S0039`。两个实物的全部 10 个视角归入同一隔离连通组，均不进入任何角色选图。清单同时保留 `fire_hood` 两件 10 图的发布类别冲突，其中 7 张正例有同视角 PNG。二元掩码可用，类型题缺测。两个冲突实物均未进入设计区。

| 冻结角色 | 实物目录 | 视角 |
| --- | ---: | ---: |
| 训练池 | 18,499 | 92,495 |
| 正常参照库 | 768 | 3,840 |
| 校准 | 2,407 | 12,035 |
| 开发设计 | 1,201 | 6,005 |
| 封存复核 | 1,219 | 6,095 |
| 整类留出 | 6,114 | 30,570 |
| 隔离 | 2 | 10 |

留出类为 `eraser`、`mint`、`usb`、`regulator`、`rolled_strip_base`、`transistor1`。24 个训练类各留出 32 件正常参照。各角色计数包含该角色内带剔除标记的视角。筛选清单生成前已验证整类、实物及源字节和 RGB 指纹的跨角色隔离。

| S0 清单 | 不同实物 | 正常 | 可见异常 | 已核不可见 |
| --- | ---: | ---: | ---: | ---: |
| 冒烟 | 128 | 45 | 42 | 41 |
| 训练 | 4,096 | 1,367 | 1,365 | 1,364 |
| 设计验证 | 512 | 256 | 256 | 0 |

训练和验证落盘 4,608 张原始 JPEG 和 1,621 张 PNG，共 1,799,092,597 字节。由实际 `load_rasters` 检查冒烟 128 图和设计组 24 个正例，所有投影格的前景面积总和与原始前景面积一致。抽查了冒烟和设计组各 24 个品类的叠图，红色掩码为显示小缺陷做了描边加粗。未发现画面整体偏移、转置或系统性格映射错误。真实视觉塔的 merger 行序仍由 GPU 冒烟核对。四项 CPU 数据测试通过。确定性重算证实可扩至 8,192 张独立实物的训练清单，保持原 4,096 张的前缀、原冒烟和设计名单，未提取扩展样本。

## 原始证据

gpu41 运行根为 `/home/zengzx/vtc-runs/efficient-industrial-vtc/E003/real-s0`。同一目录下 `assets/verified.json` 记录归档哈希核验，`data/audit-native.log` 记录 273.67 秒成员审计，`data/freeze.log` 记录 79.69 秒拆分与提图。CPU 检查见 `data/tests.log`、`data/ordering-review.log` 和 `data/geometry-review.log`。叠图在 `data/overlays-smoke.jpg` 和 `data/overlays-design.jpg`。

| 路径 | SHA-256 |
| --- | --- |
| `assets/archives.tsv` | `09e400b65c60055e16d3f5031f39cf4757369529959702de53b0b2c6aebdd8ef` |
| `assets/verified.json` | `5b91a2f3773055f88234a52d2a2b720a8b9b7fbe510a42eb642ec707fc3e768f` |
| `data/lock.json` | `3635c7f0c9255b3b1e0087c3b65d452e2e3b167b0387df11bfd7a6947b6a9abf` |
| `data/sources.json` | `833a3919af09c9520874fe009f281663c161796f2f99fbd449ce10d739134057` |
| `data/splits.json` | `6f9ba97c42d87efabad29f1afbfb8732527ecf725ff9e544ee88a85aca33c6ff` |
| `data/catalog.jsonl` | `f99d73e3b2cce6613627473c97d7a2068556b41db986c99571e7e56f773c40da` |
| `data/catalog-design.jsonl` | `eb9ea411c4d4745851e6bd9417bccbf29aef79f648c8e1607067fd75a4aa18e3` |
| `data/catalog-calibration.jsonl` | `69c360a71f7cc8d8f18073d076e15f67d40c7b91ec0fce104c2bac82c5e2be97` |
| `data/geometry-review.json` | `5e0362454e3cf1172fba5f7994c1972dbf415e639d85326b744c9ac46456d585` |

## 独立复核

另一审查者从 ZIP 目录、索引和内容摘要重建 30,210 个五相机实物与跨类别隔离、六类留出和训练设计抽样。复算核对了 30 个类别审计文件、5 个冻结输入文件、2 份叠图和 8 个冒烟分片。直接从归档抽查原图时只打开训练或设计样本。初检已完整读取 57.85 GB，复核使用全部归档目录、尺寸、初检哈希记录与抽查成员，未再次通读全部归档字节。

独立将每个源像素分成 3×3 等面积子像素，使 1024² 掩码与 24×24 格边界整除。冒烟 128 图的 199,231 个前景像素对应 367 个阳性格，73,728 个 FP32 覆盖值与真实缓存逐项一致。24 张设计正例另有 71,418 个前景像素和 141 个阳性格。若改用灰度 ≥128，10 张冒烟正例和 4 张设计正例的阳性格会改变。原采集源码行注释的简写 `EvalPixelAUC` 应为官方类 `EvalPerPixelAUC`，本次保持特征源码锁不变。实际非零判断与[官方代码第 270 行](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/utils/eval_helper.py#L270)一致。复核脚本位于 `$S0_RUNS/tmp-review-data/audit_{catalog,smoke}.py`。

独立按种子和资格重算三份清单的所有 ID 及顺序，全部相同。冒烟前 8 图另用锁定的处理器在 CPU 比对两条输入路径。缩放后像素及每图 2,304 × 1,176 输入张量逐元素一致，THW 为 [1, 48, 48]，Qwen 窗口索引与独立 4×4 分窗枚举一致。见 `$S0_RUNS/tmp-review-data/audit_processor.py`。
