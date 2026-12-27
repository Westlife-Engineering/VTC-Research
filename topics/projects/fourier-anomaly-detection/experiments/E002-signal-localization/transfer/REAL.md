# Real-IAD 1024 新产品的输入审计

2026-12-26 · gpu39 · Tier 3 · [审计代码](real.py) · [合成测试](tests/test_real.py) · [沿用的原始约定](../../E001-resolution-sensitivity/P0.md)

## 来源和边界

只取本机 `~/vtc-assets/datasets/industrial/Real-IAD` 的 `realiad_1024` 和普通 `realiad_jsons`。按产品目录先剔除旧 E002 的 `bottle_cap`、`mint`、`usb_adaptor`，其余 27 类进入检查。未使用带噪或单视角划分。产品集合依据 [Real-IAD 版本 6713deac4c5fb286c2139b2d674258a25af5ddde](https://huggingface.co/datasets/Real-IAD/Real-IAD/tree/6713deac4c5fb286c2139b2d674258a25af5ddde)的[归档目录清单](../redistribution/real-release.tsv)，清单 SHA-256 与 E001 `REAL_RELEASE_LOCK` 一致。现场只有解包内容，无法验证发布 ZIP 的字节级摘要。实际输入以本机各产品 JSON、JPEG、PNG 的逐文件 SHA-256 和 RGB 摘要为准。

这里只判定原始工件能否进入输入池。不抽样，不分配参考、校准、开发或留出角色。重复核对覆盖这 27 类的全部视角，未对历史运行或其他数据集做暴露判定。剔除旧产品本身不足以证明所有工件从未用于其他实验。

## 计数与隔离

- [E001 的标注规则](../../E001-resolution-sensitivity/fad/audit_sources.py)按实物目录 `real/<产品>/OK/Sxxxx` 或 `real/<产品>/NG/<缺陷码>/Sxxxx` 分组。目录和文件编号、缺陷码、单一拍摄时间、划分、五个互异相机、视角标签和掩码路径逐项核对。编号保留原字符串，不将同编号的不同缺陷目录合并。不猜测、改写或补足异常记录。
- [原图解码](../../E001-resolution-sensitivity/fad/data.py)要求 1024×1024、单帧、无方向变换。掩码按原坐标统计所有非零像素，另记不小于 128 的像素数，仅作灰度审计。微小图要求 `0 < 400 × pixels < width × height`。本次接口的 RGB 摘要直接对 PIL 的 `convert("RGB").tobytes()` 取 SHA-256，未加 E001 的尺寸前缀。全体图像尺寸相同。
- [E001 的排重和可见性规则](../../E001-resolution-sensitivity/fad/audit.py)在全部产品、划分和视角上比较原图文件及解码 RGB。跨工件完全重复，或同件重复但标签或掩码摘要冲突时隔离全部关联组。身份检查失败的实物也参加重复核验。只有所有视角均正常的 OK 工件可提供正常 C1。测试 NG 工件只在 C1 检出非空标注时入池。只在其他视角可见的 NG 工件不作正常样本。非 C1 空异常掩码逐视角记录，遵循原规则按 C1 自身判断阳性资格。

## 证据和复查

本机 Run 为 `20261226T140322Z-gpu39-8efdfe737bb344eab73aec00023fce2b`，实验根为 `~/vtc-runs/fourier-anomaly-detection/E002-signal-localization/`。所有输入审计输出位于该 Run 的 `real/` 下。实际命令、起止时间、输出和退出码分别保存在同名前缀的 `.command`、`.start`、`.end`、`.log`、`.exit`。只运行 CPU，最多七个解码进程和一个协调进程，数值库单线程，权限掩码 077。

| 文件 | 核查范围 |
|---|---|
| `inventory/scan.json`、`inventory/<产品>.jsonl` | 27 类索引及逐文件库存、像素数与摘要。扫描时的源码副本为 `scan.source.py`，汇总阶段验证扫描函数所在源码前缀未变 |
| `support.csv`、`summary.json` | 逐类与总计。train_rows、test_rows 按全部视角计。train_normal、test_normal、test_positive 按互异 C1 工件计。tiny 和 other_positive 分割 test_positive |
| `exclusions.jsonl`、`issues.jsonl`、`duplicates.jsonl` | 每个未入池工件只计一次排除。视角级问题及按两种摘要记录的重复集另存，不能把问题条数当作被剔除的工件数 |
| `eligible.jsonl` | 每件一行。path、mask 为相对 industrial 的 POSIX 路径，正常图 mask 为空值。其余字段为 sha256、rgb_sha256、width、height、category、group、split、positive 和 pixels |

## 全量审计结果

以下是本机实测（local-measurement），仅对上述 27 个产品的跨库排重前全池有效。2026-12-26 UTC 14:05:46–14:13:27 执行 `scan`，14:13:33–14:13:42 执行 `pool`，均正常退出。共核对 135,715 张 JPEG、46,079 张 PNG 和 27,143 件实物。普通 JSON 与本机文件逐一对应，未发现缺失视角、跨划分工件或解码错误。

| 角色来源 | 可用 C1 工件 | 单产品范围 |
|---|---:|---:|
| 训练全视角正常 | 6,649 | 218–252 |
| 测试全视角正常 | 6,630 | 217–251 |
| 测试 C1 阳性 | 8,417 | 66–509 |
| 其中微小图 | 5,141 | 24–400 |
| 其中其他阳性 | 3,276 | 14–368 |

工件入池 21,696 件，排除 5,447 件。下列排除按工件互斥计数。

- 5,438 件的 C1 标为 OK 且其他视角有非空掩码，另 1 件的 C1 标为 OK 且全视角均无可见前景。还有 3 件 C1 标为异常但掩码为空，来自 eraser 1 件和 plastic_nut 2 件。
- 3 件未通过身份核对。fire_hood 有两件目录为 HS，文件标记为 QS。vcpill 有一件目录 S141 与文件中的 0141 位数不符。三件均整组排除。
- 2 件因完全重复隔离。button_battery 的 C1 与 phone_battery 的 C5 为相同的全黑 JPEG。文件和 RGB 两份重复集对应同一对图，见 `duplicate_review.log`。

全部视角的 28 张空异常掩码已按视角记入 `issues.jsonl`。其中 3 张为 C1，其余 25 张分布在其他视角，不能再从总工件数中扣除。46,050 张掩码含两种以上灰度值。入池阳性中有 233 张若改按灰度 ≥128 统计，会从其他阳性转入微小，未据此更改口径。分项见 `breakdown.log`。

`tests.log` 记录合成测试 14 项通过。`verify.log` 另从 JSON 与文件库存重建所有组的分母与逐条入池字段，检查排除与入池互斥、全面覆盖，另用 PIL 复读 81 个样本，每类每池各一件。未运行任何模型或定位算子。汇总文件 `summary.json` 的 SHA-256 为 `3cc41ac9a352aecfaea8a736c4619deaad1de45abc92fde229efb07af455aa11`，入池文件 `eligible.jsonl` 的 SHA-256 为 `86296053f8c282ad74851496040befbbbdbdd84334a4450c1fe801665f636378`。
