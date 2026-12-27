# P0-role · 工件身份和角色

2026-12-27 · gpu39 CPU · Tier 3 · local-measurement · [Run](../runs/20261226T195249Z-gpu39-a84d1c6f41d14e14b3425b0e54cd535d.json) · [分组与筛除计数](summary.json)

| 产品 | 参考 | 合成拟合底图 | 开发 正常 / 异常（微小） | 独立正常校准 | 本次留出 正常 / 异常（微小） |
|---|---:|---:|---:|---:|---:|
| bottle_cap | 2 | 16 | 15 / 28（27） | 28 | 15 / 28（27） |
| usb_adaptor | 3 | 16 | 16 / 27（27） | 32 | 15 / 27（27） |

开发阶段仅用 ref、fit、dev。冻结整套策略后才可用 cal 锁阈值、holdout 复测。默认取各产品正常分第 27/31 小，严格超过报警。按分辨率研究的另一口径取第 28/32 小。开发拟合、选型和复测的独立性限本项目。[历史暴露](../../../../../fourier-anomaly-detection/experiments/E001-resolution-sensitivity/P0.md#历史暴露)包括这些正例曾用于 E010，不能宣称外部盲测。

## 从 326 件筛到 268 件

1. [身份重建](../../roles/identity.py)使用普通 JSON 和完整工件目录，核对时间戳、同池和五相机。以 [P0](../../../../../fourier-anomaly-detection/experiments/E001-resolution-sensitivity/P0.md) 已发布的源总表摘要校验 [gpu39 已归档的元数据](https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/GPU39.md)。逐类核对 JSON 与逐视角表摘要，两类共 10,030 条源记录，未发现文件或原尺寸 RGB 重复。复用审计表的面积和摘要判资格，未重开旧封存图。实际入选的 268 个 C1 逐张回读本机 JPEG 及异常 PNG，核对源字节、带尺寸 RGB 摘要和非零面积。未复验 ZIP 压缩字节或近重复。
2. [筛选](../../roles/build.py)沿用 P0 的 eligible_groups、ranked_groups 和 assignments，测试仅取前 128 各层奇数名次。确认件及同件其他相机均不进入。每类起点 3 参考、32 校准、64 开发正常和 64 开发可见异常。原 P0 审计另排除两类共 509 件 C1 不可见异常，记录 4 张空异常掩码，其中 2 张在 C1。
3. [工业质检 E003](../../../../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/results/DATA.md) 的六个整类留出均排除。两类均不涉及该审计的跨产品电池重复组。剔除旧 confirmation 共 14 件，含 bottle_cap 第三参考和四件校准。再剔除开发池中的旧 bank 14 件和 calibration 30 件。P0 原校准只做本次校准，仍包括旧 bank 的 3 件、旧 calibration 的 5 件。没有跨池补样。新训练与选型均未用旧库及旧校准工件。
4. [Fourier E002](../../../../../fourier-anomaly-detection/experiments/E002-signal-localization/PLAN.md) 沿用 P0 身份，扩展的[跨产品分组](https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/results/transfer/classes.csv.gz)为其余 27 类，两类均不在内。[复核程序](../../roles/review.py)调用工业质检原始 annotations、assign_roles 并独立重算 P0 名次和冲突，核对保留工件一致。属同一执行者的代码交叉检查。
5. 分产品和标签按 UTF-8 串 `IED/E001/42/{group}` 的 SHA-256 升序，正常前 16 件拟合。各层剩余前半（向上取整）开发，后半留出。工件衍生图沿用同一组。微小为原坐标掩码非零像素比例在 (0, 0.25%) 内，不参与分配。真实掩码只用于资格核验和事后评分。

## 接口与证据

gpu39 的 `~/vtc-runs/industrial-ad-evidence/E001-budgeted-evidence/roles/` 下有 manifest.jsonl、exclusions.jsonl 和 summary.json。逐图 id 是原 P0 视角 ID 的 SHA-256，group 保留完整物件目录。[load_rgb(row)](../../roles/data.py)核对文件和 RGB 摘要后返回 PIL RGB。原路径、标签、tiny 与掩码字段不得用作模型输入或在线决策。Run 同名子目录保存各次命令、开始与结束时间、原始日志、源码、环境和哈希。初始两次参考校验在导入时失败，先修正目录层级，再仅引入分组哈希、移植单工件规则，最后用带 safetensors 的已有环境核对原实现。
