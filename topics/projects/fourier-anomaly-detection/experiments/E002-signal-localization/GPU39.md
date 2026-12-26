# E002 在 gpu39 上如何复现

2026-12-26 · Tier 3 · [迁移前评估](MIGRATION.md) · [命令与恢复](redistribution/RUNBOOK.md) · [D 的 Run 记录](results/runs/20261226T063244Z-gpu39-a762e02d4e2441e7be846ec3750d4b73.json)

**2080 Ti 可以保留原尺寸、原精度和 16 张参考，完成这批 E002 开发算子与整类像素评分。** 本次使用不同物理卡分别完成查询与整类评分，未验证共卡能否满足峰值要求。结果仅适用于本文的实现、输入和资源，未执行 E001 的模型推理。下文数值均为 gpu39 的 local-measurement，开发集结论不进入 P3。

## 从哪里恢复

按[实验索引](../README.md#gpu39)使用 [GitHub 已合并的 main](https://github.com/Westlife-Engineering/VTC-Research/tree/970d749d34b866815169cec7f4c70072fa2914c6) 的 `970d749d34b866815169cec7f4c70072fa2914c6`。独立分支为 `codex/e002-gpu39`，工作树为 `/home/zengzx/VTC-Research-e002-gpu39`。该基线已经包含 E001。保留 [HANDOFF](HANDOFF.md) 与所有旧报告的当时状态。修改前[核查程序](additional/verify_handoff.py)通过 10 个 gpu41 登记、332 个文件和 4,020 项开发比较。执行增量由每个新 Run 的指纹及现场快照定位。

本节的原始证据位于 `/home/zengzx/vtc-runs/fourier-anomaly-detection/E002-signal-localization/20261226T063244Z-gpu39-a762e02d4e2441e7be846ec3750d4b73/`。下文路径相对此目录。精确命令、输出、退出码和起止时刻分别保存在 `logs/<名称>.command, .log, .exit, .start, .end`。监测、抽样和全量回执有不同分母。

## 数据和边界

1. 原始数据已解压在 `~/vtc-assets/datasets/industrial/{MVTec-AD-2,Real-IAD}`。接手时旧审计器按 ZIP 取成员，首次请求被拒绝，未取得 ZIP。后续改为[只读本地解析器](redistribution/sources.py)。用 [Real-IAD 版本元数据](https://huggingface.co/api/datasets/Real-IAD/Real-IAD/revision/6713deac4c5fb286c2139b2d674258a25af5ddde?blobs=true)（2026-12-26，siblings）重建[发布清单](redistribution/real-release.tsv)。复算可全程使用本地文件。ZIP 压缩字节未经本机校验，本实验也不需要模型权重。
2. 按 [E001 P0](../E001-resolution-sensitivity/P0.md) 复查 19,249 条原始记录、6,081 组、792 项排除。源表 SHA-256 为 `13d63d8faa94304202a19f2c832474e72bcd4893a7c035ae3e6fe00681e8ef68`。矩阵为 `e9639899a8b27700d5f7705c03606c8f400b75808215ee5720fc56d74adbf67a`。见 `logs/sources-1`、`logs/prepare-1`、`parent/audit/`。全源只用于 P0 来源、分组、排除和复原。后续算法入口只接开发数据及其正常校准和训练参考。
3. 初始清单没有历史曝光标记。[历史抽样回放](redistribution/history.py)使用同一份 Git 已同步代码，复核完整 2,283 行清单、支持清单和确认清单。首项 SHA-256 为 `1e6036696de82592c79fb371f28b7bfb4a45df0123e3726b4da4dc6413180ab8`。精确图像已曝光 403 行、其他视角已曝光 83 行、未知 1,797 行。见 `logs/history-1` 和 `parent/history/receipt.json`。未取得旧服务器原始日志，未知曝光仍按未知处理。
4. [28 行输入指纹](results/migration/dev-inputs.csv)与[实际尺寸](results/geometry.csv)均相符。逐张复解 1,272 张图、567 个非空掩码，含 926 开发查询、234 独立正常校准、112 正常训练参考。MVTec AD 2 的四类和 Real-IAD 1024 C1 的三类保持原顺序和组隔离。388 张微小图、212 组、784 域。仅共享本机生成的匿名键。详见 `meta/prepared.json`、`meta/fingerprints.json`、`logs/prepare-1.log`。

## 环境和压力

- gpu39 有 10 张 11,264 MiB 的 RTX 2080 Ti，驱动 525.105.17，双路 Xeon Gold 6136。独立 CPython 3.10.18，PyTorch 2.4.1+cu121，NumPy 1.24.4，SciPy 1.10.1，Pillow 10.4.0。见[冻结表](redistribution/requirements-gpu39.txt)及 `meta/pip.freeze`。NVCC 11.8.89 用 sm_75 重编 [积分图、投影及 AP](signalops/integrals.cu) 与 [最近块](expansion/nearest.cu)。`logs/build-1` 保留 cubin、动态链接和二进制摘要。10 张卡分别做了实际加载、FFT、DCT、Haar、近邻、选窗及 AP 核对，见[分卡结果](results/redistribution/hardware.csv)。
- 保持 batch 1、FP32/complex64、既有 FP64 操作、整数并列计分、cuFFT 缓存 128、单线程库调用，禁用 TF32、AMP 和快速数学。条件谱保留 CPU FP64 建树及匹配。[执行器](redistribution/dispatch.py)按空闲卡的 UUID 和 PID 核查占用。质量阶段只在同包内共享计算。封存 RGB 预测和热图摘要后，由另一张卡的独立进程接入掩码、重验摘要、合并整类排序与同分组、做 FP64 归约。每包完成后清理本包共享内存中的可再生响应。
- 锁前 CPU 测试 390 项。D 的合成试验 55 个包内样例、160 张响应图，保留常量与长宽极端。两个条件谱包逐组留一覆盖 448 个训练正常图档位，正式阶段逐包比对留一文件。三类实图抽查 264 个图包、768 张响应图，单名与包内一致。见 `logs/{prelock-1,pilot-1,holdout-2,probe-1}`。
- D 的 [308 个质量包](results/redistribution/memory.csv)共 896 个方法、类、档组合。查询进程已分配峰值 3.80 GiB，像素 AP 进程 8.90 GiB。进程采样与分配器口径分列，峰值不可相加。计时每个档位和信息权限固定同一物理卡，记录首次调用、预热、每个重复的前后同步时间和单法准备。见[会话](results/redistribution/sessions.csv)和[同机计时](results/redistribution/timing.csv)。禁止用旧机耗时推算提速。

## 后端与方法差异

D 使用新协议摘要 `14fdfc111d440542b1668ca20b8db08f46706b2b085daa2c0df0fb8337d446c6`。原科学协议、单法实现与新建的主机接线分别追溯。下列验证彼此独立。

| 核查 | 样本与对象 | 观察 |
| --- | --- | --- |
| [CPU 独立重算](results/redistribution/backend.json) | M 档 Q01、Q11 各 926 查询、234 校准 | 同键有序两窗各 926/926 一致。校准开关、覆盖、触达和按需覆盖均无进退。最高查询图分绝对误差分别为 1.79×10⁻⁷ 和 9.92×10⁻⁵，按绝对加相对误差均通过。最大窗密度差折算约 0.96、1.00 个热点像素 |
| 其他档位 | L、H、N 各抽 Fabric、Sheet Metal 各一张正常及微小图 | 每法每档 4/4 有序两窗相符。没有全档 CPU 逐图复算 |
| 整类精确 AP | Fabric N 的 Q01，同一 FP32 响应，156 图、782,106,624 像素、5,647,380 前景 | 单卡和 NumPy 独立复排均为 0.006417840868381019，误差 0，阈值 1e−12 |
| [两机历史汇总](results/redistribution/all-controls.csv) | 11 旧法 × 7 类 × 4 档，逐项核像素与校准分母 | 246/308 项 AP 完全相同，最大绝对差 7.81×10⁻¹⁰。校准阈值最大绝对差 1.14×10⁻⁵，跨机 AP 复核线为 10⁻⁶ + 10⁻⁵ × abs(AP₃₉)，不同于同一热图复排的 10⁻¹²。旧阈值代入本机 40,744 个图分，开关变化 0 |
| [破同分敏感性](results/redistribution/readout-moves.csv) | 相同的 M 档响应和热点计数，另换一个本机诊断键 | Q01、Q11 各有 63、284 张更改有序坐标。只衡量一次键扰动，无法还原 gpu41 的逐图决策 |
| [完整网格回放](results/redistribution/evidence.json) | 118,528 个查询响应、29,952 个校准图分 | 355,584 对窗口、376,909,568 个候选位置通过整数重建，另查 100,352 条同图背景排序记录 |

CPU 对照限 [Q01 和 Q11](redistribution/backend.py)，不代表所有新方法都做了独立 NumPy 实现。跨机仅比较 Git 已发布的可比记录。旧机逐图键和缓存未迁移，不能断言两机所有输出逐位相同。正常校准与同分机制不同，开关不变也可能更换位置。

## 同机查询计时

见 [D 的计时表](results/redistribution/timing.csv)、[分项压缩表](results/redistribution/tables/timing_class.csv.gz)、[正常参考准备](results/redistribution/tables/precompute.csv.gz)及 `logs/verify-timer-1.log`。每项 104 张图各四次，计入内存中已解码 RGB 到主机收到双窗、图分及开关。下列为单图调用耗时的 P50 / P95，单位为毫秒。每法每档合并 416 次实测直接求分位数。首调、预热和参考准备另列。共核对 53,248 次正式调用和 896 次首调的图分、有序两窗和开关，另做 8,707 次计时独占抽查。

| 方法 | L | M | H | N 原尺寸 |
|---|---:|---:|---:|---:|
| Q01 梯度 | 25.34 / 46.12 | 29.90 / 49.32 | 38.62 / 60.27 | 7.28 / 29.07 |
| Q11 幅谱白化 | 25.77 / 43.49 | 30.19 / 49.69 | 38.85 / 60.31 | 8.43 / 30.50 |
| Q19 非局部图残差 | 28.43 / 46.28 | 35.26 / 54.70 | 48.88 / 71.09 | 29.66 / 73.00 |
| DPhaseLow | 27.37 / 45.30 | 31.23 / 50.61 | 39.87 / 61.44 | 10.63 / 35.13 |
| DLapLow | 26.85 / 44.70 | 31.07 / 50.43 | 39.55 / 61.10 | 9.80 / 33.93 |
| K16Near | 25.40 / 43.72 | 29.88 / 50.39 | 40.40 / 68.88 | 28.24 / 94.38 |
| K16xCross | 68.81 / 99.39 | 144.29 / 183.98 | 329.37 / 376.49 | 583.02 / 1,811.13 |

**缩图也花时间。** [前端](signalops/frontend.py)在输入尺寸相同时直接复用原图，N 可跳过 PIL 双三次插值。各档使用的物理卡和各类像素数量也有差异。该表不能解释为 FFT 核耗时。K16xCross 包含 16 组正常窗的 CPU FP64 建树和查询，计时标注为 hybrid，未以近似搜索或跨查询缓存降低耗时。

## 全批运行与现场核验

| gpu39 记录 | 角色 | 登记 GPU 小时 | 监测到的最小余量，GiB |
|---|---|---:|---:|
| [D](results/runs/20261226T063244Z-gpu39-a762e02d4e2441e7be846ec3750d4b73.json) | 首轮开发、后端对账和整数读出 | 7.445 | 135.40 |
| [H](results/runs/20261226T082953Z-gpu39-47242328ff3043788be38736ddb84be0.json) | 独立算法、共享对照重跑及同机计时 | 6.264 | 134.28 |
| [R](results/runs/20261226T083005Z-gpu39-b793e996f4be4dd7807c0d765f11fedf.json) | 选窗聚合复核 | 0 | 135.36 |
| [T](results/runs/20261226T092022Z-gpu39-4f04ad022f58436985f4e1fe262b6c35.json) | 同分与双窗几何 | 0 | 133.97 |
| [I](results/runs/20261226T092319Z-gpu39-bb8021d4cbc0412d8e0bbd0b0504f6dd.json) | 同场景光照与门控 | 0 | 133.93 |

前两项按 [D 会话](results/redistribution/sessions.csv) 和 [H 会话](results/harmonics/sessions.csv) 汇总服务进程驻留时间，包含等待。D 另计首次硬件探测 0.037 GPU 小时，见[计量代码](redistribution/resources.py)。环境安装与独立 CPU 作业不计入。R 与 H 在时钟上有重叠。各 Run 的 `logs/space.tsv` 每十秒采样，低于 36 GiB 停止派发以保护 30 GiB 余量。所有服务 PID 与本批共享内存均已释放。H 保留指向 D 的输入符号链接，保留实验时须同时保留 D。

H 的两次路径核验覆盖 75 个合成样例、210 张响应，三类实图对照 360 个图包、1,008 张响应。原尺寸先查两个压力类别，再验收全量 420 包。与 D 共用的 24 个方法、两种新匹配路径和单法计时结果见 [H 报告](HARMONICS.md)。[H 查询和评分峰值](results/harmonics/memory.csv)分别为 3.80 和 8.90 GiB。原尺寸、整类 AP、16 参考和 FP32/complex64 贯穿两轮。

本批末次 CPU 核查在 I 的 `logs/prelock-1.log`，包含 E002 既有各组测试、全部新增测试及 E001 的数据和几何，共 841 项通过。[归档复核程序](redistribution/check_archives.py)按各 Run 登记逐项验证 24,350 条现场文件记录，含共享输入的重复索引。校验覆盖已归档文件，不包含私钥、已释放的中间热图及登记程序本身的命令输出。

## 纠错与保留

| 旧判断或故障 | 证据 | 修正与复核 |
| --- | --- | --- |
| 需要下载 ZIP | `logs/assets-1.log` 的 HTTP 401，本机存在完整解压文件 | 改用本地成员与固定发布清单，源表、矩阵和最终清单摘要已复核 |
| 同名测试模块冲突 | `logs/units-1.log` 在收集时报错 | 使用 pytest 的 importlib 模式，锁前通过 390 项 |
| 首次留一验收参数重复 | `logs/holdout-1.log` 在汇总阶段重复传入 source | 分开记录留一实现与执行快照，`holdout-2` 复核 56 个已封存包，全量阶段再核同一摘要 |
| 旧入口容易把 10% 读作算子输入面积、把按需覆盖下降读作稳定结论 | [原协议](PLAN.md#window)要求整图输入。[配对表](results/P3/tables/paired_metrics.csv.gz)中 M 档 Q11 对 Q01 按需覆盖差的普通区间跨零，[去 Walnuts](results/P3/weak_class_sensitivity.csv) 后反向 | 已核对原表，在[实验入口](README.md)区分定位面积与输入范围，给出点估计和区间。原 P3 判定未改 |
| 光照变化的两项汇总可能被当成同一组方法 | [原表](results/illumination/main.csv)中开窗率双升 34/40，固定覆盖下降 33/40 | 按方法与档位复算，交集为 30/40，已在[光照分析](ILLUMINATION.md)列明 |

所有故障保留原命令、错误输出和尝试。分支未追踪的新增源码另存现场快照。按五份登记指向的快照逐项核查，当前版本与 D 的差异为复算说明和交互表生成器，与 H 的差异为复算说明。R、T、I 所列文件均与现场一致。上述差异不涉及算法、评分或统计。原始逐图结果、掩码与匿名键均留在执行端。
