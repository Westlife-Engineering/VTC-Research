# 全局审查的证据与复核

[综合报告](../VALUE.md) · [计算定义](README.md) · [离线表](../results/value-review.html) · [发布清单](../results/value/evidence.json) · [Run 登记](../results/runs/20261226T160227Z-gpu39-4c2ff06bf0c2405bb780d20fc70abc21.json)

## 复核范围

本次是单独的 CPU 重评分与描述性分析（score-only）。工作树位于 gpu39 的 `~/VTC-Research-e002-gpu39`，分支 `codex/e002-gpu39`，基线为 `970d749d34b866815169cec7f4c70072fa2914c6`。工作区有未提交的本地研究记录，原件目录另存源码和差异。以下命令从 E002 目录执行。

1. [历史证据](history.py)核对 E001 与 E002 共 17 个上游 Run 的状态和摘要。E001 表与基线的 Git 对象逐字节比对。旧机器只用已经在本地仓库的文件，不需要网络、SSH、旧模型或旧机器的原始输出。
2. [方法和参考权限](atlas.py)、[同预算融合](fusion.py)、[与模型交叉](model.py)和[报警遗漏](misses.py)各自读取既有发布表。不把另一个输入规模、参考数或计时块的数据拼进同一项配对。历史报告补充了[校准读数](../results/readout-check)、[分带与对应关系](../BINDING.md)、[图上分散度](../DISPERSION.md)、[格内重排](../REGRID.md)等问题。
3. [开发数据入口](development.py)只接受跨产品 Run 的 A0 验收记录。由已发布的收据摘要查验评分表和任务，四档记录只取 M。使用 12 个 Real-IAD 产品，每类 128 张查询、32 张训练正常校准。1,920 张匿名原图和 M 档有效图逐一核对字节和 RGB 指纹。32 个校准分与阈值、图分和开关对账。五个方法用同一张图的两窗，校准与查询不重合。
4. [无损乐观估计](bounds.py)逐图重算半域覆盖和完全漏窗，再汇总到产品。按原支撑核对[纹理与形态](../transfer/SHAPE.md)。[秩诊断](reliability.py)不拟合规则。B 和 C 仅引用跨产品阶段的冻结汇总表。没有读取它们的逐图图分、窗、标签或 RGB。模型、响应和候选集均未改变。

## 复核命令

下列三条命令只需发布目录与同一仓库的上游证据，使用 Python 3.10 或更新版本的标准库。脚本断言必须启用。可验证汇总、方向、分母、来源与网页是否一致，不会重跑推理和重抽样。

```bash
python3 -B -S transfer/recheck.py
python3 -B -S value/recheck.py
python3 -B -S value/viewer.py --check
```

在 gpu39 可以进一步从原件重算全局审查的各张表。只读检查用外部临时目录，避免往原件目录写入缓存。需要原解释器和包版本以逐字节重现压缩文件。

```bash
export E002_RUN="$HOME/vtc-runs/fourier-anomaly-detection/E002-signal-localization/20261226T160227Z-gpu39-4c2ff06bf0c2405bb780d20fc70abc21"
export E002_ENV="$HOME/vtc-envs/fad-e002-gpu39"
export E001_RUN="$E002_RUN/parent" E002_BASE="$E002_RUN/parent" E002_PREV="$E002_RUN/parent"
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/../E001-resolution-sensitivity"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR=/tmp
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$E002_ENV/bin/python" -B -m value.release --check
"$E002_ENV/bin/python" -B -m transfer.archive --check
```

## 实际执行

[上游跨产品 Run](../results/runs/20261226T140322Z-gpu39-8efdfe737bb344eab73aec00023fce2b.json)先独立封存。以下均为本机记录（local-measurement）。

- 新 Run 在 `meta/` 保存 Git 状态、环境和每次启动清单。解释器 Python 3.10.18，依赖见 `meta/pip.freeze`。CUDA 不可见，分析用单线程数学库，GPU 小时为零。磁盘监视器每 10 秒取样，36 GiB 暂停，保留 30 GiB。
- 用 `redistribution/record.sh <尝试> redistribution/run.sh python -m value.release` 创建私有表。成功尝试为 `20261226T160441Z-gpu39-d66d9c8457db4a4283096f017f4addef`。先用[仅依赖标准库的复核器](recheck.py)逐表核对，再用 `--publish <尝试目录名>` 复制，`--check` 从上游重算并比对所有字节。各次尝试的完整命令、起止时间、日志与退出码位于 `logs/<尝试>.{command,start,end,log,exit}`。
- [查看页](viewer.py)从原表生成，四舍五入仅影响显示。浏览器检查用[本机无头 Chromium](viewcheck.py)，在 1,310×970 和 386×820 两种视口下覆盖八个页面、各 388 种条件组合，检查行数、缺测、异常值、页面溢出及外部请求。截图为本机复查缓存。
- `value.archive` 强制从上游重算，再复核清单、已发布字节与工作树快照，保存 `archive/<尝试>/files.json` 和 `run.json`，再用仓库的 `tools/register_run.py` 登记。发布目录没有匿名 ID、可回溯到单张图的记录、密钥或原图。

## 审查和修正

| 问题与影响 | 处理与复核 | 状态 |
|---|---|---|
| 同组不同图可能各自误报。按图算出的额外误开不能直接叫新增误开组。 | 同时报告两套计数，以原始 normal_joint 的图和组表分别对齐。再按七类加总对账。 | verified |
| 两两独有不一定代表相对整个方法池独有。没有模型报警也不代表模型双窗落空。 | 按类在同一模型已覆盖或未覆盖集合上取界。分开统计报警和定位，并把至少五个漏报组的合格层单列。 | verified |
| 最初的方法索引不含无算子参照，校准分位漏记正常图依赖。 | 另列 P2b 与 P3 的三种几何参照。校准分位和产品级相关显式标出 32 张训练正常图，按两两秩比较独立核查全体与留一产品相关。 | verified |
| E001 上游表仅绑定本次读取的散列可能漏掉与历史版本的差异。 | 增加按完整基线提交读取 Git 对象的逐字节核查。 | verified |
| 首版归档只复核发布表，可能绕过从原始数据重算。 | 归档时强制 `release.run(True)`，并在建表及独立复核时都把跨产品摘要与登记中的验收散列对齐。归档后用专门的回读命令核对清单。 | verified |
| 初版将不同表中的 `model_missed_images` 视为同一概念会混淆定位漏窗与未报警。 | 在[字段说明](../results/value/README.md)明确两套分母。复核脚本按 `model_tiny_missed` 与报警分层对齐，网页分行展示。 | verified |
| P2b 计时包含基础方法和机制对照，首个读取器假设只有基础方法。 | 将 32 法与 50 个变体、换参考分开。P2b 全部 416 个质量键、2,912 个产品键与 220 个计时键同源复核。添加混合计时和参考档回归测试。 | verified |

### 尝试与测试

- `build-1` 在 P2b 计时键 Q08_b1 处停止，未产生发布表。修改的是历史主表与计时表的关联，未改任何评分、分组或门槛。第二次构建 `build-2` 通过，`publish-1`、`check-1`、`portable-1` 分别完成准入、从头复算和标准库对账。曾参与部分表代码编写的审阅者另由其他人对原表复核，分开检查模型四格与融合原始计数。附表分母见[结果说明](../results/value/README.md)。
- `value-tests-3` 通过 19 项综合分析测试。`combined-tests-1` 使用本机不存在的 `/usr/bin/bash`，测试未启动。改用 `/bin/bash` 的 `combined-tests-2` 通过 1,052 项测试，包括 E002 原有与新增模块及 E001 的数据和几何测试。其后检查 gpu41 交接表、gpu39 早期五项研究、触发判定、两份新发布和页面字节。
- `viewer-3`、`viewer-check-3`、`browser-3` 复核最终页面。早期两次页面仅用于检查移动端换行及补齐对照，保留检查日志。浏览器与页面更改不参与分析摘要。查看页引用原表，研究读数以 CSV 和冻结决策为准。
