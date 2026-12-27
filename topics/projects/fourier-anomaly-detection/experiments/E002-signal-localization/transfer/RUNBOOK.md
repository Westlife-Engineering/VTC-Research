# 跨产品实验的复算与验收

[冻结设计](DESIGN.md) · [读数](READOUT.md) · [环境](../redistribution/RUNBOOK.md) · [发布器](export.py) · [离线核对](recheck.py)

## 定位记录

gpu39 的独立工作树为 `~/VTC-Research-e002-gpu39`，分支 `codex/e002-gpu39`，基线 `970d749d34b866815169cec7f4c70072fa2914c6`。以下命令从 E002 目录执行。原始证据与版本化文件分别在本机 Run 和仓库，时间戳为 UTC。该 Run 只读已解包的数据，不要求下载 ZIP、模型或再次生成 E001 分数。

```bash
export T="$HOME/vtc-runs/fourier-anomaly-detection/E002-signal-localization/20261226T140322Z-gpu39-8efdfe737bb344eab73aec00023fce2b"
export E002_ENV="$HOME/vtc-envs/fad-e002-gpu39" E002_RUN="$T"
P="$E002_ENV/bin/python"
```

**轻量复核**在 Python 3.10 或更新版本下只需仓库文件。读取发布摘要、重算汇总和判据，不能替代逐图评分或 GPU 复现。

```bash
"$P" -B -S transfer/recheck.py
```

**本机原件对账**在封存后仅可只读核对。为避免新缓存写入证据目录，把临时目录建在外面。发布器核对决策表、产品表、校准与质量收据、C 正式比较、计时、显卡会话和输入审计摘要。它不会再次计算连续响应。

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/../E001-resolution-sensitivity"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR=/tmp E001_RUN="$T/parent" E002_BASE="$T/parent" E002_PREV="$T/parent"
"$P" -B -m transfer.export --check
"$P" -B -m transfer.archive --check
```

第二条只读回已登记的本机证据，逐项核对大小、SHA-256、快照、命令退出码和磁盘记录。不会按图重新评分。第一次迁移的五个开发 Run 可在同一工作树使用 `"$P" -B -S redistribution/check_archives.py` 复核，二者有不同的清单布局。

## 已执行流程

以下是本次运行的追溯顺序，含运行中形成的决定。**不在原目录重放**。复现实验需另分配 Run、按本机可用卡重做硬件检查，留住相同的算法、输入、校准、抽样和精度。新匿名键会改变平分次序和计时样本，不能声称逐窗相同。核对本批原件时使用本机封存的匿名清单。仅本机保存匿名密钥，仓库没有密钥、RGB、GT、逐图预测或完整日志。

- 资源按 [gpu39 环境记录](../GPU39.md) 和 `meta/pip.freeze` 核对。重编两个 sm_75 CUDA 库，执行 `redistribution/run.sh build` 和 `redistribution/run.sh hardware`。质量与计时按 GPU UUID 核对。FP32、complex64、既定 FP64 和整数路径保持，禁用 TF32、自动混合精度和快速数学。计时按[独立方案](TIMING.md)排他复验。后台 `redistribution/run.sh space` 每十秒采样 `logs/space.tsv`。可用空间低于 36 GiB 暂停派发，保留 30 GiB。
- 四库用 `transfer/overlap.py` 依次做 scan、screen、compare，工作进程为 8、1、8。原命令、版本及复算小程序在 `overlap/`，包括 `scan-2.py`、`check-1.command` 和 `crosscheck-1.command`。[Real 审计](REAL.md)的 scan 与 pool 及核对命令在 `real/`，先扫 27 个产品所有视角。`transfer.history` 重核旧三个产品的全部视角。后由 `transfer.cohort` 写 `meta/support.csv`、`meta/cohort.json`、私有名册、匿名 RGB 与四档摘要。
- [八方向](ORIENTATION.md)与[实际输入近似筛查](SCREEN_REAL.md)均属锁后补查，前者绑定原扫描脚本及 `scan.json`，后者用 `transfer.screen_real scan` 与 `check`。详细命令在 `orientation/command.sh` 和 `screen_real/*.command`。四对疑似图均为正常图。未更改校准、入组或结局。
- 以下模块均通过 `redistribution/record.sh <唯一尝试名> redistribution/run.sh python -m <模块> <参数>` 运行。原命令保存在 `logs/<尝试名>.command`，同名前缀有 `.start`、`.end`、`.exit`、`.log`。`run.sh` 固定解释器、线程和 GPU 可见性。不同进程分别负责 RGB、像素评分与后验汇总。逐阶段 `stages/<阶段>/` 中的锁、清单和验收收据可追到 `tasks/<任务>/<尝试>/`。连续响应通过摘要复核，随后释放共享内存，保留 `grid.z`、整数计数、逐图分数、窗、像素和排序回执。
- 每个实际轮次依次执行 `transfer.stage <轮次> lock`、`pilot`、`quality`，再执行 `transfer.aggregate <轮次> --workers 12` 与 `transfer.certify <轮次>`。质量的像素消费者数按 A0、A2、B、C 分别为 3、4、4、3。每轮、每库按最大像素类对 N 档第一包首法另做一次[全像素 CPU 排序复核](PIXELS.md)。仅质量包验收后做区域读数，全部 C 质量包齐备才启动汇总。
- 先 `transfer.infer A0`，A1 未触发。A2 按[独立提案](CHALLENGER.md)执行。A 合并 A0 和 A2 后按门槛决定晋级者，B 与 C 各设单轮。每阶段使用 `transfer.infer <阶段>`、`transfer.diagnostics <阶段>` 与 `transfer.sensitivity <阶段> --workers 10`。A0 共有方法在合表中的五张核心表逐行与原版核对。B 汇总前按 `logs/product-plan-1.command` 记录了[产品构成描述](PRODUCTS.md)版本。四项校正不因 C 两项空缺而缩小。最后分别执行 `transfer.timing A`、`B`、`C`。门控阈值、主窗及图分均与独立质量计算对账。
- 在 `transfer.export`、`transfer.export --check`、独立核对后结束磁盘监测。用 `transfer.archive` 固化文件清单、代码、Git 差异及 Run 记录，再由仓库的 `tools/register_run.py` 登记。原件在 `archive/<尝试>/files.json`，登记中有摘要。运行成功指协议执行与证据验收通过，方法是否通过确认另看 `primary.csv` 和 `decisions.json`。

## 失败与修正

| 尝试 | 观察和处理 |
|---|---|
| overlap/scan-1 | KSDD2 带 (copy) 的训练文件触发命名检查。重新扫描时保留该原件，核验逐字节一致，抽样只留标准名。 |
| logs/cohort-1 | Pillow 的单帧 JPEG 没有 n_frames 属性。使用缺省 1，并保留动画与多帧拒绝，重试前后的名册和支持表摘要一致。 |
| orientation/attempt-1 | 对照了后续版本的排重代码。改为核对真正生成扫描清单的历史脚本及锁定的输入摘要，重新完整执行。 |
| screen_real/scan-1、check-1 | 首次命令未接入口，退出 0 但无有效产物，首次检查缺少函数而失败。补齐后重新生成、检查，详见[记录](SCREEN_REAL.md)。 |

首次失败和中间命令保留在私有原件。原四库与 Real 审计用过的源码副本属于取证，实际实现仅一份。新建 Run 重新拆分相同产品或更换匿名键不会产生独立验证集。
