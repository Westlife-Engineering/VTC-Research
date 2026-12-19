# E006 Efficiency · 执行与复验

[报告](REPORT.md) · [冻结计划](PLAN.md) · [结果索引](results/README.md) · [执行记录](results/execution.json) · [原始证据索引](results/evidence.csv)

本阶段的唯一实验编号为 `E006`，阶段为 `efficiency`。以下路径均指 gpu41 原工作树。原 E006、extension、E004 和上游模型只读。gpu41 原工作树保留执行前的计划与入口。仓库中的[归档入口](README.md)另附无需 GPU 的校验命令。[冻结计划](PLAN.md)保持原文。

## 1　回读已有结果

在 gpu41 运行以下命令。环境来自[原 E006 启动文件](../runtime.sh)，离线运行，所有可写缓存定向到该 Run 的 Git 忽略目录。回读不访问 CUDA 或操作占位。

```bash
cd ~/VTC-Research-routing-E006
export RUN_ID=20261219T102510Z-gpu41-38cc2040e3424603922029a4fa7b4865
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/env.sh
taskset -c 104-111 "$PY" -B -u "$F/independent.py" "$F/results"
```

[独立复算器](independent.py)只用原始文件和结果表，不导入测速、调度或汇总模块。重新从计时清单手工展开正反轮，校验输入、回答、浮点位模式、入选顺序指纹、报警、KV、端点状态、3 秒采样、累计计数和父记录。用标准库顺序统计、NumPy 分位数和另一套索引算法复算比值与区间。历史 AUROC 与 AP 用原有 `.tmp/e006/expert/isolated` 里的 scikit-learn 1.5.2 复核。该目录只加入复算与绘图进程的模块搜索路径，不加入模型进程。

以下命令在私有目录 `$U/analysis/<UTC-gpu41-UUID>/` 重新导出全部表和图，启动独立复算进程，比对登记哈希。`execution.json` 本身含导出时刻、当时盘占用和余额，不参与逐字节比较。命令还会核验启动时的 Git 差异和原件哈希。若以后用户提交或修改了该工作树，可用上一段的回读命令复验结果。原始输入和环境仍须可读。

```bash
taskset -c 104-111 "$PY" -B -u "$F/analyze_eff.py" --compare "$F/results"
```

## 2　版本和证据

| 对象 | 本次固定值和入口 |
|---|---|
| 计划来源 | [GitHub main 计划提交](https://github.com/Westlife-Engineering/VTC-Research/commit/e94e38cb565087ef537c687cf0d1b6981691bf89)，本地计划 SHA-256 `9fe35325df5ec7989319dd9ed25c7052a8741c7ed0a1f2a32c64664ca48e9d6a` |
| 实际工作树 | `codex/industrial-routing-e006`，HEAD `ed8f99f8358214016bcd9b6b6eb99c17db73150f`。与 [E006 归档基线](https://github.com/Westlife-Engineering/VTC-Research/commit/f223ad9d2430ef4d6be8172a25ce22963d31f01d)分开核验。保留 5 个已改文件、6,087 个未跟踪文件、原索引和原差异 |
| 计时 | [E004 源版本](https://github.com/Westlife-Engineering/VTC-Research/commit/f789557a895dcb890323e91ca114c6b486b152f0)的 [Clock、Watch、schedule](../../E004-deployment-cost/measure.py) 和 [verify_order、REJECT、THERMAL](../../E004-deployment-cost/timing_health.py)，同时核验工作树实际文件。原 E006 SDPA 快照 `.tmp/e006/code/sdpa/shared/engine.py` SHA-256 `e23032709d8bfe96d19b90c5337d96b9a5578123aabd62bbd9de16df1388856b` |
| 模型与上游 | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5) 5 分片、729 张量，[S²Prune](https://github.com/yuanyuanjia71-spec/S2Prune/tree/de3e6d497bc03e286c29fd79a3e443d76864a140) `s2prune/qwen.py`，见[资产入口](../../../ASSETS.md)与[实际补丁和环境](results/execution.json) |
| 任务资产 | [E003 资产锁](../../E003-industrial-quality/results/assets.lock.json)、[E005 划分](../../E005-divprune-anomaly-routing/protocol.py)、[E006 原执行记录](../results/execution.json)。计时文件 `~/VTC-Research-routing/.tmp/ivr/inputs/timing.json`，SHA-256 `85da7cd86aa84018bddedf1f34cadcd057c244defe4e66743db69c1101519dd5` |
| 执行配置与指纹 | [解析配置](results/config.json)和[源码哈希](results/source.csv)。独立模型进程逐一核对 5 个真实加载的权重分片、键集、精度、注意力实现、设备和 CPU 亲和性。系统快照、二进制、本地差异和完整 `pip freeze` 保存在 `$U/locks`、`$U/checks`、`$U/build` |

`$U` 展开为 `~/VTC-Research-routing-E006/.tmp/e006/efficiency/20261219T102510Z-gpu41-38cc2040e3424603922029a4fa7b4865`。`evidence.csv` 的路径以它为根。GPU 原件保存在 `attempts/<run>/`，其中 `request.json` 给出参数、卡号、配置锁、入口命令和父项，`spawn.json`、`ready.json`、`exit.json` 给出 PID、放置、装载及退出信息。`raw.jsonl.gz`、`poll.jsonl`、`begin.json`、`done.json`、`health.json` 能回读请求、计数、瞬时告警与逐长度裁决。`checks.jsonl.gz` 为验收数据，`first_forward.jsonl.gz` 与 `*.trace.json.gz` 只用于算量、内核核对。`groups/` 留有调度、占位交接和预算快照。数据集、权重及原有正常库沿用原路径，未复制。私有证据在执行机本地回读核验，未另做跨机器备份。

## 3　前置实现和实跑命令

本节为本次执行记录。已有 Run 使用不可覆盖的文件名，复验结果请使用第 1 节。下面的调度命令会操作真实显卡，仅适用于本次授权的 gpu41 现场。新一轮需单独授权、分配新 Run、重新记录初始文件指纹并更新预算起止时刻。不可在旧 Run 中删除回执重跑。

1. 启动时先在原工作树记录 `git status --short --branch`、`git diff --binary`、`git diff --cached --binary` 及原件 SHA-256 清单，保存在 `$U/initial/`。核验本地 Git 对象，无拉取、重置、提交或推送。
2. [preflight.py](preflight.py) 核对模型、数据原包与逐图身份、产品库、历史分组和 E004 清单。[history_eff.py](history_eff.py) 逐行读取历史原分、异常图与完整选序。[replay.py](replay.py) 独立取校准阈值、构造 110 图与开发样本的验收参照。该参照不交给在线路由。
3. [prefix.py](prefix.py) 用 [advance.cpp](advance.cpp) 和冻结的 [cross_routes.cpp](../extension/cross_routes.cpp) 编译带状态的选择器。两组 CPU 测试检查门限等号、相同分数下的排序、未选分支、前缀暂停和续选、计时拆分、设备告警、调度和算子计数。通过后 [lock_eff.py](lock_eff.py) 再跑两套测试，将结果和源码写入本地快照。这里的锁是文件指纹，不涉及 Git 提交。

```bash
taskset -c 40-47 "$PY" -B -u "$F/preflight.py"
taskset -c 40-47 "$PY" -B -u "$F/history_eff.py"
taskset -c 40-47 "$PY" -B -u "$F/replay.py"
taskset -c 40-47 "$PY" -B -u "$F/prefix.py"
taskset -c 40-47 "$PY" -B -u "$F/test_online.py"
taskset -c 40-47 "$PY" -B -u "$F/test_measurement.py"
taskset -c 40-47 "$PY" -B -u "$F/lock_eff.py"
taskset -c 24-31 "$PY" -B -u "$F/dispatch_eff.py" inspect
```

[dispatch_eff.py](dispatch_eff.py) 的 `--release` 先核对 E008 排除清单、物理 UUID、独占 PID、所属账号、启动命令和 `CUDA_VISIBLE_DEVICES`，然后仅对指定卡调用原 `hold.sh stop`，确认无进程和旧上下文已释放再派发。每个工作进程用单个 UUID 和 8 个本地逻辑核。调度器只负责派发和轮询。启动与重试的实际命令、UUID、时长见 [runs.csv](results/runs.csv)。

```bash
taskset -c 24-31 "$PY" -B -u "$F/dispatch_eff.py" smoke --release 2
mkdir -p "$U/cache/torch/kernels"
taskset -c 24-31 "$PY" -B -u "$F/dispatch_eff.py" accept --release 3
taskset -c 40-47 "$PY" -B -u "$F/bootstrap_eff.py"
taskset -c 24-31 "$PY" -B -u "$F/dispatch_eff.py" wave1
# 第一波首次重试进入固定长度后，在另一会话启动分段
taskset -c 96-103 "$PY" -B -u "$F/dispatch_eff.py" segments --release 7
# 本次换卡补丁、退出核对与重锁的实际顺序
taskset -c 40-47 "$PY" -B -u "$F/lock_eff.py"
"$PY" -B -u "$F/recover_eff.py"
taskset -c 40-47 "$PY" -B -u "$F/lock_eff.py"
# 以下为独立会话中执行的任务命令
taskset -c 24-31 "$PY" -B -u "$F/dispatch_eff.py" wave1
taskset -c 24-31 "$PY" -B -u "$F/dispatch_eff.py" wave2
taskset -c 96-103 "$PY" -B -u "$F/dispatch_eff.py" flops
"$PY" -B -u "$F/restore_hold.py"
```

[worker_eff.py](worker_eff.py) 把开发小试与正式验收拆开。主测和分段的每个长度在同一 PID 内完成整对。两张卡可同时运行不同配对，分段另起进程。`--release` 只用于各卡首次交接。[review.py](review.py) 的选择依据只有完整性与健康状况，拒收后重跑整个长度，包括其全部预热与正式轮次。主测和分段全部退出后，才运行 [cost.py](cost.py)。按本次用户的后续指令，[restore_hold.py](restore_hold.py) 在全部 GPU 工作结束后，用原管理脚本给空闲的物理 2、3、7 重新设置 240 分钟占位，核验新 PID、UUID 和新增心跳。

### 本次异常恢复

首次派发的两组主测完成后，4 个长度配对因瞬时状态被拒收。第一次重试仍有告警。调度器增加了同卡两次命中后将最后一次完整配对移到同一 NUMA 节点另一张空闲卡的分支。调度选择不读速度。GPU 3 上 P53 的第一次重试期间，原调度会话退出，启动端返回 143，工作进程没有记录退出码。原因无法确定。调度器补丁不修改已启动的工作进程。第二次派发使用独立进程组，并将启动端退出状态单独落盘。

[recover_eff.py](recover_eff.py) 只针对这一次中断。它验证原 PID 已消失、压缩流确实不完整、3 个长度均已触发 232 掩码中的拒收位，随后独立登记剩余可解码的 1,261 行和末次确认时刻。原件保持不动，不补缺行，没有把启动端退出码当成工作进程退出码。已退出的同伴按原筛选器复核，3 个受影响长度与同伴的 16 ID 都分别占用一次重试资格。具体证据见 `$U/relocation/`、[运行记录](results/runs.csv)和[逐对筛选](results/health.csv)。

### 交接回执

北京时间 21:31:36 最后一个独立分析进程退出。21:31:48 执行原 `hold.sh start 240 "2 3 7"`。外层定时器为 14,400 秒，原工具给内部推理进程设置 239 分钟，预留退出时间。三张物理卡和原交接前的 UUID 一致。`$U/restore/before.json` 保存空卡检查、命令及新心跳的起始偏移。

原管理脚本的后台等待进程继承了输出管道。前台 shell 已以 0 退出，E006 读取回执的进程仍在等待管道关闭。通过本机 `/proc` 中的父子关系、退出状态、管道和定时器核实后，在 `$U/restore/launch.json` 登记现场，只停止已核实的本次 E006 回执读取进程。未向占位进程发送信号。修正了本目录内的交接程序，让前台输出直接落文件。随后执行 `"$PY" -B -u "$F/restore_hold.py" --verify-existing`，只复验同一批 PID、账号、物理卡、启动时限与新心跳，未重复启动或重算时限。见 `$U/restore/verified.json`。

## 4　统计与发布

[bootstrap_eff.py](bootstrap_eff.py) 在正式计时开始前按 VisA、MVTec、KSDD2 和每库正常、异常次序，在每层保留 E004 图像顺序。NumPy PCG64 使用 seed 42，逐层一次抽取 `2000 × 层图数` 位置，四候选和两轮、两臂共用。子群沿用同一批抽样，只保留属于该群的图，空抽样不参与该群区间。主池始终有完整的 2,000 次。按图像合并两轮，计算 Full 分位数除以候选同一分位数，区间取 2.5% 和 97.5% 分位，线性插值。固定单图只描述实测轮次。

[metrics_eff.py](metrics_eff.py) 直接读合格原件算主表、资源与互斥分段。[quality_eff.py](quality_eff.py) 汇总同图转移、分支与质量差值。[register_eff.py](register_eff.py) 从回执生成证据索引、预算和失败链。[charts_eff.py](charts_eff.py) 在 CPU 上用原有 Matplotlib 3.8.4 读表绘图。首次发布先用 `analyze_eff.py` 在私有目录构建并通过复算，再用 `analyze_eff.py --publish <已通过的分析目录>` 一次性写入本阶段结果目录。发布拒绝覆盖已有结果。

所有测速与独立算量完成后，给汇总、复核、制表和制图程序补齐重试耗尽的表达，并单列非测速的设备状态。原锁内的代码副本保留在 `$U/locks/<版本>/`，分析用源码另存于 `$U/analysis/<分析编号>/source/`，[源码指纹](results/source.csv)对应本次导出的最终文件。没有修改已采集数据或测速筛选条件。

[覆盖表](results/coverage.csv)有 20 行。每一行必须有唯一的首个合格配对，或已经实际用完三次尝试。主测只缺 P53-72463 自然回答和 P24b 固定 1 ID。每个缺项的所有尝试仍在[健康表](results/health.csv)中。独立复算器由该表和原始记录核定 6,400 次正式请求、1,080 次预热和 2 个缺项，缺项不能生成速度或替代分母。每个质量差值仍以同一批测试图为准。

本次首次通过的分析目录为 `$U/analysis/20261219T133326Z-gpu41-b853272aa7d441b9b116b0b0dab29948/`。`start.json`、`audit.log`、`passed.json` 和 `published.json` 分别保存输入与源码、独立复核输出、生成文件哈希和发布回执。运行登记中的文件校验表覆盖数据、配置、图和自动生成的补充表。手写的报告与索引另外校验链接，报告五张表可执行 `"$PY" -B "$F/report_tables.py" --check` 与 CSV 对照。

## 5　结论复核

独立复核从合格逐请求原件检查了两臂、轮次、图序、时长、胜负和分段加总。对照原始记录后作出以下修正并复核通过。

- 固定生成各档的时长比接近 1，先前解释只强调首步摊薄。[负载记录](results/load.csv)显示主策略 16 ID 的合格配对换过卡，其他作业的状态也不同。[报告](REPORT.md)已把各档结论限定在对应同卡配对内。
- 路由超出语言节省 60.5463 ms。扣除搬运的算术估计中，路由与语言两项差为 31.8272 ms，根据[同一分段进程的其余差额](results/ledger.csv)计算，判分净差为 28.4548 ms。原来将两种差额混用的表述已修正。
- 独立审查与实际再导出均核验了证据、源码和发布文件。二次导出的 39 个登记文件逐字节一致。最终报告表格和补充表均通过制表程序校验。原有文档与 Git 状态另依启动时清单核对。
