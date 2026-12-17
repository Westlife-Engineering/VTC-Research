# gpu41 复验入口

请按实验选择执行树。[E006 复验与逐例读回](experiments/E006-diversity-anomaly-suppression/RUNBOOK.md) · [E005 原始证据核查](experiments/E005-divprune-anomaly-routing/README.md)。以下命令对应 E001–E004 的历史归档。

## 最短检查

在机器本人目录中执行。下列命令读取这次的原件，默认不启动 GPU。所有相对路径从独立工作树根目录起算。

```bash
cd ~/VTC-Research-routing
source topics/projects/industrial-visual-routing/environment.sh
"$TP" -m shared.verify_archive --full
"$TP" "$E3/paired_tables.py"
"$TP" tools/build_index.py --check
"$TP" tools/validate_repository.py
```

[核验器](shared/verify_archive.py)对照登记、生成表、父子关系、主锁及分段、后端、数值排查、单进程对照等补充锁、冻结代码、环境、输入清单与发布副本。带 `--full` 时验证每个运行目录的全部已登记字节。权重和数据复用资产清单，另用下列 assets 步骤逐文件重新读入。原始归档、上游路径、许可与模型版本见[资产说明](ASSETS.md)。请保留 `.tmp/ivr`。该目录含完整实验数据，不属于可任意清理的缓存。

## 从预测重算

原命令和参数保存在各实验 `results/runs/<Run ID>.json`。运行记录的 `config_uri` 指向对应独立目录，`command` 是总入口，`attempts[].workers` 含 PID、卡 UUID、退出码与起止时刻。含多个 GPU worker 的命令还在 `attempt-01/<卡号>.json` 里逐进程记录。启动早期的 R1 使用 shell 日志和当时的脚本。首轮稳定性只记录启动器 PID。旧服务器的只读比较记录不重算本轮 GPU 消耗。

[CPU 复验器](shared/recheck.py)在私有临时目录运行原快照代码。读入原父运行，以清单中同名文件为比较对象。普通文件比较 SHA-256。对 gzip 流比较解压内容，引用 gzip 哈希的回执先核本份文件，再排除该项比较其余字段。仅打印比较结果，临时副本随后释放。可以逐行独立调用。

```bash
"$TP" -m shared.recheck --local score1a pressurescore
"$TP" -m shared.recheck --local scoreocr scoreocrstack scoreocrvqa scoreocrkit compareocr scoreocrsdpa contrastocr
"$TP" -m shared.recheck --local audittest7 audittest3
"$TP" -m shared.recheck --local stats7 stats3
"$TP" -m shared.recheck --local factors robust symptoms operating qualityfig saliency switching unionfig
"$TP" -m shared.recheck --local allocation7 allocation3 anchor7 anchor3
"$TP" -m shared.recheck --local bench7 bench3 split7 split3 fronts timeaudit timefig sensitivity2
"$TP" -m shared.recheck --local sdscore3 sdbench3 sdsplit3 sdaudit3
"$TP" -m shared.recheck --local sdscore7 sdbench7 sdsplit7 sdaudit7
"$TP" -m shared.recheck --local kernels backends backendfig sdstability sdview driftcheck exactcuts caluncert hostload microvis
"$TP" -m shared.recheck --local assets
```

- R1 验完整发布路径与 POPE 压力档，R2 验原来的四套环境与提示组合，并另核[同题 SDPA 复测](experiments/E002-qwen-ocrbench/results/verifyocrbackend.json)。原始逐题表在 `$(routing_run_path scoreocrsdpa)/outputs/ocrsdpa_items.csv`，用 `id` 连接 OCRBench 的样本清单，可核对 `kit` 与 `score` 差异所在的类别。另有 [R1 复验回执](experiments/E001-qwen-public-replay/results/verifyr1.json)与 [R2 复验回执](experiments/E002-qwen-ocrbench/results/verifyr2.json)。
- `audittest7` 和 `audittest3` 从原始逐题预测重算校准分位数、误报漏报、整串编辑距离、分类排名和双向转移。`stats7` 和 `stats3` 从已评分行复算主表与成对区间。还可单独核对 `scorecal7 scorecal3 scoretest7 scoretest3`，这是逐行读取大文件的原提取过程。
- [配对表渲染器](experiments/E003-industrial-quality/paired_tables.py)默认比对已生成的 Markdown。它检查图数、行数、候选集合和两向转移，再从已登记的源表重建每项显示值。全量切片区间保存在 stats7 和 stats3 的 outputs/各库/slice_ci.csv。参阅[分析约定](experiments/E003-industrial-quality/ANALYSIS.md)和[分析复核回执](experiments/E003-industrial-quality/results/verifyquality.json)。
- `bench` 和 `split` 分别处理主测与分段。独立的 `timeaudit` 重新读取每条时间和资源记录，检查被拒批次、统计量和非支配关系。原始命令顺序由每份配置的 `parents` 和 `jobs` 确定。
- `sdscore` 把同图的两个后端逐条对照，在独立校准后保存本后端锚点。`sdaudit` 用独立实现重新核对逐图评分、阈值、汇总分数和纳入计时。后端比较的 `backends` 依赖本次封存的遥测原件。请勿向原文件继续追加下次任务的采样。`kernels` 是在 CPU 解析已采集的 profiler 记录，不会再次调用 GPU。`sdview` 在隔离的 Chromium 里核对聚合表。
- [完整输入的数值排查](experiments/E004-deployment-cost/DRIFT.md)另列于 E004。标签 `diag3e`、`diag3s`、`diag7e`、`diag7s` 的后缀按语言模型后端命名。原生前向的输入、掩码和输出与交叉结果在各自的分片内。逐图评分位于 `$(routing_run_path driftcheck)/outputs/samples.jsonl.gz`，混合代码依次指视觉与语言。
- 离线复验不修改原有注册表、预测和指标。需要形成新正式分数时，使用 [shared.analyze](shared/analyze.py) 和新标签，保留原父记录。

## 一行结果如何追到一张图

1. 每个实验的 `results/metrics.csv` 用 `run_id` 连接 `runs/<id>.json`，`source` 精确指向源表。每个 Run 的 `evidence` 给出 `artifacts.json` 的 URI、字节与哈希。私有文件的逐个哈希保存在该清单。服务器地址 `ssh://gpu41` 后是完整绝对路径。分析流程的层次是图像清单 → 预测分片 → 逐图评分 → 库内统计 → 核验和可视化。
2. 工业标签的末位 7 和 3 表示宿主规模。例如 `test7` 的留出原文和选点位于分片 `outputs/*.jsonl.gz`，`scoretest7` 的逐图行是 `outputs/<库名>.jsonl.gz`，`stats7` 的库内统计在 `outputs/<库名>/`。校准原文和阈值同理。标签到目录的映射在 `$R/<标签>-id`。逐行记录按 ID、方法和来源连接。
3. [逐图追踪器](shared/trace.py)查源样本、分片、哈希、配置、原文、判分、选点和可选同 ID 计时。下例根据冻结清单取一张正式测速的图，输出只在本人终端查看。`--full` 可加入完整提示 ID、位置、选点、区域名额与标注。另可查 `cal7 MVTec`、`test3 KSDD2` 或 `dev7b TRODO`。

```bash
sample=$("$TP" -c 'from shared.specs import load,R; print(load(R/"inputs/timing.json")["real"]["reading"]["timed"][0]["id"])')
"$TP" -m shared.trace test7 TRODO --id "$sample" --arms D C --timing bench7
"$TP" -m shared.trace sdtest7 TRODO --id "$sample" --arms D C --timing sdbench7
printf '%s\n' "$(routing_run_path cases7)/outputs/index.html"
printf '%s\n' "$(routing_run_path cases3)/outputs/index.html"
```

浏览器可在 gpu41 本机打开 `index.html`。例图使用原图和相应掩码的本地路径，保留证据目录的相对位置。可在 `plates7` 与 `plates3` 的 `outputs/` 查看经无网络浏览器渲染的同图对照。分组与双向事件的候选数、已取数分别见 `cases7`、`cases3` 的 `outputs/denominators.csv`。例图不能代替全量计数。

## 结项清单

[主计划](results/cells.csv)和[后端追加](results/cells-sdpa.csv)中，每行代表一个有明确输入和统计口径的计划单元。测量行可能包含多个请求和反序重复，不把单元数等同于独立样本数。[全部运行](results/runs.csv)列出本机 173 个运行及失败原因，另有两份历史父记录，见[归档检查](results/archive.json)。[来源表](results/sources.csv)把每个公开给项目目录的紧凑结果与原始文件哈希连接。[资源账本](results/resources.json)按进程统计预热、加载、失败和复测，按 UUID 的占用并集另列，同卡重叠不在并集中重复计费。[各卡采样](results/cards.csv)与[进程明细](results/workers.csv)记录范围。

GPU 作业从启动准备到最后进程退出共 17.88 小时，按进程累加 126.52 GPU·h，其中失败运行 0.31 GPU·h。三秒遥测为本机 UTC+8 时钟，最早的稳定性启动未覆盖，开始后另有两段间断。按样本记录真实活动，不填补缺口。原始遥测的 SHA-256 与后端及单进程汇总一致。独立验证见[原始资产](experiments/E003-industrial-quality/results/verifyassets.json)、[3B](experiments/E004-deployment-cost/results/verifybackend3.json)、[7B](experiments/E004-deployment-cost/results/verifybackend7.json)、[后端汇总与诊断](experiments/E004-deployment-cost/results/verifyhardware.json)。

## 进程与协议

- [原始的工业锁构造](shared/holdout.py)涵盖题目、选区、开发准入、两个模型的正常校准和留出矩阵。输入准备代码按[工业归档](experiments/E003-industrial-quality/archives.py)、[缺陷库](experiments/E003-industrial-quality/defects.py)、[读数](experiments/E003-industrial-quality/trodo.py)、[末轮复核](experiments/E003-industrial-quality/review_readings.py)、[选区](experiments/E003-industrial-quality/freeze_blocks.py)和[计时队列](experiments/E004-deployment-cost/cohort.py)分开保存。已有锁应直接校验，不能用新下载覆盖。
- [质量调度](shared/driver.py)以单卡单模型、每个 UUID 一个进程的方式执行。每次检查占用、跨进程锁和卡号。每个逻辑分片在完成后独立验收。所有输入及配置在派发前留存。预处理脚本、逐次推理脚本与源记录均在本项目及私有目录中。实际的源代码以该次运行的快照为准。
- [主测入口](experiments/E004-deployment-cost/dispatch.py)使用 `main`，追加复测由 [retest.py](experiments/E004-deployment-cost/retest.py)筛出尚无完整干净配对的任务。**分段入口**为 [scoped_dispatch.py](experiments/E004-deployment-cost/scoped_dispatch.py)，同时受[计时补充说明](experiments/E004-deployment-cost/SEGMENTS.md)约束。原始工作树中的 measure.py 保持主锁版本。所有已拒结果都保存在原批次。
- [SDPA 的质量入口](experiments/E004-deployment-cost/sdpa.py)按原有质量分片投影出对应的时间对照臂，先全量校准及测试。[SDPA 的测速入口](experiments/E004-deployment-cost/backend_timing.py)依次检查本后端锚点、测量清单、同卡资格、分段作用域及重试记录。两种后端的合格表相互独立。首轮主测优先复用原始 GPU 顺序。八个进程均在运行时另以 `"$TP" "$E4/sdpa_isolation.py" 3B` 或 `7B` 核对单设备，原始现场观察文件创建后即只读。当下复验请用已保存的快照，不执行现场采集。最后的[内核采集](experiments/E004-deployment-cost/kernel_probe.py)要求两种后端的主测和分段均已有完整回执。
- 在 7B SDPA 剩少数配对时，默认派发总是优先卡号靠前的设备。从 `sdtime7r5` 起，启动命令用 `python -c` 按此前的瞬时告警情况和前序负荷调整空闲卡的优先顺序。实际顺序记录在 `command`，保持原有实时占用筛选、设备锁、测量脚本、完整配对与首个合格结果的选择规则。未根据时延选样。
- 这次 GPU 调度对应固定时间预算和原始工作树。读取历史命令用于追溯。复验旧分数直接使用以上 CPU 方法，原 GPU 标签、旧截止时刻及占用记录不会被复用。


## 报告校验

[排版脚本](shared/print_report.py)从本项目 REPORT.md 和已登记的聚合图生成中文版 PDF。默认离线重排，检查本地链接、页数、字符、页边界和逐页渲染像素。Markdown 保留相对链接，PDF 仅保留论文外链，不内嵌工业原图。排版依赖分别在 `$R/viewer.env`、`$R/print.env`，运行环境与评分器隔离。

```bash
PYTHONPATH="$R/print-extra" HOME="$R/browser-home" XDG_CACHE_HOME="$R/browser-home/cache" \
  PLAYWRIGHT_BROWSERS_PATH="$R/browsers" CUDA_VISIBLE_DEVICES='' \
  "$R/viewer/bin/python" "$T/shared/print_report.py"
PYTHONPATH="$T:$E3:$E4" CUDA_VISIBLE_DEVICES='' "$AP" "$T/tests/check_cost_diagnostics.py" -v
PYTHONPATH="$T:$E3:$E4" CUDA_VISIBLE_DEVICES='' "$AP" "$T/tests/check_backend.py" -v
PYTHONPATH="$T:$E3:$E4:$R/extra:$SRC" CUDA_VISIBLE_DEVICES='' "$PY" "$T/tests/check_drift.py"
```

## 完整精度复用报警阈值

逐图判分始终用原始浮点数。展示表 `thresholds.csv` 和 `cutoffs.csv` 为便于阅读保留 12 位有效数字。重新执行严格大于判断时请使用[全精度表](experiments/E004-deployment-cost/results/sdpa/calibration/thresholds_exact.csv)。按规模、后端、库、类别、臂联合取键，读取 `hex` 或将 `decimal` 以双精度解析。若使用电子表格，注意其自动舍入。该表覆盖主测和后端复测，交叉排查另见专表。

```bash
PYTHONPATH="$T:$E3:$E4" CUDA_VISIBLE_DEVICES='' "$AP" - <<'PY'
import os
from pathlib import Path
from threshold_precision import full_cutoffs
cuts = full_cutoffs(Path(os.environ["E4"])/"results/sdpa/calibration/thresholds_exact.csv")
assert len(cuts) == 1628
print(cuts["7B", "sdpa", "KSDD2", "surface", "D"])
PY
```

[独立重建](experiments/E004-deployment-cost/threshold_precision.py)用 674,136 条正常校准预测重建全部阈值，与 287,694 条缺陷评分及报警逐条核对。若仅把阈值换成展示表精度，保持原始分数不变，有 [396 个决定会改变](experiments/E004-deployment-cost/results/sdpa/calibration/rounding.csv)。这是反事实检查，原表分数不受影响。

## 独立工作树保留

[快照检查](shared/snapshot.py)对照此次版本的项目字节与已有文件差异。`$R/handover/new-files.patch` 收录新轻量文件，`tracked.diff` 记录原有文件差异，包含与此次实验无关的初始行尾问题。两者均为只读留存用途，执行复验无需应用补丁。本机原件和补丁位于同一文件系统，未建立异机副本。

[报警区间表](experiments/E004-deployment-cost/results/sdpa/calibration/calibration_intervals.csv)使用检测模型逐图的未舍入分数。运行 `"$TP" -m shared.recheck --local caluncert` 即可复核。每行的 `delta` 是宏平均比例之差。三个阶段的方向分别为 `reuse` 沿用旧阈值的 SDPA 减 eager、`reestimate` 重校准 SDPA 减 eager，以及 `update` 重校准 SDPA 减沿用旧阈值的 SDPA。`fixed` 只重抽测试组，`joint` 独立重抽正常校准组和测试组。后者是看到评分后追加的敏感性检查。

## 并发、利用率和微小缺陷

[单进程对照](experiments/E004-deployment-cost/CONCURRENCY.md)用独立的配置锁 `$R/inputs/host-control.json`，保留两个主测期间覆盖相同时间段的项目 GPU 进程回执路径与校验值。按固定 UUID 对齐请求。原始并发的计数包括其他同机实验分片和进程加载期，早期中断的两个重试进程以首次空闲为结束上界。连续利用率只使用本卡采样时间落入测量请求的记录，其他卡按不超过 0.5 秒的最近读数对齐。其他卡利用率为零只说明采样窗内未观测到执行。

[微小缺陷诊断](experiments/E004-deployment-cost/target_coverage.py)重新检查两种宿主、16 种选择、每种 1,200 次异常图的原始索引，共 19,200 次。按漏掉的掩码面积反向计算覆盖，并核对 2,162 张 VisA 测试图各 31 个判决。成对比较将同分计为半次，大组按实际对数贡献权重。运行 `"$TP" -m shared.recheck --local microvis` 可复核。原图和逐图记录保留在本机。
