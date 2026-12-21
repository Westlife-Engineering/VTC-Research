# E001 结果目录

[研究结论](../REPORT.md) · [MMAD 详细表](TABLES.md) · [原始协议](../FALLBACK.md) · [评分口径](../SCORING.md) · [复验命令](../RUNBOOK.md)

## Real-IAD 设计自动题

[主集计时与复核](../TIME-EXPORT.md#672²-主集的输入和独立复核) · [自然回答 P50 与 P95](real-time/figures-main/main-latency.png) · [同题质量与等时性](real-time/figures-main/main-quality-resize.png) · [分段图](real-time/stage-costs/stage-savings.png)

- [2,034 个计时进程的登记](../REAL-REGISTRY.md#672²-主集登记)对应[公开计时摘要](real-time/main/summary.json)中的 276 个完整配置。计时 CSV 续片和首片一起读。仅对 [末位自然回答](real-time/main/latency-checks.csv)判定短答时延门槛。
- [同题表](real-time/qa-main/summary.json)按 48 件、142 题、每题两向复测。[相对各自 Full 的改对和改错](real-time/qa-main/quality.csv)与[相对冻结尺度的直接配对](real-time/resize-timed/quality.csv)使用不同参照。后者的 [等时条件](real-time/resize-timed/alignment.csv)取自真实自然回答。全部设计实物的 566 题另参见[独立生成](real-time/resize-design/quality.csv)。
- [分段表](real-time/stage-costs/costs.csv)重建 736 个插桩进程的请求级成本。[双投影读出](real-time/main/projection-consistency.csv)在未插桩计时中比对，两列各自有独立的 [Full 参照](real-time/main/projection-latency.csv)。

[各预算的回答和报警数](figures/answer-counts.png) · [相对 Full 的变化及配对区间](figures/answer-deltas.png) · [画图命令](../QUALITY-EXPORT.md#开发组图表)

[五档缩图的时延与冻结尺度](real-time/figures-quick/calibration.png) · [前缀余量与快检自然答](real-time/figures-quick/quick-diagnostics.png) · [读图和复算](../TIME-FIGURES.md)

[独立审核](../REAL-QUALITY-AUDIT.md) · [输入和运行](../REAL-RUN.md) · [评分](../REALSCORE.md) · [来源和导出摘要](real-quality/provenance.json)

- [路由覆盖与错误分析](../ROUTE-COVERAGE.md)按 17 个配置和 3 组可见实物复算[选格与掩码重合](route-coverage/coverage.csv)，再按缺陷格保齐、部分或未选分列[同题结果](route-coverage/outcomes.csv)。[覆盖图](route-coverage/row-coverage.png)与[回答图](route-coverage/coverage-and-outcomes.png)基于同一份[证据锁](route-coverage/evidence.json)。
- [计时校准](real-time/cal/summary.json)覆盖 42 单元、正反两向，含[缩图五档](real-time/cal/calibration-curve.csv)及[冻结选择](real-time/cal/calibration.csv)。计时使用正常校准池前八类各一张，冻结尺度只依据时间，二元报警阈值另算。[作业与失败重试](../REAL-REGISTRY.md)可从 [Run 索引](runs.jsonl)追到各次回执。
- [同题快检](../TIMED-TABLES.md#快检结果复核)对照 672² 与 1024² 输入下 VisionSelector 的[答题转移](real-time/qa-quick/quality.csv)、[独立生成一致性](real-time/qa-quick/agreement.csv)和[自然时延](real-time/qa-quick/latency.csv)。[全部快检计时](real-time/quick/summary.json)还含固定输出长度和前缀开销。8 件实物仅供诊断。

- [任务分母](real-quality/coverage.csv)和[人工题缺口](real-quality/manual-missing.csv)分开。设计组 24 类正常和可见各 96，单件一个视角。[严格准确率](real-quality/quality.csv)按题型、切片和投影分列。语义和品类见同目录相应表。分片文件依编号合并时只保留一个表头。
- [二元计数](real-quality/binary.csv)、[连续分排序](real-quality/binary-rank.csv)、[报警转移](real-quality/paired-alerts.csv)按规则分列。严格解析要求无句点，允许一个句点时另报。共同阈值在独立的 240 个正常实物上冻结。零阈值与共同阈值都只看首位分数差。
- [配对第一片](real-quality/paired.001.csv)与[第二片](real-quality/paired.002.csv)同时保留两种答题变化。[换图与重排](real-quality/controls.csv)仅测 Full。[投影核对](real-quality/projections.csv)与[视觉预算](real-quality/visual-budget.csv)逐臂列出，1024² 的来源用 1036² 实际网格。
- GPU 原件在 `~/vtc-runs/efficient-industrial-vtc/E001/real-jobs/<run_id>/`，自动题 CPU 评分在 `E001/scoring/design-v1/`，发布版在 `E001/scoring/release-design-v1/export/`。含逐题记录的文件留在 gpu41。题单与校准分别在 `E002/real-design/` 与 `E002/calibration.json`。

## MMAD 和历史单图

以下均为 gpu41 的本地测量。GitHub 保留汇总，逐题记录仅留在执行端。表格按下列顺序读。

| 想核对的问题 | 从哪里读 | 关键列与分母 |
|---|---|---|
| 全量成绩 | [七任务](qa/quality.csv)、[来源](qa/sources.csv)、[类别](qa/categories.csv) | 每行按 `projection,arm` 定义系统。七任务缩写依次为 `ad` 异常判别、`dc` 缺陷分类、`dl` 定位、`dd` 描述、`da` 分析、`oc` 物体分类、`oa` 物体分析。`mean` 四源七项等权。`q_acc` 按题汇总。 |
| 代价来自哪些问题 | [配对差](qa/contrasts.csv)、[同图](qa/joint.csv)、[报警变化](qa/alarm-shifts.csv) | `ref_projection,ref` 是参照。同方法 `-8` 相对 `-3` 行直接比较 72 与 192。同档的空间对照和 Full 另列。按题或按图核对 `n`、`wrong_to_right`、`right_to_wrong`。七项均分差按来源和任务加权，不能直接由净答对题数推回。交集为空时留空。报警仅计明确选择 Yes。 |
| 数值变化是否传到答案 | [投影](qa/readout.csv)、[间隔](qa/margins.csv)、[同题复验](subset/agreement.csv) | 词表分数、选项、首 ID、完整 ID 和判对变化分开。`check=reverse` 比较同配置两轮，`independent` 对账独立全量评测，`vs` 对照 VisionSelector 冻结原实现。 |
| 同样多的行是否落在同一处 | [网格](qa/footprint.csv)、[重合](qa/selection-overlap.csv)、[并列](subset/cutoffs.csv) | 按查询图计。K 是视觉塔和 merger 之后、第一层语言模型之前的查询视觉行数。`split_cutoff` 表示 Top-K 边界同分格中部分入选。 |
| 微小缺陷覆盖与回答 | [覆盖](qa/region-coverage.csv)、[答案](qa/region-answers.csv)、[相交与否](qa/region-conditioned.csv) | 仅 MVTec AD、VisA 可精确连接掩码的异常图。`area_pct` 为先逐图计算再平均的覆盖面积比例。`n` 为该层适用原题数。掩码未进入推理。 |
| 相同问题上的时间和质量 | [双图配对成绩](subset/paired-quality.csv)、[时间](timing/timing.csv)、[题型](timing/timing-by-task.csv) | `dataset=public,fixed=0`。按 `projection,arm` 连接。时间取正反轮共 1,472 个请求每侧，成绩取每侧正向轮 736 题。每对有自己的同卡 Full。[跨方法表](subset/contrasts.csv)仅用与 Uniform-3 相邻的 Full。 |
| 哪一步耗时 | [分段](timing/segments.csv)、[正反轮](timing/directions.csv)、[投影列差](timing/projections.csv) | 分段有同步插桩，报告单轮均值。不同投影各有自己的匹配基准。`saving_delta_pp` 为末位投影的相对节时减去全投影的相对节时。 |
| 未用软分数有多少开销 | [相邻实现](bisection/overhead.csv)、[逐块逐轮](bisection/blocks.csv)、[健康](bisection/health.csv) | 仅在这一组，`ratio` 为去二分版除原版，`delta_ms` 为原版 P50 减去二分版 P50。`paired_median_ms` 是逐请求差的中位数。该组没有 Full。 |
| 预填充实现是否影响结果 | [隐式时间](attention/timing.csv)、[题型](attention/timing-by-task.csv)、[差异](attention/differences.csv)、[答题变化](attention/switches.csv) | 仅末位投影。`explicit` 与 `implicit` 各自用同路径 Full。`full_mask_change`、`candidate_mask_change` 从显式到隐式。 |
| 单图等时与报警 | [尺度校准](cal/scales.json)、[实际等时](timing/matched-resize.csv)、[二元读出](alarms/binary.csv)、[转移](alarms/binary-pairs.csv)、[容许句点时的配对](alarm_check/pairs.csv)、[重复](alarms/binary-agreement.csv) | E006 的 100 张计时图。`within_5pct=1` 只说明选定缩图档实测时间在目标的 ±5% 以内且同卡。二元表 `generated` 为严格自然回答，`period` 另容许一个尾随句点，`common` 为 Full 的产品阈值，`zero` 为零阈值。二元配对表的差值和区间使用 0–1 比例。 |

## 读表约定

- `last` 只对提示末位做首次归一化和词表投影，`all` 对提示全序列投影后取末位。后续解码相同。后缀 `-3` 和 `-8` 表示保留查询视觉行的 1/3 和 1/8。普通 672² 输入分别保留 192、72 行。MMAD 另有固定 576 行正常参考。缩图后缀是相对等面积边长的比例，实际网格依原图而变。
- `vs` 为公开打分头的四个参数张量移植，`vs_fast` 删除未消费的二分，`vs_mean` 再改为先求平均键。`prefix` 与 `preindex` 仅诊断固定前缀的时间余量。AP192 是历史动作名，实际 K 以记录为准。有库方法仅做单图回看。
- 时间表按 `dataset,projection,arm,fixed` 查找。`fixed=0` 是自然回答，1 和 8 是固定输出 ID 数。时间为 ms，显存为字节。`f_` 和 `c_` 分别是该对的 Full 和候选。`ratio`、`tail_ratio` 为相应分位数的候选 / Full，`speedup` 方向相反。`point_10`、`speed_evidence`、`ci_10`、`tail_bound` 都只判断时间。硬件和样本限制见[报告](../REPORT.md)。
- `legacy` 是单图计时组，`high` 是 8 张 KSDD2 开发图缩放至 1024² 后对齐到 1036²，`cal` 是 24 张开发图。`cal-implicit-match` 是替代卡上的专用配对。不得跨这些组混报时延和答题成绩。

## 从表回到证据

1. [Run 登记](runs/)和[合并索引](runs.jsonl)记录命令、配置摘要、源码、设备、父 Run、环境及服务器路径。[状态](acceptance.json)包括中断、失败、健康拒收和缺测。资源账以逐作业为单位，不将并行墙钟直接求和当作项目历时。
2. [问答分片](qa/shards.csv)的 `run` 或各组健康表的 `job` 在[尝试表](evidence/attempts.csv)中唯一对应一个进程。通过 `wave` 找到[队列](evidence/waves.csv)及同名 Run，另见[逐长度父链](evidence/retries.csv)。GPU 原件在 `~/vtc-runs/efficient-industrial-vtc/jobs/<job>/`，CPU 汇总在同根 `analysis/<run_id>/`。健康表中的 `start` 为简写，精确时间见尝试表。
3. [校准健康](cal/health.csv)、[主测健康](timing/health.csv)和[隐式健康](attention/health.csv)按标签和生成长度记录是否合格及最终采纳。先完整配对，再取首个合格块。[主测筛选敏感性](timing/health-sensitivity.csv)和[隐式筛选敏感性](attention/health-sensitivity.csv)比较首次完整与首次合格。只凭退出码 0 无法判断计时是否获采。
