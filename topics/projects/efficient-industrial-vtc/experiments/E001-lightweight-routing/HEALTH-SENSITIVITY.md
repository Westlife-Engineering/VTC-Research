# E001 墙钟计时的健康拒收敏感性

[主计时协议](REALTIME.md) · [补测与父链](TIMEWAVE.md) · [汇总口径](TIME-EXPORT.md) · [分析入口](health_sensitivity.py)

## 主墙钟结果

2026-12-21 · gpu41 · `local-measurement` · [配对与时间](results/real-time/wall-health/comparisons.csv) · [物理卡与告警](results/real-time/wall-health/card-health.csv) · [输入输出摘要](results/real-time/wall-health/summary.json)

![23 个末位自然生成配置从首次完整到正式接受的中位时延比值变化。](results/real-time/wall-health/natural-p50.png)

**要求设备记录合格后，末位自然生成的 23 个配置均未跨过 0.90 的中位耗时比值线。** 包括 16 个主目标、5 个缩图和 2 个前缀诊断。末位最大绝对变化出现在 ×0.9 缩图，差 1.2785 个百分点。全投影的最大变化是均匀 72 行，差 0.2306 点以内。全部 414 个按方向、长度和投影划分的比较也没有跨过这条点值线。此结论限 0.90 点值。首次完整和正式接受的样本时序不同，个别区间判断会变，例如等尺寸缩图的末位自然加速比区间下界从未高于 1 变为高于 1，两次均未达到 10% 的降时目标。

共 184 单元、368 个分片方向。292 个方向首次通过，76 个方向有补测。472 次完整尝试中 104 次因健康标准未获接受，另 368 次各贡献固定 1、8 和自然生成三档。拒收中，32 次涉及自然正式请求告警、3 次涉及自然预热或计数器、69 次只由同批其他长度触发。按物理卡 0、1、3、7 分别拒收 22、22、41、19 次。[1 Hz 监控敏感性](MONITOR-SENSITIVITY.md#完整墙钟复核)另查未被边界采样捕捉的读数。

独立回读 944 个进程收据和含预热的 128,790 条计时记录，按品类在实物内保持配对重抽，复算 414 项全题和 1,242 项分题型的 E2E、TTFT 点值和区间。正式接受 21.1042 GPU·h，健康拒收另计 5.9603 GPU·h，共 27.0644 GPU·h。这里按每个启动器起止时间求和，不含分段进程、快检或其他实验。末位投影的 128 对冻结定容输入在最终墙钟中逐一匹配。CSV 导出改用 LF 便于跨机器验证，已比对两版逐字段内容及图像字节。E001 的 163 项 CPU 测试通过。

## 调用

在 gpu41 的 E001 独立工作树执行 CPU 回读，使用已关闭的单一主墙钟末端清单。包含普通 repair 或 `--carry-unstarted` 的清单只传末端目录。摘要用已核定的 `wall-time/summary.json` 或 `time-main/summary.json`，SHA-256 来自评分收据。主清单须有 672² 全部 23 臂、双投影、四片双向的完整接受记录。默认分析末位投影，并回读每批的固定 1 ID、固定 8 ID 和自然生成。加 `--projections last all` 可同时检查全序列投影。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
main_leaf="$IVT_RUNS/E001/time/main672-r2"
wall_summary="$IVT_RUNS/E001/scoring/wall-time/summary.json"
wall_sha=2dd693d059144fe810ef50768a429ea9ec92999013875a69749f91c68aa50060
health_dir="$(mktemp -d "$IVT_RUNS/tmp/health-sensitivity.XXXXXXXX")"
taskset -c 114-116 "$PY" -B health_sensitivity.py \
  "$main_leaf" "$wall_summary" "$wall_sha" --output "$health_dir/summary.json" --projections last all
health_sha=d7942e27a8090755fcbc44253018e4076d57a05798e853a4b644b594f97391e0
```

在输出中取 `aggregates[]` 的 `fixed=0`、`projection=last` 和 `both`。每个候选提供 Full 与候选的 E2E、TTFT 毫秒 P50/P95、候选除以 Full 的比值、生成 ID 数及请求数。固定长度和正反向也可分别查看。`point_comparison.both.crossed_10pct_point` 比较两版 E2E P50 比值处在 0.90 的哪一侧，0.90 计入同一侧。`null` 表示缺少可配对的对照。每个分片方向的尝试号、统计和证据在 `units[]`，包括 launcher、退出摘要、原始所属波次、状态摘要及原拒收原因。

## 计算边界

对同一候选、投影、分片和方向，按原台账顺序取第一对有完整收据、固定问题与顺序、同卡同 CPU 绑定且配对有效的尝试作为诊断。允许纳入台账仅因原健康规则拒收的整对。实际接受版采用台账首个健康合格的整对，回读 Full 与候选路径、物理卡、两侧退出摘要、请求与实物数、各题型与方向的点统计、生成长度及适用的 10% 点标志，逐项与固定摘要核对。只复算点统计，无额外 bootstrap。缺方向、非健康故障及读回失败在台账字段中保留。同一候选两版的输入、运行设置或物理卡不一致时不计算跨线比较。

逐批的 `observed_unhealthy_lengths` 可以同时包含多个长度。按角色和生成长度记录预热、正式请求的拒收位与计数器增量。一个请求可以含多个瞬时位，按位汇总不等于不同请求数。`natural_health` 区分正式自然请求触发、自然预热或该长度计数器触发、自然长度健康但同批其他长度触发。共同启动检查及逐秒监控保留在原件，无需进入该分母。拒收尝试只进入诊断栏，正式时延点、尾部区间及质量结论仍使用协议接受版。重试次序、温度与时钟状态均未随机化，点差不能解释为健康筛选的因果效应。自然生成的输出长度也可能改变。

## gpu41 快检验证

2026-12-21 CPU 回读已关闭的 `quick672-r3`、`quick672-shift` 和 `quick1024`，使用 `--quick --projections last all`。源为 `$IVT_RUNS/E001/scoring/quick-time/summary.json`，SHA-256 `176bee11f662498c04f3da048050cc6fab382a3dfbc1abc0e4370a79bfef63dd`。接受版点统计、计数和原始收据均已复现。以下是 `local-measurement` 回读结果。

| 清单 | 接受方向 | 健康拒收整对 | 自然正式请求自身告警 | 自然预热或自然计数器触发 | 自然健康、同批其他长度触发 | 自然双向可比候选与跨线 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `quick672-r3` | 14 | 40 | 2 | 2 | 36 | 7 个可比候选×投影，0 个跨线 |
| `quick672-shift` | 2 | 3 | 0 | 0 | 3 | 1 个可比候选×投影，0 个跨线 |
| `quick1024` | 16 | 0 | 0 | 0 | 0 | 8 个可比候选×投影，0 个跨线 |

原卡 `quick672-r3` 的末位 Prefix-8 两向均未接受，诊断比值保留。换卡的 `quick672-shift` 在自己的批次内比较。以上验证仅覆盖快检，主墙钟结论由主批结束后的回读确定。六项[合成回归](tests/test_health_sensitivity.py)覆盖健康拒收与非健康失败区分、10% 跨线、自然计数偏移、完整批次拒收、接受版摘要比对及父链尝试归属。

## 导出报告表和图

用 `--projections last all` 回读完整主墙钟末端清单，再将所得诊断 JSON 的 SHA-256 与原 timescore 摘要的 SHA-256 一并传给[报告导出器](health_tables.py)。环境和摘要变量沿用上面的调用。以下命令把图表写到新目录。

```bash
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
export MPLCONFIGDIR="$health_dir/mpl"
health_sha="$(sha256sum "$health_dir/summary.json" | cut -d ' ' -f 1)"
taskset -c 111-113 "$PY" -B health_tables.py "$health_dir/summary.json" "$health_sha" \
  --timescore-summary "$wall_summary" "$wall_sha" \
  --output "$health_dir/publication" --fonts "$IVT_RUNS/provenance/plot-fonts"
```

| 文件 | 内容 |
| --- | --- |
| `comparisons.csv` | 全部候选、两种投影、三种生成长度的双向及分向汇总。分列记录首次完整和正式接受的 E2E P50/P95 毫秒与候选／Full 比值，以及 TTFT 比值。每行有期望、接受及同卡可比的分片方向数和每臂请求数。 |
| `card-health.csv` | 按物理卡编号和投影汇总尝试数、正式接受方向、健康拒收及其他失败。自然正式请求、自然预热或计数器、仅同批其他长度触发这三种拒收原因互斥。固定 1、固定 8、自然的受影响整对计数可以重叠。投影 `both` 为该卡两列合计。 |
| `natural-p50.png` | 末位自然生成的双向汇总。连接线表示两版在各分片方向均可同卡比较。正式值减首次值以百分点表示。 |
| `summary.json` | 两份输入、末端清单、分析器、导出器、字体和每个发布文件的 SHA-256；末位自然双向比较的跨 0.90 点数、跨线方向及接受与可比分母。 |

正式导出核对主墙钟的 184 个单元、其 368 个接受方向和各方向的 1／8／自然三档。跨线计数涵盖图中的 23 个候选及控制臂，以候选的完整双向汇总为单位。同卡可比总数是跨线分母。快检用 `--quick` 按各末端清单单独导出，保留缺项和换卡边界。发布表和图可独立留存，逐尝试诊断 JSON 保留在执行端。
