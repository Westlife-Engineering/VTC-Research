# E001 自然生成的启动器监控敏感性

**gpu41，2026-12-21（北京时间），Tier 3 已授权 CPU 复核。** 本表仅描述 672²、末位投影、无分段插桩的自然生成先导。原验收继续使用请求前后 NVML 快照、各长度的累计计数和同卡配对检查。[计时边界](REALTIME.md) · [时延门槛](PLAN.md#效率验收) · [实现](monitor_sensitivity.py)

## 判定和重算

- 输入是已接受的 `real_eval.timescore` 汇总及其指定 SHA-256。对每个配对臂验证汇总所绑定的 `exit.json` SHA-256，以及其中登记的 `monitor.csv` 字节数和 SHA-256。直接回读这批完成的进程，重新校验原计时、健康检查与冻结开发设计。源汇总的配对、各方向和任务的统计及原三条门槛均精确复算一致。[汇总实现](real_eval/timescore.py)
- 以 `before.utc ≤ monitor.unix ≤ after.utc` 连接已接受的正式自然生成请求。命中条件为 `reasons & (8 | 32 | 64 | 128) != 0`。`monitor.unix` 在 launcher 构造 CSV 行时先于功耗和节流原因查询。请求快照记录 UTC，实际 E2E 使用 `perf_counter`。原记录没有逐请求的跨时钟对照。报告中的命中位置是前后快照窗内的日志时间标签，无法精确定位到真实 E2E。窗内没有采样的请求单独计数，也无法排除采样间隙中的瞬时事件。[启动器](real_eval/job.py) · [快照](ivt/timing.py) · [计时](real_eval/timing.py)
- 每个配置单独取命中实物的并集。任一 Full 或候选请求命中即从两臂、所有题和两个方向移除同一 `(category, group)`。其余请求用原 `paired_stats` 按类整件重抽 2,000 次，复算 E2E P50、P95、差值和区间，以及 `P50 候选/Full ≤ 0.90`、`P50 Full/候选的区间下界 > 1`、`P95 候选/Full 的区间上界 ≤ 1.05`。报告保留原样本和重算样本数、每类留件数、空类别与逐方向/任务的变化。无剩余样本或原函数判定区间不可用时分别标记 `no-retained-objects`、`bootstrap-interval-undetermined`。[统计与门槛](real_eval/timescore.py)

## 冻结先导结果

`local-measurement`，输入为 `E001/scoring/wall-planning/summary.json`，SHA-256 `2a5fa6008af10c28676609933f26c10874d2f598b2445aa8e9907c602bfbb0a4`。16 组 × 4 分片 × 2 方向 × 2 臂共回读 256 个启动器证据，汇总设计 SHA-256 为 `23aef23296a2e2b0ec73b70846a14428c8dfc94c66ac2acdbcd7ab59b6cce256`。

全部进程有 26,688 条监控读数，相邻读数间隔中位 1.001 秒。9,088 个正式自然请求臂中，4,280 个前后快照窗有读数，4,808 个没有读数。

命中共 9 个请求臂和 9 条读数，掩码均为 `72 = 8 | 64`。原始 `reasons` 是 `1100`（5 条）和 `1612`（4 条）。按方向，Full 正向和反向各 3 条，候选正向 1 条、反向 2 条。7 组共移除 9 个配置–实物组合，去重为 8 件。每组原有 24 类、48 件、142 道题与 284 对方向–请求，分析后 16 组仍各有 24 类。

| 配置 | 移除件数 | 保留件数 / 配对请求 | P50 比值 原 → 保留 | P95 比值 原 → 保留 | P95 比值 CI 上界 原 → 保留 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AP192-3 | 1 | 47 / 278 | 0.822917 → 0.822856 | 0.871676 → 0.871803 | 0.873357 → 0.873715 |
| P61-160510-3 | 1 | 47 / 278 | 1.071020 → 1.071088 | 1.116810 → 1.117776 | 1.120401 → 1.121832 |
| P61-160510-8 | 1 | 47 / 278 | 1.012867 → 1.012941 | 1.052668 → 1.052661 | 1.055634 → 1.055612 |
| div-3 | 1 | 47 / 278 | 0.805729 → 0.806107 | 0.859775 → 0.859923 | 0.861691 → 0.861454 |
| div-8 | 1 | 47 / 278 | 0.757429 → 0.757707 | 0.824975 → 0.825105 | 0.826144 → 0.826407 |
| norm-3 | 1 | 47 / 278 | 0.808622 → 0.808546 | 0.860856 → 0.861006 | 0.862251 → 0.862661 |
| uniform-3 | 3 | 45 / 266 | 0.805481 → 0.805534 | 0.852114 → 0.851834 | 0.854592 → 0.854062 |

全题、双方向汇总的三条时延门槛均无变化。原数据和去件后都为 14/16 组满足全部三条门槛，P61-160510 两档仍未满足。分别看正、反方向的全题汇总，各门槛也无变化。全题、双方向的 P50、P95 比值最大绝对变动分别为 0.000379、0.000967（向上取整）。这一分析只涉及时延，对质量门槛、事件的因果效应及未采到的事件没有可用判定。

## 复算与证据

从 gpu41 的独立工作树进入本实验目录后执行。命令以新文件保存诊断输出。最终主表复核时显式传入其新汇总和相应 SHA-256。默认查 16 个主目标。`--include-controls` 可加入输入汇总中已完整的同端点缩图和 prefix 对照，本次未启用。

```bash
export CUDA_VISIBLE_DEVICES=''
source ../E003-real-iad-scorer/env.sh
cd "$E1"
monitor_tmp=$(mktemp -d "$IVT_RUNS/tmp/e001-monitor-sensitivity.XXXXXXXX")
taskset -c 95-96 "$PY" -B monitor_sensitivity.py \
  --summary "$IVT_RUNS/E001/scoring/wall-planning/summary.json" \
  --sha256 2a5fa6008af10c28676609933f26c10874d2f598b2445aa8e9907c602bfbb0a4 \
  --output "$monitor_tmp/analysis.json"
cd "$E1/tests"
taskset -c 95-96 "$PY" -B -m unittest \
  test_monitor_sensitivity test_health_sensitivity test_latency_power test_real_timing test_time_export
```

本次复算输出为 `$IVT_RUNS/E001/scoring/monitor-wall-planning.json`（1,045,739 字节，SHA-256 `e24953934ea25201d65fe52e32b1521d5346fd6d6f6e9c84f525daf05f6ebd52`），已在 gpu41 独立重跑并逐字节核对。内含各进程的 `exit.json` 和 `monitor.csv` 摘要、窗内与窗外的覆盖统计、命中行和按任务、方向分组的去件结果。原监控日志定位见同一 JSON 的 `launchers[].run`，文件位于 `$IVT_RUNS/E001/real-jobs/<run>/monitor.csv`。

32 项单元测试通过。另以独立逐行脚本重新核对完整 CSV、逐请求时间匹配、受影响实物以及 Full 和候选各方向的经验 P50/P95，结果吻合。也逐一核验了 256 个进程的启动器与计时源快照，`real_eval/job.py`、`real_eval/timing.py`、`ivt/timing.py`、`ivt/model.py` 的 SHA-256 分别为 `31c664c742e74baa077408d6bb59fb00d1499f1b954f4fbcb0bf228d3b291c04`、`a25ccca718ca7e710b1c841f7f004f7fa90d5d10547a1434cc427e58d0ab46c4`、`223cd01994a5c810a5cf3b12cd04b2420bd1082107d324a3e6739a706c5052ca`、`ed278adb7737bb2ed18e9a9e3dd04485dff99f16e9c543150fa99dacf23c8449`，均与当前文件相同。[测试](tests/test_monitor_sensitivity.py)
