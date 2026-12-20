# E001 Real-IAD 计时汇总导出

[计时与配对协议](REALTIME.md) · [执行清单与验收](TIMEWAVE.md) · [效率验收条件](PLAN.md#效率验收)

运行 `real_eval.timescore` 时传入清单中完整验收单元的精确作业路径。每个单元须有正反两向，每向的 Full 与候选均通过。先算 `cal` 并保存 `resize-calibration.json`，再把该文件传给 `main` 的 `--frozen-calibration`。`quick` 的 672² 与 1024² 结果可以来自不同的 `timescore` 目录。时间、样本和分段套件沿用各自的冻结协议。

在 E001 目录运行以下 CPU 命令。三个变量分别指向本次生成的 `timescore` 目录。可以省略尚未生成的输入目录，缺测范围仍有覆盖表和缺项表。需要单独导出某个范围时加 `--scope`，可重复指定。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
export CUDA_VISIBLE_DEVICES=''
taskset -c 123-124 "$PY" -B -m real_eval.time_export \
  "$cal_summary" "$main_summary" "$quick_summary" --output "$publication_dir"
```

目标目录须为新路径。默认写入 `main/`、`cal/`、`quick/`。同一范围可以传入多个分辨率或不同配置的汇总。重叠配置须先由 `timescore` 按获选尝试重新聚合。空表由该目录 `summary.json` 的表清单体现。CSV 达到 950,000 字节前按完整行拆分，续文件重复列名。源目录保持只读。

| 文件 | 字段口径 |
| --- | --- |
| `summary.json`、`pairs.csv` | 冻结设计、输入汇总和每个导出文件的 SHA-256。`pair_record_sha256` 对输入 `pair_groups[].pairs[]` 的对应对象使用键排序、无空白 JSON 序列化后求摘要。它绑定源汇总中的配对记录。原始时序及健康证据由 `timescore` 验证并留在执行端。 |
| `coverage.csv`、`defects.csv` | 按范围、输入边长、候选、读出、套件、生成长度登记期望与已接受的分片方向。`missing-accepted-pair` 代表该分片方向没有有效 Full／候选配对。原汇总的通用配对错误允许 Full 或候选任一角色缺失或重复，导出列为 `missing-or-duplicate-role`。源错误的原文及所涉内部标识由 `issue_record_sha256` 绑定。 |
| `timing-both.csv`、`timing-forward.csv`、`timing-reverse.csv` | 每个题型及总体的 E2E、TTFT P50/P95、候选减 Full 的毫秒差、比值和源配对区间。`both` 要求两向和期望分片齐全且计时计划一致。显存为字节，`fixed=0` 为自然回答，`fixed=1/8` 为固定 ID。覆盖表的 `timing_schedules` 每行取 `[生成长度, 请求间隔毫秒, 公共启动次数]`。 |
| `latency-checks.csv` | `main` 自然生成、末位投影在线候选的暂定时延条件。保留 P50 点估计和区间的独立判断，以及 P95 拟议容差。P95 涉及的实物数另列，正式质量验收仍待人工题和联合题。 |
| `segments.csv`、`headroom.csv` | 同步分段的各臂耗时从 `segments` 套件取数，按同套件 Full 对照。分段百分位独立计算。前缀诊断以 `1 − P50(prefix)/P50(Full)` 表示相对余量，以 `0.90 × P50(Full) − P50(prefix)` 表示 10% 降时目标下的估算路由余量。收紧耗时取对应分段套件。 |
| `calibration.csv`、`calibration-curve.csv`、`equal-time.csv` | 校准固定 8 ID，完整五点曲线按同卡、同计划取最近点。`frozen` 要求旁带锁文件通过 SHA-256 核对。`equal-time` 要求主集同片物理卡、同计划且 P50 相差在目标 ±5%，并有匹配的校准锁回执。固定 8 与自然生成分行记录绝对毫秒差、相对差及缺测。 |
| `projection-latency.csv`、`projection-consistency.csv` | 各列降时以自己的配对 Full 为分母。两列均完整且每片同卡、同计划才填两列降时差。输出一致性保留已完成逐题核查后的合计，包括首位向量哈希、选项最大偏差、首 ID、完整 ID 和回答一致计数，以及自然生成的词表最大偏差。 |

期望覆盖取自 [REALTIME](REALTIME.md)。`main` 的 672² wall 表包含八种候选的两档与已冻结的缩图复测，`cal` 另要求五档缩图全曲线。`quick` 检查两种分辨率的两个前缀档和两个 VisionSelector 档。一个范围没有有效分段时显式标缺。源汇总未提供正式质量结论。校准每类一个实物，类别内实物重抽会退化。快速检查样本和尾部覆盖按各表样本数解读。逐题回答、逐请求标识、首位词表值、绝对路径和设备标识均留在执行端。

## 汇总逻辑核对

- 完整的聚合行由配对方向、分片与计时计划共同决定。源汇总的 `both` 可能包含单向或缺片观察，公开导出保留这些方向行并标明缺口。
- 源汇总在缺一列投影时省略双列结果。导出注明缺列，已有列仍可独立解读。逐题投影明细可能含中途被拒比较的前几题，导出使用 `summary.json` 中验收的投影聚合。源聚合的自然生成词表项变化统计提供最大偏差，变化项总数目前只在执行端逐请求文件中。
- `timescore` 的相邻性检查范围取决于传入的时序作业集合。使用编排器完成单元的配对验收，另查对应尝试收据可定位原始记录。公开回执绑定已选来源，不代替全量尝试台账。
