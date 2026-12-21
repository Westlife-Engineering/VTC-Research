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

## 2026-12-21 校准和汇总复核

**校准原件，`verified`。** 独立按 [Real-IAD 规则](REALTIME.md)回读 gpu41 的 `$IVT_RUNS/E001/time/cal672v2`，从冻结题单重建 8 张正常图、10 张预热图和反序。核验 42 个单元、84 对相邻同卡进程、168 个合格臂，共 1,680 条预热及 1,344 条正式请求，固定生成 8 ID。仅 `0020` 反向有一次在启动前因未空闲被拒。正式预热和请求的前后快照、累计热与制动计数均满足准入条件。预热之前的共同启动检查另有 1,344 条请求，其中 8 个进程的 16 条记录命中瞬时位 32，秒级监视另有 12 条含此位。两种采样不可相加，秒级记录也不能逐一归因到请求。按原协议保留诊断。

[校准曲线](results/real-time/cal/calibration-curve.csv)与[冻结选择](results/real-time/cal/calibration.csv)的 160 个尺度点和 32 个选择逐项一致。两种投影的选择分布相同，其中两个候选选择不同。VisionSelector 72 行在末位选 ×0.8、全投影选 ×0.9。仅 merger 的 72 行刚好相反。Norm 192 行末位中位数 695.540 ms，距 ×0.8 与 ×0.9 的绝对时间差分别为 33.105 和 33.162 ms，优势仅 0.058 ms，照原锁取 ×0.8。此处未考虑实际复测是否落在 ±5%。

**统计边界，`verified`。** 独立用 48 件、24 类、142 题、正反向 284 请求的合成数据，显式重复整件记录，复核 2,000 次分层重抽、P50 加速比和 P95 比值与毫秒差区间，另核定容中的频数分位数。复核发现原代码以绝对偏离量判断等时，浮点减法可误拒 76/80 和 84/80。现直接在未舍入的缩图与候选时间比上判定闭区间 [0.95, 1.05]。分开核对实际毫秒、方向、配卡及日程。零宽区间原可判通过，现与[定容](LATENCY-POWER.md)一样将区间判据留空，P95 状态记为 `undetermined`，保留点估计。未事后增加尾部实物数门槛。

汇总修改仅涉及 CPU。二次读取 `cal672v2` 仍得到同样的 84 对、零问题，冻结 JSON 与原件逐字节一致，SHA-256 为 `b905837a8bb22d228b08b2df3c5f70846823f804b49c8f308382a32d5bb4bf75`。以原目录重导出，全部校准 CSV 逐字节相同。[摘要](results/real-time/cal/summary.json)只更新导出器指纹。汇总代码修订后 E001 全部 128 项 CPU 测试通过。

## 672² 主集的输入和独立复核

2026-12-21，gpu41，`local-measurement`。[主表](results/real-time/main/summary.json) · [时延条件](results/real-time/main/latency-checks.csv) · [同题转移](TIMED-TABLES.md#主集同题核验) · [分段成本](SEGMENT-COSTS.md#主集复算) · [台账](REAL-REGISTRY.md#672²-主集登记)

在 E001 目录用以下输入回读。命名空间与登记完全相同。原输出使用 `$IVT_RUNS/E001/scoring/{time-main,complete-export}`，重放使用独立路径。完整单元包含每片正反向同卡的 Full 和候选。两种套件、两种投影、23 种配置、三档生成长度共 276 组。23 种含 16 个选格配置、5 档缩图、2 个仅测时的预置前缀。打开了 1,472 个不同进程的 4,416 份长度回执，得到 2,208 对，无缺失或对齐异常。[定容](LATENCY-POWER.md)时使用的 128 对也在终版逐对复核无变化。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
export CUDA_VISIBLE_DEVICES=''
p="$IVT_RUNS/E001/scoring"
out=$(mktemp -d "$IVT_RUNS/tmp/e001-main.XXXXXXXX")
waves=()
for wave in main672-r2 seg672-r2 seg672-s0 seg672-s3a-r2 seg672-s3b-r2 seg672-s3c-r2; do
    waves+=("$IVT_RUNS/E001/time/$wave")
done
taskset -c 75-77 "$PY" -B -m real_eval.time_inputs main "${waves[@]}" > "$out/jobs.txt"
mapfile -t jobs <"$out/jobs.txt"
test "${#jobs[@]}" -eq 1472
taskset -c 75-77 "$PY" -B -m real_eval.timescore "${jobs[@]}" --scope main \
    --frozen-calibration "$p/timecal/resize-calibration.json" --output "$out/time-main"
taskset -c 118-119 "$PY" -B -m real_eval.time_export \
    "$p/timecal" "$out/time-main" "$p/quick-time" --output "$out/export"
```

在 gpu41 把主集与校准、快检共同导出，校准与快检 CSV 及摘要与上次发布逐字节一致。主集源 `time-main/summary.json` SHA-256 为 `f88fcf7775b6848b82300e4b1572d0f92d34fbc3432d81fd83ae03e2f8c0397d`，导出摘要为 `0257ab46b25022042df8dd0eab26f54ff4f43de35714b0fbc6b5d547be4d6361`。验证覆盖和全部 17 个 CSV 的摘要与行数。逐个进程比对 17 份计时、选格和模型核心文件及环境、补丁、资产清单摘要均一致。主集采用 RTX 3090、PyTorch 2.4.1+cu121、驱动 620.70.06。详见[每个进程和父链](REAL-REGISTRY.md)。

**读出差异已复核。** 从 736 个端到端进程的正式请求重建 [1,104 行聚合](results/real-time/main/projection-consistency.csv)和 39,192 个双列比较。每档输出长度的 13,064 对里，首位完整向量的哈希均不同，首 ID、选项最大值位置、生成序列和答案各有 13,062 对相同。独立抽查 10 对 BF16 原件，含翻转及最大差样本。自然生成时 152,064 维词表最大绝对差为 0.125。一次定位翻转来自 ×0.67 的手机电池，末位与全序列投影之间的选项间距从 0.125 到并列，正反方向均重现。按三种长度计数会重复这一个问题。读出之间未发现长度变化。保留[两列的真实时间差](results/real-time/main/projection-latency.csv)，每列以自己的配对 Full 计算降时。
