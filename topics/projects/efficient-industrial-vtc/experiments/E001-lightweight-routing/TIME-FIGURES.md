# E001 · Real-IAD 计时图

Tier 3 CPU 导出。输入为已核定 SHA-256 的 [计时发布](TIME-EXPORT.md)和[同题质量表](TIMED-TABLES.md)。已提交的校准与快检图为 `local-measurement`。输出为中文 PNG 及 `provenance.json`。每张 PNG 小于 650,000 字节。图证摘要记录输入和输出摘要、设计锁、缩图锁、绘图代码和字体。程序逐一核对输入摘要及其全部 CSV 分片的文件名、摘要、字节和行数，再对读图涉及的配对、覆盖、实际视觉行、毫秒、比值和题量做交叉核对。

## 读取已发布的校准与快检

![八件正常实物的计时校准曲线与固定尺度](results/real-time/figures-quick/calibration.png)

![预置视觉前缀的时间余量与 VisionSelector 自然答](results/real-time/figures-quick/quick-diagnostics.png)

校准用 8 件正常实物，快检另取 4 对。路由余量为 `0.90 × P50(Full) − P50(前缀)`，单位 ms。它估算在该实现、该输出长度下仍要降低 10% 的剩余耗时空间。快检的 672²、192 行在固定生成 8 个 ID 时只余 14.0 ms，在 1 个 ID 时余 55.2 ms。不能用其中一档替代自然回答的实测。两图和校验清单在 gpu41 的 `$IVT_RUNS/E001/scoring/time-figures-quick-v1/` 独立复算，与首份导出逐字节一致。[图证摘要](results/real-time/figures-quick/provenance.json)。

从 gpu41 的 E001 独立工作树运行。可省略 `--quick` 与 `--qa-quick`，只出校准图。只传 `--quick` 时，快检图显示固定长度前缀诊断。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
scratch=$(mktemp -d "$IVT_RUNS/tmp/e001-time-figures.XXXXXX")
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
export MPLCONFIGDIR="$scratch/mpl" IVT_FONTS="$IVT_RUNS/provenance/plot-fonts"
cal_file=results/real-time/cal/summary.json
cal_sha=eb660d48aa8cb7a183412a60aad385328565a39b2aba34bd53ac0eda6513bcb9

taskset -c 114-116 "$PY" -B time_figures.py \
  --calibration "$cal_file" "$cal_sha" \
  --quick results/real-time/quick/summary.json 7950e80c2b9e89a4223781518dabae63580b2af4b7812088f0c6c5fc151d1162 \
  --qa-quick results/real-time/qa-quick/summary.json 055ae1fed9f07bdfa687a632795b02bb33227d683ec383dc0e2b34865bba6956 \
  --fonts "$IVT_FONTS" --out "$scratch/quick-and-cal"
```

## 主集导图

2026-12-21，gpu41，`local-measurement`。[自然回答的端到端时延与尾部](results/real-time/figures-main/main-latency.png) · [严格答题与冻结尺度](results/real-time/figures-main/main-quality-resize.png) · [来源和图件摘要](results/real-time/figures-main/provenance.json)。校准图与快检批次逐字节相同。右侧 ±5% 状态来自自然生成。如需逐题改对、改错和区间，使用[原回答重算的等时缩图表](results/real-time/resize-timed/quality.csv)。

先按[同题质量与时延发布表](TIMED-TABLES.md)生成含 `--main-publication` 回执的主集同题表。以下四个主集变量分别指向实测发布和同题表的摘要文件以及事先核定的 SHA-256。等时缩图沿用校准锁。已有主集图时选择一个新的输出目录。

```bash
taskset -c 114-116 "$PY" -B time_figures.py \
  --calibration "$cal_file" "$cal_sha" \
  --main-publication "$main_summary_json" "$main_summary_sha" \
  --timed-tables "$main_timed_tables_json" "$main_timed_tables_sha" \
  --fonts "$IVT_FONTS" --out "$scratch/main-figures"
```

| 图 | 读法 |
| --- | --- |
| `calibration.png` | 672² 校准，固定生成 8 ID，横轴为五个实际对齐边长。折线用各栏自己的缩图中位实测值。表格列出 32 个冻结尺度和缩图减候选的校准毫秒差。 |
| `main-latency.png` | 672²、末位投影、墙钟自然回答。每格使用候选自己的 Full，两向合计 284 请求／臂。图上同列显示 P50 或 P95 的候选／Full 比值和源配对 95% 区间。右列列候选减 Full 的 P95 毫秒差、Full 到候选的尾部实物数。缺完整配对时留空。 |
| `main-quality-resize.png` | 每方向对同一组 142 道自动题的严格生成结果。Full 对照列为百分点净差和源配对区间。冻结缩图对照列只有同题净差。时延列用自然回答 P50 计算 100 ×（缩图／候选 − 1）。只有校准回执及同片配卡、请求计划均核实，且未经公开表舍入的比值在闭区间 [0.95, 1.05] 内，才标等时。 |
| `quick-diagnostics.png` | 末位投影。固定 1、8 ID 的前缀诊断给出相对减时和 `0.90 × P50(Full) − P50(prefix)` 路由余量。下方为有同题快检发布时的 VisionSelector 自然回答对照。 |

时延比值保留各自的配对 Full。严格质量每向只计一遍共同题，正反生成分别显示。缩图对照的聚合表无法推出两臂的共同对错格，图上只给差值。正式质量与效率验收仍待人工关系题、正常结构题和同图联合评测。分段和投影一致性的完整记录见[计时发布](TIME-EXPORT.md)。

## 验证

```bash
taskset -c 114-116 "$PY" -B -m unittest discover -s tests -p test_time_figures.py -v
fixture=$(mktemp -d "$IVT_RUNS/tmp/e001-time-fixture.XXXXXX")
taskset -c 114-116 "$PY" -B tests/test_time_figures.py --render-synthetic "$fixture"
```

合成夹具经两个发布导出器构造主集汇总，覆盖等时边界、超出容差、跨卡、请求计划失配、缺测和零宽区间。测试还覆盖已提交校准与快检、输入摘要和旁表损坏、主集回执不一致，以及点估计与毫秒不符。两张主集样图标记为合成夹具。
