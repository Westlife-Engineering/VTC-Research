# E001 同题质量与时延发布表

Tier 3 CPU 导出。输入为 [同题计时与质量汇总](TIMED-QUALITY.md) 的已完成 JSON，每份都须提供已核定的 SHA-256。[冻结等时缩图](results/real-time/cal/summary.json)的公开摘要绑定选择表。程序校验文件后解析同一份字节。表格只有聚合计数、比率、配置和证据摘要，不含题干、答案、逐题生成、实物或运行标识、GPU 标识和执行端路径。

## 快检复算

从 gpu41 独立工作树的 E001 目录启动。目录名每次独有。重复运行可用 `diff -rq` 比对两个新目录。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
scratch=$(mktemp -d "$IVT_RUNS/tmp/e001-timed-tables.XXXXXX")
taskset -c 122-124 "$PY" -B -m unittest discover -s tests -p test_timed_tables.py -v
taskset -c 122-124 "$PY" -B timed_tables.py \
  --timed "$IVT_RUNS/E001/scoring/tq-q672/timed-quality.json" 82054fac0d1b0d23d5847a506323f15eb0ad1077a55672487ee8f3bfa7416c38 \
  --timed "$IVT_RUNS/E001/scoring/tq-q1024/timed-quality.json" 0942369250f0c69d71056c856a9019fb738eee0ff19e003ef2fa59e20b2dec21 \
  --calibration results/real-time/cal/summary.json eb660d48aa8cb7a183412a60aad385328565a39b2aba34bd53ac0eda6513bcb9 \
  --output "$scratch/export"
```

主集使用同样的 `--timed "$main_timed_quality" "$main_timed_quality_sha256"`。本次加入 `--main-publication "$main_time_publication/summary.json" "$main_time_sha256"` 核对[等时复测](TIME-EXPORT.md)的自然生成行，须匹配冻结缩图、两个计时来源和实测中位数。缺此参数时同卡状态未核，仅保留点值。实测的[主集同题表](results/real-time/qa-main/summary.json)和下文逐题复算使用同一份 142 题清单。

## 表格与分母

| 表 | 读法 |
| --- | --- |
| `summary.json` | 每份输入摘要、分析程序、冻结题单、阈值、独立评分、校准和计时来源的 SHA-256，以及各导出分片的行数、大小和摘要。计时与独立质量回执只列数量。每个文件严格小于 900,000 字节。 |
| `coverage.csv` | 每个臂、投影和分辨率的预期覆盖、已收方向、缺片、计时计划、独立质量的全组覆盖及共同题分母。`paired-coverage-complete` 表示同题覆盖齐全。前缀为计时诊断，无质量；该汇总提供前缀覆盖，前缀数值见已发布的[计时表](results/real-time/quick/timing-both.csv)与[余量表](results/real-time/quick/headroom.csv)。 |
| `quality.csv` | `sample=forward/reverse` 各取一次自然计时生成。`independent` 取两臂与已有计时方向几何匹配的独立生成交集，每题一次。按总体、正常、可见异常以及二元、类型、定位列出 Full 与候选方向性转移、净差、置信区间和正确保留率。二元同时列严格生成和冻结共同阈值，两者分别解释。准确率采用 0–1，`_pp` 为百分点。无效计错，二元无效分别登记正负例。 |
| `agreement.csv` | 同一臂的正向对反向、各方向计时生成对独立生成，以及同尺度缩图对配对 Full。列共同题量、单边覆盖差、几何、选集、库摘要、原答、生成 ID、停止原因、首 logits 摘要、选项 logits、严格标签与正确性、二元分数及阈值结果的不一致计数。零共同题时相应不一致计数留空。 |
| `latency.csv` | 自然回答的 E2E 与 TTFT，按方向、题型及可合并的两向列出 P50/P95、比值、毫秒差、配对区间、生成长度、显存与实测视觉网格。`both` 可含相同分片的两向部分观察，结合 `timing_complete` 阅读。两向请求分母会重复同一问题。 |
| `latency-checks.csv` | 主集末位投影中已有的时延条件。独立记录 P50 降时点值、加速区间、P50 降幅区间和 P95 容差。正式质量门槛仍待人工真值与预定评测。 |
| `resize.csv` | 按候选与投影登记固定 8 ID 校准时已选的缩图尺度、锁与中位数。另列主集自然答 P50、缩图除以候选的比值及毫秒差。只有已核定的同卡、同计划复测且比值在闭区间 [0.95, 1.05] 才记 `equal-time`。缺主集、匹配回执或完整复测均有状态。 |
| `resize-quality.csv` | 从本表的候选和冻结缩图取各自的候选侧准确率。只有完整共同冻题单可确认时才计算候选减缩图的同题净百分点。覆盖不全的子集即使题数相同也不推定题集合相同。聚合源没有候选对缩图的逐题共同对错格，因此该比较的转移数和配对区间留缺。 |

## 快检结果复核

同一组 8 件实物、4 类、24 道自动题。正反各测一次，自然计时双向合计 48 个请求。下表取末位投影，正确数分别回核正向、反向与独立生成。降时用每个候选自己的配对 Full。1024² 为发布图的高分辨率诊断，模型预处理后实际边长 1036。

| 输入边长 | VisionSelector 保留行 | 严格生成，Full → 候选 | 错转对／对转错 | 自然 E2E P50，Full → 候选 |
| --- | ---: | ---: | ---: | ---: |
| 672 | 192/576 | 8/24 → 10/24 | 2／0 | 500.5 → 422.1 ms |
| 672 | 72/576 | 8/24 → 9/24 | 2／1 | 499.5 → 396.7 ms |
| 1024 | 456/1369 | 7/24 → 9/24 | 2／0 | 1345.6 → 1160.8 ms |
| 1024 | 171/1369 | 7/24 → 10/24 | 3／0 | 1346.4 → 1093.5 ms |

以上为 `local-measurement`。两种投影的各臂与各方向在已核对的全部字段上同各自独立生成相符。672² 的全部严格正确数净增来自定位。1024² 的净增来自类型和定位。每配置每臂 8 道二元题的原生生成严格解析全部无效。冻结共同阈值下，672² 两档均由 4/8 到 5/8，来自少一次正常误报。1024² 的 456 行档仍为 4/8，171 行档由 4/8 到 3/8，来自少检出一次可见异常。共同阈值分数与原生回答适用不同判据，分别保留。以上诊断来自自动题，定位使用图像象限。部件关系、正常结构和同图联合正确率仍缺人工真值。

类别内重抽的实际支持来自 8 件实物。672² 的 192 行档总体质量区间为零宽，72 行档低端为 0 pp。快检只支持当前小样本的描述性比较。实测时延按各候选对应的 Full 配对，672² 和 1024² 的请求计划不同。Quick 中观察到的速度和自动题差异无法确认 [质量门槛](../MLLM-EVALUATION.md#3同一读出两种证据) 或 [正式效率验收](PLAN.md#效率验收)。

复核时对读 360 条质量行和 48 条一致性行，将两向合并的每条时延行与同 SHA 来源的[快检计时表](results/real-time/quick/timing-both.csv)比对，并复查文件摘要、大小和行数。8 个文件独立复算逐字节一致，见[同题表摘要](results/real-time/qa-quick/summary.json)。快检未测缩图复验，32 个冻结配置在这份快检表中均显示缺主集输入。672² 校准池给出的报警阈值直接用于 1024² 诊断，未在高分辨率重新定阈值。

## 相对冻结尺度的逐题转移

聚合准确率相同仍可能掩盖相反的答题变化。[逐题复算](resize_pairs.py)在 gpu41 读取源质量收据，按同一题号核对候选和事先校准的尺度，逐格重算两种转移和分层配对区间。发布的 [1,152 行独立结果](results/real-time/resize-design/quality.csv)以冻结尺度为 `before`、选格为 `after`。全部 32 个选择、两套样本、18 种读出与分层。两套样本分别是 566 题全设计组与其中 142 道主计时题。该子集沿用独立生成的原答，不计入计时重复。所有对比都保留，未做选择后校正。二元 `common` 列为判对数，在正常图上等于未报警数。`period` 只宽容一个尾随句点。

发布图为 1024² 方图，缩图按 28 倍数对齐。×1 在设计独立生成中直接引用同投影 Full，记录 `design_reference=full`。计时中仍读取独立的 ×1 缩放臂。同题表会核对该臂与配对 Full 的几何与读出，只有一致时才使用 Full 独立质量作几何对照。候选和各自固定尺度已分配同卡复测，适用性依复测回执另判。即使某次复测不等时，仍保留与原有冻结尺度的任务差。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
p="$IVT_RUNS/E001/scoring"
inputs=(--run-list "$p/design-v1-runs.txt" --provenance "$p/design-v1/provenance.json"
        --calibration "$IVT_RUNS/E002/calibration.json")
taskset -c 99-101 "$PY" -B resize_pairs.py "${inputs[@]}" --output "$p/resize-pairs-dev-v1"
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
export MPLCONFIGDIR="$IVT_RUNS/tmp/plot-env" IVT_FONTS="$IVT_RUNS/provenance/plot-fonts"
taskset -c 98-99 "$PY" -B resize_figure.py \
  --source "$p/resize-pairs-dev-v1" --sha256 2395aa9a95f756c16eaac3ae172a37d893a2137e875d95a44f1c320737af623b \
  --fonts "$IVT_FONTS" --output "$p/frozen-match-v2.png"
```

复算时换新输出路径。`resize-pairs-dev-confirm` 的表和[独立生成摘要](results/real-time/resize-design/summary.json)逐字节相同。[绘图](resize_figure.py)以答对题数作图，分区可相加。区间按总体正确率差重抽，单位为百分点。图 SHA-256 为 `cdc24e6311abf4f17ae6e8eac1244f693f6c70c7e45035bd1c1de7bd13e29c7b`。

自然计时完成后，在同一程序另加以下三个来源。此模式逐向读取真实计时请求，重做自然配对，复查候选、缩图与各自在同题质量表中的分母、准确数和无效数，另校验独立生成对应关系。按主表实测比值标记 ±5% 及不等时原因。转移数与直接配对区间只属于这一来源和方向，不能合并正反当成两倍独立题数。

```bash
taskset -c 99-101 "$PY" -B resize_pairs.py "${inputs[@]}" \
  --timescore "$p/time-main/summary.json" "$main_sha" \
  --timed "$p/tq-main/timed-quality.json" "$timed_sha" \
  --publication results/real-time/main/summary.json "$main_publication_sha" \
  --output "$p/resize-pairs-timed"
```

## 主集同题核验

2026-12-21，gpu41，`local-measurement`。主集源为[端到端正式生成](TIME-EXPORT.md#672²-主集的输入和独立复核)和独立设计表。执行下列命令后，前节 `resize_pairs.py` 的三个摘要变量分别取 `main_sha`、`timed_sha` 和 `main_publication_sha`。使用原路径的 SHA-256 如下，复验时另存输出，按新文件核对摘要。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
export CUDA_VISIBLE_DEVICES=''
p="$IVT_RUNS/E001/scoring"
main_sha=f88fcf7775b6848b82300e4b1572d0f92d34fbc3432d81fd83ae03e2f8c0397d
timed_sha=f3815d5513be490dafe26affca3790e5a0d35370d0a48a2f9a80ffc2aef2af9f
main_publication_sha=0257ab46b25022042df8dd0eab26f54ff4f43de35714b0fbc6b5d547be4d6361
scratch=$(mktemp -d "$IVT_RUNS/tmp/e001-qa-main.XXXXXXXX")
taskset -c 89-91 "$PY" -B -m real_eval.timed_quality \
  --timescore "$p/time-main/summary.json" "$main_sha" --run-list "$p/design-v1-runs.txt" \
  --quality-provenance "$p/design-v1/provenance.json" --calibration "$IVT_RUNS/E002/calibration.json" \
  --output "$scratch/timed-quality.json" --scope main --edge 672
taskset -c 115-116 "$PY" -B timed_tables.py --timed "$p/tq-main/timed-quality.json" "$timed_sha" \
  --calibration results/real-time/cal/summary.json eb660d48aa8cb7a183412a60aad385328565a39b2aba34bd53ac0eda6513bcb9 \
  --main-publication results/real-time/main/summary.json "$main_publication_sha" --output "$scratch/qa-main"
```

- [覆盖](results/real-time/qa-main/coverage.csv)中 42 组同题齐全，4 组前缀只作计时诊断。按每方向 142 题、48 件、24 类核验，二元 48、类型 48、定位 46。实际生成中严格二元均无效且计错，阈值读出另列。
- [一致性](results/real-time/qa-main/agreement.csv)中正反向 11,928 对、计时和独立生成 23,856 对、×1 缩图和配对 Full 568 对，逐题几何、选格、正常库、首位摘要、选项与输出均一致。这些是同一读出内部的重复。[两种投影](TIME-EXPORT.md#672²-主集的输入和独立复核)之间有差异。
- 从 168 个校准进程、736 个主墙钟进程和 16 份 672² 独立质量作业复核锁、正式流、配卡、时序、健康和反向顺序。逐项复现 32 组五点校准和 64 个主集[等时判断](results/real-time/main/equal-time.csv)。自然回答等时 8/32，固定 8 ID 等时 25/32。全投影下 AP192 的 192 行差约 +5.043%，不等时，Uniform 的 72 行差约 −4.920%，等时。
- 原答案独立计算 1,890 行[候选对 Full](results/real-time/qa-main/quality.csv)、各 1,152 行[真实计时](results/real-time/resize-timed/quality.csv)与[独立生成](results/real-time/resize-design/quality.csv)的候选对缩图转移。分母、四格、无效数和 2,000 次实物重抽区间全部通过。计时版本[摘要](results/real-time/resize-timed/summary.json) SHA-256 为 `18b9fec1cbe2695ddb4da8fc0889792a7b991b3106accdda72d02d5d112b2e25`。独立用重复整件的做法核对了末位自然回答双向合并的 E2E 区间。
