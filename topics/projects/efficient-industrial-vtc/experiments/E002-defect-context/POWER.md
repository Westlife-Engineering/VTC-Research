# E002 · 用设计组为后续复核估算样本量

[实验计划 §1–3](PLAN.md) · [共用评估协议 §2.4 与 §3](../MLLM-EVALUATION.md) · [配对计分](EFFECTS.md)

2026-12-21 · Tier 3 CPU 验证先用 Uniform，再扩到三起点的开发先导。正式验收定容为 `insufficient-evidence`。

## 输入与输出

`diagnostics.power.analyze(items, threshold, band, output)` 接收已核验的设计组视角收据流。逐条消费与 [EFFECTS.md](EFFECTS.md) 相同的对象，使用同一组独立 Full 校准阈值与重放带宽。传入新的结果目录。两种分析各需要独立的收据迭代器。

```python
from pathlib import Path
from diagnostics.power import analyze

summary = analyze(design_items, threshold=tau, band=repeat_band, output=Path(run_dir) / "power")
```

- `summary.json` 记录设计锁、分析代码和结果哈希、覆盖类别、实物数、模拟参数与未定指标。函数返回同一摘要。
- `scenarios.json` 记录各选择器、预算、可见性、实际对比及类别的总分母、计划资格、题目覆盖、初次读出与重放稳定分母。附同视角转移、配对净差、类内合格物件数、区间覆盖频率、方向、误报门槛和多题联合判定概率。
- 结果内的 `POWER.md` 可独立阅读，列出先导数据、情景假设、主要概率和零不利事件上限。

## 规划口径

读出保留各选择器、预算和正常或可见缺陷侧。自动类型、位置与二元题采用严格主生成正确性。正常件另报原生 Yes 误报及固定阈值误报。误报门槛规划用处理后减 Full 的固定阈值误报；缺陷增删和固定预算背景假干预补充与原始短集及同预算随机干预的比较。剂量端点及变长背景对比依实际干预范围分开。四臂交互使用同题四个条件的正确率差中差。

先按同一视角、同一题及同一种子计算两臂变化。对种子 42、43、44 平均，然后整件进入类别层。对象含多个视角时，抽中的对象在同一重抽中携带全部视角。一次抽样的重复次数同时作用于各自动题、各臂与可用性。各题保留自己的实际分母。多题同时判定使用同一组模拟数据，表示各题区间同时满足条件的频率。同物件同时观测的题间相关性与共同分母另列。正常件和可见缺陷件为两组实物，各做类内重抽。

外层固定 256 次经验抽样。内层每次做 2,000 次类别内实物重抽，报告两端百分位 95% 区间。情景按现有配额和每类 4、8、16、32、64、128 件候选实物推演。在候选总体重抽会让配对合格分母随情景变化，正式 [effects](EFFECTS.md) 的估计则以既有合格实物分母为条件。每类至少 2 件合格实物是经验方差能有支持的最低实物数，报告达到该条件的频率与每类最小分母分布。单类同质、小池、空分母及重抽零宽都限制区间识别。

按估计量的经验中心作区间位移，评估预设方向上 0、2、5、10 点变化与正常误报 0、+2、+4 点增加。位移沿用经验方差与可用性分布。方向成立要求整个区间在零的预设一侧。正常误报增加的候选容差为 +2 点，上界不超过 +2 点才记模拟通过。跨界和缺区间计入未定。覆盖率是围绕经验中心的内部覆盖率。所有判定概率附外层模拟的 Wilson 区间，另给一个 80% 概率的网格参考。该参考用预设方向 5 点变化、误报实际变化为零，或无方向比较的区间宽不超过 4 点。

每个种子转移中，只要同件在任一种子或视角出现一次不利翻转，便计该件发生事件。零事件下，以独立、同分布抽样为基准，97.5% 单侧上界为 `1 − 0.025^(1/n)`。4 件时约 60.2%，16 件时约 20.6%，96 件时约 3.8%，至少 183 件才降到 2% 以内。这里的 n 是真实合格实物数。同件多题、多视角及多随机种子均随件计入。对象事件率和视角加权净差分别解释。

## 结论边界

计划门槛需要同图缺陷加结构、关系题、结构题、正常误报及配对时延。当前可估自动题的精度与方向及正常误报的规划概率。联合主指标、关系和结构仍缺分层精标及逐题配对预测；效率项缺对应的在线计时。首个模拟达到参考线的网格只是相应假设下的候选配额。真实验收实物数及类别下限需要等各指标具备估计条件后重新合定，另冻结机制复核和验收清单。

## Uniform 开发先导

- `local-measurement`。4 对匹配实物来自 `phone_battery`、`tape`、`u_block`、`zipper`，每类各 1 件正常和 1 件可见缺陷实物。8 个视角各有二元、类型和位置各 1 题，共 24 题。完整设计锁有 96 对，自动题候选目标为 64–100 件不同实物的可见缺陷图及配对正常图。Full、Uniform 1/3、Uniform 1/8 各自与 E001 的 24 道原题交叉核对，字段一致。 [先导运行及校准](PILOT.md)
- `local-measurement`。缺陷补入在 1/3、1/8 各有 4 件可见缺陷实物合格，位置严格正确率相对等量普通格分别为 +25、+50 个百分点。缺陷移除分别只有 3 件、0 件合格。远处参照剂量及远处四臂交互在两档均缺部件标注。固定长度移除高相似背景在两档分别有 4 件合格，位置题相对普通格移除的配对净差均为 0。正常件位置严格正确率在 1/3 相对 Full 为 −25 个百分点。1/8 在 4 件正常实物中新增 1 件固定阈值误报，相对 Full 为 +25 个百分点。源运行的二元答案均含末尾句点，原生严格二元列反映既定解析规则。 [原始读出边界](PILOT.md)
- `estimate`。92 个对比中的 396 项独立读出都找不到至少 2 件合格实物的类别，类内方差不可识别。现有配额和每类 4、8、16、32、64、128 件合计 2,772 项情景均无可用区间。方向判定及可用的误报门槛情景均为 256/256 次未定。每类反复抽到同一件实物可产生更多合格抽样次数，仍缺类内新证据。按独立同分布近似，4 件合格实物零不利翻转的 97.5% 单侧上限仍为 60.2%。

### 聚合表

[导出器](diagnostics/power_export.py) 接受 `diagnostics.receipts --analysis power` 的成功证据目录。入口要求一个已知 `evidence.json` 的 SHA-256，并沿收据核对 `summary.json`、完整 `scenarios.json` 和原始呈现报告的文件大小及 SHA-256。还检查设计锁、配额、E001 原题对照总量、可见性、选择器和场景网格。源报告全文和逐样本材料留执行端。导出按表分块，每个文件小于 900,000 bytes。聚合 `summary.json` 登记来源和各输出 SHA-256。

| 表 | 单位与范围 |
| --- | --- |
| `question_quotas.csv` | 按正常或可见缺陷、品类和题型统计已出、未出自动题及实物分母。 |
| `operations.csv` | 逐选择器、档位、可见性、规则和品类统计候选、合格、各臂读出、排除原因和种子间范围变化。`comparison_count` 统计同规则跨类别的精确比较数。 |
| `comparisons.csv` | 比较的条件、权重、预设方向、自动题两两相关系数及共同实物数。每个 `comparison_id` 指向一个比较。固定预算、实际参照剂量和变长背景对照的范围分开，剂量范围随种子变化时按冻结口径处理。 |
| `observed.csv` | `local-measurement` 的候选、计划合格、已出题、初读和稳定实物或视角数、种子平均转移及净差。`zero_adverse_event_upper_iid_97_5` 是零不利实物的独立同分布 `estimate`。同一字段保留零值，空字段对应缺值或该指标不适用。 |
| `scenarios.csv` | `estimate`，每个比较和读出按实物配额报告区间可用、覆盖、宽度、分母分位数及 80% 网格参考。`observed-allocation` 用摘要中相应可见性各品类的先导件数，其余情景是在同一批已观察品类上每类等额抽样。观察配额与某一平衡档完全相同时只列一次。 |
| `decisions.csv`、`joint.csv` | `estimate`，分别保留预设方向的 0、2、5、10 点效应及相对 Full 的误报变化 0、+2、+4 点，另报经验方向、判定未定次数和三种自动题联合判定。 |

CSV 概率用支持、反向或未定的整次计数表达，分母是 256 次外层模拟。按 `k/256` 及同分母的 Wilson 95% 区间可恢复概率和模拟误差。条件覆盖率用覆盖次数除以可用区间次数。`first_80pct_grid` 在达到对应参考规则的首个实物配额标为 1。区间可用性和每类最低支持数须一起阅读。完整浮点概率及其 Wilson 区间保留在私有原表。

### 执行端证据与复跑

以下路径相对 gpu41 的 `$IVT_RUNS`。新旧分析使用相同的 8 视角清单，`scenarios.json` 字节一致。`power.py` 的历史 SHA-256 为 `65e5296da262aadcded2151591f480d6020f0800258e439f66f08c4e9a0b4726`，当前复算为 `ee8797ee96fec122447247218e555a1c9c93d96fadbe96ca4872f18822dc811f`。原始呈现报告相差 2 字节，分析摘要的变化限于这两个文件收据。

| 证据 | 私有路径 | SHA-256 |
| --- | --- | --- |
| 历史分析收据 | `E002/analysis/pilot-u-power/evidence.json` | `9484bd9dffe9ad0210a5baf6b69d0d48a303026708c5ab5b9012f7173f658d71` |
| 历史摘要 | `E002/analysis/pilot-u-power/summary.json` | `fe10a11a6b8f0e167c8002356336e2ba8f10d20275825f402a5d7c11edca3c54` |
| CPU 复算收据 | `E002/analysis/pilot-u-power-replay-ghJM8U/power/evidence.json` | `0a611e66f1c31083c67b773c835dfeadc1070329fcdecb3e797bf91dcc83aa6f` |
| CPU 复算摘要 | `E002/analysis/pilot-u-power-replay-ghJM8U/power/summary.json` | `e155116474d3e1b7ba4f5550005496ab68ff1769133e9d86833647502b162648` |
| 完整情景原表，4,052,648 bytes | `E002/analysis/pilot-u-power-replay-ghJM8U/power/scenarios.json` | `fa7cc23b872a02820117bd2dfdf96286b9870c8153f11b9ae4473544e0cd04ca` |
| 聚合导出摘要，8 件文件合计 614,882 bytes | `E002/analysis/pilot-u-power-export-KzzyfI/power/summary.json` | `6b96a4db611627e27e5581791d816f34b39dcc5e224334a68fc47d187534e0f1` |

`local-measurement`。gpu41 使用 CPU 108–109，OpenMP 和 OpenBLAS 各单线程。先导收据复算 4.76 秒、峰值 RSS 450,348 KiB，聚合导出 2.16 秒、峰值 RSS 409,684 KiB。先导没有可识别的类内方差，跳过内层区间重抽。

`estimate`。对 96 件、24 类的 CPU 合成输入，以每类 128 件、24 次外层、2,000 次内层重抽测得 256、1,024 个活跃读出各需 1.30、11.70 秒，进程峰值 RSS 884,520 KiB。假定正常和可见缺陷两侧各有同样多活跃读出，按 256 次外层和 7 档分配推算重抽部分约 3 或 29 分钟，另加收据核验和写表。实测耗时取决于精确剂量分层后仍有类内变化的读出数。

从 E002 起步。以下命令用旧先导作固定输入，并可独立重验原始配对收据。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
power_tmp=$(mktemp -d "$IVT_RUNS/E002/analysis/power-verify-XXXXXX")
taskset -c 108-109 "$PY" -B -m diagnostics.power_export \
  "$IVT_RUNS/E002/analysis/pilot-u-power" \
  --evidence-sha256 9484bd9dffe9ad0210a5baf6b69d0d48a303026708c5ab5b9012f7173f658d71 \
  --output "$power_tmp/export"
taskset -c 108-109 "$PY" -B -m diagnostics.receipts \
  --runs "$IVT_RUNS/E002/analysis/pilot-u.runs" \
  --e001-runs "$IVT_RUNS/E001/scoring/quick-v1-runs.txt" \
  --calibration-sha256 3ab65ab2c575d1b63607988017c2f3abe38bbd43bd711b6010fcbcd054097146 \
  --scope quick --selectors uniform --analysis power --output "$power_tmp/replay"
```

## CPU 验证

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 108-109 "$PY" -B -m unittest discover -s tests -p 'test_power*.py' -v
```

## 四格共同抽样

[主要方向](review_hypotheses.json)要求同一批 VisionSelector 和逐格 S0 两个预算的四个严格定位区间同向。逐格规划只能给出各自概率。为保留同件物品在四种配置中的相关性，[联合程序](diagnostics/power_primary.py)从设计组回执重建实物 × 四格的差值和资格矩阵。每次在类别内按实物共同重抽，外层 256 次，内层每次 2,000 次。各格共享该实物的重复次数，是否可比各自判断。种子基数 421024，在原配额、每类 4、8、16、32、64、128 件情景分别派生。与原配额完全相同的情景只算一次。单列的可用区间、经验方向与 −5 点结果须逐项复现独立运行的全干预功效表。

`estimate`。将各配额的经验分布各自去中心，假设各格真实差均为 −5 个百分点。该值是设定的真值，不能与原点估计相加。统计四个区间在同一次抽样中都非退化且上界小于零的比例。规划内层重抽会使合格实物数浮动，正式效果区间则固定各类别已有的合格数。该近似用于估计等规模下一批的检测条件，不推断两批独立，也不把四个边际概率相乘。所有外层模拟均计入分母。给出可判区间率、各类至少两件的概率、可识别变化、边际与联合概率及 Wilson 95% 蒙特卡洛区间。若没有可用区间，单独报告原因，不能据此判定真实效应为零。80% 只作定容参考。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
p="$IVT_RUNS/E002/analysis"
taskset -c 90-92 "$PY" -B -m diagnostics.power_primary \
  --runs "$p/design.runs" --e001-runs "$IVT_RUNS/E001/scoring/design-v1-runs.txt" \
  --power "$p/design-power/evidence.json" --sha256 "$power_sha" --scope all \
  --final-sha256 1c7644a088b819288b5350810f60edbe68c4a705fa7aa93efb1510682b893e67 \
  --output "$p/design-primary-power.json"
```

`power_sha` 取全设计组功效证据登记值。先导复算将上面的输入依次替换为 `design-quick.runs`、同一 E001 清单和 `quick3-power/evidence.json`（`7f7e7d01be475c10032513c57b25528bc7c18fcd71550e4f690170d3492728bf`），指定 `--scope quick`，输出 `quick3-primary-v2.json`（`fb5a14e69b031db8308619ef717fb40e5d4d3fb29aa0d1d4bffa8bae18f7c76b`）。先导每类仅一件可见图，四格均无可用区间。独立合成检查另用 48 件、12 类、四格资格不同的夹具，四格联合与嵌入六列的逐项边际相符。

## 实际设计组的可比范围与独立核验

`estimate`　gpu41 全设计组以 [47 份原作业](results/receipts/design-power/evidence.json)按冻结的四格列序重建资格。VisionSelector 192/72 与逐格 S0 192/72 可比数为 78、63、86、78，四格共同有 58 件。每格保留自身合格分母，重抽针对共同实物名册，每个抽中的个体同时影响所有合格的列。将四列单独通过概率相乘会丢掉相关性。

独立复算从原始 758 份压缩记录重建资格与严格初答。假设真实差均为 −5 个百分点，原配额 256 次中四列各有 74、74、108、156 次支持负向，全部同向 23 次。每类 32 件时对应 244、218、252、256 次，全部同向 209 次。两组边际和合取均与[原始推演](results/review-lock/design-primary-power.json)一致。[图表与结论边界](REVIEW.md#2026-12-21-揭封前登记)

[设计组摘要](results/design-power/summary.json)同时列出各项源表的字节数及散列。[操作比较](results/design-power/comparisons.csv)、[现有分母](results/design-power/observed.csv)、[联合](results/design-power/joint.csv)和[题型配额](results/design-power/question_quotas.csv)入库。逐个假设和规模的其余七个 CSV 在 `$IVT_RUNS/E002/analysis/design-power-export`。原始功效收据为 `9e079bad54da5e351a2ad63cf96ef929eaa0b7641215cbc6635bdb3751b81338`，导出摘要为 `2c215e29375be43799b0c2396ef0a6d1ffbc8958b5385ad341fccc60695468a4`。
