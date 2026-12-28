# 可见性题 · 顺序、换图与独立校准

2026-12-28 · [清单与冻结规则](DATA-CONTROLS.md) · [评分器](../lt/control_score.py) · [单测](../tests/test_control_score.py)

## 同图换序与同题换图分开计

- **同图换序。** 以工件及视角对齐 dev1 与 dev1_rev，或 dev2 与 dev2_rev。每组 192 件，每件两个顺序。先按各自菜单把严格首 token 还原成 Yes、No 或无效，再看语义翻转、两序都对、原错换对和原对换错。无效回答计错，留在总分母中。语义翻转只记两次都合法且含义不同。
- **同题换图。** 每组 43 对，每对是相同产品、机位与正常参考的两个不同工件，一张可见，一张正常或不可见。固定题面时两图都对记一次成功，两个顺序共四次都对另计。每对只贡献一次观测。配对组复用开发图，不能追加到 192 件上。
- **计算分差。** 每次按语义取 Yes logit 减 No logit。单序分别算，双序按同图两个分差的算术平均计算。平均分差需要两次请求。首 token 无效时保留有限的候选分差作诊断。配对的分差间隔为可见图减阴性图，正值表示同题下可见图分差更高。

## 评分输入和核验范围

在实验目录加载 `source env.sh`。以下直接调用示例为 unverified，`RUN_DIRS` 是已成功退出的推理目录数组，`OUT` 是新目录。正式结果通过 [Run 登记器](../lt/records.py) 的 `--variant control` 保存。

```bash
timeout 1200 taskset --cpu-list 16-18 "$LT_PY" -B -m lt.control_score \
  --root "$LT_ROOT/manifests" --dev dev1 --runs "${RUN_DIRS[@]}" \
  --out "$OUT" --shot 1 --seed 20261228 --bootstrap 2000
```

1. 每次评一个开发组，可同时读取包含两个开发组的完整 Run。按需重复传 `--arm m512/global`，默认评分所有输入臂。每臂至少需要目标开发组原序、换序两份可见性预测。可直接读四题 Run，先用原题型集合验完整预测，再取 vis。核验每题的 Run、工件、视角、支持图、选项次序、标签、题面与布局。多清单 Run 中的 `panel-*.jsonl` 若由原进程登记，校验其与 `pred.jsonl` 的逐字节投影，不重复计分。
2. 独立运行同题换图时须给齐 `dev1_pair` 与 `dev1_pair_rev`，或开发组二的对应清单，记为 `pair_source=direct`。可见性仅两个选项，缺少两份配对请求时，按同一视角、完整 prompt、支持及标签，从原序和换序中选出同题请求，保留真实来源题 ID，标记 `reused`。只给一份配对请求会拒绝评分。独立请求的输出可通过逐件误差表与复用结果对照。
3. 校准同时提供 `cal` 和 `cal_rev`。无校准输入时只报零阈值。每臂跨清单锁宿主修订、权重文件及实际模型摘要、配置、对话模板、参考、预算和相同视角的视觉特征与位置摘要。不同题型微批大小详见 `summary.json` 的 `batches`，若有多个值，需要单列数值混杂。O1 采用两序均只问 vis 的配置。
4. 校准结果只用于已冻结系统的独立读数，禁止据此挑模型、路由、阈值或权重。正常校准查询独立于开发图，按机位共享冻结的正常参考。每臂每种读数独立取 480 件的第 456、432 小分差，对应 5% 和 10%。严格大于阈值判报警，同分不拆分。前 240 件仅在已预先指定的敏感性检查中使用 `--sensitivity-240`。

## 怎样读表（workspace-inference）

| 文件 | 计量与分母 |
|---|---|
| `order.csv` | 按全部、正常、不可见、可见、微小切片，列 `both_ok`、`semantic_flip`、`rescued / lost`、有效报警与无效比例、原序和换序的平均分差、两序均值与绝对位移。 |
| `pairs.csv` | 以配对为单位。分别列首序和换序两图都对、阳性没答对、阴性回答 Yes、两序四答全对 `four_ok`、任一侧语义翻转 `either_flip`、排序胜负和并列。normal、invisible 按阴性侧划分，tiny 按阳性侧划分。 |
| `auroc.csv` | 以可见为正例，负例分 normal、invisible 和两者合并的 both。分数相同计半胜。三种读数各自计算，未用校准图。 |
| `thresholds.csv` | `mode` 为原序、换序和两序均值，`target` 为共同零阈值、5% 和 10%。正常校准与开发误报分母分开，开发报告正常、不可见、可见、微小四种实际报警率。 |
| `errors.csv` | 每件两次回答的实际题 ID、语义、对错、分差、均值及阈值错误标记。独立配对请求另附与同图同题复用结果的语义差异和分差偏移。按 `panel` 分开统计，保留在执行端。 |
| `summary.json` | 输入、输出、评分器、配置和证据摘要，实际视觉token 数、模型权重、微批和命令。 |

区间默认按有效工件重抽 2,000 次，同题换图以整对重抽。报告 2.5 与 97.5 百分位。阈值区间只对固定报警线的开发读数重抽，未传播校准样本的不确定性。排序分差、固定阈值与严格首 token 的成功条件不同。

## CPU 核验（local-measurement）

gpu41，基线 `67c791f3f5a24d0a0986d26682d841d947ef2040`，0 GPU·h。证据目录为 `~/vtc-runs/lightweight-training/E001-routing-adaptation/logs/control-score-20261227T214041Z-gpu41-105c3bc2-d26f-4149-b8e7-d67e4ef67296/`。评分代码摘要为 `dd80a5e3f033e8b32178fdcea349b77a641122f708d0b5348a998c8e7378f322`。

- 执行 `timeout 180 taskset --cpu-list 16-18 "$LT_PY" -B -m unittest discover -s tests -p 'test_control_score.py' -v`，7 项测试通过，覆盖八份开发清单同批加载、混合题型、配对投影、重复题与不完整请求、选项翻转、索引和配置漂移、并列阈值。日志 `unit-03.log` SHA-256 为 `c490298ec09c05bfb613e7a75f5f180d0ba3ed92530fb4d337b31a9ae9087463`。
- `check_panels.py` 两档 shot 核对全部十份冻结清单，读取真实 B1-m512 Run `20261227T212737Z-gpu41-7d8bcd2e5e174828acdb0ca14c208d80` 的四题预测并抽验 192 道可见性题。另用明确标记的合成分差对照 `data_controls.calibration_table` 及配对两种来源，两个开发组的固定阈值读数与配对统计一致。日志 `verify-01.log` SHA-256 为 `a14690cd6fcdf2326b5278c96d4fcb43657950cf192c78ba934fb90dafae3eb5`。这些测试只核验评分流程。

## O1 实测复核（local-measurement）

沿用以上证据目录。`check_real.py` 在 6 个 O1 推理进程均成功退出后读取完整证据，每个开发组单独核对，按 `--bootstrap 0` 复算点估计。正式区间见正式评分 Run。对照 `real-01.log` 的前 6 条 Run ID 和预测摘要追溯 `runs/<Run ID>/`。使用 [O1 配置](../configs/o1-ctrl.json) 中的三个权重，每个权重在 Global 和 Partition 上分别计算，单题微批，1-shot，待检 64 个、参考 16 个视觉token。每臂每开发组 192 张图、43 对同题换图。独立正常校准 480 件用于同配置的两组读数。

- 72 条校准记录（两个开发组 × 六臂 × 三种读数 × 两个目标）与独立的 `data_controls.calibration_table` 相符。按每对正负分数枚举，核对 108 个 AUROC。按原始预测另核对每组每臂同图两序全对、同题两图两序全对，均匹配。日志 SHA-256 为 `acc2f590270e8edcbbb7fdb3bbaa86c2756976d7b7caf9724e3611a154ef17fb`。
- **重复请求。** 每个开发组由 86 张配对图分别请求两序，六臂合计跨组 2,064 次。与完整开发组中同视角、同题面、同选项和支持的请求比较，回答语义变化 0 次，Yes−No 分差最大绝对差为 0。正式配对读数用独立请求，两个来源不叠加计样本。
- **微批敏感性。** `batch.py` 将既有四题微批中的可见性首题与单题微批 O1 原序按真实题 ID 对齐，核对模型与权重摘要、输入配置、题面和选项。两个开发组共 2,304 次跨运行比较，43 次首 token ID 不同（dev1 为 24，dev2 为 19），891 次分差不同，最大绝对差 0.25。各组源 Run 见 `batch.log`，SHA-256 为 `b79e0cb05dd95e313eadab1c8f6de26a4627c654b9ad57067f994526465de32f`。跨运行还有设备及源码快照等差异，不能把差异全部归因于微批。O1 使用同规格的原序与换序单题结果，不把旧四题微批的读数混入顺序比较。

## Q1、Q3、U2 执行前的角色核对

2026-12-28 · gpu41 CPU · local-measurement。旧检查只接受单独的校准文件，同时调入十份可见性清单会在模型加载前失败，静态预检发现。修正 [check_calibration](../lt/worker.py) 后，原校准路径保留，合并加载只允许无梯度评估、B1、只读缓存、完整十份已锁清单、仅 vis。逐文件 SHA-256、题 ID 所属、角色、正常性与工件集合隔离均要求一致。模型每次只见一个查询，校准和设计的预测按题 ID 分存，阈值单独拟合，清单合并不影响评分。实测设计 384 件、校准 480 件，含反序及换题共 2,072 条，交集为空。

从本实验目录执行 `source env.sh` 后，`PYTHONPATH="$LT_EXP/tests:$LT_EXP" LT_Q_REPLAY=1 CUDA_VISIBLE_DEVICES="" timeout 240 taskset -c 23 "$LT_PY" -B -m unittest -v test_calibration_roles test_timing_brief test_vision_position_slots` 共八项通过。包含故意引入工件重复、替换摘要、修改角色、错误批量时的拒绝检查。日志 `$LT_ROOT/logs/latency-role-tests1.log`，尚不代表任何 GPU 对比的成败。
