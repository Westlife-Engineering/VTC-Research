# A8c · 独立校准的输入、验收和读表

2026-12-28 · gpu41 · Tier 3 · CPU 实施记录。[预案](SCHEDULE-CAL.md) SHA-256 `b72562aaa17e080263d2c46aa0efbb24cc2ee426dfa7c3c9de9dfa2d7c22658d`。[程序](../lt/schedule_cal.py) SHA-256 `4ae9303236c5bb07204a8032db8a2ce8d4b85828a04078d567ef91ca9d4b3de9`。[配置](../configs/a8c-cal.json) SHA-256 `e2c0740a02f8555610d2af4510ff8202cc0e86200267c55363d634a595fb2c39`。本记录截至配置与合成检查，未读取实际预测或成绩。A8c 沿用 [A11](RECIPE-DEPLOYMENT.md) 的冻结部署，校准不使用 A6 的选步或复查样本。

## 样本与权重

以下是清单静态核验（local-measurement）。在 gpu41 的 E001 目录运行下方 `--write-configs` 以重查。输入均位于 `$LT_ROOT/manifests/`。用 [control_score.load_panels](../lt/control_score.py) 核对摘要、题目、标签和同产品同机位参考，另在 [schedule_cal.load_panels](../lt/schedule_cal.py) 核对隔离。按三个清单合计 864 件，工件、视角、文件与像素摘要各 864 个不同值，待检工件与使用的正常参考分离。校准和开发组覆盖相同 24 个产品。校准每产品 20 件，开发每产品件数有差异。每工件一个视角、一个 bank 参考。

| 清单 | 工件 | SHA-256 |
|---|---:|---|
| cal.jsonl | 480 正常 | `ebd46710c5551823a98d2a6b4583573a32bdf9d33b368a3f8fe452a122df55f3` |
| dev1.jsonl | 96 可见，48 正常，48 不可见 | `688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc` |
| dev2.jsonl | 96 可见，48 正常，48 不可见 | `b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6` |

`A8c.cal` 的 8 个作业覆盖两网络、两日程、两档部署预算。每个作业跑 wide、DIV 双路。参考 16、待检 16 或 64 个视觉token。每个配置只用原序可见性题，要求缓存全部命中。配置生成只读通过验收的训练登记与证据索引，固定各自第 384 步路径及摘要。base 复用恒定主轨迹，tail_cosine 使用末段 96 步余弦衰减轨迹。正式验收重新调用 [recipe_deployment.prepare](../lt/recipe_deployment.py) 的 `fork` 分支，检查恒定重放、四个权重的实际内容，以及 A11 端点与本次校准的权重、模板、路由、参考、视觉布局和位置。开发复用 A11 每次四问，校准每次一问。两种批量的数值差异也可能影响分数和阈值迁移。

## 复核命令

从 E001 目录执行。配置文件已经存在，重放会比对内容与摘要。合成测试使用 `$LT_ROOT/tmp` 下的临时文件。

```bash
source env.sh
taskset -c 48-51 timeout 1400 "$LT_PY" -B -m lt.schedule_cal --write-configs
taskset -c 48-51 timeout 1400 "$LT_PY" -B -m unittest discover -s tests -p test_schedule_cal.py -v
```

[合成测试](../tests/test_schedule_cal.py) 六项通过，覆盖配置、配对重抽与逐次重定阈值、同分整组排除、原生三问与路由差、A11 摘要改动、预测顺序及位置核对。另以合成数据检查全量 2,000 次重抽和输出覆盖。以上为实施者自查。正式验收命令仍为 `unverified`。仅在 A11 正式验收且 A8c 八个校准作业登记通过后使用。A11 参数为验收时保存的汇总路径和 SHA-256，OUT 为新的 `$LT_ROOT/scores/` 一级子目录。

```bash
taskset -c 48-51 timeout 1400 "$LT_PY" -B -m lt.schedule_cal \
  --a11 "$A11/summary.json" --a11-sha256 "$A11_SHA" --out "$OUT"
```

## 读表与解释

- `thresholds.csv` 每组合一行。用 cal 的 Yes 减 No 分差降序第 49 高为阈值，严格大于才报警，因此最多 48 件，边界同分整组不报。cal10 将阈值原样应用于两个开发组。margin0 固定分差大于零，raw 保留全词表原答，只有明确选到 Yes 算报警。
- `counts.csv` 的 vis_alarm 在可见、正常、不可见子集分别表示召回、正常误报、不可见误报。singles 限可见件，raw 是原生三问全对，另外两种仅替换可见性答案，保留原生类型和位置。逐表列出计数、分母、比率和无效可见性答数。原生计数须逐项复现 A11。pooled 合并两组工件，不重复计算为第三组证据。
- `effects.csv` 的 wide、div 均为末段衰减减恒定的配对差。up 和 down 为同件指示值增加与减少，误报增加是不利变化。gap_change 为 wide 减 DIV 的差在两日程间的变化。`primary.csv` 摘取合并开发组 16 个待检视觉token、wide、cal10 的两网络各四项。所有比率与差按 0 到 1 的比率单位计算。
- 用 [global_calibration.sample_weights 和 gate](../lt/global_calibration.py) 按相同产品顺序对所有组合、校准和开发同步有放回抽 24 个产品，种子 20261228，每次仅用所抽校准件重定全局阈值。按工件计比例，分母为零的抽样剔除，reps 记录有效次数，lo、hi 为 2.5%、97.5% 分位。校准目标不保证开发误报，复用开发集限于描述，不能据此选型或承诺生产表现。
- `summary.json` 保留输入、源码、运行和配置证据，含 A11 摘要、部署与校准各运行的 run_id 和 SHA-256、权重父项、布局摘要、各作业 GPU 小时及 CPU 处理时长。运行详情按 `results/runs/<run_id>.json` 和 `$LT_ROOT/runs/<run_id>/` 定位。A11 的已发生成本单列追溯，不重复计为新增消耗。
