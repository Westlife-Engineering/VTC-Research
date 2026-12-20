# E002 视觉行干预的配对汇总

此分析接收已经绑定题目、视觉路径和校准的推理结果。运行包装器负责原始收据、题单、初次推理和重放文件的来源与哈希核验。[实验计划 §2–3](PLAN.md) · [冻结题单](QUESTIONS.md) · [干预清单](EDITS.md) · [共用读出协议 §3](../MLLM-EVALUATION.md)

## 输入和运行

`diagnostics.effects.analyze(items, threshold, band, output)` 每次消费一个视角。传入独立 Full 校准的数值阈值 `threshold` 和重放极差带宽 `band`，两个预算、各选择器和正常假干预共用同一组校准值。将 `output` 指向执行端的新输出目录。函数成功后发布目录并返回 `summary.json` 对应的字典。

```python
from pathlib import Path

from diagnostics.effects import analyze

# items is a generator over the locked run receipts, one item per view.
summary = analyze(items, threshold=tau, band=repeat_band, output=Path(run_dir) / "effects")
```

每项包含 `plan`（`editplan.build` 的输出）、`category`、`micro` 和 `questions`。可见异常的 `micro` 按冻结面积层传布尔值。正常图按计划内配对异常图的 `visible_area_bin` 分层。每题含 `question_id`、`kind`、按 logits 顺序排列的 `labels`、正确答案 `truth`、按 `path_id` 查找的 `answers` 及 `replays`。读出直接使用 `real_eval.quality.generate` 的完整结果。每条已重放路径含 3 个新结果，原始结果留在 `answers`。核验每题原视觉张量、提示及选项 ID 跨路径一致，每臂行号与网格吻合，重放保持同一路径。缺少某条初次读出时，按缺测计入相关对比的分母。缺少已排程的整条重放时，初次估计保留该视角，稳定性估计排除该视角。

## 估计和分母

- **生成与分数**。主生成读出去除首尾空白，再匹配单个合法大写字母。Yes/No 忽略大小写。超长、缺答或复合答案计错。宽松敏感性仅允许一个末尾句点。选项间隔为正确选项首位 logit 减最大错误选项 logit。原 logit 和生成 ID 由原始收据保存。二元分数 `s` 使用记录中未舍入的两项 FP32 对数概率之差。输出 `s`、`s−τ`、严格大于 `τ` 或零的报警、阈值相等、带内及选项并列。正常图按 `No` 计正确，报警率则仍按 `Yes` 比例定义，便于和可见异常的召回及原始分数漂移并看。
- **先配对，再平均**。同题、同图、同种子计算各臂分差、错转对、对转错和四格转移。随后取种子 42、43、44 的均值，每个视角在一道题型内贡献一次。转移数以视角为单位，可以含小数。正确率、净差、报警率和区间以比例记录，乘 100 得百分点。保留率按原臂正确数作分母，挽回率按原臂错误数作分母，各臂无效输出由有效率读取。类别宏平均对有结果的类别等权。
- **区间**。配对差在类别内重抽实物 2,000 次，固定随机种子 42，同一实物的全部视角和所有对比臂一并重抽。每项点估计为视角均值，区间取两端 2.5% 和 97.5% 分位。所有类别各只一个可用实物时区间留空。区间为逐项描述值。自动题的结构、关系与指定缺陷题加结构题的同图联合指标在 `question_gaps` 记录，继续依赖人工真值。
- **初次与重放**。初次的输出变化、选项并列、阈值翻转或进入校准带触发重放。用同一路径的初次及三个重放检查生成 ID、原串、两种解析、选项赢家集合、固定阈值及零阈值报警变化。任何一项变化记为不稳定。稳定性视角须三种子的对应对比臂均稳定且已完成所需重放。稳定样本与初次样本完全相同时，`stable` 为 `null`，以 `sensitivity_n` 确认分母。样本全被排除时 `stable.n` 为 0。
- **共同分母**。`available` 记录可实施的视角和已得到配对读出的视角。`common-selectors` 在实际纳入的选择器之间取同视角交集，且初次和稳定性估计各用共同的完整交集。有具体剂量或交换范围时，还要求逐种子的比较范围一致。`matched-visible-normal` 取同一配对中两侧都合格的交集，分别给可见异常和正常图结果。

## 对比和结果文件

| 文件 | 内容 |
| --- | --- |
| `baseline.jsonl` | 各选择器和预算的原短集减 Full，报告四格、间隔、报警、类别与面积层。 |
| `effects.jsonl` | 匹配臂、编辑起点参照及缺陷增删对 Full 的补充比较。匹配差以目标操作减普通格操作。删目标的负向结果表示移除后变差，删高相似背景的正向结果表示移除后改善。 |
| `coverage.jsonl` | 实际纳入视角、冻结设计分母、计划覆盖、三种子均编辑合格数、排除原因、两侧配对及所有选择器共同合格数。排除原因可重叠。 |
| `matching.jsonl` | 按实际保留行数、交换数及剂量分层。匹配差取绝对值后先在种子内汇总，再按视角汇总。覆盖率按映射网格上的掩码面积估计，正常侧使用配对异常的几何来源。 |
| `directions.jsonl` | 各方向均可比较的共同视角。列缺陷补入和移除、背景固定预算移除和加回，以及固定预算移除、Full 删行、短集加行三者。逐项标出预设符号，按视角统计全部支持和任一反向。 |
| `replays.jsonl`、`replay-details.jsonl.gz` | 按题型及可见性累计重放覆盖和变化计数。压缩明细保存每条重放路径的初次和重放间隔、未舍入分数及阈值结果。 |
| `baseline-cases.jsonl.gz` | 两种方向的 Full 与短集主生成分歧，以题号和路径连回原始收据，用于案例核查。 |
| `summary.json` | cohort、代码、冻结校准数值、题单缺项、统计参数和生成表的文件哈希。原始运行与校准文件的收据由包装器保存。 |

剂量表给 `M`、实际参照数量、按原 K 归一化的比例及最低剂量是否为真实零。各图比较最低剂量至更高剂量，并列相邻阶和原短集。种子间剂量范围变化的视角计入覆盖，固定剂量表采用相同范围。四臂保留全部单臂值，并计算 `both − d − c + neither`。Full 删行按 `N−m`、短集加行按 `K+m` 各自分层。Full 删行复用的路径共用同一证据。正常图的 D 为匹配相机网格上的假干预，样本状态仍为正常。自动 B 的结论限于高相似代理和被编辑的视觉行。

压缩明细与原始推理收据保留在执行端。正文引用冻结对比、完整分母、配对区间和来源定位。

## CPU 验证

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 taskset -c 105-107 \
  "$PY" -B -m unittest discover -s tests -p 'test_effects.py' -v
```

## 运行设计组与复核组分析

在 E002 目录加载 `source ../E003-real-iad-scorer/env.sh` 并执行 `cd "$E2"`，使用 `diagnostics.receipts` 重读全部成功收据。每种统计独立核验所有输入，输出新目录和 `evidence.json`。设计组三种起点的主分析命令如下。SHA-256 从既有冻结记录读取，`design_runs` 与 `e001_runs` 为每行一个完整作业 ID 的清单。

```bash
for mode in effects matchcheck power
do
  CUDA_VISIBLE_DEVICES='' "$PY" -B -m diagnostics.receipts \
    --runs "$design_runs" --e001-runs "$e001_runs" --scope all \
    --calibration-sha256 "$calibration_sha" --final-sha256 "$s0_final_sha" \
    --analysis "$mode" --output "$analysis/$mode"
done
```

[较严匹配](MATCHCHECK.md)重算固定子集效果。[功效推算](POWER.md)只允许使用原设计样本。复核只执行 effects 和 matchcheck，换成复核作业清单与新目录，移除 `--e001-runs` 并追加 `--panel "$review_root" --panel-sha256 "$review_sha" --prelock-sha256 "$prelock_sha"`。复核先核对[预登记](REVIEW.md)及其代码与证据摘要。Uniform 快检用 `--scope quick --selectors uniform`，省略 S0 终点参数。快检只查流程。

### S0 选模重叠的敏感性分析

`local-measurement`　原设计组 96 对共 192 件，其中 1 件正常实物也属于选取 S0 检查点的 512 个设计视角。此项交集位于开发侧，详见[冻结题单](QUESTIONS.md)。在三起点正式读出之前，另登记一项敏感性分析，去掉该实物与固定的同品类、同机位配对伙伴。主表仍用所有 96 对。

[收据复算](diagnostics/receipts.py) 在开发组的完整命令上将 `--analysis effects` 换成 `--analysis disjoint`，指定新目录。全量逐题校验及 E001 回读仍覆盖 192 件，统计只用其余 95 对、190 件。所有臂、种子、提示、匹配规则与判据不变。按原设计锁计算的覆盖分母仍是每侧 96 件。可比列用同一视角条件的配对估计，位置题另标无真值数。该输出不能代替揭封前规定的全量证据。
