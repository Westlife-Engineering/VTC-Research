# Real-IAD 自动题 CPU 评分

按[共用评估 §1–3](../MLLM-EVALUATION.md)和[冻结题单](../E002-defect-context/QUESTIONS.md)执行。`real_eval.scoring` 读取成功完成的 E001 `real_eval.quality` Run，以及独立正常校准组和 E001 设计组的锁定题单。题目原文、答案和图像元数据通过 `question_id` 与变体对齐。聚合表只保留分母、统计量和配置。逐题生成、原始文本、逐图选集和 Run 文件路径留在执行端。

## 运行

在 gpu41 的本实验目录执行。每个 `--run` 接受 E001 `real-jobs` 下的 Run ID 或明确的 Run 目录，可重复。也可用 `--run-list` 指定 UTF-8 清单，每行一个 ID 或目录，支持空行及以 `#` 开头的行。相对目录按清单所在目录解释。每次使用新输出位置。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
CUDA_VISIBLE_DEVICES='' taskset -c 73-75 "$PY" -B -m real_eval.scoring freeze-calibration \
  --run-list "$CALIBRATION_RUNS" --output "$CALIBRATION_JSON"
CUDA_VISIBLE_DEVICES='' taskset -c 73-75 "$PY" -B -m real_eval.scoring score \
  --run-list "$QUALITY_AND_CONTROL_RUNS" --calibration "$CALIBRATION_JSON" --output "$SCORE_DIR"
```

先核验 Launcher 回执、退出状态、冲突状态、产物摘要、冻结清单、请求顺序、投影、实际网格、K、首次选项顺序和生成长度。清单内重复结果会中止。校准命令接收校准 Run，评分命令接收原题和对照 Run。快检、其余设计图和全设计组分别记为 `quick`、`rest`、`design`。全设计组的同组合同档统计在完整覆盖后输出，`quick` 嵌套在其中。覆盖表保留部分结果实际分母。每份 CSV 小于 1 MB，必要时按同一表头拆分。JSON 登记输入回执哈希、评分程序哈希和表名。

## 正常校准

`threshold` 是独立的 240 件校准实物首次 `s = log P(Yes) - log P(No)` 的第 228 小值。类别各 10 件，C1–C5 各 48 件。所有臂用 Full、672²、末位投影给出的同一阈值，严格 `s > threshold` 报警。独立零阈值也使用严格大于。每图三次读出的 `max(s) - min(s)` 的第 228 小值冻结为 `noise_band`。临界带含端点 `abs(s - threshold) <= noise_band`，用于诊断。冻结 JSON 保存三次越线与恰等的计数。E002 可复用 JSON 顶层的 `threshold` 与 `noise_band`，并在证据锁登记该文件 SHA-256。

## 表与分母

| 表 | 内容 |
| --- | --- |
| `coverage` | 原题和各对照的已收、锁定应有及完整性。对照另记有原题 Full 的题数。 |
| `quality`、`quality-by-category`、`quality-by-semantics`、`confusion` | 真实生成准确率与无效率，分可见缺陷、正常与缺陷面积小于 0.25% 的微小切片。准确率以全部已收合格题为分母，无效生成计错。主解析只接受首尾空白后的合法单字母或大小写无关的 Yes/No。敏感性解析额外接受末尾一个句点。逐产品类、逐真值概念及混淆各报分母。类型和定位另计选择有缺陷概念及选择无可见缺陷的次数。 |
| `binary`、`binary-rank` 及逐产品类表 | 原生生成、句点敏感性、共同阈值、零阈值各自分母与混淆格。无效原生输出既不贡献真阴性，也不计作明确 Yes 误报。连续分报 AUROC 和按并列分组计算的 AP。微小排序切片纳入有同组正常图的微小缺陷图和其配对正常图。类别宏平均对有定义的类等权，并给出参与类数。 |
| `paired`、`paired-by-category`、`paired-alerts` | 同题对同投影 Full 与 DivPrune 的错转对、对转错、净变化、参考正确保留率和分母。选格方法与同档 DivPrune 比较。四个缩图与两个 DivPrune 档分别比较，使用实际网格和 K。二元另外统计新增和消失的明确报警，以及共同阈值翻转靠近临界带的计数。 |
| `projections`、`selector-agreement` | 双投影逐题核对选集、输入与位置、完整首 logits 哈希、选项 logits 差、首 ID、完整生成及解析差异。VisionSelector 实现对照另列同档选集 Jaccard 与选序变化。完整词表记录相等性证据，幅度由保存的选项 logits 算出。 |
| `controls`、`controls-by-category` | 纯文本、换图与重排跟随对应输入答案的比例，同时保存原题键命中次数。换图的 `original_truth_correct` 按原图答案计分，`after` 按换图后的答案计分。重排沿用相同语义，原题键命中对应继续选旧字母。另列无效、换答、同字母、同概念、两边均答对及相对原题答对条件下的结果。 |
| `manual-missing` | 关系、结构、同图联合及全部适用任务均正确率仍缺人工真值，保留缺失状态。 |

配对区间以类别分层按实物整簇有放回重抽 2,000 次，采用 95% 百分位区间。换图的同一配对含两个相互作为输入的实物，重抽时绑定两个方向。无一类别存在可替换簇时，给点估计和分母，区间留空。这一规则尤其会影响 8 图快检。准确率直接按题计，重抽保留同一实物的全部已纳入题。条件比例同时给参考答对分母。自动题结果用于设计，联合验收待人工题和独立复核。
