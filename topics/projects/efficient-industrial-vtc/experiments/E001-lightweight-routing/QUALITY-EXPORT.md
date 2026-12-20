# E001 Real-IAD 自动题质量导出

在 gpu41 的 E001 实验目录执行。输入为 [CPU 评分](REALSCORE.md) 成功写入的目录。评分器 `E001.Real-IAD.auto-score.v1` 的 provenance 列出了 CSV 文件名以及运行、题单、校准和评分代码的摘要。文件锁另行登记这个 provenance 和所有已声明 CSV 分片的字节数与 SHA-256。导出从锁重新读取并验证每一份文件，使用已验证的字节解析，全部成功后才发布结果目录。锁记录的起点是执行端已有评分文件。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
quality_scratch="$(mktemp -d "$IVT_RUNS/tmp/e001-quality-export.XXXXXX")"
taskset -c 102-104 "$PY" -B -m real_eval.quality_export lock \
  --source "$SCORE_DIR" --output "$quality_scratch/source-lock.json"
taskset -c 102-104 "$PY" -B -m real_eval.quality_export export \
  --lock "$quality_scratch/source-lock.json" --output "$quality_scratch/export"
```

`provenance.json` 登记每个输入文件在 gpu41 的绝对 SSH 定位、字节数和摘要，以及每个导出分片的行数、字节数和摘要。`coverage` 保留 `quick`、`rest`、`design` 的原题与各对照的实收、应有及可配对数。`quick` 为 `design` 的子集，`rest` 是其余设计图。`design_bank_coverage` 单列 672² 的 AP192、P61-160510、merger-only 在两档与双投影的 12 个配置。摘要以 `missing`、`partial` 或 `complete` 表示观测覆盖，具体题数见 `coverage`。源评分目录、逐题原文、回答、图像、样本 ID、逐图索引和运行日志留在执行端。

| 表 | 读法 |
| --- | --- |
| `visual-budget` | 以组、输入边长、方法、投影联表。处理器实际边长为 merger 正方形边长乘 28。N 与 K 是同一待检图完整视觉塔后和选格后的行数。缩图保留该实际网格的全部行，`retained_of_full` 以同组同输入边长同投影 Full 的行数为分母。 |
| `quality`、`binary`、`binary-rank` | 原题分母、严格生成、末尾句点敏感性及两种独立二元阈值。另含明确报警格、无效输出、排序指标、分类宏平均、可见性及面积切片。比例采用 0–1。面积阈值及匹配正常图见评分协议。 |
| `paired`、`paired-alerts` | 逐题同组配对到 Full、Div 或指定实现，分别记录错转对和对转错、明确报警的新增和消失、配对分母、参考正确保留率及重抽区间。`ref_projection` 为空时参考使用候选所在投影。百分点评估字段用 `_pp`，空白区间表示评分器未给区间。配对结果沿用评分器输出的生成、共同阈值及零阈值规则。 |
| `projections`、`projection-effects`、`selector-agreement` | 汇总输入和选集的一致性、首位 logits 与答案变化。投影收益差只用两列皆达到锁定配对分母的 Full 对照，计算 `(候选−Full)末位 − (候选−Full)全序列` 的点估计。该派生量没有联合重抽区间。 |
| `controls`、`manual-missing` | 纯文本、换图、选项重排对照沿用相应输入的真值，并保留原题答案命中与配对变动。人工关系、结构、联合及全部适用题均正确率保留计分数与缺失原因。 |
| 逐类、语义与混淆细表 | 优先使用 672² Full 末位覆盖完整的设计组，其次是快检及其余设计组。覆盖都不完整时，按设计组、快检、其余设计组的顺序选首个已有质量表的组。逐产品质量保留严格生成的所有已有切片，逐产品配对保留 `slice=all` 的严格生成，逐产品二元格保留总体、微小可见和不可见切片的全部规则，排序保留总体和微小配对正常图。逐产品对照保留 `slice=all`。其余交叉切片可按 provenance 回读源表。 |

每个 CSV 分片不超过 900,000 字节。自动题结果支持开发组对照和质量诊断。正式验收需要独立复核以及关系、结构和联合真值。[共用评测](../MLLM-EVALUATION.md) · [E001 计划](PLAN.md)

## 开发组图表

[生成器](real_quality_figures.py)只接受 [21 个分片的冻结导出](results/real-quality/provenance.json)中的设计组、672² 基准、末位投影。按图表实际所需核对各源表摘要、配置全集、实际输入行数、读出分母、错转对和对转错。可见图定位 86 题，其他五个分组计数各 96 题。共同阈值看报警率，正常图的正向变化代表更多误报。二元 AUROC 在每臂全部 192 图上计算。缩图行标签是实际边长。图中未合并高分辨率、不同投影或计时样本。

从 E001 目录启动，复用 [S0 的画图依赖与两种锁定字体](../E003-real-iad-scorer/CURVES.md#复算与复核)。用 Git 中的轻量导出即可复画。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
export CUDA_VISIBLE_DEVICES='' MPLCONFIGDIR="$IVT_RUNS/tmp/plot-env"
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
out=$(mktemp -d "$IVT_RUNS/tmp/check-qa-XXXXXXXX")
"$PY" -B real_quality_figures.py --fonts "$IVT_RUNS/provenance/plot-fonts" --out "$out/charts"
for f in "$out"/charts/*.png
do
    cmp "$f" "results/figures/$(basename "$f")"
done
```
