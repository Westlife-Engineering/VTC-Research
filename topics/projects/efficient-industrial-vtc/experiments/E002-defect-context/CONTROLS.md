# E002 · 封存复核的 Full 问答对照

本接口用于自动二元、类型和象限题。对每道原题用 Full 运行纯文本，同品类同机位的配对图换图，以及选择题的选项重排。换图沿用原题面和选项顺序，按配对图答案计分，同时保留沿用原图答案的比例。选项重排沿用原图和正确概念，核对是否跟随新字母。无适用换图答案时沿用冻结的缺口记录。

运行只读封存目录中摘要锁定的请求字段，检查独立登记的预锁定摘要、题单摘要、证据文件摘要和 Full 校准。每条请求独立生成，使用 E001 同一宿主、672² 图像与 `last` 投影。对照不使用编辑索引，使用相同生成为止条件。输出包含 launcher 回执、请求协调记录、完整生成 ID、原始文本、首位选项 logits、输入和视觉特征摘要。

## 封存运行

已在 CPU 合成样本验证三类题的请求、运行记录、配对计分和篡改检查。以下为通用模板。真实复核的 1,496 次请求由[一份 Full 对照作业](results/runs/20261221T105612Z-gpu41-0bcc4ab6e3e348e89b36f9e6f65bb7e7.json)完成。使用与原始 E002 干预运行相同的 `REVIEW_ROOT`、`REVIEW_SHA`、`REVIEW_PRELOCK_SHA` 和 `CALIBRATION_SHA`。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
"$PY" -B -m real_eval.job "$GPU" E002 "$TAG" diagnostics.controls \
  --panel "$REVIEW_ROOT" --panel-sha256 "$REVIEW_SHA" \
  --prelock-sha256 "$REVIEW_PRELOCK_SHA" --calibration-sha256 "$CALIBRATION_SHA" \
  --index "$SHARD" --total "$REVIEW_SHARDS"
```

单分片使用 `--index 0 --total 1`。分片按实物配对调度。运行结果写入 launcher 指定的 `REAL_OUTPUT`。

## CPU 配对计分

`ORIGINAL_RUNS` 和 `CONTROL_RUNS` 各放一份运行 ID 清单，每行一个 ID。前者对应同一封存题单上以 `diagnostics.runner` 完成的全部干预分片，后者对应上述对照分片。评分器要求两份清单各自完整覆盖题单，核对退出记录、数据和代码摘要、请求顺序和分母。换图必须使用配对图的 Full 视觉特征摘要，题面和位置摘要与原题相同。重排使用原图 Full 视觉特征摘要并改变题面摘要。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 taskset -c 97-98 \
  "$PY" -B -m diagnostics.controlscore \
  --panel "$REVIEW_ROOT" --panel-sha256 "$REVIEW_SHA" \
  --prelock-sha256 "$REVIEW_PRELOCK_SHA" --calibration-sha256 "$CALIBRATION_SHA" \
  --original-runs "$ORIGINAL_RUNS" --control-runs "$CONTROL_RUNS" \
  --output "$CONTROL_SCORE"
```

JSON 按题型、可见性、缺陷面积及品类报告配对分母、原题和对照各自正确数、两向变化与无效数。换图使用匹配实物对重抽，其他对照按实物重抽。主生成规则只接受合法单字母或完整 Yes/No，额外容许一个英文句点的敏感性单列。二元题共同阈值与零阈值分别报告。用与原题成对的换图、重排及纯文本结果解释视觉证据，按预先冻结的判据记录切片能否支持干预解读。

## 两批实测

`local-measurement` · 2026-12-21。每批 Full 读同题原图及纯文本的严格生成。更换同视角正常与可见图时，分别核对命中新真值及原真值的次数。重排分母只计可见实物中原题答对且正确字母确实换位的题。无唯一象限的 10 对不进入换图定位对照。各计数的分母不同。

| 批次与题型 | 可见原图 → 纯文本 | 纯文本差 [95% 区间]，百分点 | 换图新真值 / 旧真值（总数） | 换入可见图命中 | 换入正常图命中 | 重排新字母 / 旧字母（总数） |
|---|---:|---:|---:|---:|---:|---:|
| 设计类型 | 11 → 0 / 96 | −11.46 [−16.67, −6.25] | 104 / 72（192） | 12 / 96 | 92 / 96 | 10 / 1（11） |
| 设计定位 | 24 → 0 / 86 | −27.91 [−36.05, −20.93] | 105 / 50（172） | 26 / 86 | 79 / 86 | 18 / 1（24） |
| 复核类型 | 8 → 0 / 96 | −8.33 [−13.54, −4.17] | 99 / 75（192） | 9 / 96 | 90 / 96 | 4 / 0（8） |
| 复核定位 | 25 → 0 / 86 | −29.07 [−36.05, −20.93] | 107 / 51（172） | 28 / 86 | 79 / 86 | 20 / 2（25） |

四行都满足[预设的三个信号](review_hypotheses.json)。这支持题型层面的视觉依赖迹象。换入正常图时更容易答对，尤其在复核类型题，换入可见图后 96 题仅命中新图真值 9 次，仍选原真值 75 次。换图和重排都可能答为第三个选项，故新旧计数之和可小于总数。不能据此认定每个干预子集都能识别具体缺陷。

[核对表](results/decisions/controls-01.csv) · [控制详情](results/decisions/control-detail-01.csv) · [复核组命令与摘要](REVIEW.md#2026-12-21-复核收据) · [设计组原题](../E001-lightweight-routing/results/real-quality/quality.csv)
