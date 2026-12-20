# E001 同题质量与墙钟时间

主计时集从设计组冻结的 192 件实物、566 道原自动题中取 48 件、142 道题，正反各测一轮。快检为设计组内 8 件、24 道题。按题号、分辨率、臂和投影分别对齐每个可用方向与独立质量生成。质量按原自动题真值计分，延迟按内存 RGB 至最终输出 ID 的自然生成计时。前缀仅保留诊断覆盖，固定长度与分段套件用于各自的计时汇总。关系、结构和同图联合质量仍待人工真值。[计时抽样](REALTIME.md) · [质量评分](REALSCORE.md) · [导出](TIME-EXPORT.md)

## CPU 用法

从 [TIME-EXPORT](TIME-EXPORT.md) 的 `real_eval.timescore` 输出取 `summary.json` 及其核定的 SHA-256，指向原计时作业仍可读的执行端。质量清单沿用 `real_eval.scoring` 的实际 `--run-list` 格式，配合同一次评分生成的 `provenance.json` 及独立正常校准冻结文件。可重复提供质量清单。多份 `timescore` 源须按候选、投影与分辨率互不重叠，同一候选投影的多个分片在 `timescore` 先合并。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
scratch=$(mktemp -d "$IVT_RUNS/tmp/e001-timed-quality.XXXXXX")
taskset -c 105-107 "$PY" -B -m real_eval.timed_quality \
  --timescore "$main_summary/summary.json" "$main_summary_sha256" \
  --run-list "$IVT_RUNS/E001/scoring/design-v1-runs.txt" \
  --quality-provenance "$IVT_RUNS/E001/scoring/design-v1/provenance.json" \
  --calibration "$IVT_RUNS/E002/calibration.json" \
  --output "$scratch/timed-quality.json"
```

复核快检时用 `--scope quick`、快检 `timescore` 摘要和 `quick-v1` 的清单与评分回执。高分辨率快检加 `--edge 1024`。输出为新的执行端 JSON。可按 `rows[]` 的 `candidate`、`projection` 和 `status` 读入表格。保留原始回答、逐题数组和 CUDA 证据文件于源作业目录。

## 结果字段

| 字段 | 口径 |
| --- | --- |
| `coverage` | 预定与已收分片、方向、题数及预定实物数。独立质量作业另给各臂在相应质量全组中的覆盖和几何对齐后的同题分母。主表期待四片正反齐全且执行计划相同。缩图计时范围随冻结锁登记。 |
| `latency` | 自然生成的 E2E、TTFT、生成长度、显存和实际网格。按方向及题型列出，两向按相同分片和同一计划合并。原始记录重算点值，配对区间取通过来源核验的 `timescore` 摘要。缺片的方向或合并统计使用其已收分母。 |
| `timed_quality` | 分向的计时生成，分正常、可见异常、二元、类型和定位。报告 Full 与候选准确率、无效数、正确性转移、净变化和分母，按条件另给区间。无效输出计错。 |
| `quality_run_same_questions` | 同一候选与同一投影的独立质量生成。分母取各已有方向中 Full 和候选均有独立记录、且两臂分别与计时几何相符的共同题集，每题仅计一次。原始生成相异仍保留在分母，并由对读字段计数。 |
| `forward_reverse`、`timing_vs_quality` | 逐臂核对共同题数、单边缺题、几何与选集、参考库摘要、原始回答、生成 ID、停止原因、首 logits 摘要、选项 logits、严格解析、答对状态及二元分数和共同阈值判定。只输出计数。 |
| `resize_one_vs_paired_full`、`quality_run_arm` | 冻结来源图为正方形，672 能被 28 整除，两条预处理路径均得 672² 并使用同一 Bicubic。逐题核对两向等尺寸缩图与各自同投影 Full 的网格、N/K、输入、视觉行、位置和读出。所有已收对照一致且有正反共同题时借用独立全尺寸 Full 质量。借用后仍与计时独立对读。 |

二值 `generated` 为严格的原生 Yes/No。无效输出分别列在正负例中，计入准确率分母。`common` 对两臂、两投影使用同一个冻结阈值，`s > threshold` 才判 Yes，等于阈值判 No。合并时延分母为两轮请求数，独立质量分母为对应唯一问题数。状态为 `paired-coverage-complete` 只表示同题覆盖齐全，计时与独立质量的生成差异见相应核对计数。

计时输入绑定摘要 SHA-256，重新核验 Launcher 回执与原始证据文件、冻结题单、同卡配对和健康状态。质量输入重验运行产物并与评分回执比对，二元阈值冻结文件摘要与评分回执一致。JSON 保留输入摘要与时序作业 ID 供执行端追溯。
