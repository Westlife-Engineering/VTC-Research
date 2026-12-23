# Real-IAD 设计组视觉行干预清单

2026-12-20 · gpu41 CPU · `workspace-inference`。按 [E002 计划 §1–2](PLAN.md) 和[冻结题单](QUESTIONS.md)为每个视角生成原短集、成对干预和执行路径。输入来自 `~/vtc-runs/efficient-industrial-vtc/E002/real-design`。其 `summary.json` SHA-256 为 `23aef23296a2e2b0ec73b70846a14428c8dfc94c66ac2acdbcd7ab59b6cce256`，登记 24 类、96 个同类同机位实物对及 192 个视角。

## 构造和调用

`diagnostics.editplan.build(root, image, mate, rows, selections)` 接收冻结设计记录中的两个配对视角、当前图原始的 FP32 merger 特征 `[576, 3584]`，以及 `{(selector, divisor): raster_indices}`。选择器键取 `uniform`、`visionselector`、`s0`，可传一个或多个。每个起点分别传 `divisor=3` 的 192 行及 `divisor=8` 的 72 行。行号为 24×24 网格的升序原始索引。构造验证清单和原生掩码哈希，固定种子为 42、43、44。

| 字段 | 用法 |
| --- | --- |
| `case`、`pair`、`cohort_sha256`、`code_sha256`、`image_sha256`、`feature_sha256` | 绑定冻结视角、配对、设计清单、代码文件、解码 RGB 和原始视觉特征。特征哈希基于按 C 顺序排列的小端 FP32 字节。 |
| `starts`、`regions`、`pools` | 记录每个原短集路径、各区域的已选与未选数量、掩码比例、D/C/R 及背景代理排名和候选池。 |
| `unique` | 路径 ID 到行索引数组。`full` 对应 `null`。短集路径为 `r-` 加紧凑 JSON 行号数组的 SHA-256。同图、同题的相同行可共用一次初次推理。 |
| `trace` | 每个 `(selector, divisor, name, seed)` 一条。记录原因、分层、原短集和 Full 的路径、编辑起点、逐对匹配差、交换数 `m` 及各臂增删索引、实际目标与参照保留数。各臂行号用 `arms[*].path_id` 查 `unique`。 |
| `expand(plan)` | 逐条展开合格比较的逻辑臂、Full 和原短集。回填时按 `(view_id, question_id, path_id)` 找初次推理，再以 `(selector, divisor, name, seed, arm)` 关联比较。 |
| `denominators`、`aggregate(plans, selectors=...)` | 每图保留冻结设计分母。汇总按可见异常和正常、比较、预算、起点列三种子均可干预人数、计划视角占比、全设计组占比、缺测理由及各方法共同合格视角。按实际长度、交换数、析因行数及参照剂量列共同分母。对同类同机位的正负图另列两侧均可干预的实物对。 |

## 干预及证据边界

- **缺陷和假干预**。可见图按原生掩码非零前景映射 D，以每格覆盖比例降序、行号升序确定优先级。`defect-add` 共用移出行，`defect-remove` 共用补入行。正常图的真实掩码为零，D 用对应异常图同机位网格和同一覆盖优先顺序。两者均登记几何来源和覆盖，正常图单列 `paired-view-grid-without-part-registration` 敏感性。
- **参照剂量**。`context-dose-near1` 和 `context-dose-near2` 固定 D、R 和另一层邻域。已选参照优先使用可匹配背景替换。匹配不足的已选参照锁在共同底集。`dose-{j}` 中的 `j` 为放回的已匹配参照格数，`dose_offset`、`true_zero_dose`、`locked_context`、`actual_doses` 及比例给出实际剂量。不同 `M` 或不同实际剂量向量的视角分层汇总。`varying_scope` 登记三个种子均能构造、实际比较范围有变化的视角。
- **四臂析因**。`factorial-near1` 和 `factorial-near2` 用相同底集及互斥的 D 和当前参照圈槽，另一个参照圈固定。每个因素的槽数是当前已选行数和 1 两者取大，两个因素合计上限 4。任一因素的缺席臂须清除该因素全部可编辑行。保护冲突、超过上限或匹配不足均记录缺测。`factor_rows` 登记实际 D、C 的剂量。
- **疑似干扰**。B 候选来自普通格的平均余弦相似度最高四分位。对照按边缘位置、离 D 的距离及特征范数分层，在同层匹配相似度严格更低的普通格。`background-remove` 和 `background-reverse` 固定 K，`background-full-remove` 比较 N−m，`background-short-add` 比较 K+m。Full 删行在同一视角和种子下跨方法、预算共用。代理只检验被改动的 merger 行。
- **人工证据缺口**。当前使用自动代理，`R` 登记为空列表。远处部件、人工确认的正常格、关系题、正常结构题和同图联合正确率分别依赖人工标注。远处剂量和析因仍占清单分母并登记 `missing-part-annotation`。

## CPU 验证

以下命令在实验目录完成，46 项通过，包含锁定掩码、正常几何顺序、目标和参照槽上限、真实零剂量及其偏移、Full 子流复用和清单展开。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 73-75 \
  "$PY" -B -m unittest discover -s tests -v
```

CPU 快检覆盖冻结 `quick_pairs.jsonl` 的 4 对、8 张图，使用锁定的真实掩码及种子 20261220 的随机 FP32 特征和随机起点。1,872 条比较记录可展开为 5,964 条逻辑臂，共 2,763 条去重后图内路径。摘要位于 `~/vtc-runs/efficient-industrial-vtc/E002/tmp-edit/editplan-smoke.json`。该记录只支持清单构造与接口完整性检查。
