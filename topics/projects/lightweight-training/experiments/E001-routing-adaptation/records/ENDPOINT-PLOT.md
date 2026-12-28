# DScale12b · 追加训练对旧题和复查各有什么影响

2026-12-28 · gpu41 · Tier 3 · CPU。[作图程序](../lt/endpoint_plot.py)只读经 [DScale12](SCALE-ENDPOINTS.md) 核验的六组完整导出。每条路径取首个固定复查步减去同一网络的起点，保留未入选的固定步，跳过只因选步而复查的点。共 40 条路径，MLP-512 和 Transformer-320 各 18 条，DScale8 另有 MLP-128 和 MLP-1536 各 2 条。

## 读图

**先看训练是否还在改善，再问换数据有何收益。** 固定 192 件训练旧题的候选交叉熵（CE）下降，说明这些旧题的拟合在两点间改善。再看另 576 件复查的 CE 和答题变化。即使两项 CE 都下降，也要查可见三问全对和召回能否同时改善，以及两类误报是否增加。四个计数是净变化，不能据此还原逐件改对和改错。单个时段无法判断是否已充分训练，需回看[其余端点](SCALE-ENDPOINTS.md)的学习曲线。

**数据扩充的增量要在同一研究、同一网络内看。** 例如在 DScale3，用换机位的变化减去等步原图重放的变化，可扣除共同起点和重放收益。换机位还可能改变参考照片和象限真值。每组 CE 短条按本组最大绝对变化缩放，颜色仅指单项指标的有利方向。单训练种子，开发组已重复使用，不跨组排名。各组原定主指标、配对区间及独立选步结果以原分析为准。

| 研究 | 起点 → 首个固定步 | 同组对照与边界 |
|---|---|---|
| [DScale3](SCALE-EVAL.md) | 384 → 576 | 原图重放、旧件换机位、新工件 |
| [DScale4](VIEW-EVAL.md) | 384 → 576 | 同图换路由、参考或选项。与 DScale7 一样，复用的 DScale3 对照只画一次 |
| [DScale5](LARGE-EVAL.md) | 672 → 1056 | 从 DScale3 新件分支续训。换机位后再换新正常件，新增工件只来自正常组 |
| [DScale7](AXIS-EVAL.md) | 384 → 576 | 原图半幅问题对改写。半幅由原标注推得。主读数为可见件象限 CE，图中为全组原三问平均 |
| [DScale8](RATE-SCALE-EVAL.md) | 384 → 576 | 使用 A7 选定的各网络学习率，分两区画出四网的新工件与原图重放 |
| [DScale9](BALANCE-EVAL.md) | 384 → 672 | 固定相同新件，旧图按产品配平或条件随机抽取。旧件身份随之改变 |

件次、题次含重复，每步 8 件、每件 3 问。每问送入语言模型的待检和参考视觉token 分别为 64 和 16 个。新工件、新待检图分别是累计去重计数的增量，不能相加。两列为零时，题面、参考或压缩输入仍可能不同。详见[训练账本](SCALE-COST.md)。

## 复算

在 E001 目录执行。先把 `ENDPOINT_SHA` 设为 DScale12 **验收时**记录的完整 CSV SHA-256，输出须为新文件。程序核对 172 行端点与分支、组内各网络的训练覆盖、三个面板的分母、共用检查点摘要及重复读数。面板身份由上游 [receipt](../lt/scale_endpoints.py) 锁定的清单摘要保证，汇总表不含逐件 ID。图内保留源表完整摘要，命令打印图的摘要。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 46-47 timeout 900 "$LT_PY" -B -m unittest discover -s tests -p 'test_endpoint_plot.py' -v
taskset -c 46-47 timeout 900 "$LT_PY" -B -m lt.endpoint_plot \
  --source results/scale_endpoints.csv --sha256 "${ENDPOINT_SHA:?}" --out results/scale_endpoints.svg
```

[四项合成测试](../tests/test_endpoint_plot.py)覆盖固定步差值、面板分母与缺行、共享权重与读数冲突、哈希及防覆盖。已用合成数据检查版面。正式图与来源摘要随 DScale12 完整导出验收。

## 完整图验收

2026-12-28 · local-measurement。[正式图](../results/scale_endpoints.svg)来自[六组主协议的 172 个候选位置](SCALE-ENDPOINTS.md)，两列网络区共 40 条训练路径。源表 SHA-256 为 `c680194ca0df1bc6b2824513759309a931b5c57a6ca416b7f5205397e7f9d0c0`，图为 `f2f5eeeca630d7d097870bf9ceaaaa6adc41bdf4be25f876603107b68017847f`。首次在 GPU41 上缩略预览时中文字体缺字。图中字段改用英文，中文释义见上文。重跑四项绘图测试并核对缩略图，数据与口径保持一致。Held CE 为复查损失，FP norm 和 FP invis 分别为正常与当前机位不可见工件的误报数变化。
