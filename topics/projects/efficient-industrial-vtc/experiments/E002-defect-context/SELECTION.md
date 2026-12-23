# E002 · 压缩后还留着哪些格

[答题与干预](REPORT.md) · [题单](QUESTIONS.md) · [配对方案](EDITS.md) · [几何和答案交叉计数](diagnostics/selection_audit.py) · [网格绘制](diagnostics/selection_figures.py)

2026-12-21，gpu41，Tier 3，`local-measurement`。从已核定的原始问答记录事后复算，未改动问题、选格或模型。先导图按原题单顺序列出四件可见缺陷实物。另四件正常实物只用于配对和流程核对。这里没有按答对、答错或选格质量筛图。

![四个可见视角分别使用三种选择器和两档预算，黑框为真实缺陷所在格子。](results/quick-geometry/selected-grids.png)

**第 4 轮的逐格头在 192 行时保留了这四幅图的全部 29 个缺陷格。7B 对四道类型题仍全部答错。** Full 也答错这四题。共同阈值下的报警数则从 Full 的 1/4 变成逐格头的 3/4。知道有异常、能够分类和能够定位要分别测量。四例只能展示现象，不能估计跨图收益。

| 起点 | 行数 | 至少一格 | 全部保留 | 逐图平均格召回 | 类型答对 | 定位答对 | 共同阈值检出 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 576 | 4 | 4 | 100% | 0 | 1 | 1 |
| Uniform | 72 | 0 | 0 | 0% | 0 | 0 | 0 |
| VisionSelector | 72 | 3 | 0 | 30.42% | 0 | 1 | 1 |
| 逐格 S0 | 72 | 4 | 3 | 97.50% | 0 | 1 | 3 |
| Uniform | 192 | 3 | 0 | 28.33% | 0 | 1 | 1 |
| VisionSelector | 192 | 4 | 1 | 57.64% | 0 | 2 | 1 |
| 逐格 S0 | 192 | 4 | 4 | 100% | 0 | 1 | 3 |

分母每项均为四张可见图。Uniform 沿用[旧版等距法](../E001-lightweight-routing/FALLBACK.md)，当多个矩形同样满足精确预算时取水平行数最少者，在 24×24 网格上分别只选三行或八行。E001 的 [Balanced 对照](../E001-lightweight-routing/REPORT.md#real-iad-设计组的回答与报警)在两个空间方向采样。不能把先导没命中归因于所有免训方法。逐格 S0 用训练侧掩码学习，VisionSelector 使用另一套监督，两者与 Uniform 并非同数据、同训练成本。

## 统计口径

- [格级覆盖](results/quick-geometry/coverage.csv)将有任一像素相交的格记为 D。按每图计算命中、完整保留、格召回及留存掩码面积比例，另给类间等权均值。列 `d`、`c1`、`c2`、`other` 分别为 D、距 D 的切比雪夫距离 1 和 2 的两圈邻域及其余所选格的平均行数，四项之和须等于 K。正常图没有真实 D。逐图均值的配对单位为实物，按类别分层重抽 2,000 次，种子 42。先导每类只有一件，本表不画退化区间。
- [问答交叉表](results/quick-geometry/outcomes.csv)按 D 未命中、部分保留、全部保留分列。每档重新限制到该方法、该题型下有真值的图。初次回答进入分母，`stable_n` 为这对回答均通过既有重放规则者。`lost`、`gained` 分别是 Full 对而短集错及反向，`failed` 为短集答错或未检出的总数。类型和位置按严格生成计分，`both` 只指这两道自动题同时正确。`tau` 以共同阈值检出，不能抵充严格二元生成。分母零表示不可估。
- 全可见组与微小、其余两层分别报告。微小定义为原掩码面积严格低于 0.25%。不同选择器的条件子组会包含不同实物。条件计数仅作描述，检验输入行可用贡献需要进一步做同图等 K 的替换和随机对照。即使几何格全部移除，视觉塔输出仍可能含跨格信息。缺少人工结构真值，尚不能评定结构保持。

## 可复算凭据

先导与完整设计组嵌套。三起点 8 图作业为 `20261220T181442Z-gpu41-c0fdd6609cc54188b22cf41bc1e9f92f`，`exit.json` 的 SHA-256 为 `58a4f1f0f469ef13e177a048b48686ccedb013fbb068794b69e05665d4bdd758`。24 个独立题目，含干预的初次读出 7,845 次、重放 6,597 次。另有 56 次未缓存输出核对。Full、Uniform 和 VisionSelector 两档在 24 题上的首位指纹、选项 logits、生成 ID 和原始串与 E001 逐项相符。S0 的原始权重见[选模与重放](../E003-real-iad-scorer/VALGATE.md)。

在 gpu41 的 E002 目录启动，[字体和绘图环境](../E003-real-iad-scorer/CURVES.md#复算与复核)与 S0 一致。读取每份原始输出之前重验源记录和题单，重新从 PNG 计算网格并比对。原图、原始掩码、逐题记录均留在执行端。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES='' MPLCONFIGDIR="$IVT_RUNS/tmp/plot-env"
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
p="$IVT_RUNS/E002/analysis"
out=$(mktemp -d "$IVT_RUNS/tmp/check-selection-XXXXXXXX")
"$PY" -B -m diagnostics.selection_audit --scope quick --runs "$p/design-quick.runs" \
  --e001-runs "$IVT_RUNS/E001/scoring/design-v1-runs.txt" \
  --calibration-sha256 3ab65ab2c575d1b63607988017c2f3abe38bbd43bd711b6010fcbcd054097146 \
  --final-sha256 1c7644a088b819288b5350810f60edbe68c4a705fa7aa93efb1510682b893e67 \
  --receipts-evidence "$p/design-quick/evidence.json" \
  --receipts-evidence-sha256 9231ab17e0b70bb03be819fa4939deb65e5da0f91f675d7d09e7dd05d43ec918 \
  --fonts "$IVT_RUNS/provenance/plot-fonts" --output "$out/export"
for f in "$out"/export/*
do
    cmp "$f" "results/quick-geometry/$(basename "$f")"
done
```

[输出摘要](results/quick-geometry/evidence.json)与[边界测试](tests/test_selection_audit.py)覆盖选格是否重复、面积和格子计数是否混用、分母和转移闭合。完整设计组和封存复核组各自从对应的全量效果源重跑，不复用先导计数。

独立复核状态为 `verified`，限本次先导。直接从 8 个实物的作业压缩包和原掩码像素回算，18 行覆盖表和 288 行条件计数均吻合。另按 24 个小图逐格检查 13,824 处单元中心颜色。重跑文档命令与已发布文件逐字节一致。使用的[共享画图工具](../E003-real-iad-scorer/curve_figures.py) SHA-256 为 `35c780d20a78e36711cb210565cf93cfed56cc5ad3371ca7e3ed4ce743eb50fd`。

2026-12-21 扩展缺题核验。真实题单允许类型码冲突而保留二元和定位题。独立复核发现原选格汇总漏掉这个分支。现分别按每种真值的有效视角抽取结果，仅两种真值都存在时才计同图两题均对，二元题仍须齐全。加入合成单题与双题回归，图源分析入口随复核预锁。用原先导重跑，图像及两个 CSV 与原文件逐字节一致。旧证据 SHA-256 `4252f98ac045095ff00a0172b01d85e26b3c118d79ec2e71e261275d46dd626f` 在提交 `ed9f3a720c6e6660a615516677f9c5c76c5fcfaf`，仅选格分析程序摘要变化。现证据 `5c9616b3af7974e08ede2ccf23197e4713ecac64f1c59381796c7746643c1cf9`。
