# P20b　只动最高风险档会怎样

2026-12-18 北京时间，gpu41 CPU，Tier 3。以下数值为 local-measurement，解释为 workspace-inference。继承[本轮协议](PLAN.md)，每个方案使用一个 192 行端点的一次真实回答。多轮反复使用相同样本，结论只限探索。

## 结论和反例

把四种视觉信号的最小值用在最高档，能改变异常与正常图的组成，最终回答收益强烈依赖库和端点表。门限 1 至 3 共 15 个位置等权，下面给原答 AP 的改变量与每库 20 对的 95% 同时区间，单位为百分点。都从四信号均值开始。

| 操作 | VisA | MVTec | KSDD2 |
|---|---:|---:|---:|
| Min4，只改最高档 | −0.47 [−0.73,−0.22] | −0.04 [−0.26,0.18] | +2.06 [0.22,3.90] |
| Min4，最高档至多降一级 | −0.43 [−0.69,−0.17] | −0.02 [−0.24,0.20] | +1.57 [−0.26,3.41] |
| 上项相对匹配正常参考降档数的单信号 | −0.38 [−0.64,−0.12] | +0.00 [−0.22,0.22] | +0.90 [−0.93,2.74] |
| U4，只改其余三档 | −0.36 [−0.62,−0.10] | −0.08 [−0.30,0.14] | +2.97 [1.13,4.81] |

[各项差](results/central.csv)、[仅偏移 · gpu41](results/README.md#f5669)、[去偏移 · gpu41](results/README.md#f5670)显示，KSDD2 第一行的仅偏移 +1.95、去偏移 +0.23，最后一行分别 +2.48、+0.10。它们是独立评分的对照，不能相加作唯一机制分解。高档与其他档变化的[差上差 · gpu41](results/README.md#f5687)各指标按 132 个对比成族，三库均无同时区间排除零。仍应保留随端点和样本变化的可能。

KSDD2 的 U4 第二、三档（从 0 起）实际都用 ADORE_SINGLE。两类信号各 33×9 个设定，共 594 个 cap 干预，383 个确实降档，0 个改变端点。VisA 12 个产品有 7 个、MVTec 15 个中有 8 个也复用最高两档的同一端点。Min4 在 KSDD2 则从 ADORE_SINGLE 降至 A3_mid_weight_0p75。相同的分档命令可能没有改变实际选行，因此必须同时看[端点表](../consensus/results/book.csv)和[每点实际换路数 · gpu41](results/README.md#f5675)。

## 跨库检测与稳定性

- 全部 [2,838 个候选 · gpu41](results/README.md#f5671)有 1,606 种[新增逐图选择 · gpu41](results/README.md#f5666)，另保留 P3。按[相同压缩对照](../compression/RESULTS.md)，VisA 有 759 个、MVTec 有 1 个通过全部 12 项，KSDD2 有 1,629 个 AP 高于所有对照。三库共同为 0。限定两个主库均严格超过 AP192、KSDD2 AP 又高于 PC_MAP_1 时有 9 种选择。例如 TT2317 为 330/46、93/17、54.85%，相应 AUROC 为 84.47%、94.42%、86.46%。它在 MVTec 的 17 次误报仍高于部分对照。KSDD2 的 8 张微小图未检出。
- TT2347 在 VisA 检出 372/722，误报 51/962。只比相同表与门限的基准多检 1 张，该配置在 VisA 也仅换过 1 张图的端点。TT2641 给 KSDD2 最高 AP 62.15%，这里 11 张图降档，其中 4 张为阳性，较原始均值四档 AP 高 1.23 个百分点，同时误报净增 3。开发 AP 第一的 TT2647 在测试为 61.24%。单一最高读数没有移除替代策略的依据。
- 在 t 为 1 至 3 且 g=0 时，均值门控的正常参考最高档为空的产品与门限组合有 VisA 45/180，MVTec 58/225，KSDD2 8/15。全部 [16,632 条频率记录 · gpu41](results/README.md#f5686)未发现边界并列造成的额外降档。匹配参考计数无法保证匹配测试计数，也不能排除小样本误差。

## 为何降下 7 张正常图却多报 14 张

KSDD2 从 MS1339、Min4、t=2 的 TT1093 改至只动最高档的 TT1094，高档由 79 张阳性、26 张正常变为 79 和 19。AP 只增加 0.021 个百分点。原阈值 −0.5 时，换回答使 35 个误报减少 1。新的正常校准阈值为 −0.5000000298023224，独立换阈值增加 15 个误报，交互为 0，最终为 49 个。15 个新增误报的原始分数全部没有变化。TT1104 同样发生，TT1105 匹配降档频次在该设定没有降任何测试图。按协议固定原数值和严格大于判决。事后[重校准四角核查 · gpu41](results/README.md#f5694)及[产品阈值 · gpu41](results/README.md#f5676)只用来解析变化。

这个现象也说明，先看误报再决定降档幅度可能过度依赖同分样本。后续应把档内排序、档间错位与重新校准拆开。保留一次真实回答的判定，用正常响应成分作机制对照。两个信号的图均列出完整的 33 档 t 和九种 g。

| 风险信号 | 各档相对基准 | 改变一致性要求 |
|---|---|---|
| MS1339 | [AP](results/figures/level_MS1339_ap.svg) · [误报](results/figures/level_MS1339_fp.svg) | [AP](results/figures/gap_MS1339_ap.svg) · [误报](results/figures/gap_MS1339_fp.svg) |
| 四信号均值 | [AP](results/figures/level_mean_ap.svg) · [误报](results/figures/level_mean_fp.svg) | [AP](results/figures/gap_mean_ap.svg) · [误报](results/figures/gap_mean_fp.svg) |

## 复算和纠错

协议 `daabe11497dc808144d4cc69abdffad8102003a4fdbd608846e39142e6479d20`。199 条见证均在七个分区复验，8,581 列的三库 240,268 个产品分数交由 scikit-learn 1.5.2 复算。[签收记录](results/receipts.csv)、[全表 · gpu41](results/README.md#f5672)、[区间 · gpu41](results/README.md#f5688)及[对照半宽](results/limits.csv)。第一次发布发现纠正误报的计数与去偏移的误报同名，汇总核对拒收。独立从三库逐产品重加 8,514 行对应的 AP、微小和误报差，均与签收估计一致。发布器改用 `corrected_false_alarms` 并在写入前拒绝字段冲突。第二次发布和字节复验通过，先前评估未改动。

加载上级协议环境后，本目录以 `"$PY" -B` 调用 `../operations/control.py run tier_replay.py replay --verify`、`../operations/control.py run tier_assess.py 数据集 --workers 8 --verify`，将末项替换成 `--mode audit` 做独立核分。对 `publish_tier.py`、`thresholds.py`、`charts.py` 各加 `--verify`，另有 `check_screen.py` 对 P20 的独立复算，三库全部比较与半宽相同。绘图与 audit 使用隔离环境。
