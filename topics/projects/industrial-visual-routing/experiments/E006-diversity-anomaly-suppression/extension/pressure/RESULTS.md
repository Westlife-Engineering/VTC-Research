# P22　哪些同预算组合可以同时超过各压缩对照

2026-12-18 北京时间。gpu41 本地测量与复核（local-measurement），使用 [P22 计划](PLAN.md) 和同一批已测语言分。以下均为看过测试集后的探索。每个方案按固定规则从 576 行选 192 个原行，保留位置，查询图一次作答。所有对照的移植范围和额外计算见[原 12 项](../compression/RESULTS.md)与[新增 12 项](../challengers/RESULTS.md)。这些对照包含原论文方法的本地移植、变体和工程控制。完整 576 行 D 与两个直接视觉检测器另列参照，不参与压缩排名。

**有方案能超过每一个单独的压缩对照，但还没有同一方案同时超过这 24 项。** 逐项看，过关方案最少的 PA_soft5、DP_question、PC_MAP_5 分别有 117、127、137 个标签通过。对 AP192（AnoPrune 查询排序移植）有 1,691 个通过。对原 12 项同时通过的 26 个标签来自 P4 的 4 个、P9b 的 6 个和 P20 的 16 个，其中 18 组输出不同。高风险样本和低风险样本换用不同参数值得继续做。尚不能从这批实验保证跨产品优势。

## 三库交集

对同一参数逐产品正常校准。VisA、MVTec 的微小检出必须严格更多，误报不能增加，宏 AUROC 不能下降。KSDD2 要求宏 AP 严格更高。微小检出 / 误报为图数，AUROC 与 AP 以 % 表示。所有判定按未舍入值。AP 是平均精度，AP192 是方法名。

| 对照组 | VisA 单独 | MVTec 单独 | 两库交集 | KSDD2 单独 | 三库交集 | 三库输出去重 |
|---|---:|---:|---:|---:|---:|---:|
| AP192 | 16,759 | 6,166 | 1,895 | 26,617 | 1,691 | 1,485 |
| 原 12 项 | 5,456 | 266 | 32 | 14,449 | 26 | 18 |
| 全 24 项 | 248 | 36 | 0 | 14,449 | 0 | 0 |

[全方法与家族分解 · gpu41](results/README.md#f3934) · [对照实测](results/grid/controls.csv) · [各项要求](results/grid/envelope.csv) · [跨库通过图](results/grid/figures/transfer.svg)

共 37,395 个方案标签，按三库六个分区逐图 FP64 原始分数的签名去重后 33,184 组。相同输出仍可能选择不同视觉行。逐列按 `index` 连接 [清单 · gpu41](results/README.md#f3929) 与 [共同胜负 · gpu41](results/README.md#f3920)，两者分片均为 00 至 02。`first` 是同分的首索引，`mask` 的位序按 `controls.csv` 逐库取 24 行，1 表示对该项三库通过。逐库 `quality_00…03` 和 `check_00…02` 给出指标和敏感性，目录为 [VisA](results/grid/VisA)、[MVTec](results/grid/MVTec)、[KSDD2](results/grid/KSDD2)。另 3 个参照占用索引但不进入分母。

## 同时过 22 项和最接近全过是两件事

| 方案 | VisA 检出 / 误报 / AUROC | MVTec 检出 / 误报 / AUROC | KSDD2 AP | 未过的对照 |
|---|---:|---:|---:|---|
| AP192 | 299 / 55 / 77.96 | 69 / 17 / 89.74 | 45.51 | 比较基准 |
| P4 CT4153 | 320 / 40 / 81.43 | 79 / 14 / 91.39 | 55.37 | DP_question、CA_res |
| P4 CT4411 | 304 / 39 / 80.82 | 79 / 14 / 90.90 | 55.92 | DP_question、CA_res |
| P9b EL3181（同 P20 SW0120） | 317 / 42 / 81.11 | 83 / 14 / 92.57 | 53.57 | PA_soft5、DP_question |
| P20 SW1097 | 313 / 42 / 81.16 | 84 / 14 / 92.79 | 53.61 | PA_soft5、DP_question |

全过要求 VisA 至少 300 / 至多 40，宏 AUROC ≥78.7573%，MVTec 至少 80 / 至多 12，宏 AUROC ≥90.8445%，KSDD2 AP >52.41587%。这些是不同对照的限制，不能合成一个实测系统。CT4153 的 MVTec 检出与 CA_res 同为 79，误报比 DP_question 多 2。EL3181 和 SW1097 则都在两库各多 2 次误报。

保留所有非误报判据时，额外容许误报的[最小组合 · gpu41](results/README.md#f3928)如下。只用它量化距离，未放松通过标准。

| VisA / MVTec 额外误报 | 见证 | 两库检出 / 误报 | KSDD2 AP |
|---|---|---|---:|
| 0 / 3 | SW0692 | 313 / 40，83 / 15 | 55.44 |
| 2 / 2 | SW1097 | 313 / 42，84 / 14 | 53.61 |
| 3 / 1 | SW0134 | 313 / 43，81 / 13 | 53.41 |
| 5 / 0 | EL4012 | 307 / 45，85 / 12 | 53.89 |

![等预算方案与最小额外误报](results/grid/figures/frontier.svg)

## 正常样本和产品影响

[敏感性表](results/grid/stability.csv)中，1,691 个超过 AP192 的标签有 233 个在两库逐一删除任意产品后仍通过，503 个经双方阈值同步加减 $10^{-6}$ 仍通过，1,636 个在两库测试集 5% 等误报插值处微小召回仍更高。三个诊断都满足有 111 个，去重后 98 个。双方独立扰动的九种配对全部通过为 0。对原 12 项，三项诊断分别为 0、4、25。测试集插值仅比较排序，实际判定使用正常校准阈值。

- 对原 12 项的 18 组不同胜者，[逐产品移除](results/grid/profiles.csv)在 VisA 的 216 个比较中有 36 个失败，24 个只差误报，11 个只差微小检出，一个两项皆差。MVTec 的 270 个比较有 78 个失败，42 个只差误报。去掉 transistor 有 15 个失败。M、F、R 依次标明检出、误报和排序失守。
- 18 个胜者共同误报的正常图在 VisA 有 11 张，其中 pcb4 有 5 张。MVTec 共同误报 6 张。两库各有 10、5 张对全部 18 个胜者都在阈值扰动带外。各有 5、2 张也是全 24 个对照的共同误报。仅调小阈值扰动难以解释这些样本。按图编号哈希和方案位图见 [VisA · gpu41](results/README.md#f3903) 和 [MVTec](results/grid/MVTec/alerts.csv)。
- 净差小仍存在双向换图。SW0692 相对 DP_question 在 MVTec 新误报 9 张、消除 6 张。新误报中仅 2 张在任一方阈值 $10^{-6}$ 内。CT4153 在 VisA 相对 DP_question 新增 23 张、消除 31 张。见 [MVTec 切换 · gpu41](results/README.md#f3901) 和 [VisA 切换 · gpu41](results/README.md#f3917)。优先检验高低分支本身的正常分数位置和选择内容两方面，保留空间覆盖与档宽选择的可能性。

## 不确定性与连续边界

CT4153 对 AP192 的逐项 95% 配对区间，VisA 检出 +21 [2, 48]、误报 −15 [−29, 4]、宏 AUROC +3.47 [2.15, 4.85] 点，MVTec 检出 +10 [−4, 18]、误报 −3 [−13, 6]、宏 AUROC +1.65 [0.39, 2.71] 点，KSDD2 AP +9.86 [5.82, 13.55] 点。逐项区间受事后选择影响。每指标 897,480 对比较同时校正后，VisA 微小检出差区间扩大为 [−46, 88]。另以七个方向分配单侧错误率时，VisA 检出有 53 个标签仍高过全对照最高值，七项均满足为 0。参见[全族半宽](results/grid/bands.csv)、[单侧计数](results/grid/directions.csv)及三库 `focus.csv` 和 `focus_products.csv`。自适应多轮设计还需新的独立样本检验。

[连续复核](CONTINUOUS.md)覆盖 P13 预定义的 56 条路线共 1,443,168 个共同阈值状态。超过 AP192 的有 26 条路线、43 段、18,735 个状态。超过原 12 项和全 24 项的共同状态均为 0。该结论只覆盖这些端点和触发规则。KSDD2 按同分块精确核算消除了 34 个网格点对 AP192 的舍入假胜。上述有限网格另复核 2,012 个近等比较，胜负未变。重复路线和密集断点都不能当独立证据。

## 复验与资源

签收印记 `5ea7928140942134077d30012d19d17ba2097d6aac367f4c768c456cd6233f01`。[输入回执](results/grid/sources.csv)列出三库每个来源及摘要。原始统计在 `.tmp/e006/runs/<directory>/batches/`，日志在 `.tmp/e006/extension/pressure/`。三库各 195 片，正式重抽分片进程 CPU 时间合计 6.489 核时，未计准备、发布与复验。复用原始模型分数，无新增 GPU 调用。2,000 次按组配对重抽和校准全部复算，三库 `verify-*-01.rc` 为 0。原始测试、签收和图表明细见同目录日志。使用 E006 的 `runtime.sh` 切到 `$E6/extension/pressure` 后，在 tmux 中执行。

```bash
set -e
run_p22() { "$PY" -B -u ../operations/control.py run "$@"; }
run_p22 study.py check
for d in VisA MVTec KSDD2; do
    run_p22 study.py "$d" --workers 12 --verify
done
run_p22 point.py --verify
for d in VisA MVTec KSDD2 combine; do run_p22 post.py "$d" --verify; done
run_p22 alarm_audit.py --verify
run_p22 profiles.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" run_p22 charts.py --verify
run_p22 continuous.py --verify
```
