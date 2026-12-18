# P22　P13 连续阈值对照复核

2026-12-18 北京时间，Tier 3，gpu41 的 CPU 后处理。沿用 P13 的正常参考、实测端点、按产品校准、测试图、单次回答和质量指标。使用 P5 的原始签收质量表提供 12 个既有对照与 P5 的 12 个新增对照。P13 的 56 条路线由八个固定信号与七种端点选择组合。指标和计数来自签收结果的本地复核，属于 local-measurement。对同一批图选阈值属于事后探索。 [P13 方案](../transmission/PLAN.md) · [P13 回执](../transmission/results/paths.csv) · [P5 回执](../challengers/results/evaluation/VisA/receipts.csv)

## 判据与区间

每条路线将 VisA、MVTec 和 KSDD2 的库级断点取并集。以区间右端查询原来的阶梯表，精确覆盖等于断点的阈值。阈值轴的首段从负无穷延伸，末段延伸至正无穷。每条路线只用一个共同的阈值 $t$。VisA 与 MVTec 同时要求微小检出严格增加、误报不增、宏 AUROC 不降。仅 AUROC 使用绝对容差 $10^{-14}$。KSDD2 要求 AP 严格增加。逐一评估每个对照，同时评估 AP192、原 12 个对照和全 24 个对照三个门槛。组比较等价于同时满足各参照的约束，允许各指标的限制来自不同参照。 [24 项分库原始分数](results/continuous/references.csv)

在 AP 的近等边界，按原评分器定义从签收的 KSDD2 原始连续选路分数及固定对照分数回读，同分块在块尾计算精确率。若第 $i$ 块内有 $p_i$ 个正样本，块尾正样本累计为 $P_i$，块尾全部样本累计为 $N_i$，总正样本数为 $P$，则 AP 为 $\sum_i p_i P_i/N_i \div P$。用 $P$ 乘样本排名的最小公倍数作为公共分母，直接比较整数分子。离签收 AP 门槛 $10^{-12}$ 内启动这项核对，最终仍按严格大小比较。输出的 AP 分数保留 P13 原始浮点表示。 [AP 舍入影响](results/continuous/ap_roundoff.csv)

## 结果

56 条路线合计 1,443,168 个共同阈值状态。各库原生状态数分别是 800,328、407,760、235,192。表内所有状态数均按合并后的轴统计。由于断点来自输入和校准事件，状态数随断点密度变化。总宽是同一路线的通过区间宽度之和，聚合值再跨路线求和。

| 参照 | VisA 通过状态 | MVTec 通过状态 | KSDD2 通过状态 | 三库共同状态 | 三库共同路线 / 区间 | 共同网格点 | 共同总宽 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AP192 | 688,033 | 539,400 | 798,754 | 18,735 | 26 / 43 | 23 | 4.353326675 |
| 原 12 个对照 | 288,509 | 56,254 | 367,414 | 0 | 0 / 0 | 0 | 0 |
| 全 24 个对照 | 15,220 | 1,294 | 367,414 | 0 | 0 / 0 | 0 | 0 |

相对 AP192 三库共同通过的状态中，VisA 微小检出 300–370 张，MVTec 为 77–96 张，KSDD2 AP 为 45.5254%–56.5068%。最宽连续区间来自 MS1266/S，$t \in (1.5641261117676517,\ 1.9564778273388683]$，宽 0.392351716。全 24 项下，VisA 有 14 条路线共 40 段通过，MVTec 有 3 条路线共 3 段，后者全部位于原网格点之间。 [逐路线通过统计 · gpu41](results/README.md#f3868) · [三库共同区间及指标极值 · gpu41](results/README.md#f3871)

全 24 项的误报上限按各库最少误报取值，VisA 为 40 张、MVTec 为 12 张。保持原微小检出、AUROC 和 KSDD2 AP 条件，只放宽误报时，跨路线的非支配额外误报组合为 $(0,7)$、$(5,6)$ 和 $(6,5)$，依次表示 VisA 与 MVTec。允许微小检出和 KSDD2 AP 持平时得到相同组合。其中 $(0,7)$ 来自 MS0924/U4 的 $(1.435320286939491,\ 1.4519780433509422]$，VisA 检出 343–346 张，MVTec 检出 93–94 张，KSDD2 AP 为 53.2638%。 [误报前沿](results/continuous/fp_frontier.csv)

P13 连续表的 AP 求和与签收网格的求和顺序在八条 S 路线上产生 $5.55\times10^{-17}$ 差值。直接比较浮点值会将 AP192 的 37 个 KSDD2 原生状态、1,295 个共同轴状态、34 个原网格点误判为胜出。精确评分全部判为平局，与签收网格一致。其他逐一对照、全 12、全 24 和三库共同通过统计均未受影响。P13 历史 KSDD2 的 AP192 判据使用微小检出、误报及 AUROC，该项目在回查历史网格时另行核对。 [舍入核对](results/continuous/ap_roundoff.csv) · [分库与逐产品网格核对](results/continuous/audit.csv)

## 验证与复现

核对了 P13 和 P5 协议摘要、签收评估登记、父回执、统计分块、报告及 P13 的逐产品和库级阶梯文件 SHA-256。P5 与 P13 的 12 个共同对照在三库六项质量指标逐项一致。5,544 个库级网格点和 51,744 个逐产品网格点的三个计数逐项相等，六指标最大绝对差均为 $4.441\times10^{-16}$。5 项合成测试通过，覆盖重合事件、左右区间与无限尾部、同分 AP、各库比较判据和额外误报前沿。完整运行和 `--verify` 退出码均为 0，程序计时约 10.1 秒和 9.8 秒。 [来源回执](results/continuous/inputs.csv) · [路线极值](results/continuous/routes.csv)

从 E006 工作树根目录加载运行环境。原执行在 tmux 中完成，完整运行和复验分别写入 `.tmp/e006/extension/pressure/continuous-run-03.log` 和 `.tmp/e006/extension/pressure/continuous-verify-03.log`。首次完整入口在 P5 同类分块回执索引处退出。第二次在 AP 舍入差导致网格胜负不一致处退出。对应日志保留为 `continuous-run-01.log` 和 `continuous-run-02.log`。校正后复验逐字节核对 CSV 与二进制阶梯表。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/pressure"
"$PY" -B ../operations/control.py run test_continuous.py
"$PY" -B ../operations/control.py run continuous.py
"$PY" -B ../operations/control.py run continuous.py --verify
```

`.tmp/e006/extension/pressure/continuous/accepted.json` 记录源文件与输出摘要。该目录下各 `.npy` 首列是区间右端，其余依次为三库六项指标。`dataset_ranges.csv` 记录 12,649 个单库通过区间。小表中的 `passing_grid` 统计 33 个固定网格点，`native_passing_states` 统计该库原生阶梯的通过状态数。无穷端点及宽度以 `inf` / `-inf` 写入。
