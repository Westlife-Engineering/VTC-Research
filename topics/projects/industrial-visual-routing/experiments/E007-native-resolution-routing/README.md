---
experiment_id: E007
topic_id: industrial-visual-routing
title: 原始分辨率下重跑 E006 的首选选格方案
stage: Tier 3 已执行并收尾，GPU 已释放，运行目录已删除，成果已归档
finding: 原始分辨率、每图保留 round(N/3) 行下，VisA 的 17 个配置 AUROC 与 AP 均高于 672²，7 条按图选路的微小检出对 AP192 和 D 都是区间不含 0 的多；MVTec AD 上路由误报由 7 张升到 19–23 张，路由之间未分出高下
next_step: 本轮结束。由研究者决定做第二轮可选对照（固定 192 行预算、覆盖邻域放大、P61 低侧 16 窗），还是另取未参与挑选的图核对路由先后与搬法差别
---

# 原始分辨率下重跑 E006 的首选选格方案

**[结果报告](results/REPORT.md)**　2026-12-19 在 gpu41 上按[计划](PLAN.md)跑完默认清单 17 个配置：VisA 和 MVTec AD 的原始分辨率，没有降档，每图保留 round(N/3) 行（VisA 624–648，MVTec AD 208–456），13,727 张图、137,270 次回答，16.91 GPU 小时。只重跑和梳理，没有调参。数字都读自同一批已见测试图，路由规则本身是在这批图上挑出来的。

[表一 672² 对照](results/table1_same_config.csv) · [表二 原始分辨率互比](results/table2_native_internal.csv) · [搬法变体](results/table2_mapping_variants.csv) · [逐产品](results/products.csv) · [资源账](runs/ledger.md) · [逐分片索引](runs/index.csv) · [收尾检查](runs/checks.csv)

## 结果

- **表一。** VisA 上 17 个配置的 AUROC 和 AP 都高于 672²，区间都不含 0；微小检出都多了 13–48 张，其中 7 条路由的区间含 0。MVTec AD 上 7 条路由的误报由 7 张升到 19–23 张，区间不含 0，其余差值的区间都含 0。
- **表二。** VisA 上 7 条路由微小检出 350–366，对 AP192（323）和 D（309）都是区间不含 0 的多。MVTec AD 上路由 77–80，对 AP192（65）多，对 D（73）的区间含 0。
- **路由之间与搬法。** 672² 下并列的 7 条路由在原始分辨率下读数拉开（VisA 上 P58、P53 为 363–366，P61 为 350），但路由之间的差、5 种搬法变体与默认的差，除少数几处外配对区间都含 0。

## 科研问题与运行入口

把 [E006 追加研究](../E006-diversity-anomaly-suppression/extension/README.md)保留的选格方案从 672² 输入搬到 VisA 和 MVTec AD 的原始分辨率重跑，保持与 672² 时相同的压缩比（保留 1/3），只重跑和梳理，不调参。KSDD2 原图比 672² 还小，不在范围内。

- [实验计划](PLAN.md)：默认清单、参数搬法、弹性要求、执行边界、资源默认上限和可能遇到的问题
- [搬法表](configs/mapping.md)与[冻结项](configs/frozen.md)：每个量怎么搬，哪些没有跑
- [临时占卡工具](tools/hold/hold.sh)：显卡在自己的轮次里要空出来时使用
- 对照来源：[E006 主计划](../E006-diversity-anomaly-suppression/PLAN.md) · [P61 结果](../E006-diversity-anomaly-suppression/extension/peak_prefix/RESULTS.md) · [三库对照](../E006-diversity-anomaly-suppression/extension/COMPARISON.md)

## 状态

运行时的代码基线是 main 的 `f223ad9`；成果在 2026-12-20 与 E008 一起归档进 main。

| 轴 | 状态 |
|---|---|
| 文献 | partial：只读了 E006 追加研究的 RESULTS、COMPARISON 和代码，没有读外部论文 |
| 代码 | core-path-verified：本轮代码在本目录 `e007/`，决定显卡结果的 10 个文件的 sha256 在 `configs/native_run.json`；上游 S2Prune 的提交和封存补丁见 `configs/frozen.md` |
| 资源 | ready：gpu41 的 8 张 RTX 3090、`~/vtc-envs/block-local-official/s2prune`、本地模型和清单，运行时逐一核对，见 `runs/checks.csv` |
| 执行里程碑 | bounded-repro-verified：先在 672² 归档上复现 E006（对账 240 项；17 个配置在两个库上的 170 个读数与 E006 归档表逐项相同），再把默认清单在原始分辨率下整轮跑完并出表 |
| 最近一次运行 | passed：正式运行 168 个分片全部完成（`python -m e007.fleet run`），出表 `python -m e007.tables`；两条 Run 记录在 `results/runs/`，原始日志随运行目录删除 |

运行目录 `.tmp/e007/` 已删除，记录见 `runs/cleanup.json`。逐图分数、信号和阈值在 `results/`，表二及其后的表都能只凭它们重算（`tests/test_scores.py`）。其中两份逐图分数表 `results/scores_VisA.csv`、`scores_MVTec.csv` 不进 Git，留在 gpu41 的本目录，字节数和 SHA-256 在推理运行记录的 evidence 里；所以这个测试只在 gpu41 上（或取回这两份表之后）能跑，别处会跳过。表一的 672² 一侧来自 gpu41 上 E006 的运行目录（`~/VTC-Research-routing-E006/.tmp/e006/`，只读）；要重算它或重做配对重抽，需要那个目录还在。
