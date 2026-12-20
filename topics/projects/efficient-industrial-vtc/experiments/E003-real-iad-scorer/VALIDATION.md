# S0 的 4,096 训练视角方案 · 设计组验证

指标沿用 [PLAN §4](PLAN.md#4小规模-s0-训练与停止条件)。本轮在冻结的 512 个设计组视角上选模。拟合入口负责核对清单、缓存身份及图序，并核验 24 类各有正常和可见异常视角。校准组、封存复核组、6 个留出类和 MMAD 不参与选模。此处记录指标定义与 CPU 校验，实测结果见各头的逐轮记录。

## 逐轮指标

- **格级检测。** 汇总设计组全部图的 576 格，任意正覆盖格为正例。格级 AP 为各不同分数阈值上精度乘召回增量之和，AUROC 在这些阈值上积分。同分格共享一个阈值。没有正格时 AP 缺测，全正时 AP 为 1。AUROC 要求正负格都存在。输出两种格的分母。学习头使用原始 logits，Token Norm 使用 FP32 范数。均匀点阵只产生保留位置。
- **正常图最高分。** 每图先取 576 格的最大值，报告图数、均值、最小值、最大值及 P25、P50、P75、P90、P95、P99 线性插值分位数。已核实不可见的异常件当前视角另列。无样本时统计字段为 `null`。
- **可见缺陷保留。** 每图保留 72 或 192 格，同分按 merger 原序选择。保留缺陷格数大于零即命中，除以本图缺陷格总数即格召回。在类内按可见异常图平均，再按有可见异常图的类别等权平均。表中保留有效图数、有效类数和各类分母。类内无可见异常图时两率为 `null`，该类不进入宏平均。若全组均无可见异常图，选模分为 `null`，无法选模。
- **选模。** 交接使用[验证 BCE 规则](VALGATE.md)，正类权重由训练组固化。历史训练摘要中的 `selection_score` 仍指两档宏平均格召回等权，逐图分数以整数计数形成精确分数，宏平均完成后再转浮点。原训练器按此分数选取并列最早轮和末轮，保留作选模敏感性对照。

## 对照和接口

- **Uniform。** 对照 E001 `ivt.route.uniform`，72 格选原序从零计的第 4、12、20 行全部列，192 格选第 1、4、7、10、13、16、19、22 行全部列。[E001 `ivt/route.py`](../E001-lightweight-routing/ivt/route.py#L55)（基线提交 `14c208ff565076d75b7a4c9272d2ca12f96a2233`）。
- **Token Norm。** 对原始 merger 行计算 FP32 L2，降序选取，同分按原序。一次最多转换 8 图，评估接口单次计算同一设计组的对照供各轮参照。[E001 `Selector.pick`](../E001-lightweight-routing/ivt/route.py#L119)。
- `evaluate(logits, rows, coverage, categories, visibility)` 给出可 JSON 序列化的 `cell`、`normal_max`、`invisible_max`、`retention` 和 `selection_score`。`baselines(rows, coverage, categories, visibility)` 单独计算两项固定对照。输入为 CPU FP32 logits 和 coverage `[图数, 576]`、CPU BF16 rows `[图数, 576, 3584]`、同序品类名和可见性。`per_view_counts(logits, coverage, categories, visibility)` 另返回同序逐图缺陷格总数和两档保留格数，可通过冻结清单连接视角及实物 ID，复核最佳轮与末轮的同图变化。

## 2026-12-20 CPU 校验

在 gpu41 的 CPU 88–90 上运行。7 项新增单测与当时 E003 全部 55 项 CPU 单测通过。复用 E001 磁盘源码中的 `uniform` 函数逐位置对照了两档点阵。256 组固定随机种子的并列分数样例与独立的阈值 AP 及正负格配对 AUROC 算法吻合。另以 512 个合成视角检查了 24 个有效品类及完整 JSON 序列化。合成特征使用共享底层存储，资源测量不能代表实际缓存。

在本实验目录运行回归命令。

```bash
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 88-90 /home/zengzx/vtc-envs/block-local-official/s2prune/bin/python \
  -m unittest discover -s tests -v
```
