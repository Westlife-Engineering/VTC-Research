# P17 开发集和正常留一分析

[site_support.py](site_support.py) 读取 P17 签收的 KSDD2 开发集 631 图（16 张小试及 615 张其余开发图）及三个库的正常参考整图留一 876 图、28 个产品。每组保留全部 56 个替换臂。KSDD2 沿原 E006 矩阵行序配对 AP192，正常参考按 `dataset/category/held` 配对 P1 的 AP192。全部开发与正常表均为无阈值的探索性诊断。正常留一分位数用于描述正常读出的尾部。

入口从 E006 的 `runtime.sh` 获取 CPU 环境，通过现行运营入口运行。生成和复验都重新读取签收来源并计算表字节。

```bash
source runtime.sh
site="$E6/extension/site_intervention"
"$PY" -B "$site/test_site_support.py" -v
"$PY" -B "$site/../operations/control.py" run "$site/site_support.py" --dry-run
"$PY" -B "$site/../operations/control.py" run "$site/site_support.py"
"$PY" -B "$site/../operations/control.py" run "$site/site_support.py" --verify
```

`--dry-run` 仅打印表行数、字节数和 SHA-256。出表固定到 `results/support/`。已有表由 `checked_csv` 比对精确字节。校准和正式测试分数及阈值没有进入计算。

| 表 | 口径 |
| --- | --- |
| `development.csv` | 全部 631 图的 AP 和 AUROC，原 AP192 及 56 个替换臂共 57 行。AP 按并列分块更新精度，AUROC 给同分正负对半分。每行附原 AP192 的指标及差。 |
| `development_response.csv` | 开发集按全体、正常、全部异常、微小、其余异常聚合。每臂列原分与原 AP192 分布、逐图配对差的分布和正负零计数。空组保留分母为零及空白分布。 |
| `normal.csv` | 所有 876 图合并、三个库分别合并和每产品的正常分布。给两臂各自均值、总体标准差、q05、中位数、q95 和最邻近秩 q95，以及均值、总体标准差和两种 q95 的臂间差。配对分布和正负零计数由逐图做差后求得。合并组按图等权。 |
| `geometry.csv` | 使用开发和正常的相同分组，按臂记录替换行的 AP 原分量、AP 损失、配对格误差、各热点前缀的实际覆盖。记录相对 AP192、任一 SITE 臂和同移除的另一种补入法的同集图数。SITE 同集对按当前臂计数。 |
| `contrasts.csv` | 在完整开发样本和全部正常留一图上，给固定剂量的 critical 减三种移除对照、signal 减 AP 补入及两者的差上差。逐图先按表中 `terms` 组合原始回答分，再汇总配对差。开发 AP 和 AUROC 列按同样系数组合各臂的原样本指标。 |
| `sources.csv` | 签收协议、分区回执、分数矩阵、逐图索引、P1 产品切片和分析代码的相对路径及 SHA-256。`execution` 指 `$R`，`E006` 指 `$E6`。 |

分布的 `std` 使用总体标准差（ddof 0），q05、中位数和 q95 使用线性插值。`nearest_rank_q95` 取第 `ceil(0.95*n)` 小的值。`q95_difference` 是两个分布的 q95 相减。`paired_delta_q95` 是逐图做差后该分布的 q95。分差方向为当臂减 AP192，或按对照表的 `terms`。

分析逐图复核受签收摘要约束的原始行，并重算 56 臂的选择顺序和位置摘要。开发集用 P11 的签收几何核对 AP 原分、信号、原选序和 U53。正常留一绑定 P1、P5、P16 源索引，按 P16 签收索引中的实际原始行核对来源。两类图均从全长映射独立重建 Qwen 的三个位置轴，以原行号升序核对每臂及 AP192 的压缩位置 SHA-256。同集另核对完整回答及分数，重复读出仍以原签收回执为证据。
