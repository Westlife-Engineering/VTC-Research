# P16 正常分布核对

在 gpu41 的 `~/VTC-Research-routing-E006` 运行 CPU 分析。正式入口从 [P16 签收](en_audit.py) 读取 876 张正常训练参考的 225 列 FP64 分数，按冻结库序逐图重建 P1、P5 和 P16 的同名原始回答。正式校准和测试覆盖 VisA、MVTec、KSDD2。查询矩阵由原 E006 的 58 个 192 行端点、静态扩展的 155 项与 P5 的 12 项组成。原 E006 历史臂读取已验 SHA-256 的 E006 原答索引库。其余臂读取各自签收的逐图原答，检查压缩文件 SHA-256、输入身份及父回答指针。每张图按冻结列序以原答的 `s = yes - no` 重建分数，并与签收矩阵逐值相等核对。

## 统计口径

- 每产品每臂的四组分别为整图留一 `loo`、正式校准正常 `cal_normal`、正式测试正常 `test_normal` 和正式测试异常 `test_anomaly`。字段含有效图数、均值、总体标准差、线性插值的 5%、50%、95% 分位数，以及同图 `s_arm − s_AP192` 的均值和总体标准差。
- 样本偏移以目标正常组减留一组计。产品级对有效的非 AP192 臂等权。分别用留一组的配对均值和高尾差预测两个正式正常组的对应统计，给出 Spearman 和平均绝对误差。高尾差定义为在同一组分别求臂与 AP192 的 95% 分位数，再相减。秩并列取平均秩。任一向量恒定时 Spearman 留空，误差照常计算。
- 库级分布对每个臂有观测的产品等权。库级偏移在两组同时有观测的产品上等权。MVTec toothbrush 的 `I_12` 有 12 个留一缺失，留一有效图数为零，数值留空。正式三组仍保留该产品该臂。库级表记录实际贡献产品数。

## 运行

P16 全量签收后，从仓库根目录在独立 tmux 会话执行。下面的 `run` 写入 `expanded_normal/results/transfer/`。替换成 `verify` 可重算并校验已有 CSV。重复执行以 `analysis6.checked_csv` 核对文件 SHA-256。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension"
"$PY" -B operations/control.py run expanded_normal/en_transfer.py run \
  > "$R/extension/expanded_normal/transfer-full-01.log" 2>&1
```

输出含 225 列来源和顺序 `columns.csv`、签收文件与 SHA-256 `sources.csv`、按库分文件保存的逐产品四组分布 `product_distributions_*.csv`、两种目标组的跨臂预测 `product_transfer.csv`、等产品四组分布 `dataset_distributions.csv` 及等产品偏移 `dataset_transfer.csv`。`sources.csv` 的回执路径以 `$R` 为根。每份表发布前检查字节数小于 5 MB。

其他分析可导入 `en_transfer.load_transfer()`，在同一次完整核对后取得 `products, sources`。例如 `products[('MVTec', 'toothbrush')]['test_normal']['AP192']` 提供 `count`、`mean`、`std`、`q05`、`q50`、`q95`、`paired_mean`、`paired_std`。

## 实测范围

2026-12-18 北京时间，七项合成测试通过，含统计、签收列序、缺失传播、发布及文件改动拒绝。签收加载检查通过 P16 小试的两张图和全部 225 列，并读取六个正式查询分区的全部签收矩阵，对每个分区首尾各一张图逐项核对原答。校准行数依次为 VisA 6,932、MVTec 2,908、KSDD2 1,668，测试行数为 2,162、1,725、1,004。命令为 `"$PY" -B -m unittest discover -s expanded_normal -p test_en_transfer.py -v` 和 `"$PY" -B operations/control.py run expanded_normal/en_transfer.py check-signed`。日志在 `.tmp/e006/extension/expanded_normal/transfer-tests-02.log`，退出码为 0。正式全量分析与输出复验待执行。
