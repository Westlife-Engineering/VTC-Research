# P56 原生风险轴的逐产品复验

[方案](PLAN.md) 固定 13 个风险、8 个 CP31 门、4 个低档动作、8 个高侧动作与每轴 16,400 个原生阈值状态，共 54,579,200 个扫描位置。索引按风险、CP31 门、动作方向及风险阈值保留全部 `spare_iso_omit` 位置。`offsets[j]:offsets[j+1]` 定位对应风险轴的连续位置。坐标来自签收扫描的 `u`、`line`、`state`。

`index` 保存原 24 对照及完整位置的逐产品码本编号，`codeNN` 逐图恢复原始校准和测试 FP64 分数。写入时按每个完整位置的风险、CP31 门和动作独立还原原分，并以每批至多 512 个位置逐位核对。 `owners` 保存同库全产品 FP64 向量逐位相同的一组中的首个位置，`slots` 将联合读数映回所有完整位置。

`static` 的六个公共静态顺序为 X_RO_2_LR、X_RO_2_FO、X_OO_8_FR、X_OO_8_FO、A5_side_3、A5_side_5。六静态与原 24 对照及完整位置共用原样和重抽表。附加对照可经 [action_statics.py](../operations/action_statics.py) 的接口读取。

逐产品复算重算正常校准阈值、原样和 1/8 归并读数，以及 VisA 与 MVTec 的产品单删余量。整数逐值相等，连续读数沿用 P33 容差。产品配对按 P33 原图组和随机流做 2,000 次重抽，每次重新校准。重抽表经 [compact_draws.py](../operations/compact_draws.py) 无损保存，读取时核对压缩与复原字节的 SHA-256。联合复算验证原 24 对照的原样与重抽读数，再保存八项联合计数、24 项逐对照胜次以及大端位序的 2,000 位联合结果。

P47 的两条固定方向与 P56 的方向 0、1 对应，共享全部 8 个 CP31 门和每轴 16,400 个原生阈值状态。历史复核覆盖 208 条风险、CP31 门和方向的组合，共 3,411,200 个状态。逐位核回原生风险轴、两阶段每张图的风险值、CP31 门和共同端点分数。每个状态的决策字和条件字均与签收档对照，两轮的完整位置一一对应。共用完整位置逐项核回原样读数、单删标志、余量、逐图 FP64 原分、八项联合计数、24 项逐对照胜次及 2,000 位联合结果。原 24 对照和六静态的逐图 FP64 原分一并核回。

## gpu41 入口

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
pr_dir="$E6/extension/policy_range"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$pr_dir/pr_index.py" seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$control" run "$pr_dir/pr_index.py" "$dataset"
  "$PY" -B -u "$control" run "$pr_dir/pr_points.py" "$dataset" --workers 3
  "$PY" -B -u "$control" run "$pr_dir/pr_replay.py" paired "$dataset" --workers 4
  "$PY" -B -u "$control" run "$pr_dir/pr_replay.py" joint "$dataset" --workers 4
  "$PY" -B -u "$control" run "$pr_dir/pr_replay.py" prior "$dataset"
done
~~~

入口依赖 P56 签收扫描。各命令加 `--verify` 可复验对应签收档。运行标签为 `policy-range-index-<dataset>`、`policy-range-bootstrap-<dataset>` 和 `policy-range-joint-<dataset>`。原样与 P47 历史核回回执分别位于 `$R/extension/policy_range/points/<dataset>/accepted.json` 和 `$R/extension/policy_range/overlap/<dataset>/accepted.json`。

- [pr_index.py](pr_index.py) 的 `read_index(dataset, fields)` 读取 `offsets`、`index`、`owners`、`slots`、`static` 与逐产品 `codeNN`。
- [pr_points.py](pr_points.py) 的 `check(dataset)` 返回原样复核回执和逐产品评分表。
- [pr_replay.py](pr_replay.py) 的 `boot.read(dataset)` 返回产品重抽表和 AUROC 分母。`joint.read(dataset, ('counts', 'against', 'mask'))` 返回去重后的联合结果。`joint.gather(tables, static, den)` 返回六静态的原样与 2,000 次重抽读数。

## 开发核验

~~~bash
"$PY" -B -u "$control" run "$pr_dir/test_pr_index.py"
"$PY" -B -u "$control" run "$pr_dir/test_pr_index.py" --prior KSDD2
"$PY" -B -u "$control" run "$pr_dir/test_pr_index.py" --prior VisA
~~~

合成用例覆盖尾端动作 31、空风险轴、FP64 邻值和有符号零、码本重开与复验、跨批的 FP64 码本核对、原样与单删余量、全部共用原生风险状态和两轮的共同完整位置，以及联合结果任一字段的失配。实际输入小试读取签收 P47 档，在临时目录复算有限位置、原 24 对照与六静态。重抽表由安装了压缩模块的 `boot.read` 核读。

五项合成测试通过。KSDD2 和 VisA 各核回八个 P47 完整位置。逐图 FP64 原分、原 24 对照与六静态原分逐位一致，八项联合计数、24 项逐对照胜次和全部 2,000 位联合结果逐值一致。两库原样与适用单删余量最大绝对差分别为 3.33e−16 与 2.22e−16。日志为 `$R/tmp/pr-index-review-tFVH1U/synthetic.log`、`$R/tmp/pr-index-review-tFVH1U/KSDD2.log` 和 `$R/tmp/pr-index-review-tFVH1U/VisA.log`。
