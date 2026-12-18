# P45 完整通过位置的索引与复验

[方案](PLAN.md) 固定 8 个风险轴、15 个 CP31 门限及 160 个 L/U/B 动作方向，每条风险轴有 16,400 个状态。索引保留扫描中全部 `spare_iso_omit` 位置，按风险、CP31、方向、风险状态排序。`offsets[j]:offsets[j+1]` 定位第 `j` 条风险轴的完整位置，空轴的两个偏移相等。坐标使用该轴扫描档中的 `u`、`line`、`state`。

每个产品的码本保存原始校准和测试分数的 FP64 位模式。`index` 按产品逐行保存 24 项原对照和所有完整位置的码本编号。`owners` 取同库全产品原分完全相同的一组中首个位置。`slots` 用于把库内去重结果恢复为所有完整位置的顺序。逐产品复核重算正常校准阈值、原样和 1/8 归并读数以及适用的 27 次对称单删余量，以各库各指标的最小余量核对扫描。整数读数逐项相等，连续读数沿用 P33 容差。

配对重抽沿用 P33 的产品分组和随机流，每次重抽重新计算正常校准阈值。用 `counts[slots, 0]` 读取所有完整位置的同次胜过全部 24 项对照次数。`counts` 的八列见 [配对定义](../operations/axis_draw.py)。`against` 按原对照顺序保存 24 列。`mask` 用 250 字节按大端位序保存 2,000 位联合胜出结果。原始观测单独核对，胜出频率分母为 2,000。三库各自重抽，按同一位置三库胜出次数的最小值进行开发集比较。

P34、P39 分别核对 180 条、300 条重合的风险、CP31 和方向组合。每条组合双向核对完整位置集合，在全部重合完整位置逐产品比较 FP64 原分，再比较八项计数、24 项逐对照计数和全部 2,000 位掩码。P40 核回 MS0297、CP31=0.435、风险门 1.2 与 1.25 的两个 λ16 完整位置，使用同样的原分及重抽核对。三项历史核对同时检查 24 项原对照的逐产品原分。联合比较也重算原对照的全部重抽读数，并与 P33 对照档逐值比较。

## gpu41 入口

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
ua_dir="$E6/extension/upper_action"
control="$E6/extension/operations/control.py"
"$PY" -B -u "$control" run "$ua_dir/ua_index.py" seal
for dataset in VisA MVTec KSDD2; do
  "$PY" -B -u "$control" run "$ua_dir/ua_index.py" "$dataset"
  "$PY" -B -u "$control" run "$ua_dir/ua_points.py" "$dataset" --workers 3
  "$PY" -B -u "$control" run "$ua_dir/ua_replay.py" paired "$dataset" --workers 4
  "$PY" -B -u "$control" run "$ua_dir/ua_replay.py" joint "$dataset" --workers 4
  "$PY" -B -u "$control" run "$ua_dir/ua_prior.py" "$dataset"
done
```

以上命令依赖已接收的 P45 扫描。各命令加 `--verify` 可重算既有回执。索引、产品重抽、联合对照分别使用运行标签 `upper-action-index-<dataset>`、`upper-action-bootstrap-<dataset>`、`upper-action-joint-<dataset>`。逐产品原分和历史重合的回执分别位于 `$R/extension/upper_action/points/<dataset>/accepted.json` 和 `$R/extension/upper_action/overlap/<dataset>/accepted.json`。

- [`ua_index.read_index(dataset, fields)`](ua_index.py) 按请求读取 `offsets`、`index`、`owners`、`slots` 和逐产品 `codeNN`。
- [`ua_points.check(dataset)`](ua_points.py) 返回原分复核回执和只读产品评分表。
- [`ua_replay.joint.read(dataset, ('counts', 'against', 'mask'))`](ua_replay.py) 返回库内去重重抽结果。

## 开发核验

```bash
"$PY" -B -u "$ua_dir/test_ua_index.py"
"$PY" -B -u "$ua_dir/test_ua_index.py" --prior
```

合成测试覆盖 160 个方向的索引宽度、空轴、乱序和越界、FP64 邻值和有符号零、同分回映、逐点单删以及历史完整位置和掩码的双向核验。真实输入小试用签收的 P34、P39 历史方向及 P40 两个 λ16 位置复算三库原分读数及 2,000 次配对结果。

四项合成测试通过。真实输入小试每库核对 16 个位置。VisA、MVTec、KSDD2 的原读数和适用单删余量最大误差分别为 2.22e−16、3.33e−16、3.33e−16。三库的八项计数、24 项逐对照计数和全部胜出位均与签收档逐值相同。日志为 `$R/tmp/ua-replay-check-z4drcR/unit.log` 和 `$R/tmp/ua-replay-check-z4drcR/prior.log`。

正式复核前两次尝试分别因历史 HEAD 校验和签收 JSON 中的 NumPy 整数退出。第三次采用 `ua_prior.py` 读取已核验的 E006 归档，仅对元数据整数做无损转换。三库各自核回 P34 的 23,156、P39 的 47,807 和 P40 的两个完整位置，并以 `--verify` 复验。保留三次尝试的日志与退出码。

以同一批 16 个 VisA 位置在独立临时目录运行封存、索引、逐产品评分、配对重抽、联合比较及各自的 `--verify`，并重新打开签收联合档恢复位置顺序。日志为 `$R/tmp/ua-pipeline-check-h3wlqk/pipeline.log`。

在签收的全扫描中核对历史坐标，P34 的 180 条共用方向共有 23,156 个完整重合位置，P39 的 300 条共用方向共有 47,807 个。P40 的两个 λ16 位置为 P45 完整位置零基行号 231927 和 232030。坐标核对日志为 `$R/tmp/ua-mapping-check-JzMGKR/map.log`。
