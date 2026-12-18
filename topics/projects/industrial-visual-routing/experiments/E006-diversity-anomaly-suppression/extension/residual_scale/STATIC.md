# P25 静态端点评估

静态实现按 [P25 方案](PLAN.md) 和 [生产签收说明](RUNNER.md) 读取三库正式校准与测试。先将 E006/F155 + P5 的 231 个原列与 P25 新增的 71 列按官方样本顺序拼接为 302 列，逐元素核对两套 64 列 E006 分数。15 个旧 λ 见证按原名读回。P25 签收中的 λ=0 只有 `RS000` 一列。按产品和端点重算第 $\lceil0.95n\rceil$ 个正常校准分数，严格超过才报警。重算的原 231 列指标、按产品指标和阈值须复现 P5 静态报告，72 条库 × 对照记录须复现 [P22 对照表](../pressure/results/grid/controls.csv)。`quality` 的 `role` 单列无压缩和直接视觉专家。

## 比较与输出

| 比较族 | 有向对数 | 差分方向 |
| --- | ---: | --- |
| `adjacent` | 170 | 每状态的相邻档逐边双向。五个首档共用 `RS000`，其中四条边同时跨入对应抑制状态 |
| `AP192` | 86 | 端点减 AP192 |
| `same_state_lambda4` | 81 | 端点减同状态的 λ=4，零点用关抑制 λ=4 |
| `same_lambda_off` | 68 | 启用抑制端点减同 λ 的关抑制端点 |

使用原产品内整组重抽、原分层和顺序。校准组与测试组独立重抽，所有端点共享各自的抽样权重，并在每次重抽重算阈值。Seed 42，2,000 次，另保留观测值。复用 [分块重抽](../route_statistics.py) 和 [成对区间](../paired_subset.py)。对每库、每指标、每族取重抽差值相对观测差值的最大绝对误差，再取该最大值的 95% 分位数。`paired` 同时给逐对 2.5%–97.5% 分位区间、全族区间与有效次数。比较保存全部标签和两个方向，`distinct_score_pair` 将同库校准与测试分数均相等的列合并，并将一条边的正反方向计作一项。`family_bands` 为每库的 24 条指标 × 比较族半宽与题内不同分数对数量。六个重抽指标为微小检出、误报、总检出、宏 AUROC、宏 AP、固定 5% FPR 插值微小召回。

- `quality`、`by_product` 与 `thresholds` 保留完整工作点、排名指标、固定 5% FPR 插值和阈值扰动结果。`transfers` 与 `by_product_transfers` 对每个比较记录左独有、右独有、共同、均未报警的计数及分母，覆盖微小异常、全部异常、正常与高纹理正常。产品分项须合计为总表，左右净差须复现对应指标差值。
- 各库 `controls` 完整列出 86 × 24 项 P22 点比较，以及端点和对照各自偏移报警阈值 ±10⁻⁶ 的九个组合。VisA/MVTec 要求微小检出严格增加、误报不增、宏 AUROC 不降，AUROC 容差 10⁻¹⁴。KSDD2 用同分组有理数 AP 判定严格增加。该库 AP 对校准阈值固定。同 5% FPR 的微小召回另列。
- 跨库 `controls_joint` 对同一端点、同一对照做三库合取。`control_groups_joint` 再分别对 AP192、原 12 项和全 24 项合取，保留未通过端点。`aliases` 按三库校准与测试分数的六个 SHA-256 标记经验等同。`distinct_joint` 每个共同通过的分数签名只计一次。两侧极端 λ 的可解释范围限于实际测试网格。

## CPU 入口

从 E006 实验目录开始，按 [现行授权](../current.json) 在 gpu41 tmux 运行。合成 CPU 单测可以立即执行。封存、实际数据重抽、全量复算与独立审计命令均待运行验证。

```bash
source ./runtime.sh
export RS="$E6/extension/residual_scale"
export PYTHONPATH="$E6/extension:$RS:$PYTHONPATH"
cd "$RS"
OUT="$R/extension/residual_scale"

"$PY" -B -m unittest -v extension.residual_scale.test_rs_assess
```

P25 生产协议封存之后、首次登记 P25 校准之前封存本页与脚本。`check` 重验原分析、原 P22 对照、P25 源码和本次比较定义。

```bash
"$PY" -B -u ../operations/control.py run "$RS/rs_assess.py" seal > "$OUT/static-seal.log" 2>&1
"$PY" -B -u ../operations/control.py run "$RS/rs_assess.py" check > "$OUT/static-check.log" 2>&1
```

各库校准与测试均签收后可单独运行。示例以 VisA 为对象，其余用 `MVTec` 和 `KSDD2`。`verify` 重抽所有块并逐字节核对签收的数组与表格。`audit` 用独立的排序阈值和 sklearn 排名指标复验各产品与全库工作点。三库分析均签收后可汇总。

```bash
"$PY" -B -u ../operations/control.py run "$RS/rs_assess.py" run VisA --workers 2 > "$OUT/static-run-VisA.log" 2>&1
"$PY" -B -u ../operations/control.py run "$RS/rs_assess.py" verify VisA --workers 2 > "$OUT/static-verify-VisA.log" 2>&1
"$PY" -B -u ../operations/control.py run "$RS/rs_assess.py" audit VisA > "$OUT/static-audit-VisA.log" 2>&1
"$PY" -B -u ../operations/control.py run "$RS/rs_assess.py" summary > "$OUT/static-summary.log" 2>&1
"$PY" -B -u ../operations/control.py run "$RS/rs_assess.py" verify-summary > "$OUT/static-verify-summary.log" 2>&1
```

## 读回与证据

`rs_assess.ARMS` 是全部 302 列的固定次序。`rs_assess.matrices(phase, ds)` 返回 `(query, scores)`，用于定位单图分数。`rs_assess.thresholds(ds, cal)` 返回包含产品 × 端点阈值的 `Calibration`，可用原样本和分数定位单图报警转移。`rs_assess.read_table(ds, name)` 与 `read_summary(name)` 返回签收 CSV 的字符串字段字典列表。`rs_assess.read_draws(ds)` 返回指标到 `(2001, 302)` 数组的映射、按产品观测数组、产品顺序。观测值是第 0 行。Python 调用者同样需载入 E006 运行时并设置上方 `PYTHONPATH`。

三库分别登记 `residual-scale-assessment-VisA`、`residual-scale-assessment-MVTec` 和 `residual-scale-assessment-KSDD2`。注册记录引用原 E006、F155、P5、P25 和原 231 列静态评估签收。在 `$R/runs/<run>/batches/` 保留已签收重抽块和观测矩阵，在 `report/` 保留表格及签收。跨库合取位于 `$R/extension/residual_scale/static-summary/`。全部结果属于同一批已观察图像上的机制检验。重抽描述给定比较族在本样本协议下的不确定性。
