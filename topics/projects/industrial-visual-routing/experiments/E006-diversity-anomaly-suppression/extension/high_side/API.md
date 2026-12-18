# P21c 证据读取

沿用 KSDD2 的 P21 方向、两种门控、1,004 张测试图及 110 张正例，逐组复算 P21b 的原始同分组。原分与 1/8 归并共用图像编号。所有 AP 都在 0–1 标度保存，汇报时乘 100 得到 AP 点。归并使用 `np.rint(score * 8) / 8`。 [P21c 计划](PLAN.md) · [P21b 结果](../tie_resolution/RESULTS.md)

在 E006 工作树加载 `runtime.sh` 后进入本目录。

```bash
export PYTHONPATH="$R/expert/isolated:$PYTHONPATH"
"$PY" -B ../operations/control.py run high_compute.py test
"$PY" -B ../operations/control.py run high_compute.py seal
"$PY" -B ../operations/control.py run high_compute.py check
"$PY" -B ../operations/control.py run high_compute.py run --workers 6
"$PY" -B ../operations/control.py run high_compute.py run --workers 6 --verify
```

证据目录由 `$R/control/high-side-test-KSDD2-id` 定位，计算封存位于 `$R/extension/high_side/plan.json`。目录的 `accepted.json` 绑定来源、配置、逐片签收和数组校验值。独立读回记录核对值在 `diagnostics`。重算时逐项比较全部数组和签收值。逐图删除按门控 × 静态端点保存，由方向索引取回。归并与逐图删除使用 `hc.HIGH_COLUMNS` 中实际切换端点和 AP192 的语言回答。其余静态列仅保存在原分矩阵。

## 方向与记录

`import high_compute as hc` 后调用 `e = hc.open_results()`。出表脚本可以由同一个 `control.py run` 入口启动。接受方向名（如 `SC1769`）或零起始方向索引。

| 调用或属性 | 维度和含义 |
| --- | --- |
| `e.arms`、`e.reverse` | 11,186 个 P21 方向和每个反向的索引，缺失为 −1 |
| `e.families`、`e.focus` | P21 的原家族索引和预列实证例与反向 |
| `e.delta[i]` | P21 正常参考均值之差，高端减低端 |
| `e.heads[i]` | `[origin, mode, head]`，起点依次 L、W、AP192，分数依次 original、rounded |
| `e.metrics[i]` | `[mode, endpoint, metric]`，同一高档的 L、W 两端各有 AP 与 AUROC |
| `e.transitions[i]` | `[mode, L_outcome, W_outcome]`，正例分数对负例的低、同、高依次对应 lose、tie、win |
| `e.extrema[i]`、`e.extrema_query[i]` | `[mode, metric, min_or_max]`，逐图删除后 W−L 的最小值、最大值和原图索引，数值并列取首个 |
| `e.omission_counts[i]` | `[mode, metric, deleted_label, outcome]`，分别删去正常或异常图后的负、零、正 W−L 计数，绝对差 ≤ `1e-14` 计零 |
| `e.p21_w_vs[i]` | 签收的 P21 W 相对于 L、AP192 的胜负 |
| `e.p21_w_mask[i]`、`e.p21_w_joint[i]` | P21 签收的 KSDD2 W 比较掩码和 P22 联合掩码，列按 `hc.s.REF` |
| `e.direction(arm)` | 按方向查以上指标、原端点、门控与反向信息 |

在 `e.heads` 中，`raw`、`high_first`、`high_last` 是完整 AP。 `expected_first` 与 `expected_last` 已相对整个组并列状态计算增量。观察增量用对应完整 AP 减 `raw`，再减随机期望得到观察与期望的差。随机期望固定组大小、正例数和首子组大小。

## 分组和图像

```python
e = hc.open_results()
groups = e.groups("SC1769", "W", "original")
queries, omitted = e.deletions("SC1769")
ap_after_each_omission = omitted[0, 1, :, 0] - omitted[0, 0, :, 0]
test_answers = e.raw_scores("SC1769")
```

- `e.groups` 返回按分数由高到低的矩阵，列名为 `hc.GROUPS`。前五列是原分或归并分、低档正常和正例数、高档正常和正例数。余列和 `hc.HEADS` 对应，依次是原始 AP 份额、两种拆分后 AP 份额、两种随机预期增量。用前方分组的样本数和正例数累加取得公式中的 $N$ 与 $Q$。列合计与对应整列头部数据一致。
- `e.deletions` 返回高档原图索引和 `[mode, endpoint, image, metric]` 的删除后绝对指标。两端每次删除同一张图。 `e.queries[j]` 提供原图 ID、分组与标签等定位，`e.y[j]` 是同一标签。
- `e.raw_scores` 返回 `[query, origin]`，W 从同一门控和签收的静态回答还原。 `e.gate` 为 `[risk/spread, query]`，`e.scores` 为 `[query, static]`，静态列名见 `hc.STATIC`。
