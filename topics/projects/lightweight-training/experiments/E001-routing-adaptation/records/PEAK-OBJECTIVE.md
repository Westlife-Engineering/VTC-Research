# A12c · 按可见件三问全对率和按交叉熵会选出同一峰值吗

2026-12-28 10:39 UTC · gpu41 · Tier 3 · 预注册（`workspace-inference`）。已知 [A7](RATE-RESULTS.md) 和 [A8](SCHEDULE-RESULTS.md) 的选择与复查。登记时未查阅 A12 新增预测、选步或复查结果。两组开发件反复使用，推断仅限当前网格、同一训练种子及开发协议。此回放不增加训练或推理作业，不改动 [A12](PEAK-EVAL.md) 的派发清单。

## 固定端点，只换选择目标

沿用 A12 的训练流和题面，种子 42，每件待检图和参考图分别给语言模型 64 和 16 个视觉token。MLP-512 与 Transformer-320 分别在恒定和预热接余弦下比较，每格有三次机会，峰值为中心 0.0001、低 0.00005、高 0.0002。三条轨迹均完成 384 步，选择与部署都用第 384 步。余弦末步学习率为零。A12 九选一可改变训练步数，[A12b](PEAK-SCREEN.md) 可提前淘汰峰值。这里两者都固定，较早的预测不参与计算。

只用 `a6_select` 的 576 件。在每一格内独立应用下列规则。按未舍入的值排序，同分依次取中心、低、高，列出并列档位。三问独立用全词表贪心首答判对，无效算错。

| 规则 | 工件与目标 | 用途 |
|---|---|---|
| `ce` | 全体，每件三道题各自候选交叉熵取均值后按件平均，越低越好 | 共同参照，对应 A12b 的 full |
| `visible` | 依真值筛当前视角可见件，取三问全对率最高 | 主比较 |
| `all` | 全体三问全对率最高 | 辅助，观察加入两个负类后的选择 |
| `conditional` | 真值可见件的类型和方位题，各自去掉空选项重归一化，平均两题 CE 再按件平均，越低越好 | 辅助，观察去空后的属性排序 |

按 24 种产品有放回地抽 24 次，整组保留工件、题目和方法配对，重复 2,000 轮，种子 20261228。每轮重选，报告各峰值频率和同轮与 `ce` 的一致率。原样本决定最终选择。先写入候选表、冻结决定和 SHA-256，再接触复查。锁定各候选权重与原预测来源，按 [A12 评分入口](PEAK-CHOICE.md) 校验选择、复查工件互斥及同件输入、问题、标签、支持与权重的一致性。缺项、摘要变化或重放不一致即停止。

## 冻结后的复查

每格主量是 `a6_recheck` 上 `visible` 减 `ce` 的可见件三问全对率。一起给出可见召回、正常误报、异常件当前视角不可见误报、可见件去空双属性严格第一率、全体三问全对率、总体三问 CE 和可见件去空条件 CE。辅助规则同样减 `ce`。误报和 CE 增加表示变差。选同一峰值时差与区间均为零，保留复查反向和区间跨零的情形。

以工件为单位在可见、正常、不可见三层内各自等量有放回重抽，保留同件问题与所有方案配对。冻结峰值保持不动。重复 2,000 轮，种子 20261228，取配对差的 2.5% 和 97.5% 分位数。二元项报分母和 0→1、1→0 数。正确指标对应改对、改错，误报对应新增、消除。四格使用相同工件，分别解释。区间反映当前开发组工件构成的波动，未覆盖训练种子、重新选型或多重比较。

预注册全文副本在 `$LT_ROOT/scores/a12c-prereg/PEAK-OBJECTIVE.md`。下方复算说明与合成测试记录另附。

## 追加的稳健性检查

2026-12-28 10:39 UTC · 原预注册冻结后，尚未读取 A12 新增预测、选步或复查结果。为观察同产品内工件相关性对区间的影响，按 [A12](PEAK-EVAL.md) 的产品整块配对方式复算同一批冻结比较的 95% 分位区间。每轮从 24 种产品有放回地抽 24 次，共 2,000 轮，种子 20261228。保留原有按工件分层的主区间、选择规则、指标、端点和比较方向。此项仅增加区间列。追加副本为 `$LT_ROOT/scores/a12c-prereg/PRODUCT-CHECK.md`。

## 怎样复算

从 E001 目录运行。以下两段真实评分命令均为 `unverified`。每段使用新的输出目录。输入目录取 [A12 两阶段](PEAK-CHOICE.md)输出的绝对路径，各 `*_SHA` 取对应作业完成时打印并留存的 `summary.json` SHA-256。保留每次调用的输出与退出状态。程序只读参数指定的阶段结果及其锁定来源，按原始作业登记回查问题、预测、输入、训练来源与模型摘要。

**第一阶段**　仅传 A12 选择目录 `PEAK_SELECT` 和摘要 `PEAK_SELECT_SHA`。留存最后一行的选择目录与摘要作为第二阶段的 `OBJECTIVE_SELECT` 和 `OBJECTIVE_SELECT_SHA`。此时无需 A12 复查目录。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$(mktemp -d "$LT_ROOT/tmp/a12c-select.XXXXXXXX")"
OBJECTIVE_SELECT="$LT_ROOT/scores/a12c-select"
timeout 1400 taskset -c 40-41 "$LT_PY" -B -m lt.peak_objective \
  --select "$PEAK_SELECT" --select-sha "$PEAK_SELECT_SHA" \
  --out "$OBJECTIVE_SELECT"
```

**第二阶段**　冻结后才接入已完成的 A12 复查目录 `PEAK_RECHECK` 和摘要 `PEAK_RECHECK_SHA`。程序先重算选择并核对原定规则、表格和源代码摘要，再打开复查汇总。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$(mktemp -d "$LT_ROOT/tmp/a12c-recheck.XXXXXXXX")"
timeout 1400 taskset -c 40-41 "$LT_PY" -B -m lt.peak_objective \
  --select "$PEAK_SELECT" --select-sha "$PEAK_SELECT_SHA" \
  --frozen "$OBJECTIVE_SELECT" --frozen-sha "$OBJECTIVE_SELECT_SHA" \
  --recheck "$PEAK_RECHECK" --recheck-sha "$PEAK_RECHECK_SHA" \
  --out "$LT_ROOT/scores/a12c-recheck"
```

### 结果字段与证据

- [选择](../lt/peak_objective.py)写 `grid.csv` 和 `choices.csv`。每个网络、日程和规则分别列三档及一项选择。按 `ties` 查看最优并列档，`match` 表示和原样本 CE 选择相同，`match_frequency` 在每次产品重抽中对两规则重新择优再计一致率。`p_base`、`p_slow`、`p_fast` 为各档入选频率。`choices.json` 冻结候选、决定、训练快照、程序和来源摘要。
- 复查 `effects.csv` 的四行主量筛 `rule=visible, subset=visible, metric=singles`。`before` 是 CE 选择，`after` 是该行规则选择，`delta=after−before`。率差乘 100 得百分点，CE 用自然对数。分母 `n` 按该行对应工件计。`lo/hi` 是工件区间，`product_lo/product_hi` 是追加的产品区间。`up/down` 对应 0→1 和 1→0。对 `vis_alarm`，可见件的 1 代表召回，正常和不可见件的 1 代表误报。
- 每阶段 `sources.csv` 保留 12 条第 384 步运行记录和预测摘要。两阶段均用 [A12 读数](../lt/peak_choice.py)和 [A12b 文件核验](../lt/peak_screen.py)回查，早期候选只涉及上游收据及表格完整性。按 `$LT_ROOT/runs/<run>/pred.jsonl` 定位各运行原件。`summary.json` 给出命令、上游摘要、模块指纹、抽样设置和输出文件摘要。

## 实现核验

2026-12-28 · gpu41 · `local-measurement` 仅指 CPU 合成测试。未读取 A12 新预测、选择或复查数据。以 [合成测试](../tests/test_peak_objective.py)构造选择和复查收据，检查仅访问末步、组间工件互斥、变更冻结表后即使重算摘要也被拦截、可见件去空分母、同分处理和改对改错。在 24 种产品、576 件的合成组中，和 A12b 的 full 逐格核对峰值与重抽频率。七项通过。真实评分尚待执行。

首轮曾将同一轮重抽的两规则一致率误写成低峰值获选率。合成例仅抽到第二种产品时，可见件全对率三档并列，依序选中心，CE 选低。修正测试期望后通过，选择规则保持不变。随后增加 24 产品对照并加强收据复核，重跑七项。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$(mktemp -d "$LT_ROOT/tmp/a12c-tests.XXXXXXXX")"
timeout 1400 taskset -c 40-41 "$LT_PY" -B -m unittest discover -s tests -p 'test_peak_objective.py' -v
```

| 文件 | SHA-256 |
|---|---|
| `$LT_ROOT/scores/a12c-prereg/PEAK-OBJECTIVE.md`，10:39:28 UTC | `633c86a3bfacb5ceb9d6938839d69eaf541659ffa10b863c2f0e0344e7a6e755` |
| 同目录 `PRODUCT-CHECK.md`，10:39:51 UTC | `1294767414cad8f6ab9176d8eac95d4818e97d9ff6ea7ae0b18d823a0700ee88` |
| `lt/peak_objective.py` | `46837c812a59ac936adab983726504f662e0ebfb85be65a6ddd688eb3633a7ff` |
| `tests/test_peak_objective.py` | `ee1033c97d72473402cea75db54e43211113862cb2481c56ec317d62f0c09dab` |
| `$LT_ROOT/scores/a12c-tests/attempt-1.log`，首轮失败 | `8271c4a8ae768b96179654dd0c339a1d9e18a3ec5f6a77307927ad43d6544c0a` |
| 同目录 `attempt-2.log`，六项通过 | `c7ba547df7ad9fe9f8ae0bf682c2a26435320d8b543ac76d7c45bd3baca011d0` |
| 同目录 `attempt-3.log`，七项通过 | `ef5f943b64991be9ce3937ae9d8e2eb967d2c9624bc6c10269a6f69826143d32` |
