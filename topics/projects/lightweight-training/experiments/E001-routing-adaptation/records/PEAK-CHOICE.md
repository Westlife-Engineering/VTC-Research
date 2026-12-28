# A12 · 峰值学习率选步与复查入口

2026-12-28 · gpu41 · Tier 3 范围内的 CPU 实现与合成验证。依据[预注册](PEAK-EVAL.md)及[四条训练配置](../configs/a12-train.json)。下文的计数为方案推导（`workspace-inference`）。此记录不含真实选择或复查结果。正式命令在本记录中均为 `unverified`。

## 按什么顺序运行

1. 核对各条训练轨迹，新增训练见[训练审计](../lt/peak_training.py)。保留 A6 的选择目录、A7 的 `rate_choices.json` 和 A8 的 `schedule_choices.json`。三者均须有相邻的选择汇总与来源表。
2. 用 [peak_probe.plan](../lt/peak_probe.py) 生成新选择作业。传入 `("select", arch, "warm_cosine", mode, step)`，其中 `arch` 取 `m512`、`t320`，`mode` 取 `slow`、`fast`，`step` 取 96、192、384。共 12 个。每个作业填入 `init` 与 `parents`，按 `fit_owner` 找对应训练及保存该步的分片，调度器计算 `init_sha256`。选步作业不得带复查收据。
3. 全部选步作业登记后运行 [peak_choice](../lt/peak_choice.py)。将下列变量绑定到已有选择文件和两个新输出目录的绝对路径。输出目录须在 `$LT_ROOT/scores` 直属层。先执行第一条，保留生成的 `summary.json` 与全部表格。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
timeout 1400 taskset -c 48-51 "$LT_PY" -m lt.peak_choice \
  --a6 "$A6_SELECT" --a7 "$RATE_CHOICES" --a8 "$SCHEDULE_CHOICES" --out "$PEAK_SELECT"
```

4. 用 `peak_choice.audit_receipt(path)` 校验 `$PEAK_SELECT/peak_choices.json`。只对 `pending` 中的每一行生成 `peak_probe.plan("recheck", *row)`。除 `init` 和 `parents` 外，再填写 `fit_choice`（收据的绝对路径）与 `fit_choice_sha256`。权重文件摘要必须等于 `evaluations[label]`。已在 `reused` 中的标签等待原作业登记，不重派，不按复查成绩调整清单。
5. 所需复查均登记后，在同一环境运行第二条。程序先从选择预测重建所有候选、来源和选择收据，一致后才加载复查面板。任一文件、模型、输入或标签核验失败都停止。

```bash
timeout 1400 taskset -c 48-51 "$LT_PY" -m lt.peak_choice \
  --a6 "$A6_SELECT" --a7 "$RATE_CHOICES" --a8 "$SCHEDULE_CHOICES" \
  --recheck "$PEAK_SELECT/peak_choices.json" --out "$PEAK_RECHECK"
```

## 选择与复用

两种网络各自比较恒定和预热接余弦。每种日程在 9 个候选中按 `a6_select` 的逐件三问平均候选 CE 取最小，并列按早步、中心、低、高排序。中心、低、高分别为 0.0001、0.00005、0.0002。初值与 288 步不参选。所有作业使用待检 64、参考 16 个视觉token。先用 A6 核对实际问题、支持图、特征摘要、位置与长度，再对其余作业逐项比对。恒定的 96 步使用 A1 共享前缀，另核对完整训练同期的模型张量摘要。恒定九选一的步数、学习率、CE 和重抽频率须重现 A7。

| 轨迹 | 选步来源 | 复查来源 |
|---|---|---|
| 恒定中心 | A6 | 先用 A6 已释放的步数，其余恒定胜者用 A7 |
| 恒定低、高 | A7 | A7 已释放的步数直接复用，缺少的 384 步才补派 |
| 余弦中心 | A8 | 复用 A8。若 A8 选了 288 步，A12 可能还需补派 96 或 192 步 |
| 余弦低、高 | A12 | 每条轨迹的 384 步及九选一胜者，按实际检查点去重 |

`required` 与 `pending` 的列顺序均为网络、日程、峰值档、步数。`selected_weights` 末列增加检查点文件 SHA-256。复查评分对新派与复用作业均核对选择时的训练分片、检查点文件和实际加载的模型张量。两个面板按工件隔离，来源只从调度器的标签索引查找。

## 表格与解释

- `grid.csv`、`decisions.csv` 列出候选和四个独立选择。重抽按 24 个产品配对，种子 20261228，共 2,000 次，报告 95% 分位区间。`frequency` 为重抽中该候选成为最小值的比例。`gap` 是相对原样本胜者的 CE 差。
- `cost.csv` 按每网络每种日程列出最终选择的训练步数、件数、答案监督数，以及三条完整训练轨迹和九次选择的方案开销。余弦第 384 步学习率为零，另列非零步数。`anchor_questions` 只计 `training.csv` 重放统计使用的固定前 192 件，历史 A6 作业还处理过更长的训练序列。实际预测行数见 `sources.csv`，训练用时另见训练审计。共享轨迹不能重复计入本轮新增算力。
- `points.csv` 和 `metrics.csv` 报各组读数。`vis_ce`、`type_ce`、`loc_ce` 分别对应整道题，`conditional_per_question` 是可见件去掉空选项后两道属性题的平均 CE。`singles` 为全词表首个回答三问全对，`joint_strict` 为两道属性的非空正确项都严格排第一。`vis_alarm` 在可见、正常和当前视角不可见件上分别表示召回和两类误报。
- 复查 `comparisons.csv` 的主行取 `policy=nine, subset=all, metric=ce`。每网络的差为余弦减恒定，`t320-m512` 为两网络该差之差。`same_peak` 固定 384 步同峰值，`equal_sum` 固定 384 步、余弦峰值是恒定的两倍。后者只匹配学习率之和。二元指标的 `up/down` 为同件从 0 到 1 和从 1 到 0 的次数，误报的上升表示恶化。差之差没有逐件改对改错计数。

## 合成验证

在 E001 目录执行以下命令，7 项测试通过。测试使用临时构造的输入、预测和收据，覆盖并列、缺项、A7 重现、A8 额外候选、复查去重、同件输入漂移、权重或收据变更、两阶段隔离与差之差。未在此步骤运行真实选步、复查或 GPU 作业。

```bash
source env.sh
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  timeout 90 taskset -c 48-51 "$LT_PY" -m unittest discover -s tests -p 'test_peak_[cp]*.py' -v
```
