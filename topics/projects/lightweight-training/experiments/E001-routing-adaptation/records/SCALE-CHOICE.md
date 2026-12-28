# DScale3 · 同一训练起点下如何选步和复查

2026-12-28 · gpu41 · Tier 3。[评测预注册](SCALE-EVAL.md) · [后缀训练](SCALE-FORK.md) · [隔离边界](SELECTION-DATA.md) · [评测入口](../lt/scale_probe.py) · [两阶段分析](../lt/scale_choice.py)

本记录描述既定口径和 CPU 夹具核验。冻结副本 `$LT_ROOT/scores/dscale3-prereg/SCALE-EVAL.md` 的 SHA-256 为 `11f97881b1785748c7218ec44ed55827120db75f2d744ded1027cd1d6a534a07`。以下计数来自预注册与程序约束，真实执行以运行收据和后续分析为准。

## 先锁选择，再复查

- m512 和 t320 各从同一架构的 A6 原序 384 步出发，分别比较 replay、camera、new。只复用 A6 的原序 384 步答题。选步批次每架构三臂各补 480、576、672 步，合计新增 18 个快照、复用 2 个。每个新快照先读 576 件 `a6_select`，再读 warm 前 192 件 `fit_anchor192`。后者的 SHA-256 为 `651777d4cafd2fa9fe61835a487d178faba8fde5ad59b03a58c940fa6a5ff84b`。两个清单各自从 Global 开始轮换 Global / DIV / Pool，待检与参考各 64、16 个视觉token，逐件三问一次前向。
- 每架构每臂在 384、480、576、672 步中，以选步 576 件的三问菜单 CE 工件等权均值取最小，完全同分取最早。固定训练读数不参与选择。`scale_choices.json` 记录完整网格、六个决定、所有候选和复查快照的文件 SHA、A6 选择摘要、预注册和来源摘要。复查共同保留 384、576、672 步。仅当该臂选到 480 才为它补此步。新增复查数量为 12 至 18 个。不得用其他臂的选择扩大复查清单。
- 复查 worker 打开清单前核查配置、父训练、快照、选择文件及其摘要，逐项还原应执行的标签和 SHA。CPU 复查先重新审计六条训练链和选步答题，逐项重算选择并与原收据对照，随后才读取 `a6_recheck` 的 576 件答题。两阶段均按 [A6 回读](../lt/fit_read.py) 的题号、图像、菜单、首符号、视觉布局与位置逐项验证，复查另用同批 A6 原序 384 步作参照。选步阶段也核对 A6 训练布局与训练日志。已登记的分片须能追溯到 [完整训练链](../lt/scale_fork.py) 的候选证据。

## 输出如何读

| 文件 | 内容 |
|---|---|
| `metrics.csv`、`sources.csv` | 每个独立快照按件读数与运行、父节点、权重、代码、配置和证据摘要。384 步每架构只计一次，标为 original。实际首符号及候选 logits 见该运行的 `pred.jsonl`，布局见 `layouts.jsonl.gz` |
| `branches.json` | 六臂继承的祖先、后缀增量、累计真实监督、覆盖、视觉输入、步次和各分片成本。祖先成本共享，缓存预热另查对应作业 |
| `training.csv`、`exposure.csv` | 仅选步。固定训练 192 件总表及按复见拆分的附表。对每个 cutoff，用 replay 和 camera 共同后缀截至该步的工件集合划分 paired=1 和 0，原序和新件组沿用同一分组。revisit 记录该臂实际复见方式。原序 384 的同一批读数随 cutoff 重新分组，不重复计入样本量 |
| `grid.csv`、`decisions.csv` | 仅选步。保留全部 24 个候选位置与 6 个决定，含重抽选择频率和相对所选点的 CE 差 |
| `comparisons.csv` | 按下述方向给出配对差与区间。选步表含 480 早期诊断，复查表只有固定 576、672 和 chosen 策略 |
| `summary.json` | 调用命令、模块摘要、随机种子、输出摘要和选择来源。两阶段使用不同新目录 |

**主读数取复查表的 `policy=576, metric=ce, subset=all`**。每架构看 `new_minus_replay` 和 `camera_minus_replay`，负数代表左侧方法损失更小。同时报告 new 减 camera、各后缀减 original、同方法 t320 减 m512 和交互。交互为 t320 的方法差减 m512 的同一方法差。672 步覆盖全部后缀。chosen 可跨步，须并列披露所选步数。每项差在相同工件上计算，按 24 产品配对重抽 2,000 次，种子 20261228，报告 2.5% 和 97.5% 分位数。二元项的 up / down 是 0→1 / 1→0，误报的 up 为恶化。可见件 `vis_alarm` 为召回，正常和不可见分别为误报。

**workspace-inference**　换机位同步改变待检和参考图，也可能改变真值。第 672 步含产品未对齐的位置。复查与 A6 共享工件，区间不能表征更换训练种子的波动。训练分层仅作诊断。

## 复验

在实验根目录执行的 CPU 合成夹具核验通过 9 项，涉及[评测入口](../tests/test_scale_probe.py)和[分析流程](../tests/test_scale_choice.py)。覆盖源代码一致性、三问数值、身份隔离、父快照替换、同分顺序、固定复查点、交互方向、复见分层和两阶段重算。未读取真实预测，真实 GPU 评测和真实分析在本次代码核验中均为 `unverified`。

```bash
source env.sh
taskset -c 28-31 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$LT_PY" -B \
  -m unittest discover -s tests -p 'test_scale_[pc]*e.py' -v
```

**正式命令 · unverified**　`A6` 是包含 `choices.json` 的 A6 选步目录，`SEL` 与 `CHECK` 是 `$LT_ROOT/scores` 下不同的新目录，均用绝对路径。先登记训练和选步运行，再执行第一条。按 `scale_choices.json` 的 evaluations 逐一生成复查配置，绑定 `fit_choice` 及 `fit_choice_sha256`，完成复查运行及登记后再执行第二条。

```bash
source env.sh
taskset -c 28-31 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$LT_PY" -B \
  -m lt.scale_choice --a6 "$A6" --out "$SEL"
taskset -c 28-31 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$LT_PY" -B \
  -m lt.scale_choice --a6 "$A6" --recheck "$SEL/scale_choices.json" --out "$CHECK"
```
