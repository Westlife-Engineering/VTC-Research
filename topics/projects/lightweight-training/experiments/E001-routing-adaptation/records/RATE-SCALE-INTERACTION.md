# DScale8c · 学习率是否改变新工件相对重放的收益

2026-12-28 · gpu41 · Tier 3 CPU · workspace-inference。落实 [DScale8 的跨学习率比较](RATE-SCALE-EVAL.md)，承接 [DScale3](SCALE-EVAL.md) 和 [DScale8 选择与复查](RATE-SCALE-CHOICE.md)。已知 DScale3 汇总和可能出现的选择回退。本节在实现和合成测试前固定。只做配对重算，不训练、不改变选步和报警规则。

## 估计量

- 主比较分别针对 m512、t320。在相同的 576 个 `a6_recheck` 工件，各计算绝对第 576 步的 Δ = (new − replay)₂ − (new − replay)₁，下标 1 为 DScale3 的 10⁻⁴，2 为 DScale8 的 2×10⁻⁴。先按工件计算四个读数的差，再求等权平均。主指标为三个问题的菜单 CE 平均值。Δ < 0 表示升率后新工件相对重放更有利。即使 Δ < 0，高率下新工件也可能仍比重放差，须同时看两个单率差值和各后缀高减原率的结果。
- 这时每臂从 384 步再训练 192 步，合计 4,608 件次、13,824 题次。后缀前 1,536 个位置对齐产品、可见状态、路由与题面。学习率覆盖整个前缀和后缀，各率在同网内各有一个共享起点。另列 384 步高减原率的差，避免把父训练差异当成续训阶段才产生的改变。
- 辅助 `chosen` 使用两研究各自冻结回执，逐架构、逐率、逐后缀取所选步，不重新选择。选回 384 步时，每网原率取 A6 original，高率取 A7 fast。两臂都选回同一个起点则使用同一份作答，差为零，允许区间退化。若单率差为零，另一率差仍需实际计算。选步比较包含曝光量差异，672 步还混入最后 768 件次的产品构成差异。另报 t320 减 m512 的跨网络比较。
- 复用同一组 24 产品配对整簇重抽，种子 20261228，2,000 次。每次各指标子集重新归一化权重，所有端点共享抽样序号。取 2.5% 和 97.5% 分位数，不用两个区间的端点相减。逐项区间未做多重校正。这里仅反映已训练模型面对不同产品构成的变化。单种子、适应性探索与面板复用限制外推。
- 并列三字段 CE、三问首符号平均命中率、Brier、全体与可见件三问全对、可见件去空严格双属性、类型与方位命中、可见召回、正常及不可见误报。CE、Brier 和误报降低更好，命中与召回升高更好。二元指标直接比较两套作答时保留同件 0→1 及 1→0。差中差本身不计作二元转移。

## 证据边界

先核验两个正式复查汇总和各自文件摘要、回执及端点映射、训练链与同率起点、相同后缀输入。只读上述两网两后缀固定与所选步及原点对应的复查作业。复查工件、视角、支持图、64 个待检和 16 个参考视觉token、路由、张量指纹、问题顺序、真值、位置与长度应逐一对齐。根据候选 logits 重算 CE，首符号以实际贪心 ID 为准。核对来源登记、快照文件与已加载权重的不同摘要、端点指标及可对照的上游配对输出。只从冻结回执获取已放行选择，不读选步工件、选步逐题预测、开发或封存面板，也不拟合阈值。

## 实现与复验

[入口](../lt/rate_scale_interaction.py)对物理作业去重并调用 [DScale11 的端点核验](../lt/expansion_contrast.py)，逐题记录沿用 [A6 的判读](../lt/fit_read.py)。两个研究的复查输出都须与各自汇总摘要一致。DScale3 另须匹配[既有复查](SCALE-RESULTS.md)的摘要。作业清单的逻辑 `original` 在 DScale3 对应 `phase=original`，在 DScale8 的 m512 和 t320 对应 `phase=fast`。两个研究共享相同的 A6 选择回执和复查工件，但同一架构在两率下的起点分别核对。程序只从训练验收账本核对更新、曝光和输入轨迹，不重算训练过程。排除 camera 及其余架构的逐题预测。

**local-measurement** · 2026-12-28 · gpu41 CPU 36–37。初始方案 SHA-256 为 `4b3f4270d0d277c7f74c6b51d6d595ca058cf87ac1dbf0db4ca794cd94fa987a`，实现为 `0a1523513fbf9c5d94b0ebc4a4805cba82c5af2a9417234a7380c1f332978282`，[新增测试](../tests/test_rate_scale_interaction.py)为 `600e877b0e1b7b04e0393e5994c84640e6cf613bbb2f42e062400ee59d4d3091`。

初测发现把 384 误改为 576 仍会通过权重集合检查，因为两者原本都要复查。已增加冻结候选表中选择标记与决策表的一致性检查，该反例复测通过。最终 7 项新增合成测试和 1 项复用的逐题合成测试均通过。双研究合成作业在逐题读取处注入数组，另测逐题身份及布局错配。用两研究各自的评分函数生成配对参照，并在 2,000 次重抽上按产品求和与子集计数复算交互区间。合成结果不代表真实复查通过。控制台未另存日志，复验命令如下。

~~~bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHONPATH="$LT_EXP/tests:$PYTHONPATH" taskset -c 36-37 timeout 900 "$LT_PY" -B -m unittest -v \
  test_rate_scale_interaction test_expansion_contrast.TestExpansion.test_identity_and_layout_mismatch
~~~

正式命令已在两套复查均验收后执行，见[双率复查结果](RATE-SCALE-RESULTS.md)。`DS8`、`DS8_SHA` 取 DScale8 复查目录与其 `summary.json` 的 SHA-256，`OUT` 指向 `$LT_ROOT/scores` 下全新目录。保持上面的环境设置。

~~~bash
DS3="$LT_ROOT/scores/dscale3-recheck-20261228T091032Z-gpu41-465fa3ee-94bc-4657-b9e9-f9096671827c"
taskset -c 36-37 timeout 900 "$LT_PY" -B -m lt.rate_scale_interaction \
  --scale "$DS3" --scale-sha 4e520a6c587c30550dabdf8b20671ca4c5ec390a3d02f1ac08c03faf6ff0d046 \
  --rate "$DS8" --rate-sha "$DS8_SHA" --out "$OUT"
~~~

## 读表

- `comparisons.csv` 实测 294 行。主行取 `arch=m512` 或 `t320`、`policy=576`、`contrast=rate_interaction`、`metric=ce`、`subset=all`。此处 `before` 与 `after` 分别为原率和高率的 new 减 replay。所有行的 `delta` 均按 after 减 before，`lo/hi` 为配对区间。
- `rate_new`、`rate_replay` 是单后缀的高减原率，`rate_original` 是 384 步父训练的高减原率。`arch=t320-m512` 在每个学习率内先作架构差。`policy=chosen` 的 `d3_*` 和 `d8_*` 列显示四个网络与学习率组合的实际选择步。比例均为小数，`up/down` 为工件数。
- `sources.csv` 每个实际端点一行，含运行、登记、权重、布局及预测摘要。写出前应核对 DScale3 的 286 条和 DScale8 的 308 条上游对比，包括两种不同编码的架构交互。DScale3 未列全体三问全对的区间，核对其三类工件的正确数后用同组重抽计算。`summary.json` 保留命令、输入、脚本与输出摘要。
