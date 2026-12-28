# A9b · 同一工件在三个初始化下，真值概率分歧能解释多少训练差异？

2026-12-28 · gpu41 · Tier 3，CPU 补充分析。**已知** [A6g 单种子复查](FIT-NULL.md)中，可见件的每题条件属性 CE 差中差在 384 步为 +.0890，按三问 CE 选步后为 −.0690（local-measurement，种子 42）。新增两个初始化的复查结果尚未读取。此处在 A6g 后提出问题，沿用 [A9 预注册](SEED-REPLAY.md)及[审计](SEED-AUDIT.md)，不改变训练、选步、复查或 A9 主判据。

## 先看哪些差

沿用 [E001 宿主和数据修订](../PLAN.md#gpu41-实施记录与比较约定)。输入为原 A9 复查 B3，同一工件的三问各自使用 64 个待检视觉token、16 个正常参考视觉token，无额外视觉token。Global、DIV、Pool 固定轮换。训练域 [a6_recheck](SELECTION-DATA.md) 576 件含可见 288、正常 144、异常件当前视角不可见 144，24 产品。只分析冻结候选菜单的自然对数 CE。

1. **等曝光**。先比较每个网络 original 减 repeat。384 步各 3,072 件次、9,216 题次，前者见 3,072 件，后者将 768 件按同序重复四遍。差中差为 Transformer-320 的变化减 MLP-512 的变化。分别看全体三问 CE、可见件二元与具体贡献、可见件每题条件属性 CE。在 `effects.csv` 筛 `contrast=original_minus_repeat`、`policy=384`，差中差用 `arch=interaction`。
2. **选步敏感性**。同样读 `policy=old` 和 `chosen`。old 全部使用种子 42 的步数，新件 384、重复 MLP-512 为 288、Transformer-320 为 192。chosen 使用各自的四选一，允许复用共同的 96 步。逐种子核对条件 CE 差中差的方向，若只有均值同向，保留反例。另筛 `arch=interaction`、`policy=original_minus_repeat`，`contrast=384_minus_old` 或 `384_minus_chosen` 给出差中差随选步变化的直接配对区间。选步比较会混入不等曝光，chosen 的分歧也包括检查点选择变化。
3. **后段变化**。按 `policy=repeat` 分解 384 减旧步和 384 减自身选步，辅助看 MLP-1536 的重复组，旧步为 192。近等参两组还列 `policy=original` 的 384 减自身选步。对是否过拟合的判断仍需合看 A9 的固定训练、选步和复查三组损失。

## 单种子、平均概率与差值

以下为计算约定（workspace-inference）。每题按原候选顺序从 logits 归一化。令 $p_s$ 为种子 $s$ 的真值概率，$E$ 为对 42、17、2026 等权平均。逐题计算

$$
L=E[-\log p_s],\qquad M=-\log E[p_s],\qquad J=L-M\ge 0.
$$

`mean`、`mixture`、`gap` 依次给出这三项或其配对变化。先在同一工件、相同选项上平均概率，再计算混合损失。每个比较都有 $\Delta L=\Delta M+\Delta J$。端点 $J$ 看初始化之间对真值给出的概率有多不一致。它无法识别错误选项之间的分歧。另在 `metric=ce` 行报无标签 `js`，即各完整菜单分布对平均分布的 KL 的等权均值，再按三问平均。两项都保留浮点舍入误差。比较中的差值可正可负。

**如何判断哪项变化更大**。对 `ce`、`binary`、`conditional_equal`，`gap_minus_mixture` 在差值表给出 $\Delta J-\Delta M$。它与 $\Delta L$ 严格同号时，$|\Delta J|>|\Delta M|$，总变化方向由真值分歧项主导。异号时平均概率项更大。仅当两者的配对区间都排除零才说该大小关系在产品重抽下稳定。若两项抵消，分列方向，不算占比。混合只用于算术诊断，不能据此新增部署臂、推断初始化总体方差、把 $M$ 当作不可约噪声，或认定具体视觉证据的因果作用。

**门控与属性**。在单种子及完整菜单混合后各依 [A6g](../lt/fit_null.py) 拆分。可见性题 `vis` 及类型和位置的正确空或非空事件 `type_binary`、`loc_binary` 合为 `binary`。可见件再加去空真值的 `type_specific`、`loc_specific`，合为 `specific`，其余工件这两项为零。五项均已除三，逐件 `binary + specific = ce`。包含所有真值可见件，即使模型漏报也保留。

- `conditional_per_question` 仅限可见件，等于 `specific × 3/2`。这是核对 A6g 的主读数，按两道属性题取平均。设 $g_s$ 为该题非空概率，$c_s$ 为去空真值概率。完整菜单先混合再去空所得真值概率是 $E[g_s c_s]/E[g_s]$。此行及具体属性贡献的 `gap` 为有符号余项，可能为负。
- `conditional_equal` 先对每个种子去空，再对 $c_s$ 等权平均。单种子读数与上行相同，这一行的端点 `gap` 是非负的条件 Jensen 差。该行单独诊断，不能代入上面的三问恒等式。

同件先配对再按 24 产品成块有放回重抽 2,000 次，种子 20261228，每次按所含子集件数归一化。列尾 `_lo`、`_hi` 是配对重抽 2.5% 和 97.5% 分位数。先计算差再求区间。逐种子列为 `seed42`、`seed17`、`seed2026`，`seed_min`、`seed_max` 为三点范围。区间以三次初始化、当前选步、固定数据顺序和当前产品为条件，未重选步或做多重比较校正。三次预测仍只计同一件。结论不外推至新产品、封存组或其他视觉token预算。

## 运行和验收

在 E001 目录执行。先完成 A9 两阶段评分，将 `SELECT`、`RECHECK` 设为 A9 选择与复查的绝对目录，`SELECT_SHA` 和 `RECHECK_SHA` 分别取两阶段验收登记的 summary.json SHA-256。输出为 `$LT_ROOT/scores` 下新目录。**真实命令 unverified**。

```bash
source ./env.sh
A6SELECT="$LT_ROOT/scores/fit-select-20261228T070844Z-gpu41-b9e1d1ed-a373-465a-92fe-673b6a9fb7fe"
A6RECHECK="$LT_ROOT/scores/fit-recheck-20261228T073035Z-gpu41-712305d4-d25e-4cb5-b16b-370d151c2958"
OUT="$LT_ROOT/scores/seed-uncertainty-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 taskset -c 32-33 "$LT_PY" -B -m unittest discover -s tests -p 'test_seed_uncertainty.py' -v
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 taskset -c 32-33 "$LT_PY" -B -m lt.seed_uncertainty \
  --a6 "$A6SELECT" --a6-recheck "$A6RECHECK" --select "$SELECT" --select-sha "$SELECT_SHA" \
  --recheck "$RECHECK" --recheck-sha "$RECHECK_SHA" --out "$OUT"
```

[入口](../lt/seed_uncertainty.py) 内置复用 `seed_choice.A6_SHA`、`fit_null.CHOICE`、`fit_null.RECHECK`。从 [A9](../lt/seed_choice.py) 的 `audit_receipt` 和已验收复查摘要追溯训练审计、选步目录、权重摘要和来源表。仅复读所需复查端点，逐项核对 [登记、布局与问答](../lt/fit_read.py)，不加载模型权重、不重跑选择。任何证据不符或数值绝对误差超过 1e−12 均停下，原始预测保存的 CE 对独立重算沿用 A9 原容限。

- `sources.csv` 保留物理端点与 `$LT_ROOT/runs/<run>/pred.jsonl` 摘要、逐题及逐件最大误差。`points.csv` 为 15 个策略端点共 510 行，`steps` 依 42、17、2026 排列。`effects.csv` 为 19 个比较共 646 行。
- `summary.json` 记录输入和输出摘要、命令、模块、环境及 CPU。核对 `matched.checked=68`，即 17 个 A9 共有比较乘三种子与等权均值，核对全体三问 CE 差值、两端分位数和种子范围。其余两个比较直接配对选步前后的差中差。

**实现自查，非独立**。2026-12-28 在 gpu41 CPU 32–33 通过上述 [6 项合成测试](../tests/test_seed_uncertainty.py)，覆盖题序、选项、布局、摘要篡改、属性余项为负、仅错误候选变化、共同 96 步和产品配对。另用合成的 576 件、24 产品和 2,000 次重抽检查命令入口、来源索引与表格回读，替换真实收据、题单和预测加载，68 项共有比较最大误差 1.11×10⁻¹⁶。放大合成面板时，随行号无界增加的 logits 偏移曾使生成器的解析值超出容限，已将测试偏移限制在每 12 行内循环并复验，保留原验收容限。此处未读取真实题单、权重或预测，正式读数待 A9 复查后登记。
