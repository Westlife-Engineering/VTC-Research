# E002 最后阶段证据

[切换模型和支持](readout.html) · [最后一组报告](../../REPORT-RESUME.md) · [Routing 综合](../../ROUTING.md) · [复核手册](../../RUNBOOK-RESUME.md) · [原判据和修订](../../RESUME.md) · [前四次运行的表](../increment/README.md)

## 从一个问题查起

| 想核查的判断 | 最短路径 |
|---|---|
| 异常窗的影响可否传到另一件正常工件 | 从 [V1 主表](sender-main.csv) 取 `stratum=all, contrast=O.V-N, kind=kv, term=E`，依次看 W、F、yes。对照 [判据](sender-decision.csv)、[同件转移](sender-changes.csv) 和 [反例](sender-examples.csv) |
| 正常图先在内部交流是否有益 | [O5 主表](history-main.csv) 取 `metric=D, term=A`，读 a、a-b、a-s、a-r。再看同机与异机 D、mN 和 mV 各自怎么变。回查 [实答](history-answers.csv) 与 [各层改动](history-capture.csv) |
| 是读多少，还是读什么 | [O6 主表](spacing-main.csv) 看 a-t，随后看 a-i 与 m-t、a-m 与 i-t。用 [逐层记录](spacing-layers.csv) 查总质量和条件分布，用 [同一题的改变](spacing-flips.csv) 查原始回答 |
| 位置先验能否解释选择 | [O7](affinity-main.csv) 先固定模型和间隔，看 `role=normal, metric=H` 的 live、center、live-roll。再与 [O6 首层](spacing-first.csv) 区分输入规模 |
| 让正常图和窗外内容竞争是否有用 | 用 [V7 主表](compete-main.csv)、[同件差](compete-contrasts.csv) 对照 y 与 a、e，查 [剂量](compete-geometry.csv) 和 [多问重叠](compete-task-overlap.csv) |

## 读表时保留方向

- 本次子运行 Z 使用 X 已见的 18 品、360 对工件。V1 有 351 对符合分区约束。V 和 N 各占一个独立工件，各自作答。R1 和 R2 是同一待检件的两次单支持条件。比例以 1 为满量，分数 m 为 Yes 相对 No 的对数分差。D=mV−mN，C=(mV+mN)/2。模型间只对比概率量及差值。区间按 18 品配对重抽 4,000 次。分品、分头和极值件只作定位。
- V1 在第 8 个视觉块更换 U 从 T 或 P 读取的键 k、值 v 或两者 kv。O 是同品同机位另一正常工件。O.V-N 固定 O 作接收者，供体取 V 减 N。T 是标注触及的窗，P 是匹配窗。E=T−P。W 为供体分差为正计 1、为零计半的比例，F 为供体分差，yes 为真实 Yes 之差。小写 t、p 用于物理端点。身份、交换与同换 O 另列。O 的 Yes 是误报。
- O5、O6 的自然臂 a 共用两张完整图的答案。same 是同机，shift 是同件正常图换邻机，A=same−shift。O5 的 b 禁读前格，s 改用等质量自身值，r 反向可见。O6 的 i 只换正常库内条件权重，m 只换库的总质量，t 同换。AD 改短，原生改长。主表 `a-t` 始终是 a 减 t。判据按长减短判断，网页按改动减原样展示。
- 主表中的 `within_auc` 为品内排序，平局算半。answers 用件数，main 用均值或比例。batch 为按批留出整品，用其他品的正常件定目标误报 10% 的门。control 沿用自然同机门。两者均不改变实答。changes 按 before 到 after，表中含干预回原样的方向。nIJ 是转移数，二元 0/1/2 为 No/Yes/无效，排序为负/正/平。flips 只列确实改变的二元答案，固定原样到干预的方向。
- O7 的 H 是正常库内部对应概率减全交叉对照。live 为原格相位，roll 只轮换位置，center 共用中心位置。原始值是概率差，报告将其乘 10,000。16 个均值池和 12 格构成的短输入，与 O6 的 576 加 576 行不能直接合并。
- V7 的 y 是逐行竞争，a 为原样，m 和 e 是同头常数，分别保持混合系数均值和写入能量。s 轮换，q 只保留待检侧逐行变化，w 和 d 分别用错机位提供系数或方向。task-deltas 用正确性差，正常二元 +1 表示救回。方位和两问均对各以 328 件为分母。无题不计。

## 全部表及数据行数

**V1 · 第一次跨窗**　[sender-answers](sender-answers.csv)（156） · [sender-changes](sender-changes.csv)（384） · [sender-decision](sender-decision.csv)（6） · [sender-dose](sender-dose.csv)（504） · [sender-examples](sender-examples.csv)（1,404） · [sender-main](sender-main.csv)（4,174） · [sender-model-diff](sender-model-diff.csv)（168） · [sender-origin](sender-origin.csv)（40） · [sender-parsers](sender-parsers.csv)（156） · [sender-product](sender-product.csv)（288） · [sender-strength](sender-strength.csv)（6）

**O5 · 正常格的历史**　[history-answers](history-answers.csv)（96） · [history-capture](history-capture.csv)（896） · [history-changes](history-changes.csv)（560） · [history-decision](history-decision.csv)（2） · [history-delivery](history-delivery.csv)（1,792） · [history-direction](history-direction.csv)（52） · [history-examples](history-examples.csv)（104） · [history-flips](history-flips.csv)（900） · [history-main](history-main.csv)（2,058） · [history-products](history-products.csv)（1,512） · [history-readers](history-readers.csv)（64）

**O6 · 跨图间隔**　[spacing-answers](spacing-answers.csv)（96） · [spacing-changes](spacing-changes.csv)（896） · [spacing-decision](spacing-decision.csv)（4） · [spacing-direction](spacing-direction.csv)（88） · [spacing-examples](spacing-examples.csv)（176） · [spacing-first](spacing-first.csv)（216） · [spacing-flips](spacing-flips.csv)（357） · [spacing-layers](spacing-layers.csv)（1,792） · [spacing-main](spacing-main.csv)（2,940） · [spacing-products](spacing-products.csv)（2,160） · [spacing-readers](spacing-readers.csv)（64）

**O7 · 首层对应**　[affinity-decision](affinity-decision.csv)（2） · [affinity-examples](affinity-examples.csv)（96） · [affinity-heads](affinity-heads.csv)（896） · [affinity-main](affinity-main.csv)（906） · [affinity-products](affinity-products.csv)（864） · [affinity-regions](affinity-regions.csv)（35）

**V7 · 末块竞争**　[compete-answers](compete-answers.csv)（96） · [compete-arms](compete-arms.csv)（512） · [compete-changes](compete-changes.csv)（832） · [compete-contrasts](compete-contrasts.csv)（832） · [compete-decision](compete-decision.csv)（3） · [compete-flips](compete-flips.csv)（123） · [compete-geometry](compete-geometry.csv)（3,458） · [compete-main](compete-main.csv)（16） · [compete-products](compete-products.csv)（288） · [compete-strata](compete-strata.csv)（2,176） · [compete-task-deltas](compete-task-deltas.csv)（39） · [compete-task-overlap](compete-task-overlap.csv)（2） · [compete-thresholds](compete-thresholds.csv)（576） · [compete-workers](compete-workers.csv)（16）

**运行账**　[cost](cost.csv)（1） · [waves](waves.csv)（5） · [workers](workers.csv)（121）

[清单](manifest.json) 的 outputs 将每张表连回仓外来源。inputs 记录来源指纹，extras 记录网页和本页指纹。工作进程的回答行数包含复用和重放，不能当成新样本数。原始预测、逐层明细和失败尝试留在 gpu41，定位见[运行手册](../../RUNBOOK-RESUME.md)。网页直接打开即可，无联网或脚本依赖。
