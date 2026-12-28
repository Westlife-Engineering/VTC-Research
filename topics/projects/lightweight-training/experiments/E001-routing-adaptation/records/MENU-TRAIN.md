# J1 单图三问的换序训练

2026-12-28，gpu41，Tier 3 CPU。[内核](../lt/menu_train.py) · [测试](../tests/test_menu_train.py) · [无图先验与换序诊断](PRODUCT-PRIOR.md)。本记录仅覆盖制题与损失自查。未读取开发面板、模型预测、图像或权重，也未运行训练。训练建议为 workspace-inference，核验数字为 local-measurement。

## 固定输入与对照

只用原 `tune.jsonl`，SHA-256 为 `05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d`。沿用 384 件的工件、视角、参考、顺序和所有单问真值。每件按 vis、type、loc 各读两遍，先原三问再第二组三问。同一工件六道独立请求可以一次合批，不能跨问拼接上下文。一次遍历计 384 件、1,152 个原始问题、2,304 次单问曝光。按原 8 件一批即 48 次更新，每件损失先取平均再除以 8 反传。绑定题不进入该分支。

| 模式 | 第二次呈现 | 优化目标 |
|---|---|---|
| same | 原文、原序、单独编号 | 六问平均选项交叉熵 |
| rotate | 全菜单左移一位 | 同上 |
| semantic | 同 rotate | 同上，加语义对齐的双向 KL |
| letter | 同 rotate | 同上，加按原字母下标对应的双向 KL |

原问题不变。第二问 `parent_question_id` 指向第一问，`order_shift` 为 0 或 1。same 的 ID 取原 ID、`/repeat-original/` 和原提示串连接后的 SHA-256。其余三臂复用 [objectives.shifted](../lt/objectives.py)，沿用原 ID、`/rotate-one/` 和换序后提示串的 SHA-256。相同问题在不同实验臂保持相同 ID，配对后按 Run 和题号共同索引。若 H2 已用相同的换序问题，沿用相同题号。原题与变体没有落盘替换清单。

类型、象限菜单在训练中均左移一位，区别于既有开发菜单的左移四位、两位。可见性题只有两项，任何全移都只能互换。固定移位能检验单步排列敏感性，不能证明任意选项序下都稳定。

## 调用与损失

`second(q, field, *, same=False)` 只接收原训练单问。训练端为每个工件构造 `original` 和 `alternate`，各有三个 `(packed, question)`，每个 packed 与 [host.pack](../lt/host.py) 一致。逐件日志保留六个题号、字段、两次字母目标、语义真值、顺序、词数、实际支持及待检视觉token。示例训练接线 **unverified**。

```python
from lt.menu_train import SINGLES, second, loss

qs = [row["questions"][f] for f in SINGLES]
alt = [second(q, f, same=(mode == "same")) for q, f in zip(qs, SINGLES, strict=True)]
original = [(host.pack(slots, q, model), q) for q in qs]
alternate = [(host.pack(slots, q, model), q) for q in alt]
logits = host.logits([x for x, _ in original + alternate])
ce, penalty = loss(logits, original, alternate, mode)
((ce + weight * penalty) / objects_per_step).backward()
```

六份完整词表 logits 按上述顺序输入。交叉熵复用 [worker.task_ce](../lt/worker.py)，每问只在该问合法答案字母内归一化。第二问目标随真值位置移动。same 与 rotate 的 penalty 为带计算图的零标量，系数用 0。

semantic 用 `option_ids` 将第二问按原语义重排。letter 故意按相同字母对齐，不随语义重排，交叉熵仍使用真实答案。令 p、q 为一对问题对齐后各自的候选概率，含“无可见缺陷”。惩罚为 `0.5 × Σ (p−q) (log p−log q)`，等于两个方向 KL 的平均。通过 log_softmax 在至少 FP32 精度计算，梯度保留两侧。每件三项惩罚等权平均后返回，内核不乘权重。letter 会主动拉近语义不同的答案，可能与正确监督冲突。若 semantic 只优于 letter，还需与 rotate 比较，避免把负对照的受损解释为语义一致性的收益。

## 训练前权重

在相同初始参数、特征、支持、路由和预算下，仅用 tune 首三批，各 8 件，不更新优化器或调度器。对每一批，分别累加 8 件的 CE 梯度、semantic 梯度和 letter 梯度，每件都先除以 8，取同一可训练上投影权重的 L2 范数。记录与 CE 梯度的余弦、批次编号、初始化权重摘要及估计值。使用 `autograd.grad`，探查后确保参数与梯度缓存未改变。零梯度批次保留日志。若某项没有正的有限范数，先排查或报告不可定标。

沿用 [objectives.scales](../lt/objectives.py)。各自以 `scales(history, 0.30, names=(mode,))["all_weights"][mode]` 定标，history 每批的 `norms` 含 `task` 和对应模式。取正范数中位数，系数为 `min(1, 0.30 × median_task / (median_penalty + 1e-8))`，全程固定。semantic 和 letter 互斥，分别调用，避免多项同时优化的除数。目标是初始辅助梯度约为任务梯度30%，达到上限后实际比例可能更低。原始与加权比例均应披露。该选择不看任何开发统计，尚无 GPU 梯度或训练效果读数。

## CPU 核验

GPU41 的 `$LT_ROOT/scores/menu-train-60e07638-3483-4500-b2da-f7599b931f99/`。Qwen2.5-VL-7B-Instruct 本地处理器，`use_fast=False`、Transformers 4.49.0、Torch 2.4.1+cu121、Python 3.10.18，CUDA 空。源文件摘要见 `grad.log`，内核 SHA-256 为 `0133ce13850ed2504319f329499e3f0307496c77e6b45f9a5fa19215bb333796`。

- `token-input.log` 和 `token.log` 逐题用宿主模板和分词器核验原题、同序副本和左移副本，3,456 个不同 ID。描述串总摘要为 `9e9e0f313a8838b81be8f85e22f0c6896724c1f6a9322df5f3474f49fa0d846a`。每个候选（含否定）都换位置，原语义与提示文字一致，两个图像占位索引及非视觉长度不变。A 至 I 各自只增加一个 token，ID 为 32 至 40。
- 每问去除两个图像占位后的非视觉长度为 56、97、77。若待检和参考分别为 64、16 个视觉token，按打包公式推得长度 136、177、157，六问合批右侧补齐到 177。可见性正确字母均为 192 次，类型各 42 至 43 次，象限各 76 至 77 次。四种训练方案的题长预算一致，未测实际耗时。
- `tests.log` 的六项测试通过，包括 same 的 CE 与梯度等价、对齐方向、两边梯度和独立双向 KL 公式、极值和不合规输入。`grad-input.log`、`grad.log` 为第一个训练工件的 6 × 152,064 合成 logits，seed 42。三个换序臂的平均 CE 均为 1.389019，semantic 和 letter 惩罚分别为 0.378022、0.241561。非选项词表位置梯度全零。合成值只检查数值与梯度，不作为实际权重估计。

从 E001 目录重放 CPU 核验。日志中的输入程序只读 tune 和本地处理器文件。

```bash
source env.sh
a="$LT_ROOT/scores/menu-train-60e07638-3483-4500-b2da-f7599b931f99"
timeout 120 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p test_menu_train.py -v
timeout 180 taskset -c 8-11 "$LT_PY" -B -u - <"$a/token-input.log"
timeout 120 taskset -c 8-11 "$LT_PY" -B -u - <"$a/grad-input.log"
```


## J1 执行前约定

2026-12-28 · [配置](../configs/j1.json) · [训练接线](../lt/menu_update.py) · [训练循环](../lt/learn.py) · [回归测试](../tests/test_menu_update.py)。初稿建议取 0.25，GPU 实验前统一到 [TRAINING](../TRAINING.md) 的初始比例 0.30。四臂在 96 步 A1 和 192 步 A2 原序终点各复制一次，冻结共享 MLP，用同一初始 map 训练 384 件各 6 问，48 步，每批按 8 个工件平均。每件保留 64 个待检、16 个正常参考视觉token。每件三问的两次呈现一起算，严格核过原序和第二份的位置及长度。每个训练分片的 `stream.json` 记录原题与第二份的 ID 和循环位移，`menu.json` 记录初始权重、代码及三批梯度范数与余弦，`inputs.jsonl.gz` 对每件保留六项 CE、一致性和选点证据。same 和 rotate 不需要定标，另两臂的三批探查均不更新参数。

主比较为每个起点下 rotate 相对 same、semantic 相对 rotate。letter 是非语义惩罚对照，不要求它保留真值偏好。B1 单次请求，开发 dev1/2 的每件分别答原序和开发换序，先比可见类型、象限、两者均对及三问均对在两序同时成立的件数，再看去空具体项、多选一并列、真值分差、阴性和不可见报警。语义翻转减少也可能由两序都不回答属性造成。起点不同不解释成纯数据效应。

八项 CPU 测试通过，含用同一训练题目、模拟可微宿主跑通绑定、三批探查与参数更新前反传。模拟梯度量不作 GPU 权重。

## 两次提问都正确的工件

2026-12-28，local-measurement，[训练后评测](../configs/j1-dev.json)。[原序](../results/menu_train.csv)、[双序](../results/menu_train_order.csv)、[去空并列](../results/menu_train_ties.csv)、[配对分差](../results/menu_train_response.csv)。S1-J1、S2-J1、S1-J1order、S2-J1order。按 [属性复核](ATTRIBUTE-RESPONSE.md) 在 9 份评测上用 E2-B1-map 作 e1_map 对照。输出 `$LT_ROOT/scores/attribute-response-j1-20261228T014618Z-gpu41-7e02930c-fd17-4ee2-bd51-637fa5b4dc1f`，summary.json SHA-256 `76cafa01df210c85cb60b15897b10c6ee887dc83118f3153dabd585329b49f07`。

每组 96 件可见工件，左右为 dev1 和 dev2。去空项限具体候选，双属性指类型及方位。末列为去空后的类型首选在双序间改变语义的件数。

| 起点与训练 | 两序类型 | 两序方位 | 两序三问全对 | 去空两序双属性 | 去空换类型 |
|---|---:|---:|---:|---:|---:|
| A1 重复 | 16/13 | 24/19 | 10/4 | 25/16 | 35/39 |
| A1 旋转 | 16/14 | 24/18 | 10/5 | 24/17 | 35/39 |
| A1 语义 | 16/14 | 21/18 | 9/5 | 25/18 | 37/40 |
| A1 字母 | 12/11 | 15/10 | 6/3 | 15/13 | 53/41 |
| A2 重复 | 21/21 | 33/28 | 16/13 | 24/20 | 35/39 |
| A2 旋转 | 21/21 | 34/28 | 17/13 | 26/20 | 38/37 |
| A2 语义 | 21/20 | 35/28 | 17/13 | 25/21 | 31/41 |
| A2 字母 | 18/19 | 23/20 | 12/7 | 20/20 | 43/42 |

A2 起点的旋转、语义一致性相对重复，双序三问都只多 1 件。A2 语义一致性在首组减少 7 件去空类型变化，次组增加 4 件，方向不稳。字母对齐使 A1、A2 两序三问分别少 5、10 件，提示惩罚可能有害，却不能证明语义惩罚胜过仅旋转。83 对同产品机位异类型工件，A2 重复、旋转、语义的原序双差方向正确 61、61、59 对，两图真值均唯一 16、16、13 对，仍然混有选项差异。后续 J2、O5 固定题面只换图。
