# L3　训练时聚焦高偏离视觉token 的增量

2026-12-28 · gpu41 · Tier 3 CPU · [训练计划](../configs/l3.json) · [聚焦机制](../lt/mass.py) · [L2](FOCUS-AUDIT.md) · [独立审计](../lt/focus_training.py) · [单测](../tests/test_focus_training.py)

**workspace-inference**　同一图里，聚焦偏离较高的待检视觉token 可能让回答更常从“无可见缺陷”变为具体象限。要支持学到了更好的方位辨别，还需检验在相同部署下，训练权重是否改善了去空后的真值排序，是否比反向和错位对照更好，以及要付出多少阴性误报。这里锁定 L3 分析，未读 L3 实测。O5a 的同题换图与本次单图原序评测有不同的配对单位、题面和批次，不能从本次 AUROC 直接推论同题辨别。

## 比较顺序

令 `Y(T,D)` 表示以 T 训练后按 D 部署的同一指标。0 为显式零偏置 `zero`，F 为 `focus1`，P 可取 F、`roll1`、`reverse1`。0 也走显式因果掩码路径。所有部署都保留原图 wide 的 64 个待检视觉token 和首张正常支持的 16 个参考视觉token。仅在待检图之后的文字读取待检键时，按 [focus_weights 和 mask](../lt/mass.py) 为非零方案加入 log 倍率。FP32 倍率均值为 1，加入 BF16 偏置后的实际注意力概率还取决于各键的内容。roll 按光栅序循环移 32 位，reverse 在偏离值稳定升序上分配降序倍率。

在各自的训练网络内先看 `primary.csv`，主指标为可见件实际定位 `loc_hit`、去空真值唯一最高 `loc_strict` 及可见对全部阴性的可见性 AUROC。dev1、dev2、合并面板分列，三种差值、两个网络，共 54 个估计。前 18 个为主交互。

| 差值 | 公式 | 解释 |
| --- | --- | --- |
| `focus1_interaction` | [Y(F,F)−Y(F,0)]−[Y(0,F)−Y(0,0)] | 聚焦训练是否改变部署聚焦的效果 |
| `focus1_train_fixed` | Y(F,F)−Y(0,F) | 部署固定为聚焦，换权重还有多少收益 |
| `focus1_train_zero` | Y(F,0)−Y(0,0) | 去掉部署聚焦后，训练差异是否还在 |

正交互可能完全来自 Y(F,0) 变差。只有固定部署的增益、去空方向、两组一致性和阴性代价也支持时，才考虑推进。若两种固定部署增益相近，训练可能有迁移效果，缺少部署依赖。实际定位改善而 `loc_strict` 与真值领先分差均未改善时，保留“更常报警”这一解释。

`specificity.csv` 为反向与错位的次要反证。P 替换 F 即得各自的前三项。另看下列差值。

- `P_train_at_focus` 为 Y(P,F)−Y(0,F)。将其和 `P_train_fixed` 对照，检验反向训练是否在相同反向部署下弥补了原先的损失。还要看 `effects.csv` 中的 `P_deploy_zero` 即 Y(0,P)−Y(0,0)、`P_deploy_fixed` 即 Y(P,P)−Y(P,0)、`P_total` 即 Y(P,P)−Y(0,0)。如果偏置本来有害而重训后不再有害，不能直接推出该偏置有用。
- `match_focus_vs_P` 为 [Y(F,F)−Y(P,F)]−[Y(F,P)−Y(P,P)]。即使两个匹配方案同样有效也可能为正，表示匹配倾向。
- `focus_specific_vs_P` 为 [Y(F,F)−Y(F,0)]−[Y(P,F)−Y(P,0)]。这是对同一个 F 部署扰动的反应差。若反向或错位训练同样有效，降低对高偏离位置特异性的判断。完整对照方向在 `summary.json` 的 pairs 和 interactions。

## 答案、代价和不确定性

- 每组 96 件可见、正常和不可见各 48 件，共 192 件，合并后各分母翻倍。每次部署同件独立作答四题，原菜单，单图 B4，记录全词表首符号。实际命中要求首符号严格正确，无效计错。三问全对 `singles` 指可见性、类型和定位同时正确。去空读出仅用于评分，真值并列计错，`loc_concrete` 另保留候选序打平。AUROC 按 Yes 减 No 排序，平分计半。另分正常和不可见作阴性。可见性答 Yes、属性答具体分别算报警，无效回答不计报警。
- `counts.csv` 共 32 个训练与部署条件 × 3 个面板。命中、并列和报警为件数，`loc_score` 是最高具体分减无缺陷，`loc_margin` 是真值减最强其他具体项，`loc_truth_vs_none` 是真值减无缺陷，分差按件平均。按 `visible`、`normal`、`invisible` 查各自代价。
- `flows.csv` 保留可见件每个直接比较的完整状态转移。实际回答分空、真、其他具体、无效，去空分唯一真、唯一错、并列。先核对 `none_to_true`、`none_to_wrong` 和相反方向，再核对 `wrong_to_true` 与 `true_to_wrong`。`wrong_changed` 是错转错中改投另一错误象限的子集。各状态转移总和等于对应分母。交互的两条边按 `summary.json` 追溯。
- `effects.csv` 的 delta 为 after 减 before，交互的 before 和 after 均为配对差。up/down 为逐件变化正和负的件数，交互时计逐件效应变强与变弱，AUROC 留空。比例乘 100 得百分点。每次所有方案共用重抽权重，`lo/hi` 按产品整块，`item_lo/item_hi` 按工件有放回重抽，两者均取 2.5% 与 97.5% 分位。合并时同一产品横跨两组共同重抽，AUROC 允许跨组配对并在每次重抽重算，保留有效次数。单种子、复用开发组、多重比较和训练波动均未纳入区间，按探索性诊断解释。

## 训练暴露与输入核验

**workspace-inference**　所有条件来自同一 A1-m512 第 96 步，warm 768 件，global、div、pool 各 256 件，三问 2,304 个监督项。每个 L3 训练再看相同 tune 384 件，单轮 48 步，每步 8 件，三问共 1,152 个监督项，未加 binding 训练或教师调用。8 次训练共享样本，独立工件数不会乘八。

| 网络 | 可训练参数 | 学习率 | 与 A1 的关系 |
| --- | ---: | ---: | --- |
| mlp | 3,674,112 | 0.0001 | 直接更新 m512 全部权重 |
| map | 463,488 | 0.001 | 冻结 m512，在待检视觉token 上训练 8→128→3584 的零输出残差 |

比较两个网络时结构、学习率、容量和可读信号共同变化。固定网络后才隔离训练策略。复核每份训练的 0、24、48 步权重与优化器状态、完整训练流、逐件问题和输入长度、首批损失、逐步梯度与损失。相同偏置下两网络首批损失应一致。流中包含 `train_mass`，不同策略的流摘要可以不同，其余字段逐项对照同一清单。

只接受八份登记通过的 L3 原始评测及各自通过的训练父项。用已登记的两份 L2-64 一倍评测锚定支持、选点、偏离、倍率与位置，历史权重不混入 L3 估计。用冻结 CPU 缓存核对训练和开发的原视觉向量摘要、支持池化、64 个选点与聚焦倍率，严格检查 GPU 记录的三种非均匀倍率排列。复算偏离绝对差须小于 5×10⁻⁶，聚焦倍率相对差小于 0.005，截点逆序小于 10⁻⁵。评测还核对四题位置、长度、题面和首符号，map 同权重各部署的适配后向量摘要必须一致。MLP 没有保存适配后摘要，训练未保存独立位置张量，两阶段均未保存实际逐层注意力概率。审计只核查已记录的输入、代码与响应。

## 复核

在 E001 目录执行。正式命令须在 `configs/l3-dev.json` 与作业快照一致、八份登记通过后运行，尚未执行（unverified）。`RUNS` 为八份原始推理绝对目录，顺序任意。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
L3_AUDIT_HISTORY=1 timeout 1450 taskset -c 24-27 "$LT_PY" -B -m unittest discover -s tests -p test_focus_training.py -v
out="$LT_ROOT/scores/focus-training-$(cat /proc/sys/kernel/random/uuid)"
timeout 1450 taskset -c 24-27 "$LT_PY" -B -m lt.focus_training \
  --runs "${RUNS[@]}" --out "$out" --bootstrap 2000 --seed 20261228
```

**local-measurement**　2026-12-28，gpu41 CPU 预检 7 项通过。五项合成覆盖偏置排列与篡改、训练状态、部署父项、交互方向及实际和去空转移。两项历史预检核验 E1-map 已登记的三份检查点及 A1-m512、L2-64 的 384 件。首次对照旧表时测试误将旧版三问准确率字段写为 `visible_singles`，改为读取 `visible_singles_accuracy` 后，[历史表](../results/focus.csv) 16 个条件的七项件数及合并阴性 AUROC 均复现。把同份历史预测复用于各训练条件，主表训练差与交互及其两种区间全为零。开发缓存合并摘要 `7a2d6b2fe689f689fe61079465eb89ab0b8bf56640637fd4eca08aced64fb08f`，最大偏离绝对差 5.96×10⁻⁷、最大倍率相对差 2.84×10⁻⁵，截点无逆序。预检只向终端输出，未登记 L3 结果。

- [训练配置](../configs/l3.json) SHA-256 `8cc84e4650b7dd13628dd03e65e72793eb7606ff18748e72c13b05fe7935fe01`
- [脚本](../lt/focus_training.py) SHA-256 `abbe71e4dac4e273a4303565af44d5d60234117aa980d4bffbf1d1cc58c75e53`
- [测试](../tests/test_focus_training.py) SHA-256 `9c5f4dc34604c3f0d56ba6c33208094a9eaa42d16468936dbf2a222f1da191db`

