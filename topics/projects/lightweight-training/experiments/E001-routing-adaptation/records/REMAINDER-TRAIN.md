# C5r · 专项训练会放大还是抵消峰格内容的效果

2026-12-28 · Tier 3 CPU · [核验](../lt/remainder_train_audit.py) · [测试](../tests/test_remainder_train_audit.py) · [C5](../configs/c5.json) · [原部署](../configs/c5-dev.json) · [补测](../configs/c5s.json) · [新训练](../configs/c5r.json) · [B5c 输入审计](REMAINDER-AUDIT.md)

## 优先读数

在 `squares.csv` 先取 `panel=pooled,subset=visible,effect=content`，分 MLP、map 和邻域、第二疑点看。每次展开两处共 8 个原始视觉token，剩余 62 个在首格坐标读取单元均值 X 或峰格原向量 Y。两臂共用同一参考的 16 个视觉token，待检各 70 个视觉token。每件三问，B3。

| 训练输入 | 部署 X | 部署 Y | 同权重换部署 |
|---|---|---|---|
| X | xx | xy | deploy_x = xy − xx |
| Y | yx | yy | deploy_y = yy − yx |

- 主交互 `interaction` = deploy_y − deploy_x。固定部署换训练的效应是 `train_x` = yx − xx 和 `train_y` = yy − xy。两者同时换的 `joint` = yy − xx。单看 joint 无法把差异归给训练或部署。
- 先看 `strict_both`，即去掉无缺陷后类型、位置均唯一答对。若 deploy_x 为正且 deploy_y 减小，训练可能缩小同权重下的内容差异。还要核对 train_x 和 train_y，区分模型在两种部署都改善、只适应其中一种和两种都变差。用 `type_margin`、`loc_margin` 检查真值对最高具体干扰项的连续分差。`forced_both` 按原序解并列，`share_both` 各题并列均分后相乘。`joint_clean` 限四格两题的具体最高分都无并列，读实际分母 n。不同对照方格可能筛出不同子集，主要结论仍用全可见件。
- 再看实际首符号三问全对 `singles`、类型与定位双对 `first_both` 和是否只改变答题倾向。最强具体项相对无缺陷的差值为 `type_gate`、`loc_gate`。可见性 `margin` 为 Yes−No，`alarm` 为实际首符号回答 Yes 的比例。分开可见召回、正常与不可见误报。检查 `auc_both`，合并开发组另列 `auc_normal` 与 `auc_invisible`，可见对阴性并列计半分。若门限两侧分差平移，误报与召回同向移动，而具体分差与排序没有改善，结果更符合工作点移动。
- `position_order` 的 X、Y 改为峰格内容的首格与峰格坐标。坐标变化可连带改变视觉token 的因果次序，无法分开。`wide_value` 和 `wide_peak` 的 X 是直接 wide，Y 分别是首格和峰格坐标的峰格内容。此处 joint 比较各自专项后部署自身，仍须核对相同训练权重下的差值。

同一产品整组配对重抽 2,000 次，报告 95% 百分位区间。合并及两个开发组分开，四格共用相同重抽。up/down 按工件统计上升与下降，二值正确率可解释为救回和丢失。未计入随机训练波动，多重比较未校正。以上判据属于 workspace-inference。

## 核验范围

14 个训练终点来自相同 A1，均在 tune 的 384 件上按相同顺序每步 8 件，48 步。逐项核验来源、训练流、三题 ID、正常参考、学习率计划、起始模型和最终加载摘要。MLP 更新 3,674,112 个参数，学习率 0.0001。map 冻结基础映射并更新 463,488 个参数，学习率 0.001。按更新方式分开锁定起点和日程。

20 份成功登记评测包括既有 C5 的六份、C5s 六份和 C5r-dev 八份。原 C5 的自动策略部署仅核对请求，排除在比较外。74 个训练与部署组合中，只统计构成上述完整方格的共同条件。每题核对题面、语义、首符号和 M-RoPE。采用已独立从缓存重建的 B5c 参考布局，逐件核验坐标、来源、原值、同输入的偏离与 map 摘要。适配后摘要允许随权重变化。B5c 的汇总 SHA-256 为 `70479f48fc5ee25237d5d1d9adfbcf1ccc759f79b020910c825a8907dfeae892`。未把 B5c 的旧终点当成等步数专项训练。

## 命令与状态

在 E001 目录运行。只传新 14 份评测目录时，脚本自动补六个已锁定 C5-dev 目录。也接受完整的 20 份目录。要求各评测和训练来源都已登记。正式汇总待运行（unverified）。

```bash
source env.sh
timeout 120 taskset -c 16-18 "$LT_PY" -B -m unittest discover -s tests -p test_remainder_train_audit.py -v
mapfile -t RUN_DIRS < <("$LT_PY" -B - <<'LOCKED'
from lt.records import labels, read
from pathlib import Path
for plan in ("c5s","c5r-dev"):
    for job in read(Path("configs")/(plan+".json"))["jobs"]:
        print(labels(job["label"])[0])
LOCKED
)
OUT="$LT_ROOT/scores/remainder-train-audit-$(date -u +%Y%m%dT%H%M%SZ)-$(cat /proc/sys/kernel/random/uuid)"
timeout 1200 taskset -c 16-18 "$LT_PY" -B -m lt.remainder_train_audit \
  --runs "${RUN_DIRS[@]}" --out "$OUT" --bootstrap 2000 --seed 20261228
```

local-measurement · gpu41 CPU。五项测试通过。既有 C5 六个训练终点的保存、起始状态与学习率计划核验通过。抽查 dev1 前 10 件在六个 C5 作业的 wide、邻域、第二峰输入，与 B5c 对应布局一致。以合成相同读数遍历 384 件和全部预定方格，2,000 次重抽的 joint 与交互以及对应区间均为零。未读 C5s 或 C5r 正式预测。

## 正式交叉结果

2026-12-28 · local-measurement。[部署汇总](../results/remainder_train.csv)、[并列](../results/remainder_train_ties.csv)、[方格效应](../results/remainder_train_effects.csv)。S1/2-C5r-mlp、S1/2-C5r-map。正式核验已执行，输入 [8 份 C5r](../configs/c5r-dev.json) 再 [6 份 C5s](../configs/c5s.json)，补入 6 份原部署。`$LT_ROOT/scores/remainder-train-audit-20261228T020651Z-gpu41-2e7b5749-87d3-4051-ad12-9aa2de1082ed`，summary.json SHA-256 `cde5646a094d9b2daf9f9d3eaee3f0e2ca169947ba67f48e93210f22160d2993`。

| 训练分支 | 去空类型、方位都唯一正确 xx / xy / yx / yy | 部署差的交互，百分点 | 四格均无并列时 xx→yy | 实际三问 xx→yy |
|---|---:|---:|---:|---:|
| MLP 邻域 | 41 / 45 / 41 / 52 | +3.6 [−1.0,7.8] | 35→38 /121 | 13→21 |
| MLP 第二疑点 | 44 / 50 / 46 / 49 | −1.6 [−6.8,2.6] | 40→41 /125 | 21→26 |
| map 邻域 | 45 / 48 / 39 / 51 | +4.7 [0.0,9.4] | 39→41 /128 | 20→20 |
| map 第二疑点 | 43 / 48 / 41 / 49 | +1.6 [−1.0,4.2] | 38→45 /119 | 18→18 |

除另列分母外均为 dev1+2 的 192 件可见工件。替换为峰格内容的四个对角变化均为正，排除最高分并列后增幅缩小或分母改变。仅 MLP 的实际三问随之提高。均值输入下邻域弱，邻域训练与部署同时切换后实际三问多 8 件，+4.2 个百分点 [1.0,7.8]。这不能证明达到同预算直接选点的质量。

对照各自专项训练后直接部署 wide，MLP 与 map 去空双属性唯一第一各为 53、49，实际三问 20、26。第二疑点配首格坐标峰格内容，相对 wide 的 MLP 实际三问增加 5、1 件，map 减少 3、5 件。MLP 的可见报警 105→126，正常误报 11→15，不可见误报 17→22，全体 AUROC 变化 +.005 [−.013,.025]，去空双属性均唯一 53→49。map 的可见报警 117→124，正常误报 19→16，不可见误报 27→20，全体 AUROC 变化 +.016 [−.001,.033]。同结构下读数变化也可能包含报警倾向，不能把两个系统的实际三问反向直接解释为选点或表示优劣。保留候选，以扩大训练和固定误报复测为条件。
