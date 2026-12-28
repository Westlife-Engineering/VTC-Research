# N5 · 全部外象限代表能否改善微小缺陷覆盖

2026-12-28 · gpu41 · Tier 3 CPU。[N4 方案](MATCHED-DRIFT.md) · [N5 实现](../lt/drift_replication.py) · [测试](../tests/test_drift_replication.py)

## 查看 warm 与 tune 分数前冻结

**local-measurement**　N4 已验计划、分数锁、源码、表格和 768 件身份。route 上 held 的主排序 .76036 低于 wide .76874，微小 16 档覆盖只高 .01055，未过原门。事后注意到 untrim 的微小覆盖 .82297，高于 wide .79585 与 innovation .80904。N5 只复查这条空间线索，不重新选岭系数。route、warm、tune 共 1,920 件的工件、视图和图像哈希互斥，全部待检与支持分离。24 种产品相同，首支持来自相同 24 个正常工件，route、warm 覆盖相同 120 张，tune 使用其中 116 张。因此检验的是换待检工件，不能推至新产品或新参考。

**workspace-inference**　主分析为 warm 768 加 tune 384 的 1,152 个训练工件，合并后按产品、机位和首支持重组；分组各自报告作一致性检查。仅从 448² 第 16 块冻结缓存读待检图和首张正常参考。先锁逐图所有分数，再读掩码与答案。保持 N4 的最近邻、四子块合并、外象限、岭系数、分解求解、平分取原格序。每个目标象限独立评估。

- wide、innovation、held 原定义不变。untrim 使用外部全部 192 格的匹配残差均值方向，每格一向量。fixed 按外部格的原序每四格取前三，使用 144 格，与 held 等规模。三条残差路线各增加一个 channel 对照，把各自基矩阵的所有通道统一循环平移一半，岭系数保留原值。fixed 对 held 检验风险筛选，untrim 对 fixed 同时改变样本量、组成与岭系数，不单独识别规模效应。
- 主终点是微小可见件（正面积乘 400 小于 1024²）中，选中 16 个待检视觉token 的掩码质量占比逐件平均。主比较是 untrim 减 wide 和 innovation。次看有无触及、全阳性覆盖、峰值象限定位（全阳性与微小）和最高两格均值的排序。按同产品、机位、首支持的组内可见对正常与可见对不可见分别算 AUROC，并列取半，各等权平均有正负的组，再将两项均分。保留产品数、分母与救丢。按产品整块配对重抽 10,000 次，种子 20261228，取 95% 百分位区间。
- 沿用 N4 空间门槛的覆盖分支，要求 untrim 微小覆盖比 wide 至少高 .020、胜同规模 channel、两项排序均值相对 wide 不低逾 .005。另要求覆盖高于 innovation，才建议考虑后续部署对照。区间跨零时仅作线索。比较同规模控制与两子组方向，避免用次要指标替换主终点。训练区复核不作为语言模型、误报门限、速度或部署收益的证据。

## 复核结果

**local-measurement**　未过主覆盖门。untrim 在 433 个新微小工件的平均覆盖率为 .84775，优于 wide 和 innovation 的点值分别为 .01248、.00710，两个区间均跨零。下面相对量均取 untrim 减对照，方括号为按产品配对重抽的 95% 区间。route 是发现样本，单独复算，不并入 N5。

|训练清单|微小件|减 wide|减 innovation|
|---|---:|---:|---:|
|route|295|+.02712 [.01086,.04560]|+.01394 [−.00136,.02879]|
|warm|289|+.01805 [−.00020,.03834]|+.01398 [−.00185,.03157]|
|tune|144|+.00129 [−.02243,.02513]|−.00671 [−.02552,.00829]|
|warm 与 tune 合并|433|+.01248 [−.00396,.02962]|+.00710 [−.00550,.02010]|

新微小件中，untrim 对 wide 有 32 件覆盖增加、26 件下降，至少触及一次从 398 到 406 件，救 11 丢 3。对 innovation 覆盖增加 32、下降 17，触及救 5 丢 2。全可见 576 件最高分格的象限命中从 wide 的 385、innovation 的 383 至 untrim 的 393，分别救 42 丢 34、救 37 丢 27，净差区间均跨零。全可见覆盖相对 innovation 增加 .01070 [.00046,.02167]，这是次要指标。

组内排序的两个阴性类别各有 103 个可比较组，覆盖全部 24 种产品。可见对正常的 1,359 对上，untrim .81984、wide .80796、innovation .81661。可见对不可见的 1,438 对上，依次为 .73658、.74568、.75713。两类等权均值为 .77821、.77682、.78687。untrim 减 wide 为 +.00139 [−.02444,.02836]，减 innovation 为 −.00866 [−.03437,.01846]。组内先分别求 AUROC，再按组等权，因此合并后的结果不等于两份清单结果的加权平均。

**workspace-inference**　untrim 对自身 channel 的微小覆盖差为 +.01564 [−.00047,.03209]，对 held 为 +.00365 [−.00749,.01582]，对 fixed 为 −.00390 [−.00923,.00127]。相同 144 格时 fixed 减 held 为 +.00755 [−.00470,.02029]。点值没有支持保留全部 192 格的必要性，也未确定风险过滤的代价。fixed 减自身 channel 有 +.01882 [.00428,.03440]，可作为方向信息的线索，不能据此回选新主臂。**不建议据本轮启动部署评估**。相同产品与正常参考复用使两轮偏差可能相关，换参考后的外推仍未知。

## 证据与重放

N4 目录 `$LT_ROOT/scores/matched-drift-20261228T042703Z-gpu41-671c920e-d21a-41d9-9f6d-2e8249bf1fc1`，summary.json SHA-256 `98fb06928f5940d83160073cba34431a2c4c288a4c187f3ce3777b7bff9586f0`。N5 目录 `$LT_ROOT/scores/drift-replication-79c84545-8a16-4696-9017-652e2276fabc`。

|N5 文件|SHA-256|
|---|---|
|plan.md，本文结果前冻结文本|f18e1abaf968e3450967f8b29cdbdbe50627a95d7852bff8bba5e26ebad02933|
|lt/drift_replication.py|8b292b6f2f30ba2e40d6b1366c0181014c8de580e346bf653a102dc7e3442588|
|maps.jsonl|a7974137a2e6f7b7f2812bedbc0e1b7a4ad25644018fc3d873f9f518ffd689ab|
|lock.json|58a82940d8b5f20e3a474dc1c06871f612e9e1c49edc186d05051950b55d7489|
|summary.json|9c4eeff3aff2075946ba5df4c283111ead40b9e1acd670e30201384816043f1a|

通过 6 项测试。提取每 64 件比对一次原实现，共 18 次核对 wide、innovation、held、held_channel 和 untrim 的全部 256 个分数，逐项相同。锁定后对 N5 与 N4 分别复算。n4_effects.csv 所涉原 7 项指标在 8 臂上的基准、held 差和区间复现至绝对误差 1e−12。N5 effects.csv 对应 groups.csv 和 pieces.csv，后者 margin 是最高两格均值。用逐件表显式展开产品重数，6 个主覆盖差区间与表一致。下列命令在实验目录执行，OUT 每次取新 UUID。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
timeout 300 taskset -c 16-19 "$LT_PY" -B -m unittest discover -s tests -p test_drift_replication.py -v
OUT="$LT_ROOT/scores/drift-replication-$(cat /proc/sys/kernel/random/uuid)"
timeout 1450 taskset -c 16-19 "$LT_PY" -B -m lt.drift_replication --out "$OUT"
```
