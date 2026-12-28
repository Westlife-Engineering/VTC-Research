# DScale5f · 平均权重能保留多少候选概率集成收益？

2026-12-28 11:31 UTC · gpu41 · Tier 3 CPU · workspace-inference。基于 [DScale5e](LATE-AVERAGE.md) 提出的探索性分解，以下规则在本分析读取复查预测前固定。不重新选步、训练、推理或按结果筛选轨迹。

1. 只接受已验收的 DScale5 原复查、[DScale5c](LARGE-HORIZON.md) 和 DScale5e 三份 `summary.json` 及各自 SHA-256。核对来源、工件、问题与菜单，只读 [A6](SELECTION-DATA.md) 的 `a6_recheck`。MLP-512、Transformer-320 各取 replay、camera、newnormal，每条轨迹取原第 960、1,056、1,152 步及其平均权重，共 24 份不同预测。共享 576 件，逐件三问，同参考、路由及视觉token 预算（待检 64、参考 16）。
2. 在原题菜单内分别做 softmax。记 M 为三个单点正确答案交叉熵（CE，自然对数）的等权均值，P 为三份候选概率等权算术平均后的 CE，W 为平均权重单模型的 CE，E 为末点 CE。每件三问等权，再对工件等权。P 需三次模型推理，W 和 E 各一次。M 仅作损失参照。P 不提供全词表预测。
3. **主比较**为全体 CE 的 `half_margin = (M + P)/2 − W`。Jensen 差 `J = M − P` 非负，J 有正收益且 half_margin 大于零表示 W 获得超过一半的这项收益。报告 M−W、W−P、W−E、P−E，防止将对 M 的收益误作优于末点。不给小分母比值。另报 W 与 P 的候选分布总变差距离（逐问概率绝对差之和的一半），与 E 到 P 的距离作配对比较。CE 接近不能证明逐题分布等价。
4. **分解**每一问的 CE 为判空损失和非空条件下的正确项损失。可见性题以 No 为空，类型与方位以 no-visible-defect 为空。真值为空时只有判空损失，真值非空时加上 −log[p(正确项)/p(非空)]，可见性题条件项恒为零。P 必须先混合原菜单概率再条件化。全体两项仍按三问、全工件同分母计，另列可见件类型与方位条件损失。仅总 CE 与判空项的 M−P 保证非负。若条件项方向不确定，不能认定改善只来自报警。
5. 24 个产品整组配对重抽 2,000 次，种子 20261228，所有轨迹、比较和分解共用同一批权重，子集按实际分母归一，报 95% 分位区间。主比较区间跨零或触零保留不确定性。六条轨迹分开列出，区间未经多重校正。结果仅适用于单次训练、反复使用的开发工件、已见产品与支持、训练题面。不能据此推断全词表准确率、实际加速或新品泛化。

## 重放

在 E001 目录执行。仅在三组复查分别验收后传入其绝对目录及已验收的摘要。正式命令为 `unverified`。目标目录须为 `$LT_ROOT/scores/` 下未使用的绝对路径。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 24-26 timeout 1320 "$LT_PY" -B -m unittest discover -s tests -p test_late_predictions.py -v
taskset -c 24-26 timeout 1320 "$LT_PY" -B -m lt.late_predictions \
    --large "$D5" "$SHA5" --horizon "$D5C" "$SHA5C" --average "$D5E" "$SHA5E" --out "$NEW_PATH"
```

[评分器](../lt/late_predictions.py) · [合成测试](../tests/test_late_predictions.py)。`sources.csv` 追溯实际使用的 24 份预测，`metrics.csv` 列四种 CE 及分解，`comparisons.csv` 列配对差与区间，先看 `metric=ce` 的 `half_margin` 和 `jensen`。`distances.csv` 列总变差距离及其配对差，`summary.json` 记录输入、运行与输出摘要。
