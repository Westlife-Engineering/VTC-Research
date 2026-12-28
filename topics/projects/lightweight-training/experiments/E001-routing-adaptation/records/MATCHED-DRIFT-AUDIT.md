# N4 · 丢弃高偏离区域会不会失去重复成像偏差

2026-12-28 · gpu41，Tier 3 CPU。local-measurement。按[事前设计](MATCHED-DRIFT.md)算完所有训练区分数，再单独[评分](../lt/matched_drift_audit.py)。[配对效应](../results/matched_drift_effects.csv) · [定位与接触](../results/matched_drift_transitions.csv) · [实现](../lt/matched_drift.py)

|方法|正常排序|不可见排序|等权均值|定位 /384|微小定位 /295|微小掩码覆盖 16 / 64|
|---|---:|---:|---:|---:|---:|---:|
|wide|.8199|.7176|.7687|260|188|.7959 / .9422|
|innovation|.8322|.7370|.7846|264|199|.8090 / .9457|
|held|.8100|.7107|.7604|261|194|.8064 / .9467|
|untrim|.8339|.7196|.7768|265|200|.8230 / .9502|

- 首两项分别只统计同时有正负件的 99、90 个产品机位组，共 572 和 599 对。正负配对在组内均权，组间均权，两项均值权重各半。不是合并后按 1,171 对直接平均。24 个产品整体重抽 10,000 次。16 和 64 是保留的待检视觉token 数量。掩码统计按工件等权，每格覆盖对应的原图 64×64 像素。当前未做语言模型回答。
- **两个条件均未达到。** held 相比 wide 的排序变 −.0084 [−.0249,.0071]，低于错通道约 .007。实际峰所在象限救 15 丢 14。78 件跨象限材料救 6 丢 3，306 件单象限救 9 丢 11。微小 16 档覆盖 +.0105 [.0006,.0213]，微小能接触缺陷的件数救 3 丢 1。仅用平均方向已经达到约 .809 的覆盖，未证明多方向贡献。
- **事后观察。** untrim 保留其他三个象限所有 192 个匹配代表，微小 16 档覆盖比 held 高 .0166 [.005,.032]，也高于 wide、innovation。排序仍未超过 innovation。它同时增加了代表数量和高风险成分。后续在互斥的 warm、tune 训练工件检查这个现象，保留方向错位和等量抽取，N4 主结果不变。

## 复核链

原始目录 `$LT_ROOT/scores/matched-drift-20261228T042703Z-gpu41-671c920e-d21a-41d9-9f6d-2e8249bf1fc1`。768 个工件，120 张训练参考，固定第 16 块、448²，视觉特征来源与每幅图的 SHA 见 maps.jsonl。每件的 wide 与原始算子逐元素相等。分数固化 lock.json SHA-256 `8316758420e98daea061ff288124e865bbc32fc9be32844119a3ad48910ef398`，summary.json `98fb06928f5940d83160073cba34431a2c4c288a4c187f3ce3777b7bff9586f0`。登记同名轻量表为 effects.csv、transitions.csv 原样内容，表内差值为 held 减基准。九项数值与审计单测通过。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d="$LT_ROOT/scores/matched-drift-$(cat /proc/sys/kernel/random/uuid)"
mkdir "$d"
cp records/MATCHED-DRIFT.md "$d/plan.md"
taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p 'test_matched_drift*.py'
timeout 1490 taskset -c 8-11 "$LT_PY" -B -m lt.matched_drift "$d"
timeout 1030 taskset -c 8-11 "$LT_PY" -B -m lt.matched_drift_audit "$d"
```
