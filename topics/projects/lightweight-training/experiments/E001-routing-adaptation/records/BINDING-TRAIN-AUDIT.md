# J3 外观与位置交换训练的独立核查

2026-12-28 · Tier 3 · gpu41 CPU。已完成预检。正式八份训练与十六份评估需登记通过后再验。本页和早期[绑定题诊断](BINDING-AUDIT.md)分别维护。

## 要排除的解释

沿用[方法依据](../../../literature/swap-identification.md)和[训练配置](../configs/j3-train-64.json)。先比较 peak、spread 内各自的 split 减 repeat，再检查 split 减 both。repeat 把双可见对的两道具体题再问一次，split 每个产品各一对只换外观 t 或位置 p，both 同时换二者。额外曝光和具体题损失权重一致。保留 `split_effect_peak_minus_spread`，即前一个布局的 split−repeat 减后一个布局的同一差。若两个布局改善相当，无法认定按象限分写是必要条件。四峰均分与按象限分写在同一组投影权重下保留同一向量和。各臂分别拟合后实际向量和可以不同。

- native_repeat 是原 wide，off_repeat 将四个象限的峰留在 64 个待检视觉token 内。二者只训练 map 支路，共 463488 个参数。peak、spread 在相同保底选点上多训练 155776 个参数。首张正常参考 16 个视觉token。单列 off 减 native 与两种 repeat 减 off，区分选点、增加参数和交换训练。
- t 可能带有位置信息，p 的尖锐程度可能反映显著性。即使真图双属性进步，也无法据此证明两个分量独立。诊断只检查未经交换的开发图。现有两序无缺陷项保持 E 或 C，不能排除固定字母偏好，未做全菜单循环移位或测试期交换。

## 证据锁

[审计程序](../lt/binding_train_audit.py)先验登记与摘要、共同 A2 起点、0/24/48 步权重、冻结参数、训练顺序与每题位置。[训练分支](../lt/binding_train.py)每批 8 件，含 VV、VN、VI、NI 各一对，原三问 24 道做全候选交叉熵。VV 另双向各问类型和位置，只在具体选项上计算，共 4 道。每题权重 1/28，48 步合计 1152+192 道。原题和辅助题各自核对题号、次序、接收图、供图、语义与字母配比。由记录的逐题损失重算目标，无法从损失本身独立还原所有训练 logits。

[交换](../lt/binding_signal.py)仅允许改指定 t 或 p。核对原始摘要、供图摘要、支持、索引、位置、位点指示矩阵、map 通道、重复题输出和各批目标。根据原 wide 与保底选点并集重建排序，未落盘的其余格分数不由这一步验证。summary.json 的 replaced 给出每件被替换 0 至 3 个视觉token 的件数分布。每臂以首对 VV 首件的冻结缓存和第 48 步权重重算投影，检查写入位置、BF16 舍入、CPU 输入是否与历史记录完全相同。部署按同件原图核查 B4 与 B1 双序的视觉输入及投影哈希，所有部署分量均为 original。native 与保底布局分开锁定。

## 优先读数

- `effects.csv` 的 O5_pairs 取同产品、同机位、同参考、同题面。type 只看同象限异类型 95 对，loc 只看同类型异象限 72 对。第一读数 `four_strict` 要两图两序各自的真项都严格超过其余全部具体项，`four_actual` 要四次真实首符号均正确。另报每序两图严格命中、双序平均分严格命中、两属性均满足的 `eight_strict` 与 `eight_actual`。候选分按语义复序。[双差](../lt/swap_score.py)只诊断方向，平计半，另一个未参与双差的选项仍可胜出。
- O5_images 分开正常、不可见及可见的每序、两序同时和任一序报警，另列可见件真实与具体双属性和三问。B4 两开发组原题另表同口径首符号及候选分差。O5 复用 B4 的 384 件，不能当作独立复现。没有按正常集重新校准。
- 每对等权，按产品整块配对重抽 2000 次给 95% 百分位区间。列出工件复用峰值、产品数、净变化及增减件数或对数。负例报警增加为代价。若主比较有变化，`changes.csv` 留 split 对 repeat 的具体图对。区间不含训练种子方差。双差单独改善、减少弃答或平均分打破并列均不足以说明真实辨认进步。

## 复验

local-measurement。五项[测试](../tests/test_binding_train_audit.py)通过，包括八臂 J2 首批冻结缓存、模拟语言模型分数、交换元数据篡改、状态和投影检查、O5 真实菜单配模拟答案、并列与按产品重抽。未读取 J3 正式预测。正式命令待验证，dev 与 swap 分别为八个已登记目录的 Bash 数组，顺序不限。

```bash
source env.sh
J3_AUDIT_CHECK=1 timeout 1450 taskset -c 24-27 "$LT_PY" -B -m unittest discover -s tests -p test_binding_train_audit.py -v
out="$LT_ROOT/scores/binding-train-audit-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
timeout 1450 taskset -c 24-27 "$LT_PY" -B -m lt.binding_train_audit --runs "${dev[@]}" --swap "${swap[@]}" --out "$out" --bootstrap 2000 --seed 20261228
```

## 真实训练与原图部署

2026-12-28 · local-measurement。上文正式命令已通过。全部八个训练、八个原题 B4 和八个同题 B1 已登记，384 个训练工件中保底改动了 4 件，581 个 O5 开发工件中改动 5 件，各只替换一个视觉token。完整摘要 `$LT_ROOT/scores/binding-train-audit-20261228T053341Z-gpu41-b08e3e1c-0c47-452c-bb11-cac2b0465845/summary.json`，SHA-256 `b9b6a2a511ffcd2368ce418b8c71c1cf49827f0503d64152f37c0f3bc3ff62e1`。审计脚本 SHA-256 `a53d3a33ef97630cffa23f0252f026f88a0a80302f8ac2c599e0a61210b12945`。[同题与原题配对读数](../results/binding_train_effects.csv) · [原题](../results/binding_train.csv) · [并列](../results/binding_train_ties.csv)。

|写入与目标|类型严格 /95|类型实际 /95|定位严格 /72|定位实际 /72|O5 双序三问 /299|原题实际定位 /192|
|---|---|---|---|---|---|---|
|native repeat|10|3|22|13|29|68|
|off repeat|12|3|22|13|28|68|
|peak repeat|7|3|20|13|31|67|
|peak split|10|3|19|12|29|60|
|peak both|8|3|18|7|19|51|
|spread repeat|10|3|20|13|32|68|
|spread split|10|3|18|11|30|60|
|spread both|8|3|20|7|20|49|

类型和定位四答指标只在各自异真值的同题对统计。peak 单交换相对原样再问的严格类型多 3 对，产品区间触零，实际没有任何改对或改错。两种写入的类型双差分数均下降约 .18。定位双差分数分别下降 .404 [.283,.514] 与 .395 [.269,.492]，两个布局效应之差 −.009 [−.050,.023]。原题实际定位在 peak 得 1 失 8，spread 得 1 失 9。两种写入下双交换都只在 7/72 对上四次定位全对。

**workspace-inference**　交换一个分量带来的不一致监督并未安全地教会模型使用该分量。交换两个分量的代价更大。其余图像证据和真值同时冲突，不能反推外观或位置没有信息。保留原样重复和不写入的对照。若要复开，优先用真实同一属性、另一属性变化的工件，在不改真值的前提下测一致性。
