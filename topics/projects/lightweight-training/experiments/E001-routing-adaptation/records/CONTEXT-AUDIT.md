# Z6 正常参考位移能否恢复分块后的定位

2026-12-28，Tier 3，gpu41 CPU。正式 Z6 预测待登记后核验。此处锁定原题答题检验，[离线探针](CONTEXT-PROBE.md)单独报告视觉表征。

## 比较

[八份作业](../configs/z6.json)各两种处理。待检分块、首张正常参考整图，沿用 [Z2 TW](TILE-AUDIT.md) 的 wide 选点、全局 M-RoPE 以及 map 侧输入。语言模型看到待检 64、参考 16 个视觉token。B4 每件四问同批，dev1、dev2 各 192 件。待检和正常参考分块各需四次视觉塔调用，另需一次正常参考整图编码。缓存命中不代表这些计算免费。

- identity 必须复现 TW 的特征、位置、适配结果（若记录）、首符号和全部候选分数。WW 同时换回整图选点等输入。与干预位置相同的整图内容端点为 [Z3](TILE-FACTOR.md) MLP 的 tile_100、map 的 tile_101。三位依次控制选点、merger、map，1 代表分块。
- [干预](../lt/context_transfer.py)仅用同张正常参考的整图和分块单位向量之差。aligned 在同一位置加该差再归一化，保留原范数。reverse 反转切向，quadrant 取对角块同局部位置，within 在同一块平移半块并循环，mean 取参考全图平均位移，spatial 取扣除该平均的位移，random 使用固定方向场。六种主动对照均匹配 aligned 逐位置角度，因而都保留了原配对给出的旋转幅度。mean 和 spatial 分别重新匹配角度，不能相加分摊收益。
- [CPU 核验](../lt/context_audit.py)先检查 Run 登记、权重和清单、原题菜单、逐题位置、支持身份与布局、原始值、map 通道及加工记录。再按已登记索引检查[探针](CONTEXT-PROBE.md) TW64 八种处理及 whole 的 3456 个摘要。独立从 [Z2 缓存](TILE-AUDIT.md)重算全部输入与剂量，用网格循环平移复核两个错位方向，FP64 运算后显式转 FP32 再转 BF16。原始特征哈希要求精确，余弦和范数比与设备日志逐点误差均须低于 0.000005。`dose.csv` 给出各件角度、余弦、舍入差及最大偏差。

## 优先判别

1. `effects.csv` 先读可见组 `aligned_minus_identity` 的 `loc_strict`（去空真项唯一最高）、`loc_hit`（真实首符号）、`loc_margin`（真项减最高其他具体项）。`loc_fractional` 并列均分，`loc_concrete` 用原菜单顺序打破并列。对比 reverse、quadrant、within、mean、spatial、random。若仅优于反向，或均值可复现，证据不足以支持需要同格空间位移。并查可见报警、正常和不可见误报、具体类型和双题均唯一最高、三问全对。二元量 up/down 计由 0 到 1 和反向的件数。`changes.csv` 给出相对 identity 的可见件变化。
2. [Z3b](FOLDED-LOCATION.md)的全局答案 G 与块内诊断方向 L 在 189 件冲突，另 3 件相同，仅进入整体读数。看 `g_minus_l` 与 `local_minus_others`，分别为 G 减 L、L 减另外两错误项平均分。前者增、后者不动可以由提升 G 解释。106 件对角、83 件相邻分开看。相邻组另报 `local_minus_peer`，对手为与 G 等距的另一相邻方向。L 不作为正确答案。沿用已冻结的 geometry.csv，无需再读掩码。
3. 主表各件等权，按产品整块配对重抽 2000 次，报 95% 百分位区间。`interaction.csv` 仅取两层都有样本的产品，先在产品内算处理差的对角减相邻，再产品等权重抽。该交互为事后反证，层间缺陷或题面差异不能消除。即使恢复定位，仍须区分视觉位置、语义和上下文共同变化，不能单独归因于坐标或 M-RoPE。

## 重放

在 E001 目录执行。正式命令的 runs 为八个已登记通过目录的 Bash 数组，CPU 24–27 不可用时改为 4–7。

```bash
source env.sh
Z6_REPLAY=1 timeout 1450 taskset -c 24-27 "$LT_PY" -B -m unittest discover -s tests -p test_context_audit.py -v
out="$LT_ROOT/scores/context-audit-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
timeout 1450 taskset -c 24-27 "$LT_PY" -B -m lt.context_audit --runs "${runs[@]}" --out "$out" --bootstrap 2000 --seed 20261228
```

local-measurement。五项[预检](../tests/test_context_audit.py)通过，含八份历史父记录、真实缓存首三件、身份篡改拒绝、并列、产品配对和方向比较。将历史 TW 与 whole_content 代入同一评分流程，冲突组 whole_content 减 TW 的 G−L 变化分别为 MLP +1.521、map +1.678，与 Z3b 互换方向取反一致。探针目录 `$LT_ROOT/scores/context-probe-9f5418d6-6b20-447f-9b41-3ed9b111764b`，summary.json SHA-256 `0308399e1bbcca4ebc1dffe2d40afa8ad8f635f721cba31bb559c9e82bc0e4c4`。核对全部输出摘要及源算子 `d43be61ffc433689cc47387cf56f85b1c6968eff4b8868952dc6722019587cd7`。

另行离线全量复算 384 × 8 组，3072 组 BF16 摘要与 by_view.csv 一致，独立重建与算子逐元素相同。逐位置最大范数比绝对偏差 0.001107。将预检变量改为 `Z6_REPLAY=all` 可重复全量检查。此项只用历史布局与 CPU 缓存，尚未涉及正式 Z6 回答或设备日志。

## Z6 正式结果与 Z7 的依据

2026-12-28 · gpu41 · local-measurement。[八份作业](../configs/z6.json)全部通过。按上文命令传入各自登记目录，CPU 4–7。`$LT_ROOT/scores/context-audit-20261228T035605Z-gpu41-6a28f5d2-d6cc-4262-8275-984dbae6c905`，summary.json SHA256 `d21d00215cef7bc1fb27db08be7ce3d1ae594bb82f5d9d6097bf5e39f337ddf2`。首次调用选择 32–35，脚本在读取结果前因 CPU 范围拒绝，已换回允许的 4–7。两套权重 identity 各 1,536 题重放一致，剂量日志独立复算的最大差为 2.45×10⁻⁷ 以内。[单臂读数](../results/context_transfer.csv) · [主要效应](../results/context_transfer_effects.csv)

每格先列 m512，再列 map。可见件分母均为 192，冲突组 189。列 G−L 是真实全图象限减切块后块内象限的平均候选分差。参考同为一张图、16 个视觉token，待检固定 64 个。WW 同权重整图仅作描述性参照。

|编辑|实际定位|去空唯一定位|实际三问|G−L|类型命中|
|---|---:|---:|---:|---:|---:|
|identity|5 / 6|32 / 29|1 / 2|−.42 / −.43|43 / 40|
|aligned|23 / 20|65 / 65|8 / 5|+.27 / +.31|37 / 33|
|mean|7 / 5|40 / 39|1 / 1|−.40 / −.44|28 / 30|
|spatial|20 / 23|66 / 73|5 / 6|+.33 / +.39|41 / 31|
|within|14 / 10|52 / 57|5 / 3|−.09 / −.07|38 / 39|
|quadrant|2 / 3|32 / 28|0 / 1|−.38 / −.42|35 / 30|
|random|12 / 6|41 / 38|4 / 1|−.26 / −.29|47 / 38|
|reverse|5 / 2|31 / 24|1 / 0|−.71 / −.79|32 / 29|
|WW|48 / 53|104 / 114|25 / 25|1.07 / 1.22|47 / 42|

- 按原工件配对并重抽产品。aligned 相对 identity 的实际定位改善 +9.4 [4.7,14.1]、+7.3 [2.6,11.5] 个百分点。相对 random 为 +5.7 [−.5,11.5]、+7.3 [4.2,10.4]。去空唯一定位相对 random 改变 +12.5 [4.7,20.3]、+14.1 [7.3,20.8]。保留随机扰动本身也可改变定位的事实。
- 块间错位比块内错位破坏更大。使用均值方向不能重现 aligned。减去空间平均后 map 去空唯一反而比 aligned 多对 8 件，冲突分差多 .078 [.022,.139]。剩余常见失败为回答无可见异常，aligned 两份权重各有 148、153 道定位题选空。
- 代价还包括报警与类型。aligned 在 m512、map 下可见性召回分别 186→179、167→144。96 正常误报 83→71、60→37，96 不可见误报 76→69、67→34。不能从整体报警同时下降推断辨别能力提升。同图正常参考的整图和分块编码都参与，可能带入正常外观。以[排除同产品的模板](CONTEXT-FIELD.md)检验。
