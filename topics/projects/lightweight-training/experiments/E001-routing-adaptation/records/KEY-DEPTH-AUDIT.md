# K4 图内开放深度与文字后缀增益

2026-12-28，Tier 3，gpu41 CPU。已完成历史输入与评分预检。正式四份结果待登记核验。两份 smoke 不进入主表。

## 固定比较

[实现](../lt/key_depth.py)和[审计](../lt/key_depth_audit.py)均按 A2 的 wide、full 两套训练权重和 wide、div 两种部署选点分别计算。首张正常参考 16 个视觉token，待检 64 个视觉token。每个布局的核心 16 按相同路由的真实 16 个选点确定。文字后缀从待检图结束标记开始，各层仅能读待检核心。保留原有参考、文字及自回归因果约束。倍率为 4 时给可读的待检核心键加 log(4) 偏置，图内倍率均为 1。归一化后的注意力份额未必变成四倍。每件四问同批，dev1 和 dev2 共 384 件。

| 条件 | 图内可读待检键 | 后缀倍率 | 端点 |
|---|---|---:|---|
| core1 | 全程核心 | 1 | K1 both |
| open1 | 全程开放 | 1 | K1 tail |
| core4 | 全程核心 | 4 | K2 真实 16 的 tail4 只核数值漂移 |
| open4 | 全程开放 | 4 | K1 compensate |
| early4 | 第 1–14 层开放，此后核心 | 4 | 前半 |
| late4 | 第 1–14 层核心，此后开放 | 4 | 后半 |

开放时允许图内查询额外访问 48 个键中符合因果顺序的部分。所有臂都处理完整序列。后半段关断不会抹去前半段已传入核心的信息，后半段开放也不能恢复早期缺失的更新。由此比较的是访问时序效应，不能直接判定某层完成了定位，更不能从此推断真实 16 的延迟。

## 优先读数

在 `effects.csv` 先取 `panel=pooled`、`subset=visible`。各项 delta 均为 after 减 before。

- `inner1`、`inner4` 分别是 open 减 core。主交互 `interaction` 为 inner4 减 inner1，检验后缀增益能否改变开放额外图内键的作用。对照 `suffix_core`、`suffix_open`。
- 在倍率 4 下，`early_alone`、`late_alone` 分别是仅前半、仅后半相对 core4。`early_minus_late` 比较相同开放层数。两半交互 `half_interaction` 为 open4−early4−late4+core4。沿两个加入次序平均，`early_mean` 与 `late_mean` 之和为 inner4。倍率 1 没有对应半程臂。
- 看真实首符号定位、去空定位、三单问全对。去空提供按菜单顺序首选 `loc_concrete`、唯一胜出 `loc_strict`、并列均分 `loc_fractional` 和真项减最佳错误项 `loc_margin`。同步看类型、可见召回、正常和不可见报警以及 Yes−No 的 AUROC。另报同产品、机位、支持和可见性题面完全相同的图对排序。AUROC 并列各计半分。
- 同件各臂共同按产品整块有放回重抽 2000 次，报 95% 百分位区间。分组结果均保留，不能把两个开发组视为独立产品集。`up/down` 在直接命中率比较时为救回和丢失数，在连续量或交互中只表示每件变化方向。`paths.csv` 可查各可见件六种响应。若只改变报警而去空辨认不增，不能据实际定位改善认定空间信息增加。

## 核验路径

[K1](KEY-ACCESS-AUDIT.md)和[K2](KEY-GAIN.md)由 K2 审计目录 `$LT_ROOT/scores/key-gain-audit-20261228T031627Z-gpu41-ec09b7d0-bb03-4d5b-ae04-74a359e12fdf` 锁定，summary.json SHA-256 `50ef69a4ff5942019c85ff5122835c67b32159bfcdf2ad0430d728724de3e314`。复验登记与证据、训练权重、题号、选项、真实解码、参考、视觉特征、文字及图像位置。每件每臂重建 28 层策略，调用 [depth_trace.verify](../lt/depth_trace.py) 查实际层号和掩码。每份须覆盖 384 × 6 × 28 次 SDPA 调用，四份合计 258048 次。三个等长端点须逐题复现 K1 首符号及全部候选 logits，共 18432 次。真实 16 对照在 `endpoints.csv` 以 K2 为起点，核对 core4 与 tail4、core1 与 zero。区分首符号变化、候选分数和去空首选变化，另报原先最高分并列的改答。不同序列长度的数值差异单列。其影响可参看 `suffix_core_minus_short`，即 core4−core1 减去真实 16 的 tail4−zero。

local-measurement。四项[测试](../tests/test_key_depth_audit.py)通过，含 20 份历史登记及证据重放。以历史臂填充单测矩阵仅验证算术，不产生正式 K4 分数。下方第二条 Python 命令待核验。runs 为四份正式登记目录的 Bash 数组。

```bash
source env.sh
K4_HISTORY=1 timeout 1450 taskset -c 24-27 "$LT_PY" -B -m unittest discover -s tests -p test_key_depth_audit.py -v
out="$LT_ROOT/scores/key-depth-audit-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
timeout 1450 taskset -c 24-27 "$LT_PY" -B -m lt.key_depth_audit --runs "${runs[@]}" --out "$out" --bootstrap 2000 --seed 20261228
```

## K4 正式复核

**local-measurement**　2026-12-28 · gpu41。两个权重、两种选择，每组 384 件，合并可见 192 件。固定 64 个待检视觉token，文字后缀只读 16 个核心视觉token。结果不能用于估算缩短物理序列的时延。[主比较](../results/key_depth_primary.csv) · [分组](../results/key_depth.csv) · [并列](../results/key_depth_ties.csv)。

|训练 / 选点|开放 48 个额外位置，实际定位净变，倍率 1|倍率 4 与救 / 丢|倍率 4 的去空唯一定位净变|前半段减后半段，实际定位净变|前半段减后半段，去空唯一净变|
|---|---:|---:|---:|---:|---:|
|wide / wide|0|+10，16 / 6|+6|+8|+4|
|Full / wide|−4|+15，17 / 2|+9|+15|+12|
|wide / DIV|+3|+3，5 / 2|+7|−3|−1|
|Full / DIV|+5|+8，9 / 1|+10|−1|+1|

- 预设交互为开放位置的效应在后缀倍率 4 相对 1 的改变。wide 选点上，wide、Full 权重的实际定位交互分别 +5.21 [0,10.42]、+9.90 [6.25,14.06] 个百分点。去空唯一分别 +3.65 [−1.04,8.85]、+8.85 [2.60,16.15] 点。DIV 的实际定位交互为 0、+1.56 点，两个区间都跨零。
- 固定倍率 4 和 wide 选点。仅前半段相对仅后半段，wide 训练救 12 丢 4，两组净增 2、6；Full 训练救 15 丢 0，两组净增 6、9。去空唯一定位多 4、12 件，真象限对最强错误具体项的平均分差只变 −.009、+.029，区间均跨零。三问全对分别救 8 丢 6、救 8 丢 0。正常报警分别少 1、1 件，不可见报警多 3、1 件。可见对两类阴性 AUROC 分别 −.006、−.007，区间均跨零。不能把判断特定位置的改善延伸成全面检出提升。
- 按臂核验 4 × 384 × 6 × 28 共 258,048 次注意力调用，三种与 K1 等效的路径共 18,432 个逐题端点精确重放。在同等规则下比较短序列与带遮蔽的长序列仍有数值差异。core4 对短序列 tail4 共 6,144 个回答有 56 个首符号不同，core1 对短序列 zero 有 61 个。两者均为 4 组重复工件上的问题次数。

**workspace-inference**　早期可读的内容、选出的额外位置集合、与原位特征的对应都可能造成差异。[K7](EXTRA-CONTENT.md)替换图内额外视觉token 的内容。另由 [K6](CORE-CONTEXT.md)比较物理 16 个核心视觉token 的机制迁移。

### 核验修正

首次 `lt.depth_trace` 与评分在读取 K4 正式快照时都被旧的 `lt/key_share.py` 摘要阻止，未产出有效分数。小试与正式快照间加入了 K5 选项换序及共享份额策略。K4 只导入其中的 SOURCE 和 modeling_hash，两者源码与依赖均相同。保留小试旧版本 `9968194d3ecff72072776688d580ccd2727b7b73d4674a74650bcafe84f19be3`，按小试与正式标签、面板、停止位置分别锁定。正式为 `ad6bab7b0bde85e6dc61db8a7b3bf25678b6639088894726f914cf452810ad92`。没有改动 K4 运行算子、原始预测或掩码。完整历史、版本互斥等 5 项测试通过，见 `$LT_ROOT/logs/depth-pin-v2-grid.log`。小试两组重验通过。状态 verified。

- 逐层复算 `$LT_ROOT/scores/depth-trace-20261228T050416Z-gpu41-7ee56d3c-83f5-4345-9aed-b81e50f0b246/depth.json`，SHA-256 `36f5a84d9ecb138c17113ac145d4d9659084e6901f5c38f70515616205019692`。
- 全部效应与命令 `$LT_ROOT/scores/key-depth-audit-20261228T050416Z-gpu41-77ba4d2a-fa3e-4f17-a02a-48a0fb5eb98c`，summary.json SHA-256 `4e6c674a19ef992877fa48e137c72c931beeda908e42ed6c21d7c79a1d21213a`。
