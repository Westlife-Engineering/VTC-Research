# N3 图级报警与方向读出核验

2026-12-28，Tier 3，gpu41 CPU。仅完成实现预检，尚未核验正式 N3 结果。

## 判别量

[审计](../lt/signal_split_audit.py) 中主表 A/B/C/D 依次为 constant_off、constant_center、peak_off、peak_center。先读 `effects.csv`。

- 图级峰值对照 C−A、D−B，方向对照 B−A、D−C。主效应各取两差平均，交互为 (D−C)−(B−A)。`up/down` 是直接对照上从 0 到 1 及从 1 到 0 的件数，报警为 1 时对负例不利。
- 分开看可见、正常、不可见的首符号、三单问全对、Yes−No 和报警。可见件另看去空类型和定位的真值减最佳错误项、按菜单顺序打破并列的首选、无并列首选和双首选。AUROC 计并列半分。若只改报警，定位实际命中和误报可能同步上升，去空真值分差及 AUROC 可以不动。
- `cue_wrong` 在可见件中预先按冻结方向首位错误分组。若 `cue_margin` 增而 `loc_margin` 降，方向更可能牵引答案。冻结方向并列独列，排除于跟随度。各分母按产品整块共同重抽 2000 次，报 95% 百分位区间。仅一轮权重、原题序、旧开发集，未校准同误报，区间不含训练方差。
- 支线分别比较中心化与原方向、图级形状与峰值、均值与峰值、逐点与均值。若已登记唯一通过的 W2-dev-64-unit，另列 map_center 减 W2 的 map_local。W2 训练和评估另批次，源码摘要在 summary.runs，不能只归因于中心化。各支线均各自训练。

## 输入与反证边界

[训练配置](../configs/n3-64.json) 锁 A2-original 第 192 步，384 件 tune 各三单问等权、每批 8 件、48 步。检查登记、训练流、初始与冻结权重、首批适配输出和交叉熵、题目、位置、原始特征与实际载荷。dev1 和 dev2 各 192 件，单参考 16、待检 64 个视觉token，四问同批。登记的 W2-64-unit 提供训练端原图级特征和方向锁。峰值由所选前两格独立复算。形状分数和 map、level 依赖未全量记录的 256 格，按抽样 CPU 重算报告偏差。map_center 另与 W2 原载荷逐件比哈希。

[实现](../lt/signal_split.py) 在 FP32 方向输出投影后按实际 64 个视觉token 等权去均值，象限权重为选点频数。`projection.csv` 固定各产品首个可见件与首个非可见件，按实际索引和记录偏好复算。raw_mean、signal_mean 为中心化前后均值向量的 RMS。rounded 为加方向和不加方向两种最终 BF16 输出之差的 RMS，rounded_mean 为其均值向量的 RMS，between 与 within 分开象限间和象限内变化。spatial_rank 是中心化方向协方差的参与率，非零方向最多三个独立维度。exact_extra 比 CPU 重建和原载荷哈希，跨设备末位差可能改变哈希。保留方向输出范数和空间变化可排查方向塌缩，不能保证相同注意力权重或排除方向强弱携带的图级信息。

constant 仍可学共用偏置。off 使无偏置方向支路全零。693120 个可训练参数是分配数，实际参与更新的维度会不同。peak 的概率是冻结的单变量单调映射，不能据此声称引入新视觉证据。

## 复现

在 E001 目录执行。正式命令待八个评估均已登记通过后再用，`runs` 为对应绝对目录的 Bash 数组。

```bash
source env.sh
N3_AUDIT_W2=1 timeout 1450 taskset -c 16-18 "$LT_PY" -B -m unittest discover -s tests -p test_signal_split_audit.py -v
out="$LT_ROOT/scores/signal-split-audit-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
timeout 1450 taskset -c 16-18 "$LT_PY" -m lt.signal_split_audit --runs "${runs[@]}" --out "$out" --bootstrap 2000 --seed 20261228
```

local-measurement，五项[测试](../tests/test_signal_split_audit.py)通过，含 W2-64-unit 训练全流、首件 tune 以 W2 非零投影代入八种干预，以及真实菜单配模拟答案。预检日志和代码摘要在 `$LT_ROOT/scores/signal-split-audit-preflight-20261228T025914Z-gpu41-76bb0b04-5f50-463f-ad76-728a8d1f9a59/`，sha256.txt 摘要 `b8946775ee2138067bf4bd0cd78771442edf8612376e7e409d3bac35b40f8d08`。

## N3 实测

**local-measurement**　2026-12-28 · gpu41。八份训练和八份部署核验完成。主四臂的合并开发件按 A、B、C、D 顺序，实际定位分别为 70、75、71、78 /192，三问全对为 37、39、39、40 /192。以下效应按 24 个产品成对重抽。读数有多个终点。

|干预|实际定位，百分点|去空唯一定位，百分点|去空唯一类型，百分点|三问全对，百分点|可见对两类阴性 AUROC|
|---|---:|---:|---:|---:|---:|
|图级峰值|+1.04|+.52|−.52|+.78|+.013|
|中心化方向|+3.13|+6.77|−2.08|+.78|+.008|
|交互|+1.04|+1.04|0|−.52|约 0|

- 方向项实际定位区间 [−.26,+6.77] 点，去空唯一定位 [+2.86,+10.94] 点，去空唯一类型 [−4.69,−.26] 点。真象限减最强错误具体项的 logit 在 144 件提示正确的工件平均增加 .354 [.308,.402]，在其余 48 件降低 .116 [−.191,−.033]。后者实际跟错增加 4.17 点，错误提示相对其他项分差增加 .212。方向与类型可能有取舍，不能凭去空定位单独选择方案。
- 相对同样使用峰值的 peak_local，peak_center 实际定位救 1 丢 1，三问救 0 丢 2，正常报警新增 4/96、未减少，不可见净增 2/96。仅去均值未表现出预期的抑制误报作用。两份权重各自训练。
- 抽查 48 件峰值加中心化方案，平均 raw_mean 为 .01977，signal_mean 为 2.35×10⁻⁹，rounded_mean 为 .000686。peak_local 的 rounded_mean 为 .02091。实际浮点数和各位置权重使均值约束不能直接外推到回答。

**workspace-inference**　先做[关断及交换](../configs/n3c.json)。对已经训练的 peak_center 和 peak_local 固定权重，分别关闭方向和同时反转两轴。前者另测单轴交换、图级可见概率设为 .5 和 1−p。优先看各轴偏好、真值、报警和两组的可见三问。以上比较继续使用已打开的开发件。

[效应](../results/signal_split_primary.csv) · [分组](../results/signal_split.csv)。正式输出 `$LT_ROOT/scores/signal-split-audit-20261228T045934Z-gpu41-03af206f-bc3e-4004-b00f-b52c7e56b74e`，summary.json SHA-256 `6c335d543a25423bf69a0ae0ded069e1debb90bd4af66d75c76271d6061120f2`。首次 CPU 审计误用 4–7 核，启动时触发 scope 检查，未产生得分。改用上列 16–18 核后全量通过。
