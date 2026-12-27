# G08 二动作偏移与临界同分诊断

2026-12-26，开发 A，设计为 workspace-inference。[binary_offset.py](binary_offset.py) 只读取已登记的 R01、G06、G07。沿用 [M07](configs/M07.json) 的部分或全部二动作门，对照必须是始终执行低动作。真实门由原始高低动作读出逐图核对，另外构造两个分差诊断。没有新选集、训练或计时证据。

## 先固定两个动作，再检验一种偏移

[match_gate.py](match_gate.py) 核对组和角色隔离、图像 SHA、视觉与消息指纹、原序输入集合、优先序、压缩位置、命中与分差。高门 H=1 由登记分支给出，不能由报警反推。每图的 L 和 U 为固定低、高动作的同图分差。父用 L，真实门用 S = L + H(U−L)，实现直接选择对应实测分差。每产品估计 δ = mean(U−L)，在**所有该产品正常校准图**上取配对差的按图均值，不按高门筛选。两种诊断使用以下定义。

| variant | 分差 | 解释 |
|---|---|---|
| real | S | 实际门分派 |
| offset_only | L + Hδ | 低动作视觉输入固定，仅高门图加正常均值差 |
| debiased | S − Hδ | 保留真实换路的视觉输入，扣去同一项 |

A 用整个正常校准样本估计 δ。给每张校准图计算合成分差时，排除其所在原始组的所有图和所有重复副本。先按组累积同图差，再复用 [offsets.py](offsets.py) 的 crossfit 和逐次加权分位数。校准重抽只剩一个独立组时，合成臂的独立校准阈值缺失。固定父阈仍有效。两种阈值口径均取产品内校准分差第 n−⌊n/20⌋ 小值，严格大于才报警。fixed_parent 对四项共同使用低动作阈值，recalibrated 各取自身阈值。即使 H=0，重校准也能改变报警。固定父阈下 H=0 的所有读出判定须恒等。

## 精度诊断和统计

原协议为 BF16 投影后做 FP32 log_softmax，再将 Yes 与 No 分别转为主机浮点相减。raw 沿用这个原始分差。quantized 用 Q(s) = round(16384 s) / 16384，正负半格均舍入到最近的偶数。分别对 A 和校准图的原始 L、U 先量化，真实门据此取值。每次按量化后的 U−L 重估 δ，均值本身保持双精度，最后对两种合成分差再量化一次并重算阈值。两轮都不在判定中加容差。此扰动检查临界数值敏感性，无法恢复原始投影 logits，也无法证明观察到的波动仅由 BF16 引起。

按 [STATS.md](STATS.md) 的开发和校准两个独立随机流，seed 42，共 2,000 次。按库、产品和组内标签集合分层，整组有放回抽取。不同精度、门、动作和变体在每次重复中共用相同组重数。先合并各产品的分子和分母再求各库点差。报告 95% 配对百分位区间和有效次数。反复使用 A 的区间仅作机制诊断。微小、全异常报召回，正常报误报。差值均为百分点，误报上升有害。

- summary.json 的 comparisons 每库、门、mode、threshold、variant 一行。三端点为变体减低动作。gap_to_real 为变体减真实门。quantized 行的 quantization_gap 在每个重抽中计算量化后的变体减父与原始变体减父之差，区间不能由两组边际区间相减得到。
- transitions 记录原始样本点估计的父报警、变体报警、救回、丢失、真实救回或丢失中被同图复现的次数、额外翻转和没有换路却翻转的次数。正常图消除误报记为救回。by_gate.H 和 by_gate.L 按原始门分派再分这套计数，groups 是该端点独立组总数。quantization_flips 逐端点分别给父与变体从 raw 到 quantized 改变报警的图数，两种精度行重复同一计数。
- details.json 的 products 含逐产品对照，以及 fits 中的正常配对均值差、校准组数与各自阈值区间。ties.csv 按产品、门、精度、阈值口径、四个分差和角色列原始样本计数。exact 表示精确相等，near 表示绝对距离不超过 1e−5 且包含 exact。另列 near_not_equal、高门和各类分母及同分数。校准图按上述留组分差统计。audit.json 保存来源、设计、清单与结果哈希。

只有同图救丢同时重现才支持这一均值代替的解释。扣偏后的变化还可能来自分派的选择条件、分布尾部和阈值移动。校准图与 A 使用的偏移估计量略有不同。不能把两个非线性报警差相加分摊贡献，也不能据此宣布视觉证据改善。

## 接口

正式命令模板为 `source env.sh && "$PY" -B study.py configs/G08.json`，未执行（unverified）。配置沿用 M07 的 comparisons 字段和 seed、samples、pred、parents。改为 kind=analysis，program=binary_offset.py，code 登记 paired.py、offsets.py、match_gate.py、test_binary_offset.py、BINARY_OFFSET.md 与 configs/M07.json。outputs 登记 summary.json、details.json、ties.csv、audit.json。运行端保留明细，汇总另按实验选择。

## 合成核验

在 E003 目录内执行以下 CPU 检查。使用既有 timing 共享锁，独占计时进行中时跳过。

```bash
source env.sh
(
  flock -sn 9 || exit 1
  BINARY_STRESS=1 /usr/bin/time -f "elapsed %e rss_kib %M" taskset -c 56-59 "$PY" -B -m unittest -v test_binary_offset
) 9<"$R/locks/timing.lock"
```

首次加载时 Python 3.10 不支持下标中直接展开元组，改为显式元组后重验。七项测试通过。独立参考逐图展开重抽副本，核对每次留组均值、阈值和严格报警。另检验精确同分与近同分、常量偏移、无有效留组估计、M07 真实报警和固定父阈差的重现。全尺寸项使用内存合成的 27 产品、2,381 张开发图、9,840 张校准图、6 道门，每种精度各重抽 2,000 次。整套测试约 40 秒，最大 RSS 约 199 MiB，供资源估计。全尺寸项不含正式输入加载、签名核验和结果落盘。
