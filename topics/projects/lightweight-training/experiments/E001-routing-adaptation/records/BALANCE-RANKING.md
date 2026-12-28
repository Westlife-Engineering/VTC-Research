# DScale9r · 补缺重放能否缩小跨产品的排序劣势

2026-12-28 09:18 UTC · gpu41 · 第 3 层 · 仅 CPU 的补充分析预案。制定时已知 [DScale3r](SCALE-RANKING.md) 在同一批复查工件上的排序差异与 [DScale9 训练构成](BALANCE-PANELS.md)，尚未读取 DScale9 评估结果。本问题由已有结果引出，同一面板上的分析不能计作独立验证。[主方案](BALANCE-EVAL.md)仍以固定 672 步三问交叉熵为主读数。

## 固定问题与判读

**workspace-inference**　每种产品每 96 步各 16 个可见与非可见位置的 matched，相对条件随机重放 random，能否在相同产品内的排序之外，进一步改善不同产品之间的排序？各网络独立比较第 672 步，不以所选步或其他端点替代。MLP-512 与 Transformer-320 分开给出。

1. 对每臂先算 G = 异产品 AUROC − 同产品 AUROC。补充诊断的首要量为合并负例的 G(matched) − G(random)。预期为正。若 random 的 G 为负且此差为正，跨产品相对劣势缩小，若跨过零则标明方向反转。若 random 的 G 非负，只描述差的移动方向。逐臂报告 G 及同品、异品与总体 AUROC，均附 matched 减 random 与配对区间。若差主要来自同品下降，即使 G 变大也不声称异品排序改善。区间含零时保留不确定性，不主张等效。
2. 同法分别对正常工件及异常件当前视角不可见的负例计算。已知 DScale3r 的两类异品变化相反，关注正常对照的方向和不可见对照是否存在代价。正例固定为全部 288 件可见，负例各 144 件。每类同品 1,728 对、异品 39,744 对，合并后 3,456 对与 79,488 对。合并原始点值中两类各占一半，异品占 23/24。不同负例只覆盖 24 与 17 种产品，不能把类别差与产品组成分离。三种口径并列保留，不按结果择优。多项分位区间不校正，训练和随机重放各只有一份实现。
3. 按产品列出 385–480、481–576、577–672 三窗及完整 385–672 步的真实训练可见率。按 384 步前缀中的工件身份标记旧件。各列新、旧及合计的三状态数与可见率，分母为该产品该组曝光数，空组留空。另列旧件减新件的可见率差。两臂共用 1,682 个新件，在相同的 622 个位置重放，两臂旧件交集为 275 个。matched 的每产品可见率在合计中为 1/2，拆分新旧后仍可含强烈的产品与熟悉度交互。新旧标记描述前缀曝光，不能证明模型记住某张图。具体旧件、题面、候选、缺陷和难度共同变化，排序差不能单独归因于配平。

## 实施和验收

沿用 [DScale9 评分器](BALANCE-CHOICE.md) 中锁定的 Qwen2.5-VL-7B、Real-IAD、同一初始状态、同题与同参考、Global / DIV / Pool 轮换、待检 64 个视觉token 和参考 16 个视觉token。只在其正式复查评分通过后，由[分析脚本](../lt/balance_ranking.py)验证选步回执、复查摘要及产物、四条训练链、实际快照、复查工件与题目顺序、候选语义及输入布局。复算来源表、指标表，要求与父复查逐字节一致。父表其他端点只参与身份核对。复查 576 件固定，不读新评估工件，不拟合、校准或回选。

沿用 [DScale3r 算法](../lt/scale_ranking.py)，SHA-256 为 `c1c0003ff55c1cbe1d74a5d5f03ee0fd485b7adfd4eebed021e4067f16af6c92`。得分为可见题 Yes 减 No 的候选分数，正例更高计 1，同分计 0.5。每个臂、网络和负例子集共用同一组 2,000 次产品配对重抽，种子 20261228。若某产品重复 m 次，同品按该产品的原有配对重复 m 次，异品按两个不同原产品的抽中次数相乘。G 使用这两个口径。产品等权同品只含有配对的产品。另列同品乘 m²，用于与异品逐次重组完整总体。合并总体逐次对照父评分器，复查表固定 672 步差和 95% 分位区间也须复现。每次重抽先算差再取 2.5% 和 97.5% 分位数，空分母停止。

输出 `balance_ranking.csv` 列两臂胜平负及配对总数，`balance_ranking_effects.csv` 列两臂和差值、区间，首看 `negatives=both, scope=across_minus_within`。`balance_ranking_mix.csv` 列逐产品分布。`summary.json` 绑定预案、父评分、源文件、清单及产物。该脚本不调用 GPU 或登记作业。

真实分析命令为 `unverified`。先在实验目录指定正式选步目录 SELECT、复查目录 RECHECK 和独立核对的复查 `summary.json` 摘要 SHA。输出路径每次全新。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR="$LT_ROOT/tmp"
taskset -c 44-47 timeout 1500 "$LT_PY" -B -m unittest discover -s tests -p test_balance_ranking.py -v
OUT="$LT_ROOT/scores/dscale9r-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
taskset -c 44-47 timeout 1500 "$LT_PY" -B -m lt.balance_ranking --choice "$SELECT/balance_choices.json" --recheck "$RECHECK" --sha256 "$SHA" --out "$OUT"
```
