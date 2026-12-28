# L2 · 文字读取偏置能否牵引象限回答

2026-12-28 · Tier 3 · [配置](../configs/l2.json) · [干预](../lt/mass.py) · [审计](../lt/focus_audit.py) · [单测](../tests/test_focus_audit.py)

## 可证伪读法（workspace-inference）

固定待检 wide 的 16 或 64 个视觉token、16 个参考视觉token 和权重。每图四题 B4。只改变待检图结束后文字查询访问待检键时的加性偏置。每项均在同工件上比较。

- `paired.csv` 中 `uniform` 比 tail4 减 zero。`focus` 比聚焦减对应均匀对照，均值 1 对 zero、均值 4 对 tail4。`roll/reverse` 分别比按光栅序循环平移一半位置、按偏离值反序分配减同均值 focus。优先看 pooled 的 `moved`。其中 `true_to_wrong`、`wrong_to_true`、`wrong_to_wrong` 三组互斥。若新旧指向都错仍改投新象限，支持“受指引牵引”。`same_true/same_wrong` 观察峰仍在同一象限时是否也发生变化。没有有效件的组不出数。
- `target_minus_source` 为新指向象限的 logit 减原象限，delta 为移动前后这一分差的变化。`raw_target/forced_target` 分别检查严格首符号、屏蔽无缺陷后首选是否指向新象限。两者都在全部对应阳性上算，具体首选同分按原选项顺序，记录并列。`raw_switch/forced_switch` 的 before、down 表示新→旧的比例和件数，after、up 表示旧→新的比例和件数。`truth_lead/target_lead` 各减去其他三个象限最高分。
- `raw/forced` 查真实定位与具体首选正确率，`specific` 查是否答具体象限，`loc_gap` 查最优具体项减无缺陷，`alarm/vis_gap` 查可见性 Yes 与 Yes−No。分列可见、微小、正常、不可见。`focus` 下 `wide_true/wide_wrong` 按原偏离峰分，`point_true/point_wrong` 按重建偏置峰分。不能由报警增加推出辨认改善。
- `interaction.csv` 比同一对照的变化在均值 4 减均值 1，方向性读数限定两档均有唯一明确指向且两端象限一致的工件。各项按产品整组配对重抽 2,000 次，报 95% 百分位区间，不含训练波动。`views.csv` 保留逐件答案、指向与并列记录。

## 同分、量化与边界

`profiles.csv` 同时保留原 wide 峰、FP32 系数峰、CPU 重建 BF16 对数偏置峰的全部位置。截断和量化都能产生并列。并列点全在同一象限才定义明确指向。跨象限并列列入 ambiguous，保留在总体。`concentration.csv` 按预算和策略汇总。归一化系数 p 的峰占比为 max(p)，有效位置数为 1/Σp²。重建先对 FP32 系数取对数、转 BF16，再取指数，报告对数最大误差和系数和相对变化。均匀策略无方向性解释。

核对八份已登记预测的题目、首符号、布局、原向量摘要和 M-RoPE，同一权重下 map 输入、输出也须一致。读两组指定缓存复算 wide，绝对容差 5×10⁻⁶。按选中偏离与全图中位数及 MAD 复核聚焦公式，最大相对容差 0.005。两种权重和同均值各置换要求系数多重集完全相同。实际 GPU 偏置张量和注意力未归档，BF16 仅为按源码复算。等和先验不能保证实际注意力总量、空间分布或缺陷相关性相同。

正式命令已执行，`RUN_DIRS` 为 L2 八份成功目录。

```bash
source env.sh
OUT="$LT_ROOT/scores/focus-audit-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
timeout 1200 taskset --cpu-list 16-18 "$LT_PY" -B -m lt.focus_audit \
  --runs "${RUN_DIRS[@]}" --out "$OUT" --bootstrap 2000 --seed 20261228
```

local-measurement · gpu41 CPU 证据在 `$LT_ROOT/scores/focus-check-20261227T230614Z-gpu41-e3a067d7-973f-4d14-b66b-0505c9f969d6/`。六项单测见 `tests-02.log`。旧 E2-B1-map 384 件复用相同回答，模拟两档预算与系数、2,000 次重抽，全部差值和区间为零，最大聚焦系数相对复算差 1.27×10⁻⁵ 以内，见 `smoke-01.log`。这次预检只验证程序。

## L2 实测

GPU41 CPU 实图审计通过，`$LT_ROOT/scores/focus-audit-20261227T231702Z-gpu41-32650e17-199a-414d-91e7-54eb792892f4/summary.json` 的 SHA-256 为 `945394d983527765abdf0fa5662c640700b10eb63af3167e61ec927167b0e476`，含 8 个 Run、完整参数及表摘要。两组共 384 件的系数最大相对复算差 2.841×10⁻⁵ 以内。64 档 focus1 的单个峰值系数份额均值 7.76%，均匀分布为 1.56%。16 档为 13.47% 与 6.25%。均为重建系数的份额，不代表注意力概率。方向结果见[报告](../REPORT.md#l2--更偏向高差异视觉token会带动方位回答吗)，新增定位来源用两份配对 Run 的 `transitions.csv`，first / visible / loc / Mfocus1 和 Pfocus1。
