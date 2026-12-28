# X1 · 镜像空间坐标与改变读取顺序，各自牵引了哪些答案

2026-12-28 · Tier 3 · [配置](../configs/x1.json) · [干预](../lt/spatial_intervention.py) · [CPU 核验](../lt/axis_audit.py) · [单测](../tests/test_axis_audit.py)

## 主读数（workspace-inference）

dev1、dev2 按同件比较。固定 wide、A1-m512 或 E1-map、待检 16 或 64 个视觉token、参考 16 个视觉token和四题 B4。h 左右翻，v 上下翻，真实标签始终不变。对每个阳性 y 记 H(y)、V(y) 为两个方向的镜像象限。对照按同一工件和产品配对。

1. **有没有同轴牵引。** 先读 `specificity.csv` 的 pooled、visible。对每个空间干预，计算 ½ × [水平干预下 H(y) 减 V(y) 的得分 + 垂直干预下 V(y) 减 H(y) 的得分]。logit 用候选分数，raw 用真实首符号是否选该象限，forced 用屏蔽无缺陷后是否首选该象限。具体项同分按原序，另记并列。正值表示更偏向同轴镜像，两个方向共有的偏移在差中抵消。镜像响应不计入任务收益。
2. **来源是哪里。** `effects.csv` 的 rope 只改变原视觉token在稠密网格的 M-RoPE 坐标，order 只重排，坐标随原内容走，both 同时改变两者。三项分别减 identity。rope_after_order 为 both 减 order，order_after_rope 为 both 减 rope，interaction 为 both − order − rope + identity。首看 `true_minus_mirror` 的变化，负值表示真象限相对镜像失去分数。与 `true_minus_orth` 互查。再看 `raw_true`、`forced_true`、`vis`、`type` 和 `alarm` 是否退化。正常与不可见分开。二值项直接对比的 up/down 为由零到一、由一到零件数，交互和连续量则为差值正负件数。
3. **改变的是原有偏好还是辨认。** `moves.csv` 给 identity 到干预后逐件转移，按 truth、mirror、orth、diagonal、none、invalid 编码。source_n 是该来源分母，未出现的转移计零。`follow.csv` 以原具体答案为锚，concrete 取全部原具体首选，wrong 再限原本答错。比较原答案不变、按同轴翻、按正交翻、转无缺陷。random_pair 是同一产品内保留新旧答案频率、随机配对时同轴减正交的期望差，adjusted 为观察差减该期望。单件产品没有可交换信息。条件子集和随机配对只作诊断。
4. **顺序干预的强度。** `order.csv` 给实际移动数和逆序对比例。水平只倒置同一纵坐标上的点，垂直只倒置不同纵坐标的点。两者逆序对之和须等于 K(K−1)/2。并列报告两轴都有移动的 both_active，不能凭两轴幅度不同断言模型偏好其中一轴。

均值按工件计。固定权重，按产品整组配对重抽 2,000 次，报 95% 百分位区间。未含重复训练或多重比较调整。tiny 表示可见且面积 × 400 小于 1024²，与 visible 重叠。

## 可复核范围

核对实际请求和选项、首符号与候选分数、原始待检向量缓存、参考与 map 额外特征摘要。按真实题面逐题重建前后完整 M-RoPE、时间基值和待检区间。独立从稠密网格坐标推导输出排列与来源。归档的逆排列还原摘要须等于原序，同一排列的实际输出摘要须跨题和策略相同。CPU 未重跑投影与解码。identity 与同权重、同预算 [G1](../configs/g1.json) wide 的首符号 ID 和候选 logits 逐题重放。若不同，保留 `replay.csv` 后报错。

正式命令尚未执行（unverified）。`RUN_DIRS` 仅传八份 X1 已登记目录。G1 四份历史 ID 见 [U1 审计](../lt/paired_reference_audit.py)。

```bash
source env.sh
OUT="$LT_ROOT/scores/axis-audit-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
timeout 1200 taskset --cpu-list 16-18 "$LT_PY" -B -m lt.axis_audit \
  --runs "${RUN_DIRS[@]}" --out "$OUT" --bootstrap 2000 --seed 20261228
```

local-measurement · gpu41 CPU 预检在 `$LT_ROOT/scores/axis-check-20261227T233128Z-gpu41-26334995-eb35-4c5c-8b49-8f0cfadbe9f2/`。五项单测覆盖实际干预算子、逆排列摘要、稀疏重排与人工已知交互，见 `tests-01.log`。四份 G1 历史布局均无完全不动的重排。以历史同一回答模拟七臂，384 件、2,000 次重抽下各项配对差和双轴方向性均为零，见 `simulation-01.log`。该模拟不提供 X1 的干预结果。

## 开发复核 · local-measurement

[结果与边界](../REPORT.md) · [原题计数](../results/changed_axis.csv)。gpu41 输出 `$LT_ROOT/scores/axis-audit-20261228T004031Z-gpu41-929a2fda-7d1f-4aeb-9792-cb86c8af89c0/summary.json`，SHA-256 `acc99b4e88bbcfbeb54a419399126221e30dd7ed505b7f8f0ce6db2097c00313`。同目录含逐条件配对表。以配置内任务次序用 `lt.records.labels` 解析八个完成目录，执行 `"$LT_PY" -B -m lt.axis_audit --runs "${dirs[@]}" --out "$out" --bootstrap 2000 --seed 20261228`，out 必须为新路径。
