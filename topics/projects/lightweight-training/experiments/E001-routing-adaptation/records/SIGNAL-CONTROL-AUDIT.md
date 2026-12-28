# N3c · 同一权重下改变方向和图级读出

2026-12-28，gpu41，Tier 3 CPU。[N3 读出分解](SIGNAL-SPLIT-AUDIT.md) · [干预配置](../configs/n3c.json) · [审计脚本](../lt/signal_control_audit.py) · [测试](../tests/test_signal_control_audit.py)

## 检验次序

**workspace-inference**　每臂相对自己未经干预的 N3 端点，差值统一取干预后减原值。两份权重分别训练，peak_center 在 64 个待检视觉token 的方向投影后减均值，peak_local 不去均值。前者有 x、y、xy、off、neutral、reflect，后者仅 xy 和 off。x 左右互换，y 上下互换，xy 同时互换。都只重排四象限偏好，不移动视觉token 或位置编码。

1. effects.csv 先看 off 下的 loc_hit、loc_strict、loc_margin 和 loc_unique_blank，分别为真实首符号命中、排除无缺陷后真象限唯一最高、真象限减最佳错误象限、真象限唯一最高但实际答无缺陷。若原方向对回答有牵引，关断后可能在 cue_right 上下降、cue_wrong 上上升。两组由原冻结方向的唯一最高象限与真值确定。按组变化不等于干预正确性的因果效应。
2. 轴交换中原方向为 p，交换后方向为 h。swing 是 h 分数减 p 分数的改变量。cue_actual、cue_strict、cue_margin 始终锚定 p，destination_actual、destination_strict 锚定 h。now_right 与 both_wrong 细分原来指错的可见件。swaps.csv 分别用真实首符号、去空唯一最高统计 p→h 与 h→p，net 是两计数相减再除以全部合格工件数。并列方向不进方向指标，保留在真值、报警指标。方向交换可同时改变每个方向对应的视觉token 数和经非线性投影的总幅度，另按新方向的选点数是否多于旧方向拆组。
3. interactions.csv 的 axis_specific 为 peak_center 的两次轴交换之差的一半。令 L(x) 为 x 编辑后原方向左右镜像象限的分数减上下镜像象限的分数，L(y) 在 y 编辑后取同一差，则报告 (L(x)−L(y))/2，正值表示分差相对更支持指定轴。另两种交互取同件 peak_center 的 off 或 xy 效应减 peak_local 同种效应。后者包含两次独立训练的差异。
4. neutral 把图级概率改为 .5，reflect 改为 1−p，方向保留。前八维输入均为 2p−1，neutral 仍可有层偏置。按原概率是否高于 .5 区分 high、low 或 half。分开核 vis_score（Yes−No）、vis_alarm、定位和类型非空回答、可见三问全对及绑定题。AUROC 按正常、不可见和二者合并分别计算，并列按半。这些读数未对齐固定正常误报。

dev1、dev2 合计 384 件，每件一张正常参考 16 个视觉token，B4 四问，原菜单。全体可见 192 件、正常 96 件、不可见 96 件。组间存在包含关系，不能相加当新工件。区间按该指标有观察的产品整块配对重抽 2,000 次取百分位，少于两个产品留空。仅一个种子，已知开发集，区间未含筛选和重训方差。

## 接线与预检

**local-measurement**　N3 历史证据为 `$LT_ROOT/scores/signal-split-audit-20261228T045934Z-gpu41-03af206f-bc3e-4004-b00f-b52c7e56b74e/summary.json`，SHA-256 `6c335d543a25423bf69a0ae0ded069e1debb90bd4af66d75c76271d6061120f2`。依原审计和登记，重新校验两个 48 步训练终点、原始 B4 预测、输入摘要、同参考、题目及 M-RoPE。训练过程以原审计为据。正式检查还要求每项干预有精确的父级、配置及实际权重，核对原图级分数、未编辑位置、通道和方向偏好的逐字节重建。inputs.csv 记录输入、适配后向量、四问候选与首符号是否不变。若一项干预在所有工件上都未改变适配输出则中止。该检查无法仅凭摘要还原全部 GPU 浮点运算。

- **off 保留方向向量，门控为零。** [quadrant_signal.content](../lt/quadrant_signal.py) 保留原 preference 及其四个局部通道，置第九维门控为 0。[Comparison.forward](../lt/evidence.py) 在投影和可能的去均值之后乘门控，保留峰值图级更新。N3 另训的 peak_off 把后五维全清零，载荷摘要不同，不能拿该模型当同权重关断。
- 四项测试通过。用已登记的两个 N3 端点重放 384 件历史输入，取 dev1 首件和两份真实检查点在 CPU 检查八种控制，逐个核对 map、signal、extra 摘要。两个 off 的 BF16 适配输出与零方向载荷完全相同，各自的 signal 摘要不同。另用不变回答检查效应和交互归零。未用 N3c 预测。脚本 SHA-256 `453560fb132dce80fa8e204ea0e9c15a52047e47548f1b4e6defa297c03c0e7d`，配置 SHA-256 `bdb1011d9a2fb05b368d8a4bb5b9b60b923b5cfe65091035ef50ff2126a7ba22`。

## 命令

在 E001 目录运行预检。正式命令 **unverified**，待八个 N3c 评估通过登记。RUNS 为 [配置](../configs/n3c.json) 所列八个评估目录的绝对路径数组，顺序任意，原 N3 两个端点自动读取。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
N3C_HISTORY=1 timeout 1450 taskset -c 24-27 "$LT_PY" -B -m unittest discover -s tests -p test_signal_control_audit.py -v
OUT="$LT_ROOT/scores/signal-control-audit-$(cat /proc/sys/kernel/random/uuid)"
timeout 1450 taskset -c 24-27 "$LT_PY" -B -m lt.signal_control_audit \
  --runs "${RUNS[@]}" --out "$OUT" --bootstrap 2000 --seed 20261228
```
