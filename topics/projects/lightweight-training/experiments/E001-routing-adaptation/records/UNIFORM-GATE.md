# W3　统一强度、逐图强度与反向分位

2026-12-28，Tier 3 授权内的 CPU 预检。算子版本 `w3-1`。训练日志复核与 CPU 测试通过。GPU 部署和正式评分均未执行，以下预设没有新增开发结论。

## 要证伪的解释

W2x 用同一权重下的关闭和全强度响应构造直线，估算 K64 错误提示组的衰减多大程度可由平均系数解释。非线性或离散首选可能让这条直线失效。W3 直接部署相同训练均值 M 和反向分位 R，分别考查逐图强度相对统一缩放的增量、打乱强弱对应关系后的方向。R 按强弱反向映射，仍保留图像信息。若 G 与 M 在实际定位和跟错上的差值接近零、R 也未明确恶化，逐图分配有益的主张缺少支持。区间宽时仍无法断言两者等效。若 G 优于 M 和 R，先查 R 的边际偏移、阴性代价与正确提示组损失，再讨论逐图对应的价值。

## 部署与标定

- [w3.json](../configs/w3.json) 固定 K16 或 64 个待检视觉token，单张正常参考 16 个视觉token。448²、wide、taps 16、B4 原序四问、dev1+dev2。复用四份 W2 的第 48 步权重，权重首字母 U/G 代表训练用单位系数或逐图 gap。第二个字母 U/G/O/M/R 代表部署系数 1、原 gap、0、统一均值、反向分位。历史六格沿用 W2x。新增 UM、UR、GM、GR 两档各四份，标签 `W3-{k}-{unit|gap}-{mean|reverse}`。无新增参数或训练步。
- W1 的 shape_q 方向头继承 route 监督。W2 的 gap 为最高与次高象限分差 d 除以 d+0.25。标定重读四份已登记训练的 `inputs.jsonl.gz`，锁定同一 tune 清单、384 个视角、每步 8 件、顺序及原始分数。各预算两份训练的原始 gap 逐项相同，各用 384 个值一次。计算不需要训练答题结果、开发标签、开发系数或开发答案。日志与哈希见 [w3-stats.json](../configs/w3-stats.json)。这次没有额外标注或图像曝光。
- 对升序训练值 s，定义 L 为小于当前值 x 的数量，H 为小于等于 x 的数量。中秩概率 u=(L+H)/(2n)，镜像下标 j=n(1−u)−0.5，截到 0..n−1，在相邻顺序统计量之间线性插值。超出两端时取相反端点。该变换仅依赖当前图和训练表，可单件部署。两个预算的训练值各有 384 个唯一值，重放训练集时完整倒序。开发分布和条件子组分布不保证保持。
- [uniform_gate.apply](../lt/uniform_gate.py) 在 `learn.inputs` 的 `reliability_gate.apply` 之后执行一次。从冻结源码快照相对路径读取独立标定表并核验 SHA，按预算缓存。只写 FP32 `extra[:,8]`，同步 `meta.w2.applied`，另存 `meta.uniform_gate`。保留原始 `gap` 和 `own`、前八维 map、后四维方向、视觉token、位置和参考。M 取 FP64 的 `math.fsum(s)/384`，M 与 R 在写入处转 FP32。保留完整 W2 计算开销，R 额外两次长度 384 的二分检索。未测时延。

**local-measurement**　gpu41 的 CPU 预检，原始顺序的摘要按 little-endian float64 计算。

| 待检视觉token | 最小值 | 最大值 | 训练均值 | FP32 写入值 |
|---:|---:|---:|---:|---:|
|16|0.00117847|0.85329681|0.39303619017164504|0.3930361866950989|
|64|0.00144024|0.85355563|0.39135013202993535|0.391350120306015|

## 独立核验与预设读法

[审计程序](../lt/uniform_gate_audit.py) 从四份训练日志重建两份 JSON 并逐字节核验。正式评分要求八份 W3 已登记通过，再由 W2x 的历史索引重建旧六格，单独重读 UG/GG 并检查逐题输出和输入摘要，旧 `levels.csv` 各分母完全一致、各均值误差不超过 1e−12。新结果核对父项、权重、快照、题序、选项、首符号、M-RoPE、缓存、布局与特征。独立使用 NumPy 经验秩重建每件系数，复核方向信号 SHA、map 不变、两权重间输入相同，允许适配后 BF16 因舍入而相同。

1. 先读 `primary.csv`。K64 可见且原读出唯一最高象限与真值不同的 `old_wrong` 组，分别在 U/G 两份权重下看 G−M 和 G−R。六项为错提示减真值分差、错提示去空唯一首位与实际首选、真值去空唯一首位与实际首选、实际给出具体象限。组别由原读出确定，真值仅供事后分组。实际使用全词表首符号，去空唯一要求超过其余三个象限。跟错下降可能伴随答空上升。
2. `transitions.csv` 核查实际和去空首选在错提示、真值、其他错误、答空及无效间的迁移。去空并列沿原选项顺序处理。另查 `levels.csv` 与 `effects.csv` 的全体三问全对、可见、原提示正确、正常和不可见，区分报警与属性。三问为 vis/type/loc，binding 保留用于输入和答案核验。每档的错误组成员可能不同。差值均为 after−before，交互为 G 训练差值减 U 训练差值。按同件配对、产品整块重抽 2,000 次，报告未校正 95% 分位区间。复用开发面板、单个训练种子，探索性解释。
3. `gates.csv` 查 FP32 强度均值、标准差、分位数、唯一值个数、相对 G 的逐件绝对偏移及一维 Wasserstein 距离（排序后平均绝对差）。相同均值允许完全不同的边际。`adapted.csv` 记录适配后摘要未变数量。`line.csv` 对连续读数重算 W2x 的直线参照。令 D 为 G 减 M 或 R 的系数差，Z 为同权重单位响应减关闭响应，Δ 为真实部署响应差。分解 EΔ=E(D)E(Z)+Cov(D,Z)+E(Δ−DZ)，每次重抽重新计算各项。这是均值、配对和直线残差的算术分解，无法唯一识别因果路径。

## 命令与证据

源索引为 `$LT_ROOT/scores/reliability-cross-20261228T045524Z-gpu41-c6627b00-bfc9-41f6-8074-0b13a4b0cf8c/summary.json`，SHA-256 为 `124093d04ffc73696c214162bd2eca553ca2627147ef8d0ca33abe6fd1c117a2`。预检仅用此索引定位已登记训练父项。训练清单 SHA 为 `05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d`。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
W3_TRAIN=1 timeout 1450 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p 'test_uniform_gate*.py' -v
```

9 项通过，含真实训练首件八路 `learn.inputs`、原始训练表复建、并列及端点、重复写入拒绝、信号摘要、合成配对统计与等均值异分布反例。两个预算所有训练点、所有相邻中点和边界经独立实现逐值复核。正式命令 **unverified**，`RUNS` 为八份已登记通过的 W3 绝对目录，顺序任意。

```bash
out="$LT_ROOT/scores/uniform-gate-audit-$(cat /proc/sys/kernel/random/uuid)"
timeout 1450 taskset -c 8-11 "$LT_PY" -B -m lt.uniform_gate_audit \
  --runs "${RUNS[@]}" --out "$out" --bootstrap 2000 --seed 20261228
```

| 文件 | SHA-256 |
|---|---|
| configs/w3.json | `b6d3a3510d34930559c60a7b1a75a5e180951d1dfa62a337f622f69f5e276f3e` |
| configs/w3-stats.json | `325fed30c301282c5f03838c1e96ecff169711048c99ec94a0bc1e996b77b30a` |
| lt/uniform_gate.py | `df93a48e053008d5643f937985e2a5211454f07699ca8221ebb9fa2e2a4dcff5` |
| lt/uniform_gate_audit.py | `c68ba84b657c48de32c3af3f3aa6d4cd4b59813a4b0d773b5b97a9f18bd6127a` |

