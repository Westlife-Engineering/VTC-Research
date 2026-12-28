# B6p · 固定八通道，类型方向是否优于无标签投影

2026-12-28 · gpu41 · Tier 3 CPU。[原始读出](CONTEXT-TYPE.md) · [实现](../lt/type_signal.py) · [测试](../tests/test_type_signal.py)

**待检验假设（workspace-inference）。** 固定 wide 的位置、门控和新投影输入宽度，若类型监督方向能改善真实属性，至少应胜过同宽 PCA、随机方向及保留产品类别先验的乱标训练。如果同一图的全局向量广播也有相同效果，应降低对局部绑定的解释。这里完成的是投影发布、数值与训练曝光核验，尚未评估语言模型答题、泛化或 GPU 成本。

## 接口与不变量

```python
from lt.type_signal import FEATURES, config, content

spec = config(feature)
signal = content(pair, slot, feature, control=None)
```

一张 448² 待检图和一张固定同机位正常参考。wide 原位 64 个待检视觉token，参考 16 个。保留原始向量、顺序、M-RoPE 和 map。返回 FP32 [64,9]，第一列是原门控，后八列是输入内容投影的向量。调用方在原 8 维 map 后拼接，内容投影输出再乘门控一次。`config` 和 `slot.meta.type_signal` 记录训练角色、筛选、类型标签使用数、扰乱种子、归一化和摘要。`slot.meta.type_control` 记录干预。发布的 `signals.npz` 包含全部系数、均值和尺度，部署时只读这一文件，按 SHA-256 校验后缓存，不调用训练过程。

所有分支直接调用 `lt.context_type.content(pair,slot,"ctx_peak")`。每格以和参考匹配后偏离最大的子块为中心，取其第 16 层特征，除以 √1280 恢复单位向量 q。gᵢ=exp(32(dᵢ−max d)) 取自原始 wide 偏离。不给部署函数类型、产品、机位、位置答案或掩码。

## 方向和控制

方向拟合与校准只用 route 的可见 384 件，每产品 16 件，共 24 产品，24,576 个视觉token。可见子集沿用原训练 vis 题。原 8 类顺序为 AK、BX、CH、HS、PS、QS、YW、ZW，样本数 51、7、26、76、26、84、6、108。全体局部方向由图级描述 Σ(gᵢ qᵢ)/Σgᵢ 构造或用作对照。没有给局部子块分配真实类型标签。

| 名称 | 方向及额外监督 |
|---|---|
| `b6p_ridge` | 原普通八类岭回归，384 个类型答案 |
| `b6p_balanced` | 原各类别等总权重岭回归，使用相同答案 |
| `b6p_within` | 原岭回归加产品与机位组内残差损失，使用同一批答案与组别 |
| `b6p_pca` | 384 个图级描述居中后的前八个主方向，解释 25.65% 总方差，未使用类型答案 |
| `b6p_random` | 固定种子 20261228 的高斯矩阵经 QR 正交化，无类型监督。PCA 和随机方向均使最大绝对载荷通道为正 |
| `b6p_product` | 每个产品内部以种子 20261229 打乱 384 个类型答案，按普通岭回归重拟合 |
| `b6p_shuffle` | 种子 20261230 全局打乱 384 个类型答案后按普通岭回归重拟合 |
| `b6p_global` | 使用 balanced 同一方向，先按原 g 加权平均成图级八维向量，独立全局校准后广播给原位置。门控仍逐格变化 |

前三份矩阵连同截距逐位复现 [原始发布](CONTEXT-TYPE.md)。只取各自前 1,280×8 个系数，去掉截距，不作类别 softmax。PCA 与随机方向不使用类型答案，但在同一可见子集定标，不能称为完全没有筛选。八类独热目标居中后总和为零，真标签和打乱标签的五个局部头数值秩均为 7，PCA 和随机方向秩为 8。宽度一致，独立方向数有差异。

**标签扰乱（local-measurement）。** 两次均是完整索引双射，8 类总频数不变。产品内打乱有 25 个工件索引原位，384 个都留在同产品内，24 个产品各自的类型频数完全保持。256/384 件类型改变，其余 128 件与真类型相同，按各产品频数求置换期望为 130.75 件。全局打乱无原位索引，19 件仍在原产品，24 产品的频数都变化。308/384 件类型改变，76 件与真类型相同，期望 74.31 件。乱标保留了一定的偶合和类别先验。完整供体索引和混淆矩阵见 `calibration.json`。

## 全局尺度和独立干预

每个方向输出 a=qW。局部以 384×64 个向量等权计算各通道均值 μ 和单个尺度 s=√mean((a−μ)²)，跨所有位置和八个通道求平均。全图分支先求每图的加权均值，再按 384 个向量同样计算 μ、s。模型收到 (a−μ)/s。没有逐图、逐位置或逐通道除以独立标准差。图级向量广播后按视觉token 等权仍满足同一整体 RMS，单图强度变化保留。

| 方向 | 校准前 s | 每图校准后 RMS 的 P10 / P50 / P90 | 直接乘 g 的 RMS |
|---|---:|---|---:|
| ridge | .15569 | .863 / .986 / 1.149 | .224 |
| balanced | .16521 | .849 / .959 / 1.122 | .219 |
| within | .17637 | .872 / .988 / 1.132 | .219 |
| pca | .10558 | .846 / .978 / 1.133 | .230 |
| random | .02567 | .928 / .990 / 1.081 | .149 |
| product | .13803 | .857 / .979 / 1.150 | .185 |
| shuffle | .14044 | .884 / .984 / 1.115 | .187 |
| global | .19599 | .525 / .887 / 1.424 | .148 |

表中最后一列仅检查门控与信号强度的关系。实际模型先经过可学习内容投影。输入 RMS 相同不保证门控后更新强度相同，global 与 balanced 同时改变内容分布和定标常数。解释结果时应另报更新范数。

`off` 只关门控，`uniform` 将门控均分且保持总量，`gate_roll`、`vector_roll`、`both_roll` 分别将门控、向量或两者沿原光栅顺序平移 32 位。global 先用原 g 汇总，再作干预，避免只换门控时暗中更换广播向量。global 的 vector_roll 数值恒等，可作实现核验。

## 证据与复验

gpu41 AMD EPYC 7742，CPU 20–23，CUDA 隐藏。Real-IAD `6713deac4c5fb286c2139b2d674258a25af5ddde`，Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5`。无开发、校准面板、保护区或外部数据读取。7 项 CPU 测试通过。逐件核验 384 对输入的 SHA、64 个原位置和门控，重聚合的 q 与归档图级特征最大绝对误差 5.96×10⁻⁸。全量通过发布的 FP32 投影重放八个分支，校准后各通道均值最大绝对值 6.69×10⁻⁸，整体 RMS 相对 1 最大偏差 3.32×10⁻⁸，撤销校准后与原图级投影的最大绝对误差 1.16×10⁻⁶。

原始目录 `$LT_ROOT/scores/type-signal-20261228T003054Z-gpu41-92e384de-695d-423c-b556-598e7f2967a2`。实际命令如下。前两脚本调用 `extract` 和 `_build`。模块入口也提供 `extract` 与 `fit`，重新生成请指定同前缀新目录。

```bash
source env.sh
d="$LT_ROOT/scores/type-signal-20261228T003054Z-gpu41-92e384de-695d-423c-b556-598e7f2967a2"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TMPDIR="$d/tmp"
timeout 1450 taskset -c 20-23 "$LT_PY" -B "$d/extract.py"
timeout 1450 taskset -c 20-23 "$LT_PY" -B "$d/fit.py"
timeout 1450 taskset -c 20-23 "$LT_PY" -B -m unittest discover -s tests -p test_type_signal.py -v
timeout 1450 taskset -c 20-23 "$LT_PY" -B "$d/audit.py"
```

| 文件 | SHA-256 |
|---|---|
| lt/type_signal.py | `6b868a502b1ef256cc4c03c4af757ca333691490fd97e1f89f9255bbaf94241f` |
| tests/test_type_signal.py | `0b3087f1b92ce47348bdf1f920b97df744c1c93df00c75bc6f22d6df61af7939` |
| route.jsonl | `0d34b6ea2ae1b87f2a7548a88be6148354255776f19f73f456517dc433c0e43a` |
| 原 heads.npz | `408dbe5b4fd1b0651276689f1135603f35f0093b71f5f37eb80a9d7f98223333` |
| tokens.npz | `a5a9c890e25d19ac94ee440edc62a919c71e0691d958854238a0bb98995cebe9` |
| signals.npz | `e0dc30a640f2163d519b872b3c420f5bb84e49d86845e0cb62b18b3ddda2e364` |
| calibration.json | `bc74aa6eff2993ed264b32fa1fa66a0f325f61626e13ac650f0d4315a74e0290` |
| tests.log | `4130030f2d0f6c80ff2f8476bbfaf18b69ed16192a65af157b1427973de33b31` |
| audit.log | `59d4070e5c945a90a73830b8cfce22a57b5d03891a76bcbc0403361397af71ab` |

实接后另用 `timeout 1450 taskset -c 20-23 "$LT_PY" -B "$d/hook.py"` 核验 `lt.learn.inputs`、`lt.evidence.Comparison` 和 `slot_info`。24 个产品各取 route 首件可见件，每件验证八路输入，首件另核五种干预，共 232 份布局。原始 BF16 待检和参考向量、选点与 map 全部相同，正常路径门控与原记录逐位相同，附加特征形状 64×17。首件各路初始更新均为零，内容上投影梯度非零，共 693,440 个可训练参数。`hook.log` 含接入模块摘要，文件 SHA-256 为 `a3b24b471d4a8918db40672617946866f400541c3dcba8815568079b6835f2ad`。
