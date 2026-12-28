# B6 · 该给每个已选位置写入什么类型线索

2026-12-28 · gpu41 · Tier 3 CPU。[实现](../lt/context_type.py) · [测试](../tests/test_context_type.py) · [四区读出](REGIONS.md) · [V1](QUADRANTS.md) · [选点反证](GEOMETRY.md)。

**优先试原始第 16 层内容乘原位偏离门控，同时保留同门控的原 merger 对照。** 训练内按产品外推时，原位门控相对等权和错位更能读出类型。同门控下原 merger 的成绩接近。遮住中心再预测正常内容的首个假设未显示额外优势。以下结论仅限已知可见条件下的八类浅层读出，尚未验证语言模型属性问答、定位、报警或 GPU 成本。

## 表达和干预（workspace-inference）

固定 448²、一张同机位正常参考、16 个参考和 64 个待检视觉token。原 wide 的选择、顺序、位置、原向量与 map 全部保留。每个选中格的四个第 16 层子块分别归一化。对子块取正常参考 1,024 个子块中最大余弦相似度，再选该最大值最低的待检子块 q，记其原 wide 偏离为 d。门控 g=exp(32(d−max d)) 逐格作用于独立内容投影的输出。系数 32 固定，用于在 64 个候选里集中读少量强峰，未做搜索。按 g 归一化后求有效位置数 1/Σw²，训练两批的中位数均约 2.8。

`content(pair,slot,feature)` 返回 FP32 的 [K,1+C]，首列 g，余下是单位向量乘 √C。C 通常为 1,280，`ctx_merger` 为 3,584。`lt.evidence.add_evidence` 在原 8 维 map 后追加这两项。`Comparison` 沿用 V1 的内容投影，训练参数含 map 共 774,848，merger 对照共 922,304。默认各路径无需另训类型头。原位置之外的侧信息仅来自同一对图像。

- `ctx_peak` 写 q，`ctx_merger` 写同格 z。`ctx_uniform` 每格用 g 的均值，保总量。`ctx_gate_roll` 按光栅顺序平移门控 K/2 位，`ctx_rolled` 仅平移内容。后两者在 K64 加权求和探针中代数等价，只计一次。在带原坐标和注意力的宿主中可分别干预。
- `ctx_ring` 在原 32×32 子块网格中对比上下左右及四个对角方向。选定 q 后，完全排除其自身相似度，用八个相邻子块与参考候选周围同方向邻居的平均余弦相似度检索正常中心。边界只用待检图存在的方向，参考必须具备这些方向。按稳定排序前四候选的 softmax(20×相似度) 加权求预测向量，写入 q 减预测向量的方向。`ctx_wrong` 将预测向量平移 K/2 后再相减，`ctx_normal` 只用预测向量，`ctx_near` 用中心直接匹配的最近正常子块作差。视觉塔已混入上下文，遮中心仅约束检索操作。
- `ctx_local` 减八邻均值，`ctx_center` 减参考全图均值。`ctx_white` 和 `ctx_self` 分别按参考或待检图做通道中心化，再除以 √(通道方差 + 全通道平均方差/4)，`ctx_constant` 用常量。
- 冻结训练终点可用 `slot=perturb(slot,policy)`，返回新槽。可选 `gate_roll`、`vector_roll`、`both_roll`、`uniform`、`off`。原 map、原 z 和位置都不动。若同步错位仍有效，表示绑定到空间位置的必要性较弱。若仅去掉门控才受损，需要检查是否为共用的全图类型提示。

## 训练内诊断（local-measurement）

Real-IAD `6713deac4c5fb286c2139b2d674258a25af5ddde`，Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5`。只用 route、warm、tune。在已有训练题中按 vis=Yes 筛可见件，以 type 语义作八类目标。未用标注位置、像素掩码或工件属性作为视觉输入。面积字段只在评分配对时读取。分折沿用 `lt.routes_map_score.folds`，24 产品每折留 6 个，同产品的查询和支持整块隔离。无开发样本。三种口径分别是 route 内每折 288 拟合、96 预测，warm+tune 内 432 拟合、144 预测，以及只以 route 的 288 件训练，预测 warm+tune 留出产品的 144 件。两批工件互斥，产品、机位及正常支持来源可重复，不能看作独立数据集。

探针输入为 Σ(gᵢ qᵢ)/Σgᵢ，不含 map 或额外文本。每种表示分别按训练折居中并除以训练折均方范数的平方根。带非惩罚截距的岭回归，独热目标，平方损失求和，惩罚 1。逐件最高分决定八类。两件配对只看同产品、同机位、不同真类型、缺陷面积比不超过 2 的无序对。在预测冻结后比较两种标签指派的总分，同分记半。该条件评分利用真实候选二元组，消去共同类别偏置，比八选一容易。route 有 141 对、198 件，warm+tune 有 304 对、337 件，均覆盖 24 产品，同一件可参与多对。

| 输入 | route /384 | warm+tune /576 | 迁移 /576 | 配对正确率，按同序 |
|---|---:|---:|---:|---|
| 仅排序的 64 个 d | 98 | 174 | 161 | 58.2 / 57.6 / 57.2% |
| 仅最强格 q | 181 | 300 | — | 81.6 / 78.6 / —% |
| 原 q，等门控 | 131 | 190 | 190 | 75.9 / 72.4 / 71.7% |
| 原 q，错位 | 87 | 146 | 137 | 48.9 / 58.6 / 50.0% |
| **原 q，原位** | **181** | **314** | **295** | **83.0 / 86.8 / 86.8%** |
| 同格 z，原位 | 180 | 309 | 283 | 82.3 / 80.9 / 85.2% |
| 最近正常差 | 153 | 283 | 244 | 77.3 / 85.2 / 80.3% |
| 遮中心预测差 | 173 | 308 | 289 | 80.9 / 85.5 / 85.5% |
| 预测正常错位后作差 | 169 | 292 | — | 78.0 / 85.5 / —% |
| 用参考做通道归一化 | 171 | 309 | — | 79.4 / 86.5 / —% |

- 同一批预测按产品整块重抽 2,000 次，种子 20261228，95% 百分位区间，未重拟合。迁移时原 q 相对错位救 197 丢 39，+27.43 个百分点 [19.97,34.20]。相对等门控救 151 丢 46，+18.23 [11.46,25.17]。相对 z 救 71 丢 59，+2.08 [−2.43,6.60]。相对遮中心差救 46 丢 40，+1.04 [−1.91,3.12]。同批重拟合中，route 的原 q 与单峰 q 计数相同，逐件有 17 胜、17 负。没有充分证据支持额外的参考重建开销。
- 收紧面积比为 1.25 后，迁移只剩 107 对，原 q 83.2%、错位 45.8%、同格 z 86.0%。进一步收紧至 1.10 后只剩 49 对，分别为 77.6%、38.8%、83.7%。保留了门控对应信号，q 对 z 的排序翻转。相近面积不能排除形状、部位和局部材质混淆。
- 同一模型的稀有类弱。迁移八类 AK/BX/CH/HS/PS/QS/YW/ZW 分母为 84/12/38/89/27/144/7/175，原 q 命中 37/0/3/48/4/76/0/127，宏召回 30.75%。异物集中于一个产品，留出时缺乏该类示例。未评估正常、不可见件的误报或九选一中的无缺陷竞争。

## 另计监督的八维类型偏好

主读出之外，balanced 让训练折每个存在的类型总权重相同，工件权重均值为 1。within 在普通损失之外加入一份去同产品同机位均值的特征和目标残差损失。迁移时分别为 303/576、300/576，宏召回 36.26%、31.32%。相对普通岭，balanced 救 36 丢 28，+1.39 个百分点 [−1.74,4.17]，within 救 10 丢 5，+0.87 [−0.35,2.26]。尚未证明某一种适用于宿主。

独立发布的三个 FP32 矩阵只用 route 的全部 384 件可见类型标签，另计 384 件曝光，和上表跨产品折内系数分开。每矩阵含 10,248 个标量，最后一项为各类截距。仅在显式启用时加载。以下为独立调用，八维分支与已有 1,280 维分支不能直接共用输入权重。

```python
head = load_head(path, sha, "ridge").to(device)  # 或 balanced、within
extra = project(content(pair, slot, "ctx_peak"), head)
```

得到 K×9，首列仍为 g，另八列为上列顺序的未校准分数。每格单独变换后按门控加权平均等于先平均再做仿射变换。输出没有无缺陷类，无需输入答案选项。建议与等维随机或移位控制、原 q 比较，明确额外监督。训练端和预测端均不需要读取部署样本的任何真值。

## 核验、开销和证据

gpu41 AMD EPYC 7742，CPU 20–23，PyTorch 2.4.1+cu121，CUDA 隐藏。六项单元测试通过。通过实际 `Comparison` 和 `add_evidence` 接口，每产品取 route 首件可见缓存，14 种表示的图像特征与离线预计算最大绝对误差 4.18×10⁻⁷，三个类型投影先后计算一致。首件各分支零初始化保持 BF16 恒等，内容上投影梯度非零。原 q 路径当前会重算 1,024×1,024 子块相似度。24 件 CPU 单次调用 `add_evidence` 含 map 的中位时间为原 q 17.37 ms、ring 21.53 ms、merger 0.83 ms，已有 wide 和缓存，未预热，固定顺序，仅作排查开销的依据。

首次常量基线受到 FP32 权重和微小误差的放大，改为精确常量并重算两批探针，采用 `*-v2.json`，旧记录保留。首次实接核验将常量单位向量误比作标量 1，在 `replay2.py` 里按 1/√1280 对齐后通过。其余表达不依赖上述修正。阶段为 CPU `smoke-passed` 和训练区诊断完成，未测语言模型效果。

原始目录 `$LT_ROOT/scores/context-type-20261228T001119Z-gpu41-190a0718-7c50-4cda-bbf7-48b12b1e7af4`。三份训练清单 SHA 锁在 `SHA`，`*-inputs.jsonl` 含缓存键、文件摘要和具体选点。以下为实际命令，前四个脚本分别调用同名模块中的提取和诊断函数。模块入口也支持 `extract`、`probe`、`transfer` 三个阶段，重放应另建同前缀目录并保留原证据。

```bash
source env.sh
d="$LT_ROOT/scores/context-type-20261228T001119Z-gpu41-190a0718-7c50-4cda-bbf7-48b12b1e7af4"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TMPDIR="$d/tmp"
for step in extract-route probe-route extract-challenge eval
do
  timeout 1450 taskset -c 20-23 "$LT_PY" -B "$d/$step.py"
done
timeout 1450 taskset -c 20-23 "$LT_PY" -B -m lt.context_type "$d" transfer
timeout 1450 taskset -c 20-23 "$LT_PY" -B -m unittest discover -s tests -p 'test_context_type.py' -v
timeout 1450 taskset -c 20-23 "$LT_PY" -B "$d/replay2.py"
timeout 1450 taskset -c 20-23 "$LT_PY" -B "$d/size.py"
```

| 文件 | SHA-256 |
|---|---|
| lt/context_type.py | `a1069ade34064393f034355852d9231ed03e43f0740585c0db907450182721b2` |
| tests/test_context_type.py | `356af6f274f3c5bffb624922ecd22d9a7ecf115ca569a623d7e9e7ee9aa8c3b3` |
| route-ridge-v2.json | `d8971e8be13473d0b73f8247bd8f2f21c14f8d25f42ad1a86dbb104fbb401317` |
| warm-tune-ridge-v2.json | `793cb71da4e80aa22e436f43363bb8566b7f0ebfa975db2bd3f824b5adbb1d55` |
| transfer.json | `67433c378a4ef3d88e88887c44c42090a2a4b0c0304774cba1a3b3d26344bf01` |
| heads.npz | `408dbe5b4fd1b0651276689f1135603f35f0093b71f5f37eb80a9d7f98223333` |
| size.log | `f69d51708a2f84f2602667e2390fffb0efc4737c76b2011a154131dd17b5d19a` |
| replay2.log | `898864db336986c553ed806b0bc3e746dc1a3309bc5c31fc50ac33609b7199db` |
| tests.log | `e24309863fa60aba8a452f90b3a8944ed6f06462ac995c9cf619b3fb60bc7818` |

## 开发复核与后续

[首轮问答](../REPORT.md)、[配对提取](../results/context_response.csv)。gpu41，`$LT_ROOT/scores/attribute-response-b6-20261228T005319Z-gpu41-32fc2e86-1123-40f2-80d9-427fb47b0941/summary.json` SHA-256 `f33e2a9e46f65423b4db693dc838e88d830c9694a521c2000eca7e81ffb48c68`。按[属性复核](ATTRIBUTE-RESPONSE.md)取 E1-dev-map 和 [B6 开发](../configs/b6-dev.json) 八个 Run，种子 20261228，2,000 次按产品配对抽样。从 estimates.csv 取 subset=all、mode 为 original、mean 或 orders，保留 actual、unique、margin、gap、win、both_over_foil、double_unique、flip、specific。

[B6i](../configs/b6i.json) 固定 ctx_ring 训练权重。保留 map、原图和 gate，只将预估正常向量与接收处错开、换成最近正常、待检邻域均值、打乱正常匹配方向或改用无序邻域。另比直接关断、内容错开和门控错开。反序只颠倒有效邻居的次序。内部格为中心对称置换，边界有奇数个邻居时中间一个不动。无序版仍要求对应的边界有效，候选分数取 n×n 个内积均值，n 是该处有效邻居数。两者保留同样的四个候选名额及权重温度，候选自身可变。[B6r](../configs/b6r.json) 分别从 A1 再训练，核对是否能适应。换特征可能改变输入分布。只凭固定终点下的性能下降无法确认模型使用了方向。中心和邻居已由视觉塔编码，掩去匹配公式中的中心项也无法隔绝视觉塔上下文。

## B6i 冻结后的邻域替换

2026-12-28，gpu41，local-measurement。[实际回答](../results/context_ring_fixed.csv)、[并列处理](../results/context_ring_fixed_ties.csv)、[配对分差](../results/context_ring_response.csv)。S1-B6i、S2-B6i 两次登记，父项为 E1-dev-map、B6-dev-ctx_ring 和八份 B6i。按上节规则，属性复核基准改为 ctx_ring。输出位于 `$LT_ROOT/scores/attribute-response-b6i-20261228T011525Z-gpu41-71ef6666-617b-4c31-a01e-7624b5b2b86c`，`summary.json` SHA-256 为 `2c82bc469511e67167f74de4b3e192a21f50e6b6d8b5a088246742d45c3b81fa`。

关闭中层内容后，类型实际答对 49→38/192，具体真类型相对最强对手的分差变化 −.039 [−.075,−.006]。门控错位后 39 件，分差 −.048 [−.083,−.012]。83 对同机位共用参考、不同类型的工件，方向正确数分别为原始 60、关断 61、门控错位 61。方向正确率和平均优势需要分开。

保留门控及中心信息后，替换匹配项的影响较小。错配正常方向、邻居反序、无序、最近正常、待检本地邻居均值分别答对 48、48、47、45、47 件，类型分差相对原始分别变化 +.005、+.002、+.009、+.001、−.002，按产品配对重抽区间均跨零。原始唯一最高 79 件，替换后 75–77 件。两题同为去空首选在原始有 59 件，替换后 54–57 件。此结果更支持“在合适位置写入中心相关内容”较重要，尚不能断定参考邻域细致对应有益。保留重新训练、固定题面对照。

## B6r 重训与 B6x 关断

2026-12-28，local-measurement。沿用同图同原序、同 64 个待检视觉token，短调均为 48 步。B6r 见[训练](../configs/b6r.json)、[开发](../configs/b6r-dev.json)、[逐法汇总](../results/context_ring_train.csv)、[属性复核](../results/context_ring_train_response.csv)。B6x 见[配置](../configs/b6x.json)、[逐法汇总](../results/context_perturb.csv)、[属性复核](../results/context_perturb_response.csv)。S1-B6r、S2-B6r、S1-B6x、S2-B6x。[复核](ATTRIBUTE-RESPONSE.md)分别以 ctx_ring、e1_map 为基线，输出 `$LT_ROOT/scores/attribute-response-b6r-20261228T013331Z-gpu41-65900eb4-4be8-4939-8932-9f3fafdd83b2`、`$LT_ROOT/scores/attribute-response-b6x-20261228T013932Z-gpu41-84d68e0e-911d-4944-a2ae-1a6204329156`。summary.json SHA-256 分别为 `c30b60cfc0e20b34ef3901d9059c81e3d36eddd8493f3bf50dd075e10052c401` 和 `7ef325fd9d5c3ad25ca37443f4410758f6ac1ed57f52a2cd8ac976ecedb4c43d`。

| 重新训练 | 实际类型 /192 | 去空类型唯一 | 去空类型与方位均对 | 两图真类型均唯一 /83 | 正常误报 /96 |
|---|---:|---:|---:|---:|---:|
| E1 | 42 | 77 | 54 | 14 | 19 |
| 有序 | 49 | 79 | 59 | 16 | 14 |
| 无序 | 51 | 76 | 51 | 14 | 18 |
| 反向 | 45 | 74 | 48 | 13 | 17 |
| 仅中心 | 46 | 79 | 52 | 14 | 18 |
| 待检局部 | 42 | 76 | 53 | 16 | 22 |

无序相对有序，真类型减最强具体对手的平均分差变化 −.012 [−.042,.014]，反向 −.033 [−.055,−.012]。工件图对双差变化 −.011 [−.121,.081] 与 −.050 [−.151,.038]。保留有序进入固定题面评测。尚无稳定的精细对应优势。

冻结 ctx_peak 或 ctx_merger，仅关断内容时，类型实际答对分别从 47→37 和 50→38，去空后唯一正确为 74→73 和 75→76。仅移门控后实际 39、39，仅移向量后 42、43。掉分主要出现在是否实际答出具体类型。不能把这十余件归结为丢失类型信息。
