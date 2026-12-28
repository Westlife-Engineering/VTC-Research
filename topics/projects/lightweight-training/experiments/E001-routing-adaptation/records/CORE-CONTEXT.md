# K6　将图内上下文写回原有 16 个核心视觉token

2026-12-28 · gpu41 · Tier 3 CPU 预检。[算子](../lt/core_context.py) · [测试](../tests/test_core_context.py) · [K2](KEY-GAIN.md#相同后缀可见集下能否移除其余-48-个视觉token) · [K3](KEY-SHARE.md) · [K4](KEY-DEPTH.md)。本次只做合成导数与单次更新检查及训练输入重放，未做问答训练、未运行语言模型、未测 GPU。首轮设计为 workspace-inference。

## 要推翻的解释

**第二版问题。** 保持核心、参数量、物理语言输入和训练曝光不变，限制为光栅前驱是否比独立训练的双向或只读后继更能保住定位和类型？[方法对照](../../../literature/core-context.md#对照来源)已核对 [Visual Anchors Are Strong Information Aggregators For Multimodal Large Language Model](https://arxiv.org/pdf/2405.17815v2#page=6)，2024-11-04 的 arXiv v2，PDF p.6 Information Aggregation Module，式 (4)–(6)。此处沿用该记录的核查结果。锚点从原视觉序列读取信息已有先例。K6 的双向臂只从 wide 64 排除核心后的 48 个位置取键值，未复现论文架构。

K2 把后缀读键固定为核心 16 个且未归一化权重乘四。真实 16 相对图内 64 的四组实际定位净少 9、2、12、9 件，分母 192 个可见件。改动同时包含长度与图内可读范围。K3 在两套训练权重下，wide 让文字只从核心取内容、沿用全读份额时，总体可见性排序改善，去空唯一类型却净减 1、净增 1，定位持平、净减 9。见 `$LT_ROOT/scores/key-share-audit-20261228T034956Z-gpu41-6402f9b8-6549-49d2-840b-dfba72e03d99/effects.csv` 的 `pooled / wide / content_at_D`，这些数字来自已评分 local-measurement。K4 固定长度检查图内可读范围，需先看去空定位和实际定位是否相互支持。

K6 检验在语言模型前把早于核心的其余内容写成小残差，能否保住定位和类型，同时保留 wide 核心的排序优势。[M3](ADAPTIVE-POOL.md) 在固定分组内重加权，[M4](TREE-POOL.md) 改变空间分组，[B5c](REMAINDER-AUDIT.md) 替换组内代表，[map](MAP.md) 使用相对正常的标量。K6 不重新分组，不替换核心，也不送入新的位置。一个供体可同时影响多个核心。没有执行 64 个待检视觉token 的语言前向，没有教师或其他题目参与。

## core-context-v2

448²，首张同机位正常参考。双图视觉塔均完整编码 256 个视觉token。选点使用原第 16 块 wide，以原序稳定打平。保留原生 16 个核心的 merger 向量、来源、原图 M-RoPE 和光栅顺序。正常参考固定 4×4 均值布局。语言模型各层均为待检 16、参考 16，附加 0。

`cross` 的 48 个供体取 wide 64 去掉原核心，按原坐标升序。在每个核心 i 与供体 j 间，允许 j 的光栅索引严格小于 i。记 `u_i = normalize(down(z_i))`，无偏置 FP32 投影 3584→64，L2 下限 10⁻⁶。权重为允许集合内 `softmax(8 u_iᵀu_j − (|x_i−x_j|+|y_i−y_j|)/4)`。使用原 16×16 网格坐标。8 取投影宽度平方根，距离每 4 格衰减一个 logit，均为事先固定。输出残差为 `up(8 Σ_j w_ij u_j)`，无偏置 FP32 64→3584，末层初始全零。没有供体时整组权重、残差与对应的参数梯度为零，先屏蔽空组再作 softmax。冻结 m512 独立处理核心，先按原方式输出 BF16，提升为 FP32 加残差后再转 BF16。位置限制只约束新增交叉读取，视觉塔本身已混合图内信息，wide 也使用全图排序。

| 训练模式 | 供体张量 | 可读规则 |
|---|---|---|
| cross | 48 个额外位置 | 只读此前的非核心供体 |
| both | 相同 48 个额外位置 | 全部可读，排除核心 |
| future | 相同 48 个额外位置 | 只读其后的非核心供体 |
| self | 16 个核心复制三遍 | 仅读自身及此前核心 |
| project | 16 个核心复制三遍 | 仅读自身，等价于低秩逐位置投影，允许 FP32 归约舍入 |

五个训练臂都计算 64 个下投影、16×48 打分、16×48 加权和及 16 个上投影。复制仅在模块内部，softmax 对完全相同的三份值等权。self 与 project 看不到任何额外位置的内容、数量分布或坐标。self 的对角相似度可能较高，应保留 project 检查实际是否使用其他核心。同种子下参数张量完全相同，检查点架构名包含模式以防误载。冻结视觉塔、m512 和语言模型。每臂新增 458,752 个训练参数，单图新增约 18,448,384 次乘加，按 `64×3584×64 + 2×16×48×64 + 16×64×3584` 估计，未含坐标、归一化、softmax、索引、日志和传输。训练样本和三问共享一次新增投影，m512 仍按原 pack 路径逐问调用。五路主矩阵计算相同，不保证运行时间相同。真实输入缩短也无法单独证明首符号提速。

### 单独训练与部署干预分开比较

第一版含 cross、self、project 与 cross 部署时临时反转。仅比较 cross 的 aligned 和 reverse，混入了改变训练时读取分布的影响。第二版为 both、future 各自从同一 m512 初值训练，以各自 aligned 部署。统一使用同一训练流、更新数和投影初值。设 A、B、C 分别为 cross 训练且 aligned 部署、cross 训练后临时 reverse、future 训练且 aligned 部署。对同一指标，C−A 是总差，B−A 是冻结权重的干预差，C−B 是都读后继时更换训练终点的差。三者在同件上配对计算，后两项相加恰为总差。若 B 落后而 C 恢复，不能据 B 的下降说明前驱优于后继。若 both 领先，要保留双向结果。若 cross 和 future 都领先两种无额外信息的对照，支持额外内容有用。只有 cross 对 both 与 future 都稳定领先，才继续核查前驱特有的解释。可读数量、距离和空集合率没有匹配，此时仍无法单独归因于方向。

### 同一权重的反证

- `aligned` 使用原路径。另三种主动干预仅用于 cross 评测。`shuffle` 在每个核心允许的前缀内将键值对共同错配至别的供体坐标。固定种子 20261228 加允许数生成单循环置换，不消费训练 RNG。只有 0 或 1 个供体时保持相同。实现对原序供体取对应新位置的距离，避免给每个核心复制一个值矩阵。原序键值对、允许集合和全部查询保持不变。若删除距离项，这种错配理论上会恒等。
- `position` 只把距离项中的供体坐标变为 (15−x,15−y)，可读集合及实际 M-RoPE 不变。`reverse` 保持原坐标，只读后继供体，会同时改变可读数、距离分布及可写核心数。它在语言模型外仅读同一张图，不能当作图内因果匹配的证据。所有控制均不接收题目、标签、预测、缺陷掩码或其他工件。
- `off` 令写入为零，检查冻结原生 16 的逐题重放。仍计算侧路，用于核验而非快速端点。原有 `sources` 只表示原始核心直接来源。供体索引、模式、错配种子、供体向量与原序有效权重 SHA-256 见 `meta.core_context`。原始视觉token、残差和写入后输入的哈希由 `host.slot_info` 保存。后两项分别是 `extra_sha256` 与 `adapted_sha256`。

优先比较 cross 与 self、project 的可见件去空唯一定位、真实定位、两属性去空唯一联合、三问全对。单列每组和合并、同题换图双序、正常与不可见报警、同误报水平及 AUROC，按产品配对重抽。分别在原生和后缀乘四下比较，保留显式零漂移；训练只用原生。若只增加报警、错位同样有效、或仅依赖核心的等参臂取得同样读数，收缩外部上下文改善属性的解释。若反向也有增益，需另行匹配可读数量，不能认定学到与 K4 相同的因果传播。

## 接线建议

公共代码由调用端接入。在 `lt.learn.frozen_init` 读取并校验初始权重之后、其他分支之前插入第一段。在 `lt.learn.inputs` 入口插入第二段。训练输入的 `init` 为原 m512，评测输入为 K6 模式对应的检查点。无需修改 `Host.pack`、`optimizer`、`snapshot` 或原来的 up/down 梯度记录。

```python
if c.get("core_context"):
    from .core_context import model as core_model
    return core_model(model, state, c, host.device)
```

```python
if c.get("core_context"):
    return model.slots(routes, name, k, c)
```

建议锁定 `arch=m512, core_version=core-context-v2, k=16, slots=[0], ref_k=[16], taps=[16], side=448`，开启确定性与缓存。仅替换 `core_context` 为 cross、both、future、self 或 project。训练参考 [K2](../configs/k2.json) 使用 A2-wide 384 步父项，tune 384 件三问 CE、8 件一步、48 步、学习率 0.001，原生 `routes=["wide"]`。评测可用以下互斥方式。

1. 维持 `routes=["wide"]`，将 `core_control` 设为一个干预，默认 aligned。
2. 无倍率多臂评测用 `routes=["wide__aligned","wide__shuffle","wide__position","wide__reverse","wide__off"]` 或有序子集，不设 `core_control`。both、future、self 和 project 只接受 aligned 和 off。
3. 仅评测时固定一个 `core_control`，采用 `mass_base="wide"` 和 `routes=["wide__native","wide__zero","wide__tail4"]` 或有序子集。此时原 `learn.evaluate` 先去掉倍率后缀，将 wide 传给 K6。tail4 只修改后缀对待检图键的未归一化权重。

## 第一版 CPU 预检历史

local-measurement。core-context-v1 使用以下命令在 E001 目录通过 12 项，11 项合成及 1 项训练区重放。仅输出至终端。合成核验覆盖掩码和零供体、零初始化、参数数目、首次梯度、更新后的导数、同权重同核心、模拟三题共享反传、M-RoPE、错配逐项等价、屏蔽位置的零导数及内存重载。相同非零权重下，三模式的原始待检视觉token 和坐标逐项相同，写回结果和新增投影梯度各有三种。冻结 base、原视觉输入和第 16 块均不接收梯度。未调用 GPU 快照 RNG 路径。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
K6_TUNE=1 timeout 1450 taskset -c 16-19 "$LT_PY" -B -m unittest discover -s tests -p test_core_context.py -v
```

训练区只读 `$LT_ROOT/manifests/tune.jsonl` 及 448 缓存，逐件与原 wide 16、64 布局核对。使用[已登记 A2-wide](../results/runs/20261228T001635Z-gpu41-14e7e677382b426f89ace6e3cc7948c9.json)的 384 步 m512，所有 384 件初值均逐元素复现原输出。共 6,144 个核心，88 个没有供体，107 个仅有一个，合计 148,577 个可读关系。每件至少一个核心可读，每步 128 个核心中最少 121 个可读。

用同一份人为随机非零上投影检查扰动有效性。shuffle、position、reverse 和 off 相对 aligned 的 BF16 写回结果分别改变 5,945、5,858、6,144 和 6,056 个核心，各自均涉及 384 件。这个数量只说明干预改变了输入，不衡量性能或训练后的差异。合并缓存标识、核心、供体与写回摘要的 SHA-256 为 `f31fb445ea99177b9bdb08cd8f85ca48cd56cd275dc6b339396db6f2ff0156b2`。算子 SHA-256 为 `656932562135b5a2f8ad666c52fb4bafdf4d5342ac0136979f73ff15fe92eb53`，测试为 `ea0a5f213db46a4e361cfcacf9cd70665565b0975dc9dffb00fe17aed7aadbfc`。

**接线后的额外 CPU 检查。** 使用已接入的 `lt.learn.frozen_init` 和 `lt.learn.inputs`，固定 CPU 种子 42，每个模式独立加载上述 A2-wide 父项，取 tune 首件，按上述训练字段计算投影后核心的 FP32 平方均值并反传。三份 `model_hash` 均为 `c9053de98220daac49772ff4548d23508b8c73fb649abbc60defad291f3995e3`，原始核心摘要均为 `b6ce825f427956b0791635fcc45a8c8113279f07eadfbd47cc61f88ec51eec7d`。依次为 cross、self、project 的 up 梯度范数为 0.136619、0.132381、0.132827，down 均为零。该探查只验证入口与导数，没有修改权重，也没有使用工件答案或实际三问损失。

## 第二版 CPU 复核

local-measurement，2026-12-28。沿用上面的命令和同一训练区，15 项全部通过，含 13 项合成与 2 项接线和缓存核验。版本字段固定为 `core-context-v2`，新架构名绑定版本与训练模式，拒绝第一版配置和不同模式的检查点。保留第一版算子、测试及重放的摘要记录，第一版说明文件修改前 SHA-256 为 `d909663ae70adab159d46442cd7de7006981b2be54ca0575ee26b85d24e2ccf0`。

- 五模式各经 `lt.learn.frozen_init` 与 `lt.learn.inputs` 从原 A2-wide 384 步加载，在 tune 首件均匹配第一版模型初值和原始核心摘要。初始输出逐项一致，首次平方均值反传 down 均为零。新增 both、future 的 up 梯度范数分别为 0.137305、0.127908，其余三组复现第一版。五组均能通过倍率评测的输入路径，未测试真实语言模型后缀读键。
- 合成输入上，cross 与 future 供体集合互斥且并集为 both。用相同非零权重，future 的 aligned 与 cross 的 reverse 获得逐元素相同的注意力、残差和 BF16 写回。按两种规则分别在合成数据上进行一次平方均值梯度更新后，权重和输出都分开。该检查仅证明训练机制可产生不同结果。
- 384 件、6,144 个核心，先对 cross 按第一版字段和顺序重算，将版本标识归一为 v1 后完全复现 `f31fb445…0156b2`。真实图像缓存上，两个方向和双向均取同一组 48 个非核心供体。复制同一份随机非零权重后，全部 384 件的 future 均逐位复现 cross 临时反转的 BF16 写回。

| 读取模式 | 可读关系数 | 空集合核心数 | 仅一个供体的核心数 | 每批 128 个核心中最少可读数 |
|---|---:|---:|---:|---:|
| cross | 148,577 | 88 | 107 | 121 |
| both | 294,912 | 0 | 0 | 128 |
| future | 146,335 | 113 | 108 | 119 |

第二版合并重放摘要增加 both 和 future 的非零写回，SHA-256 为 `a52cf8d12e19aa53cce2265f1466645ae7eb3a5d6092556d34dca39437b6d678`。算子 SHA-256 为 `7e60d5b3952ad4886b0e117d6ef1b1d2a7d7aa582ccd3e39852fc03dc123d5d9`，测试为 `b6c3ac4fee46547adc298293dbd2373668951749831095b505acda15b5b3e1d3`。
