# P16　正常库能否预示另一批图的回答偏移

北京时间 2026-12-18，Tier 3。[计划与协议](PLAN.md) · [预算内端点列序](results/transfer/columns.csv) · [签收来源](results/transfer/sources.csv) · [D1 独立重建](D1_REPLAY.md)。以下为 gpu41 本地测量（local-measurement）。整图留一正常库提供分支诊断和选择规则的候选输入，实际判分仍由每个产品独立的正常校准确定。

**正常图平均回答的相对位置能迁移到大多数产品，误报尾部的迁移更不稳定。** 以 AP192 为参照，在同一产品内计算各端点的平均分差，以及各自 95% 分位相减。用留一结果预测校准正常图和测试正常图中的端点顺序，在每个产品内部求 Spearman 秩相关。分数为固定回答位上原协议的 yes 与 no 对数概率差。此处 95% 分位用线性插值作描述，报警时依旧采用正常校准样本的指定顺序统计量。

| 数据集 | 产品 | 校准均值 / 分位 ρ | 测试均值 / 分位 ρ | 测试均值 / 分位平均绝对误差 |
|---|---:|---:|---:|---:|
| VisA | 12 | 0.933 / 0.770 | 0.925 / 0.643 | 0.066 / 0.180 |
| MVTec | 15 | 0.947 / 0.620 | 0.887 / 0.536 | 0.076 / 0.246 |
| KSDD2 | 1 | 0.898 / 0.667 | 0.889 / 0.670 | 0.020 / 0.112 |

每格取逐产品中位数。排除参照后一般比较 224 项，toothbrush 比较 223 项。测试正常图上有 27/28 个产品的均值相关高于尾部相关。macaroni1 是反例，其均值相关只有 0.322。zipper 的尾部相关为 −0.247，transistor 为 0.075。carpet 的尾部相关达 0.844，分位差平均绝对误差仍有 0.246。知道哪一端通常分高，不能直接推出哪一端更少误报。参见 [逐产品迁移](results/transfer/product_transfer.csv) 与 [分库端点偏移 · gpu41](results/README.md#f1479)。

![逐产品的排序与偏移误差](results/figures/transfer.svg)

## 端点和条件切换的含义

按产品等权，限定可用产品齐全的端点，留一正常图对 AP192 的平均分差在 VisA 从 SETS_VLM 的 −0.232 到 A5_side_5 的 +0.291，在 MVTec 从 SETS_VLM 的 −0.317 到 ADORE_SINGLE 的 +0.876，在 KSDD2 从 −0.398 到 +0.332。以 D 的十近邻残差、原始 A 和关闭抑制为例，λ 从 2 增至 8，分差在 VisA 从 −0.100 变为 +0.257，在 MVTec 从 +0.086 变为 +0.443，在 KSDD2 从 −0.109 变为 +0.035。若只在高风险图提高 λ，即便高档内部次序不变，跨档图对也可能因整体位置差而重排。这一解释需以固定低档回答、只加正常均值差和从实测回答扣回该差两种干预检验。端点分布覆盖[全部组别 · gpu41](results/README.md#f1478)、[VisA · gpu41](results/README.md#f1483)、[MVTec · gpu41](results/README.md#f1482) 与 [KSDD2 · gpu41](results/README.md#f1481)。异常图仅用于观察。

## D1 的 17 张选集差异

- 对全部 876 张图，GPU 实测记录重建的 192 步 D1 十近邻选序和集合均与原 P1 一致。对照 P8 的 CPU 路径，782 张同序、859 张同集，17 张选集不同。其中 VisA 6 张、MVTec 11 张，合计换出 144 格。见[全图清单 · gpu41](results/README.md#f1468)与[分组](results/d1/summary.csv)。
- [17 个差异例和 17 个配对例](results/d1/pairs.csv)逐张重建。每个差异例都只有 576 个查询行中的一行发生前十近邻集合变化，且只替换一个邻居。保留共同的 A⁰ 及 GPU 的 Gram，换为 P8 的 CPU 残差距离，17/17 恢复 P8 选序。给 CPU 固定 GPU 的前十近邻再重算距离，17/17 恢复 GPU 选序。该条件下跨两种 Gram 和两种 A⁰ 共 68/68 同序。17 个配对例中有两例也各替换一个邻居，最终选集均相同。zipper/5 全程同序，zipper/12 首次在步骤 113 分叉。该因素可以解释本批差异，无法单凭邻居变动断言必然换格。详见[逐行近邻 · gpu41](results/README.md#f1469)、[数值差异 · gpu41](results/README.md#f1471)和[408 项互换 · gpu41](results/README.md#f1475)。
- 继续保留真实 GPU 顺序及同分处理，未用 CPU 回放改写任何端点。此处重建检查视觉选点。单个 D1 端点的原语言回答仍是只读复用。

## 覆盖、资源和复验

28 个产品、876 张留一正常图 × 225 个端点，197,088 个有效得分。P1 复用 19,272，P5 复用 10,512，新增 167,304，另有 5,347 次倒序复跑。MVTec toothbrush 每张留一后仅余 11 张，I_12 的 12 个位置保留缺失。两图小试与剩余 437 个分片全签收。9 次单卡工作进程累计 8.608870 GPU 小时，同一时间最多 8 卡。北京时间 03:19:49 至 04:26:49，04:29:04 完成整体验收。累计含先前阶段 168.818220 GPU 小时。

- 协议 `f58cef7b8b0c5df095af669ec41cff64e88d9b3d3bc9af170b8af3de86e73212`，主登记 `20261217T192159Z-gpu41-316d510cd9c0430a86d0af9cf025f94e`，`scores.npy` 的 SHA-256 为 `82a35a4279cef81e917c8564e5034e5c8d85799d464c0b39ec5dab42bdd2f135`。
- 日志和槽位回执见 `.tmp/e006/extension/expanded_normal/`。`accept-full-01`、`finish-01`、`reverify-01`、`transfer-01`、`rebuild-d1-full-01`、`plots-01` 均退出 0。按 [PLAN](PLAN.md) 加载 E006 的 `runtime.sh`，在 tmux 中复验。统计重读正式校准与测试六个分区的 16,399 条原始记录，逐项对照签收矩阵。

```bash
set -e
cd "$E6/extension/expanded_normal"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run_p16() { "$PY" -B -u ../operations/control.py run "$@"; }
run_p16 en_process.py verify pilot
run_p16 en_process.py verify full
run_p16 en_transfer.py verify
run_p16 d1_replay.py verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```

### 审核后补充

更正了配对例中近邻集合变化的例数，详见[审核记录](../REVIEW.md)。以测试正常图的 95% 分位差为目标，比较两种留一库估计。对去除 AP192 后每产品所有可用端点对按产品等权，使用均值差和直接使用分位差的平均绝对误差分别为 VisA 0.161 与 0.194，MVTec 0.199 与 0.256，KSDD2 0.043 与 0.070。均值差在 26/28 个产品更接近目标。固定 AP192 为参照，该数降至 23/28。多对共享端点，不作独立重复。见[追加表](results/transfer/paired_tail.csv)。接上方复验，运行 `run_p16 pairs.py --verify`。
