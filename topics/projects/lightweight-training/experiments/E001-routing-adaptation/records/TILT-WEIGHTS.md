# DScale10 · 同一批工件能把产品组间的可见率差拉开多少

2026-12-28 · gpu41 · Tier 3 · local-measurement。只核对 Real-IAD 自定义训练清单与权重，不运行模型。下列可见率均指**三问平均损失中，可见件占本组权重的比例**。原始工件、问题及视觉token输入顺序不变。沿用 [DScale3s 分组](PRODUCT-DIRECTION.md)，由 [split](../lt/product_direction.py) 核验[训练产品计数](../results/scale_prior_mix.csv)，H 有 9 种产品，L 有 15 种。求解和核验均不读取选择、复查、开发题或预测。

## 两个方向

在 DScale3-new 的第 576 步后，MLP-512 和 Transformer-320 共用同一对权重向量。第 577–672 步每批 8 件。每件可见性、类型、方位三问取 CE 平均，同乘该件权重，再按 8 件平均。soften 用 $1+0.75a_i$，sharpen 用 $1-0.75a_i$。H 可见和 L 负例只取 −1 或 0，L 可见和 H 负例只取 +1 或 0。负例包括正常和当前视角不可见的异常件，配对时两者严格分开。

| 权重 | H 可见权重 / 总权重 | L 可见权重 / 总权重 | H − L |
|---|---:|---:|---:|
| soften | 275.25 / 351 (78.42%) | 108.75 / 417 (26.08%) | 52.34 个百分点 |
| 原等权 | 306 / 351 (87.18%) | 78 / 417 (18.71%) | 68.47 个百分点 |
| sharpen | 336.75 / 351 (95.94%) | 47.25 / 417 (11.33%) | 84.61 个百分点 |

两臂相差 **32.27 个百分点**。两边均为 82 件权重 0.25、604 件等权、82 件权重 1.75，合计 768。按件计算 Kish 有效样本量 $(\sum w)^2/\sum w^2=685.64$，约为等权的 89.28%。H 内 310.23，L 内 375.47。该量只描述权重集中度。同件三问共用图片和权重，不能当成三次独立抽样。

## 为什么最多能改 164 件

**workspace-inference**　每批按可见、正常、不可见分别要求 $\sum a_i=0$。同一状态内，一件 H 必须搭配一件 L。每格能配出的对数以较小组的件数为上限。对 96 批分别取小再相加，得到可见 66 对、正常 40 对、不可见 1 对。若只守批内状态，最多改 214 件。H 跨后缀总权重不变要求可见对数等于负例对数，故最多各 41 对，合计 164 件。这样少用 25 对可见件。L 同时守恒。

[固定解](../lt/tilt_weights.py)达到 164 件，三条路由分别守恒。25 批没有同状态跨组对，其余 71 批全部覆盖。每批改 0、2、4、6 件的批数依次为 25、61、9、1。任一批内可见、正常、不可见三种状态的权重分别合计 4、2、2，三问各自如此，两臂在每批每种状态的权重直方图也相同。

## 剩余差异

下表为各路由和状态的权重和，依次列 soften / sharpen。原等权每条路由为 128、64、64。达到 164 件时必须用完 41 对负例。每批每种负例仅有两个位置，跨组配对的选择已确定。正常件中 Global、DIV、Pool 的系数和为 +7、−7、0，不可见件均为 0。为使每条路由合计 256，可见件的差必须相反。

| 路由 | 可见 | 正常 | 当前视角不可见 |
|---|---:|---:|---:|
| Global | 122.75 / 133.25 | 69.25 / 58.75 | 64 / 64 |
| DIV | 133.25 / 122.75 | 58.75 / 69.25 | 64 / 64 |
| Pool | 128 / 128 | 64 / 64 | 64 / 64 |

[逐产品明细](../results/tilt_weights.csv)中，`n` 是原件数，`active` 是改权件数，`net` 是 $\sum a_i$，`*_sum`、`*_visible`、`*_ess` 是总权重、可见权重和有效样本量。每产品实际只用首个正常参考工件。按 C1–C5 拆开的 `n_C*` 与 `net_C*` 对应其五张参考图，各图权重为 $n\pm0.75\,net$。

- 19/24 种产品的总权重有变化，单臂相对等权最多差 2.25 件。mounts 的系数和为 +3，u_block 和 plastic_nut 为 −3。
- 77/120 张参考图有变化。toy 的 C2 从 9 调为 12 / 6，绝对变化最大。bottle_cap 的 C3 仅出现一次，调为 0.25 / 1.75。
- **workspace-inference**　这里能检验同一训练流内整套损失改权的效果。组间差在 soften 下仍大。后续解释需保留路由与状态交叉项、产品、参考图以及具体类型和方位标签的影响。权重守恒也不能保证梯度范数或更新相同。

## 选择与复验

在件数、批数均达上限后，用 $1000\sum_p net_p^2+\sum_r net_r^2$ 选解。$p$ 是产品，$r$ 是参考图。系数 1000 用于优先减少产品总权重漂移。实得两项平方和 52 和 166，合计代价 52,166。用现有 NetworkX 3.4.2 的整数最小费用流求一个解，在同成本解中固定 164 个训练位置。具体做法是将下文带路由价格的整数费用放大 100,000 倍，再按清单顺序给可配对的可见位置附加 0 到 99 的整数打破平局。用 Python `random.Random(seed).randrange(100)`，从 0 起依次试种子，17 首次同时满足三条路由守恒。82 个可见位置的附加费用总和小于 100,000，不能改变原整数目标的优劣。训练及复验直接使用固定解。

[独立算法复算](../tests/test_tilt_weights.py)从返回权重重建系数，另用 `learn.stream` 核对顺序。固定负例后，每个可见对在 H → 产品 → 参考图 → 批内可见对 → 参考图 → 产品 → L 送一单位流。每个可见位置容量 1，批内上界为两组可见件数的较小值，无负例对但有可见对的批次下界为 1。产品和参考图的费用是选中可见数减固定负例数的平方，分别乘 1000 和 1。对每个可见位置额外加路由价格 $(2002,4,0)$ 乘该位置选中时的 $a_i$。对所有满足路由约束的解，此项之和相同。按增减一个单位的费用构建残余网络，Bellman–Ford 检查无负环，故放松路由约束并加价后也无法降低费用。该结论仅限上述目标。6 项 CPU 自检通过，未做独立人员复核。

### 顺序与 SHA-256

[weights(mode)](../lt/tilt_weights.py) 只接受 `soften` 或 `sharpen`，返回 768 个浮点数的元组。下标 $j$ 从 0 开始，更新步为 $577+\lfloor j/8\rfloor$，批内下标为 $j\bmod 8$，原清单下标为 $1536+j$。路由按 Global、DIV、Pool 三循环，参考取槽 0，待检与参考分别为 64、16 个视觉token。Real-IAD revision `6713deac4c5fb286c2139b2d674258a25af5ddde`。文件按原字节，向量与顺序按 `json.dumps(items, sort_keys=True, separators=(",", ":")).encode()` 计算。

| 对象 | SHA-256 |
|---|---|
| `$LT_ROOT/manifests/scale_new_2304.jsonl` | `d5696f8f64b635c4aff9b0178cff3c516cd607a665d2842abcbff7935dc595b1` |
| 最后 768 行，保留换行 | `23c202925e91909b1f0f79347054dec5e66341206ab61c906379b1078887f23a` |
| 768 条 `fit.presentation`，含路由、题 ID、待检和参考视图 | `e4dc9d1aece5e907f839d9052e0f6f9aacc6a3aa7d4391f971df7736b3cfd373` |
| 系数向量 | `4194d4846d8d661c56331fb8420be21820c5cecc81d28ea6006af9a67a1fa69e` |
| soften | `129df471738b1c6115cfa156e2007a7d1eb4bb6913bcac63d15c49a6948dc597` |
| sharpen | `18ccfb36725339d3ebfc3a6188bf40858ffce1ec25b12122cfc1891b0e303c46` |
| `lt/tilt_weights.py` | `ac7f18c1ed3b1fea20a8123595792012bb0f086c94f987674f123e5cc6924529` |
| `tests/test_tilt_weights.py` | `3de19b09162524ec925a7347102260bbad4fdd0f9a867cda38ea4c3993a32518` |
| `tilt_weights.csv` | `5d17f0f06e6224199dc1ddd695fc03c06b0c448c2cbd163de72f559a65855e56` |
| `summary.json` | `1940d058151ea72f7de4ca925f6034ccdef06039a72372642d894193f16e8f25` |

原始汇总与明细在 `$LT_ROOT/scores/dscale10-weights-20261228T094401Z-gpu41-3093febf-3c34-4361-8eb0-594902b2927e/`。在 E001 目录运行下列命令可重新生成到新目录。汇总包含时间与路径，复验时对比内容和 CSV 摘要。

```bash
source ./env.sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 20-23 timeout 1300 "$LT_PY" -B -m unittest discover -s tests -p 'test_tilt_weights.py' -v
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 20-23 timeout 1300 "$LT_PY" -B -m lt.tilt_weights --out "$LT_ROOT/scores/dscale10-weights-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
```
