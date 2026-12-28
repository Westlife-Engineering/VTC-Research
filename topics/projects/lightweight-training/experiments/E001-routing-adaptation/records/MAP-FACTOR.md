# X5 · 固定原选点后拆分八维 map 输入

[配置](../configs/x5.json) · [通道交叉](../lt/map_factor.py) · [评分](../lt/map_factor_audit.py) · [输入测试](../tests/test_map_factor.py) · [评分测试](../tests/test_map_factor_audit.py) · [X4](REFERENCE-FACTOR.md)

## 对齐目标

**local-measurement**　X4 固定语言参考及选点为原图，只把 map 对比参考切至上下翻转版的那条边为 `000→001`。已从这两份原始预测独立重算 192 件可见样本。实际定位从 53 降至 46，去空四选一从 117 降至 115，最高具体分减空分的均值变化为 −0.11979。X4 的同件转移为实际定位 0 件纠正、7 件损失，去空后 1 件纠正、3 件损失。依据 `$LT_ROOT/scores/reference-factor-audit-20261228T013658Z-gpu41-b313cd6f-fc83-4188-94b2-b78d0e13820e/edges.csv`，SHA-256 `4463b351022ff5d8b507d74d29318f7c1257457e60e6fe6333df2eac8eeb9c52`。

**workspace-inference**　X5 要分摊的是这条边上 7 件的净损失。X4 全部输入同时改变时有 12 件净损失，且 X4 的 map Shapley 项综合了其他语言输入和选点，两个口径需区分。若某组主要改变具体分与空分差、实际作答与报警，而去空定位和去空真值领先分差稳定，更支持该组影响是否作具体判断。若去空结果也变，需保留象限排序受影响的解释。不能把交叉产生的人工输入视为天然图像分布。

## 通道定义与接线

冻结 E1-map；原始待检图与同机位第一张正常参考，448²、层 16。原始参考按 4×4 网格均值形成 16 个视觉token。待检始终按原图 wide 保留 64 个视觉token，送入语言模型的总数为 80。问题、答案、M-RoPE、顺序和选点完全固定。上下翻转仅取同一参考在 X2 已保存的另一份视觉塔输出。每件三份缓存命中、零写入，计算两次完整偏离场，每臂 384 件，四题同批。额外读取与审计开销未测端到端时延。

令 d 为各版本的 256 格偏离场，I 为原版选择的位置。每个版本独立调用 [add_evidence](../lt/evidence.py)，计算 v=d[I]，m 为 d 的下中位数，s 为 1.4826 乘绝对离差的下中位数（乘前下限 0.0001），r 为 (v−m)/s 截至 [−4,12]。三位从左到右均用 0 选原场、1 选翻转参考场，列号从零起。

| 因素 | 列 | 已计算的输入 |
|---|---|---|
| raw | 0 | v |
| relative | 1–4 | r/4、max(r,0)/4、max(r−2,0)/4、max(r−4,0)/4 |
| global | 5–7 | 全场前两峰均值、m、s，在 64 个位置重复 |

先对每个版本独立计算，再拼接三个已完成的通道组。relative 始终使用自身版本的 v、m、s。若混合后重新标准化，raw 和 global 的变化会同时改变 relative。这里只分解送入投影的通道组，不能直接把 global 项解释为中位数或尺度的全部作用。

`MapFactorHost` 复用 X4-001 的只读缓存路径，保留原语言输入与选点。`worker` 先调用 `validate(c)`，保存 `host.trace(row)`。在 `learn.inputs` 创建槽后由 `add_map(routes, slots[-1], c["map_factor"])` 接管本次 map 写入，禁止二次调用。两个版本都使用全新的槽元数据，避免沿用另一场的 `selected_wide`。该字段最后指向 raw 组。审计载荷 `meta.map_factor` 保存计划、两份 256 格偏离场和实际 64×8 的 FP32 矩阵。

## 审计与推断

- `000` 完整重放 X4-000，`111` 完整重放 X4-001。每端剥离新增审计载荷后要求槽位、投影摘要、位置完全相同，核对各 1,536 题的首符号编号和所有候选分数。有差异时不发布归因表。
- 独立验证八臂输入的参考、来源、原向量、选点、位置及缓存身份。重算两套完整 h16 偏离场，绝对误差上限 5×10⁻⁶。按记录的原场稳定排序须精确复现选点。对两个实际记录的 FP32 场独立排序求中位数、MAD 和峰值，核验矩阵的 raw 与 global 精确值，relative 容许至多 2×10⁻⁶ 的算术差异；整矩阵须匹配 `extra_sha256`，同组同来源在其他位变化时须逐字节不变。`checks.csv` 按工件报告两场重算差异、通道复原误差及各统计量变化。
- 复用 X4 的逐工件指标、三位差分和 Shapley 运算，仅把位名按顺序映射到 raw、relative、global。`arms.csv` 为各臂均值，`edges.csv` 含十二条单边及总变化、纠正和损失。`effects.csv` 中 main 对另两位的四种状态取平均，interaction 为二阶或三阶差分，shapley 对六种开启顺序取平均，仅三项 Shapley 要求相加等于 111 减 000。分 dev1、dev2 与合并组，分别报告可见、正常、不可见样本。使用相同工件配对，按产品整块重抽 2,000 次，取 95% 百分位区间。交互和辅助指标为探索性。
- 关注实际首符号定位 `loc`、去空象限命中 `forced_loc`、最高具体分减空分 `loc_gap`、真值减最强对手 `loc_margin` 和去空版 `forced_margin`，并看可见性、三问全对与分组误报。空或非法首符号不得当作具体属性预测。

## 复核命令与证据

在实验目录使用下列命令。正式评分需八个已登记的 X5 目录组成数组 X5_RUNS，D 取新的 `$LT_ROOT/scores/map-factor-audit-…`，该评分命令本次 **unverified**。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
LT_X5_REPLAY=1 timeout 1450 taskset -c 20-23 "$LT_PY" -B -m unittest discover -s tests -p 'test_map_factor*.py' -v
timeout 1450 taskset -c 20-23 "$LT_PY" -B -m lt.map_factor_audit \
  --runs "${X5_RUNS[@]}" --out "$D" --bootstrap 2000 --seed 20261228
```

**local-measurement**　2026-12-28，gpu41，CPU 20–23，禁用 CUDA。8 项测试通过。输入两端各 384 件与 X4 CPU 同缓存重放时，剥离新增审计载荷后 `slot_info` 完全相同。对照已有 X4 GPU 记录，两个端点各 384 件的参考池化、保留位置和原始 BF16 向量摘要都一致，raw 偏离最大绝对差分别为 5.9605×10⁻⁷、7.1526×10⁻⁷。此处没有运行 X5 的正式模型推理。四个预处理及布局证据的哈希固定在 [EndpointReplay](../tests/test_map_factor.py)，两份原始预测的哈希固定在 [ParentCheck](../tests/test_map_factor_audit.py)。

| X5 | X4 输入来源，位于 `$LT_ROOT/runs/` | CPU 按清单顺序累计槽位摘要 SHA-256 |
|---|---|---|
| 000 | `20261228T013116Z-gpu41-57359880adf849a199246f3a89a8f0f2` | `3d674dcfbc69ef446cd6ffe0486a0dd407fd7eb4e71382c6290e8c2ce1fd1b6c` |
| 111 | `20261228T013116Z-gpu41-bb284886266f478ea3def95f0ef11061` | `ef563d6d95fc6ead872d03e2e43bbfb592fbba0ba3dca6b1491189cc35e2a33e` |

| 文件 | SHA-256 |
|---|---|
| configs/x5.json | `fbc7957b98e7cca6247b86e058ecf398182e3359d7903288a60355cb23bc4177` |
| lt/map_factor.py | `ac8ff5e592e20b815ea3b491418e05385740049a31ee6c6ebcf1d7d1c29e8fb0` |
| lt/map_factor_audit.py | `270bca9103693519862889e0811fa109a227949a69e74ddd2fa4827a335f7e96` |
| tests/test_map_factor.py | `aa76965f9bd978f9567b1193930e3cc44a16d55df05a9cc44183d777854dddff` |
| tests/test_map_factor_audit.py | `e83adf26160da495ac71bdb951da01f80c8aa2278340e441a1bcef88850f274e` |

## X5 读数

2026-12-28 · gpu41 · local-measurement。[开发评分](../results/map_factor.csv) S1-X5、S2-X5，[并列](../results/map_factor_ties.csv)、[按产品配对重抽](../results/map_factor_effects.csv)。8 项父评估按 000 至 111 输入，按前文审计命令运行，绑核 16–18。输出 `$LT_ROOT/scores/map-factor-audit-20261228T015536Z-gpu41-61a0401a-8ff1-40c3-8be9-ad73ff93e80c`，summary.json SHA-256 `703e544f3dc89953ea1a10ef578b94d6ccb340cbc7c440ce9707fa8c4149895f`。两端共 3,072 问首选与候选 logits 完全重现，CPU 重算选点至少重合 64/64，偏离最大绝对差 1.073e−6，通道重构误差为零。

| 介入来源 | 实际定位变化，百分点 | 最高具体项减无缺陷 | 真方向减最强具体对手 |
|---|---:|---:|---:|
| 全换，111 减 000 | −3.65 | −.120 | −.047 |
| raw 平均分摊 | +.43 | +.003 | −.003 |
| relative 平均分摊 | −3.99 [−6.34,−1.91] | −.131 [−.173,−.091] | −.047 [−.077,−.019] |
| global 平均分摊 | −.09 | +.008 | +.003 |

只换 relative 为 010，实际定位 53→46，去空方向 117→116，真方向减最强具体对手均值 .323→.271。三组全换时去空为 115。表内按三组加入顺序取均值，可见件合计 192。relative 由原始强度与全场中心尺度共同生成，不能由 raw 和 global 独立通道的影响小推断绝对强度或整图尺度无用。下一步 X6 分离排序、排序后的数值和换算尺度。
