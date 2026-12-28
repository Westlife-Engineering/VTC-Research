# K7 · 图内额外内容与开放时序

2026-12-28 · gpu41 · Tier 3 CPU。[K4](KEY-DEPTH-AUDIT.md) · [K7 配置](../configs/k7.json) · [内容干预](../lt/extra_content.py) · [独立核验](../lt/extra_content_audit.py) · [测试](../tests/test_extra_content_audit.py)

## 先看阴性对照

**workspace-inference**　同一 448² 输入，首张正常支持固定池化至 16 个视觉token，待检仍占 64 个视觉token 的完整序列。只改变待检中非核心的 48 个向量，位置和原顺序不变。核心 16 沿用同一 K4 布局，后缀各层都只读这些待检键并加 log(4) 偏置。图内开放时不加偏置，仍有自回归约束。

- original 为 K4 原向量。normal 用正常支持未池化的同坐标向量。permute 在待检图内，按额外 48 个视觉token 的原有格序，用 PCG64(20261228) 排列的后继构成一个无不动点的周期。干预在逐点 Adapter 之前。normal 还会改变内容分布及其与正常支持的相关性。
- core4 使图内和后缀均只能读取待检核心键。未改动核心向量和全部位置，故期待与 K4 的 core4 完全相同。replay.csv 须在这八个端点的 12,288 道题上均无首符号、候选分数变化，3,072 次四题同批的全词表分数摘要也须相同，任一不同即中止。其他三种开放条件的变化仅记录。
- 固定宽度和掩码能排除输入长度、核心集合或后缀直接读额外内容的解释。开放较早时已有信息可经后续核心层传递。较晚开放时，额外位置也保留了早期自身残差和已读到的核心信息。不能将早晚对照解释为信息只在某层产生。

## 对照读法

先看 primary.csv。按 A2 训练权重 wide、full 及实际路由 wide、div 分列，dev1、dev2 合并。每项 delta 是 after 减 before。

- minus 留空时，open_core 为 28 层全开减全程核心，early_late 为只开前 14 层减只开后 14 层。effects.csv 还包括 early_core、late_core 及 half_interaction（全开减早开减晚开加全程核心）。
- minus 有值时，报告 content 条件的上述差减 minus 条件的同一差。主看 original 减 normal 与 original 减 permute，再看 permute 减 normal。即使原布局全开优于全程核心，替换成正常图仍保留相同优势时，也不足以认定非核心得益来自待检图特异内容。
- 可见件读实际首符号定位 loc_hit、删去无缺陷后唯一第一 loc_strict、三个单问真实全对 singles。另列真象限减其余最佳具体项的分差、并列均分、类型和报警。vis_alarm 在正常件和不可见件上为误报，增加表示风险上升。可见性 AUROC 以 Yes−No 排序，并列计半。二元直接比较的 up/down 为由错转对、由对转错，报警则指启动与取消，交互仅计逐件变化方向。
- 384 件中可见 192、正常和不可见各 96。按产品整体配对重抽 2,000 次，区间为 95% 百分位，同产品在两组中同步抽取。effects.csv 同时保留两组各自结果。仅单个训练种子、原序 B4 与既有开发工件，多重筛查未校正。

## 置换的可达性限制

**local-measurement**　使用 K4 的已锁顺序，额外 48 个视觉token 中能处在至少一个核心之前的平均数为 wide 42.93，DIV 45.74。按固定周期置换，至少有一个原在最后核心之后的向量移到某个核心之前，wide 为 332/384 件，DIV 为 266/384 件。即使不变更格位置、掩码或者待检向量集合，具体内容的可达性也会改变。

cache.csv 的 reachable 为在最后一个核心之前的额外位置数，causal_pairs 为每层开放时额外位置可被后续核心读取的有序对数，formerly_hidden 在 permute 下计此前对所有核心不可达、现在至少能被一个核心读取的向量数。access.csv 是看到上述几何分布后追加的可见件分层，moved 表示该数大于零，delta 一律为 original 减 permute 的效应差。即使 moved 为假，内容可以到达的核心个数和距离仍可能变化。置换涉及原内容、位置与因果顺序，不能归因于 M-RoPE 单一因素。

## 证据和命令

K4 证据目录为 `$LT_ROOT/scores/key-depth-audit-20261228T050416Z-gpu41-77ba4d2a-fa3e-4f17-a02a-48a0fb5eb98c`，summary.json SHA-256 `4e6c674a19ef992877fa48e137c72c931beeda908e42ed6c21d7c79a1d21213a`。校验原审计脚本及表格摘要，复查四份登记、预测、布局和深度轨迹。沿用其 K1、K2 父级核验结论。K7 单独验八份登记、冻结快照、显式 K4 父项、A2 权重与配置。逐题复验首符号、选项与 M-RoPE，复用 [独立掩码重建](../lt/depth_trace.py) 验 K7 共 344,064 次层调用。只读 dev1、dev2 的冻结缓存，从 256 个原向量独立重建替换后的全部 64 个待检视觉token，核对核心、每个来源格、原始及改后摘要。不能据输入摘要直接推断注意力质量或计算开销。

**local-measurement**　四项预检含旧 K4 与合成样例，未读取 K7 预测。在内存中把 K4 响应复用作两套相同的模拟干预，检查交互归零，并重放 K4 的 1,320 个差值及产品区间。预检脚本 SHA-256 `7ef04623982552b66d44b7ea34e14e853b40500a0f1a59d73787d2e76a6ae479`，K7 算子 `3370c61947f27d3699b84c8c10d85ff1bcf7475a0b8d849c66675a2d9689225f`，配置 `1828012ecf8350f95d0409e07043962394f6e28e1f01e4070a4d504355c75785`。正式命令待验证（unverified），RUNS 是八份 K7 评估通过登记后的绝对目录数组，顺序任意。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
K7_HISTORY=1 timeout 1450 taskset -c 24-27 "$LT_PY" -B -m unittest discover -s tests -p test_extra_content_audit.py -v
OUT="$LT_ROOT/scores/extra-content-audit-$(cat /proc/sys/kernel/random/uuid)"
timeout 1450 taskset -c 24-27 "$LT_PY" -B -m lt.extra_content_audit \
  --runs "${RUNS[@]}" --out "$OUT" --bootstrap 2000 --seed 20261228
```
