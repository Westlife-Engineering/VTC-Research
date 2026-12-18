# E006 · 定长 DPP 与条件 DPP

2026-12-17 · Tier 3 CPU 算子验收。固定 E006 的 Qwen2.5-VL-7B-Instruct 修订 `cc594898137f460bfe9f0759e9844b3ce807cfb5`，直接缩放到 672²。选择对象是 merger 输出的 24×24 原始栅格行，预算 192。三个臂共用视觉行、Gram 核、贪心选择器和语言入口，变化量是每个候选格的相关度。工业报警、质量与端到端时延待独立实机验收。[E006 PLAN §3](../../PLAN.md)

## 论文与代码

**primary-paper**　Zhang 等，*Beyond Attention or Similarity: Maximizing Conditional Diversity for Token Pruning in MLLMs*，NeurIPS 2025 proceedings 版。PDF 第 4–5 页 §3.2–3.4、式 (3)–(8) 定义余弦 Gram $G$、定长最大子式和条件核 $L=\operatorname{diag}(r)G\operatorname{diag}(r)$。当 $r_i>0$ 时，集合对数行列式增加 $\sum_{i\in S}2\log r_i$，其余项由选中集合的 Gram 行列式决定。PDF 第 16–17 页附录 A、式 (9)–(17) 及算法 1 以最大 Schur 残差贪心选点。PDF 第 8–9 页 §4.5、表 4 的 Qwen 工作点为 1008²、1,296 个候选行，附录 B.4 第 20 页记录 VLMEvalKit。工业 576→192 工作点源于 E006。[论文 PDF §3](https://proceedings.neurips.cc/paper_files/paper/2025/file/2433fec2144ccf5fea1c9c5ebdbc3924-Paper-Conference.pdf#page=5) · [附录 A](https://proceedings.neurips.cc/paper_files/paper/2025/file/2433fec2144ccf5fea1c9c5ebdbc3924-Paper-Conference.pdf#page=16) · [§4.5 与表 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/2433fec2144ccf5fea1c9c5ebdbc3924-Paper-Conference.pdf#page=8)

作者仓库 `9541616c40fcd5625de1cdb8ea6c33c129eb7864` 的 `LlavaMetaForCausalLM.encode_images` 从 projector 输出生成 Gram，以 CLIP 图文余弦取负并聚合生成相关度，归一化分子加 $10^{-6}$，再作 Fast MAP。作者将负号限定在 LLaVA 的 CLIP 路径。对 Qwen，论文 §3.3 使用 projector 输出和语言模型输入词向量的平均，并在归一化前取正向余弦。作者对 Qwen 的公开说明还给出保留视觉行原 position ID 的约定。本文使用 Qwen 的嵌入分支和 E006 既有入口。[作者 LLaVA 源码](https://github.com/Theia-4869/CDPruner/blob/9541616c40fcd5625de1cdb8ea6c33c129eb7864/llava/model/llava_arch.py#L126-L167) · [CLIP 图文投影](https://github.com/Theia-4869/CDPruner/blob/9541616c40fcd5625de1cdb8ea6c33c129eb7864/llava/model/multimodal_encoder/clip_encoder.py#L53-L90) · [符号说明](https://github.com/Theia-4869/CDPruner/issues/9#issuecomment-3067742257) · [Qwen 位置说明](https://github.com/Theia-4869/CDPruner/issues/10#issuecomment-3067757043)

E002 的实际 OCRBench 执行链为 `shared/worker.py:calculate → Engine.prefill/entry → Engine.query → routing.diversity → routing.dpporder`。在 run `20261213T184939Z-gpu41-a898923803c04ddb8e0e0c7ec00fcfc4` 的 `snapshot/shared/` 核对了 `engine.py` 第 171–194 行和 `routing.py` 第 37–83 行。前者 SHA-256 `fcd3566ecf3f3d4442f5c9409f04cf50ec4f02c713b6a9f5adb69d4c0db7a724`，后者 `987f103cd933961e878493aea10f2e5d693b70debac70dc36135a77a83d8828a`。E002 使用正向余弦、逐图 min–max、平分取较小索引，以及 $10^{-10}$ 的平坦范围和小残差阈值。E002 的 OCRBench 对账保留了与论文的分差，`DP_question` 沿用该 Qwen 移植的相关度口径。[E002 对账及 Run 记录](../../../E002-qwen-ocrbench/REPORT.md) · [共享入口](../../../../shared/engine.py#L251) · [共享 DPP](../../../../shared/routing.py#L47)

## 相关度与贪心序

| 臂 | 权重 $r$ |
| --- | --- |
| `DP_plain` | 所有候选格取 1。 |
| `DP_ap` | E006 的 `AP192` 原图分逐图 min–max。其原分为 $A_i^{16}(0.5+0.5R_i)$，$R_i$ 为查询格内四个 patch 到正常库首图的最大同层 patch 余弦。 |
| `DP_question` | 冻结 Qwen 的真实问题词向量先取 FP32 均值，后做 L2 归一化。与同图单位 merger 行取正向余弦，逐图 min–max。 |

AP192 的正常参考、位置与第 16 块取法沿用原 E006。条件臂共同使用 $r=(s-\min s)/(\max s-\min s)$。若范围不超过 $10^{-10}$，将所有权重设为 1。最低非平坦分可映射到 0。DP_plain 对 DP_ap 隔离加入 AP 相关度的影响，DP_ap 对原 AP192 同时改变了选择目标和它对 AP 分的使用方式，DP_question 使用一个固定的工业问题作为条件。[AP192 原分实现](../../routes.py#L426-L434) · [原题及答复格式](../../../E005-divprune-anomaly-routing/protocol.py#L16)

**workspace-inference**　FP32 原 Gram 转 FP64 后对称化，按对角范数恢复单位对角。已选格权重均大于 0 时，条件核对未选格的 Schur 对角恰为 $r_i^2$ 乘原 Gram 的 Schur 对角。因此在原 Gram 上增量更新 Cholesky，候选比较仍使用 $r_i^2 d_i^2$。这种计算避免对很小的相关度开平方后作除法。等值选择较小原格号。DP_plain 的首点由单位对角平局固定为 0。计算耗时阶为 $O(576\cdot192^2)$，共享输入核空间为 $O(576^2)$，每臂 Cholesky 系数空间为 $O(576\cdot192)$。[本地实现](dpp_routes.py)

输入是单位行的 Gram。形状、有限性、对角、对称和余弦范围先校验。负的数值残差记入 trace 后截为 0，低于 $-5\times10^{-4}$ 的残差视为输入或数值异常并报错。有效枢轴要求原 Gram 残差大于 $8\epsilon_{\mathrm{FP32}}$，同时该格相关度为正。有效枢轴耗尽时，剩余格按相关度降序补至 192，同分按原序。trace 中的 `fallback_steps` 区分补齐段，`fallback_reason` 为 `zero_relevance` 或 `unresolved_geometry`。此时低秩或零权重使剩余行列式增量为零，或小到低于输入精度。回退补点的顺序服从显式相关度规则。原 E002 在加权核中作 FP32 更新并将小枢轴置为零更新。本实现的 FP64 原 Gram 更新、对角修正和回退约定构成数值口径差异。[本地实现](dpp_routes.py) · [E002 贪心实现](../../../../shared/routing.py#L47-L80)

## 接入 E006

在已冻结的 E006 engine 得到同一图像的 `inp.visual_tokens` 后，直接传入 `Bank.features` 的 Gram 和原 `RoutesResult` 的 AP192 分数。问句函数通过 `Engine.query` 使用同一个 Qwen 输入词嵌入表，默认使用原提示的问句部分。模型判分时所用原提示和答复格式仍取 E006 清单。该函数只用词嵌入查表和逐格余弦，接受调用端已有的张量设备。选择器接受 CPU NumPy 数组。

```python
from extension.challengers.dpp_routes import question_relevance, select

gram = feature_args["sim"].detach().cpu().numpy()
ap = native_routes.anomalies[native_routes.anomaly_keys["AP192"]]
question = question_relevance(session.engine, inp.visual_tokens)
orders, trace = select(gram, ap, question=question)
selected_for_entry = orders["DP_ap"].copy()
selected_for_entry.sort()
```

传入 `question=None` 时输出前两个臂。保留 `orders` 用于轨迹审计，向语言入口提交排序后的 192 个唯一原格，带回各自原 M-RoPE 坐标。每臂 trace 只含 JSON 标量，包括原信号最小/最大值、平坦回退、最小有效枢轴、负残差统计和实际贪心步数。Qwen 问句向量取用的冻结 E006 `$SNAP/shared/engine.py` SHA-256 为 `e23032709d8bfe96d19b90c5337d96b9a5578123aabd62bbd9de16df1388856b`。[E006 原始位置入模核查](../../worker6.py#L29) · [E006 FP32 Gram](../../features6.py#L268-L283)

## CPU 验收

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
"$PY" -B -m unittest -v extension.challengers.test_dpp_routes
```

**local-measurement**　六项测试通过。小矩阵逐候选用 `slogdet` 枚举主子块，完整 576→192 另用逐步重建加权 Cholesky 的慢参考，选序均逐项一致。良态合成图的加权 192 个格也与 E002 归档的原 FP32 代码逐项一致。覆盖平坦信号、秩饱和、零或极小权重、Gram 舍入噪声、非法输入、重复运行，以及 E002 问句入口。另用冻结 Qwen tokenizer 和首个权重分片的实际输入嵌入行作 CPU 切片验证。实际问句为 10 个 token，配合 576 个合成 BF16 merger 行与独立 FP64 余弦核对，最大绝对差 $4.51\times10^{-8}$。[测试](test_dpp_routes.py)

**local-measurement**　gpu41 的 AMD EPYC 7742，NumPy 1.24.4、SciPy 1.14.1、OpenBLAS 单线程。固定良态合成 Gram 预热 10 次后，100 次完整 `select` 的中位数 / P95 为两臂 19.302 / 19.499 ms，三臂 28.348 / 28.680 ms。逐步重建加权核的独立参考为单次 138.7 ms。计时从已在 CPU 的 Gram 和原分开始，包含校验、数值修正与每臂贪心。Qwen、特征生成和设备传输属于另一个计时边界。原始证据位于 `$R/extension/dpp/check_and_time.log`，可用同目录 `check_and_time.py` 及 `run_checks.sh` 复核。
