# 单张正常参考下，哪些差异要随视觉token 送进模型？

2026-12-28 · [E001 探索树](../experiments/E001-routing-adaptation/TREE.md) · [已有对照](training-and-routing.md)

**问题。** 知道某处偏离正常，和看出那里是缺件还是污渍，是两个不同的任务。只把疑点坐标留给语言模型，模型可能不知道为什么这个位置被保留。把整块特征替换成差值，反过来可能丢掉工件本身。先看 [B1 原模型](../experiments/E001-routing-adaptation/results/runs/20261227T212617Z-gpu41-913fdcc677d34c739c521b410c58d820.json) 的反例。纯差值在 48 张正常图中发出 43 次报警，3 次回答无效。不能用它在可见件上更频繁地报警来证明辨认能力提高。

## 邻近方法核读

以下为 primary-paper，均为 partial，仅核读所列章节，代码与权重此次 unchecked。访问日期 2026-12-28（北京时间）。用途为决定机制对照，各自数据、监督、任务和开销不同。

| 一手来源、版本、位置 | 如何使用正常参考或区域证据 | 与本轮问题的关系 |
|---|---|---|
| [FastRecon: Few-shot Industrial Anomaly Detection via Fast Feature Reconstruction](https://openaccess.thecvf.com/content/ICCV2023/papers/Fang_FastRecon_Few-shot_Industrial_Anomaly_Detection_via_Fast_Feature_Reconstruction_ICCV_2023_paper.pdf#page=5)，ICCV 2023 论文集，PDF p.5，印刷 p.17485，§§3.3–3.4 式 6、12–14 | 从支持特征重构接近正常分布的查询特征，用逐位置重构误差定位并以最大误差给图像打分 | 要与普通近邻偏离比较。重构误差可作辅助信号，尚不能据此推断模型能读出缺陷属性 |
| [FastRef: Fast Prototype Refinement for Few-shot Industrial Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_FastRef_Fast_Prototype_Refinement_for_Few-shot_Industrial_Anomaly_Detection_CVPR_2026_paper.pdf#page=4)，CVPR 2026 论文集，PDF pp.3–4，印刷 pp.43042–43043，§§3.2–3.3 图 2、式 5–6 | 用查询特征校正正常原型，以传输约束限制异常被吸收，再以特征距离构造异常图 | 容易忽视的对照是支持自身的模糊度。只考虑当前请求的支持和查询，不把测试批次当正常库 |
| [AnomalyGPT: Detecting Industrial Anomalies Using Large Vision-Language Models](https://arxiv.org/html/2308.15366v3#S3.SS2)，AAAI 2024，核对 arXiv v3 HTML §§3.1–3.2、3.4 | 少样本路径由正常样本特征估计异常图，经学习模块转为提示嵌入。训练包含定位监督 | 显式传递异常图已有先例。需和只给标量图、额外提示的简化方案区分 |
| [AD-Copilot: A Vision-Language Assistant for Industrial Anomaly Detection via Visual In-context Comparison](https://arxiv.org/html/2603.13779v2#S4.SS2)，2026 预印本 v2 HTML §§III、IV-B | 视觉合并前跨图交互，将比较结果聚成 100 个比较 token，保留原图表示。训练包含 Real-IAD | 不在本轮用作教师。可检验在已保留位置原位写入少量信息的作用，严守同一输入预算 |
| [AnoPrune: Training-Free Normality-Guided Token Pruning for Industrial Anomaly QA](https://arxiv.org/html/2612.05432v1#S3.SS2)，2026 预印本 v1 HTML §§3.1–3.4 | 正常库中层特征估偏离，参考相似度作有限调权。按空间相关性调整预算，另用文字说明证据集中的位置 | 单张参考的 Global 不等价于原版。要用同一偏离图区分硬选点、直接给位置提示及改变原有视觉token 表示 |
| [AnomalyPruning: Crop-Adaptive and Attention-Distilled Token Pruning for Industrial Anomaly Detection with Large Multimodal Models](https://arxiv.org/html/2612.40326v1#S4.SS1)，2026 预印本 v1 HTML §4、§4.1 | 在语言模型前按多裁块冗余分配预算，浅层分支学习深层注意力 | 注意力监督、额外裁块和训练数据需单列。首轮只询问一次，并在语言入口前压缩 |

查找范围为项目既有文献、[跨课题索引](../../../../knowledge/research-reuse.md)、CVF 会议论文集和 arXiv。使用 few-shot industrial anomaly feature reconstruction、reference patch matching、normality-guided token pruning、visual comparison tokens 等检索词。GPU41 未挂载兄弟知识库。未穷尽全部工作，不作首创判断。

## 如何让实验区分解释

以下为 workspace-inference。固定 merger 后进入语言模型的待检视觉token、原始位置、支持和提示，保持真实开发题上的贪心回答口径。仅从训练工件形成标定量。

1. **偏离有多大。** 对同样的选点，将中层标量偏离输入残差分支。分别试图内共同分数、正确位置和同图打乱。若共同分数同样有效，优先解释为报警信息；若仅正确位置改善屏蔽无缺陷后的象限排序，再查空间归因。
2. **偏离是什么。** 对每个被选中的子块，在单张支持的局部邻域匹配，保留特征差异的方向。以零初始化的小投影写回相同位置，保留原图表示。用参数匹配的 merger 差值、同图置换与无差值版本排除额外学习量和图像级提示。
3. **支持本身不可靠。** 当支持图有强反光或同一部件重复时，最近邻错配也会产生峰值。用邻域重复度或反向匹配预测这种歧义，直接与不校正的峰值竞争。看同位正常反例、同件可见性改变和两张支持交换。若只在一套支持上有效，保留支持依赖边界。

各分支先测有无可用信号，再决定是否送入模型。掩码、标签以及其他视角不随推理请求进入模型。

## 原位改写、显式提示与选项顺序

2026-12-28 追加检索，使用 region prompt token marks、visual marking feature space、LVLM MCQA option bias 等词。以下为 primary-paper，均为 partial，核读所列 arXiv HTML 章节，未核代码。预印本与会议接收信息分开列。访问时间为北京时间 2026-12-28。

- [Omni-RGPT: Unifying Image and Video Region-level Understanding via Token Marks，CVPR 2025，arXiv v2 §3.1](https://arxiv.org/html/2501.08326v2#S3.SS1) 将区域提示与随机抽取的可学习标记配对，把区域标记池化并投影后逐位置加到视觉特征，也给文字侧相应标记。向已有视觉token 加向量已有直接先例。E001 待检位置和强度由单参考匹配得到，无用户区域输入，也无目标标记写进问题。
- [Visual Marking as a Native Reasoning Capability for Multimodal LLMs，2026 预印本 v1 §§3.2–3.3 式 5–7](https://arxiv.org/html/2611.20278v1#S3.SS2) 将预测的标注条件转换成视觉特征，以渲染标记的编码为训练目标，作答时在序列后追加标记图并保留原视觉输入。另一种做法是让压缩后已有的视觉token 带连续标量，不再追加。两者的监督、任务与入口预算不同。
- [Benchmarking and Mitigating MCQA Selection Bias of Large Vision-Language Models，EMNLP 2025 主会，arXiv v1 §5](https://arxiv.org/html/2509.16805v1#S5) 将一般偏置和上下文偏置估计结合，按置信度校正选项分数。E001 先用成对换序测影响，禁止用目标域外部评测样本估偏置。双序平均另计两次请求。若需训练一致性，在同一训练视角的不同排列间对齐语义分布，和同样看两序但只用交叉熵的对照一起试。

[错位诊断](../experiments/E001-routing-adaptation/records/MAP-AUDIT.md)发现，移动偏离信号主要影响是否选无缺陷。由此保留两种相反解释（workspace-inference）。细粒度对齐可能让模型更相信视觉证据，单一方向就能表达；若需要输出位置，则还要读出偏离和原图坐标的联合关系。先检验投影压缩，再把坐标支路和强度支路独立镜像，观察模型在原始象限、提示象限和无缺陷之间的选择。
