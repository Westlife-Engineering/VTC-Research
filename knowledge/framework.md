# Visual Token Compression：从方法分类到设计空间

> **使用说明**：本文件是面向研究的多轴分析框架，用于辅助文献梳理、方法对比与缺口/想法生成，不代表文献已一致采用的标准分类体系，也不强制束缚全新课题探索。文中提及的具体论文示例属于工作笔记（`secondary-relay`），立论或设计基线前须按 `AGENTS.md` §5 回查一手论文或官方代码。

不要把所有概念放到同一棵分类树里。例如：

- **Pruning / Merging / Frequency-domain**：描述如何压缩信息。
- **Parameter-free / Learnable**：描述是否引入可训练参数。
- **Training-free / Retraining-required**：描述是否需要额外训练。
- **Pre-projector / Post-projector**：描述在哪里压缩。
- **Query-independent / Query-conditioned**：描述压缩时是否需要知道用户的问题。

这些是不同维度，一个方法可以同时属于多个类别。以 Braco 为例，它既是 frequency-domain compression，又包含 learned spatial pooling；它在 projector 之前压缩，需要训练，但压缩时不依赖用户当前的文本问题。

> **核心分析问题**：它在什么位置、根据什么信号、用什么操作、生成什么表示、以什么训练与计算成本，保留了哪些信息？

---

## 一、第一层：Compressor 在哪里工作、改变了什么？

这一层属于 **Architecture / Representation Design**，决定 Compressor 在整个 VLM 中的角色。

### 1. Compression Location：压缩发生在哪里？

- **Image / Video Input**：裁剪、降分辨率、帧采样
- **Vision Encoder**：Encoder 内部动态 pruning / merging
- **Pre-projector Compression**：Braco、Fourier Compressor、VisionZip
- **Multimodal Projector**：把压缩和投影融合在同一个模块
- **Post-projector Compression**：CDPruner；Braco 表中的 TokenPacker 对照
- **LLM Layers / KV Cache**：层内视觉 token pruning、progressive compression、KV 压缩

这个维度不仅决定在哪里操作，还决定能节省哪些计算：

| 位置 | 能节省的主要计算 | 无法直接节省的计算 |
| --- | --- | --- |
| 输入预处理 | 可能减少 Vision Encoder + LLM 成本 | 不一定等价于 feature-level 压缩 |
| Encoder 内部 | 后续视觉编码层 + LLM | 已执行的早期视觉层 |
| Pre-projector | Projector + LLM | 已执行的 Vision Encoder |
| Post-projector | LLM | Vision Encoder 和完整 Projector |
| LLM 内部 | 后续 LLM 层 | 已执行的前面几层 |
| KV Cache 压缩 | KV 显存与后续 attention 读取成本 | 已经完成的历史计算 |

以 Braco 和 CDPruner 为例，它们的输出预算即使相同，节省范围仍可能不同。需要注意：Post-projector 和 LLM-internal 是两种不同位置，前者仍然可以在任何 LLM 层运行之前完成压缩。

### 2. Compression Operator：究竟如何压缩？

| 压缩操作 | 核心动作 | 典型方法 |
| --- | --- | --- |
| Pruning / Selection | 从 $L$ 个 token 中选 $K$ 个，直接丢弃其他位置 | CDPruner、DivPrune |
| Merging / Clustering | 把多个相似 token 合成一个 | ToMe、部分 PruMerge 设计 |
| Pooling / Aggregation | 根据权重将多个 token 汇聚成少量表示 | TokenLearner、Braco residual |
| Resampling / Latent Queries | 用少量 queries 从原序列提取信息 | Q-Former、MQT-LLaVA、QueCC |
| Transform Coding | 换基、截断系数、可选逆变换 | Fourier Compressor、Braco backbone |
| Hybrid | 结合多种操作 | VisionZip、Braco |

Learned Compression 不适合与 Pruning、Merging、Frequency Domain 并列成互斥类别——Learned 描述是否学习参数，而非进行何种操作。例如 Braco 本身就横跨了两种压缩机制：

$$
\underbrace{\mathrm{DCT+Truncation}}_{\text{Transform coding}}
+
\underbrace{\mathrm{Sparse\ Pooling}}_{\text{Learned aggregation}}
$$

### 3. Output Representation：压缩后到底是什么 token？

过去很多方法只强调：

$$
L \rightarrow K
$$

却很少追问：这 $K$ 个 token 在语义与几何上究竟代表什么？

| 输出类型 | 每个 token 的含义 |
| --- | --- |
| 原始 Patch Token | 原图某个保留下来的位置 |
| Merged Token | 多个原始位置的聚合特征 |
| Latent / Query Token | 学习得到的抽象视觉表示 |
| Frequency Coefficient | 一个全局频率基对应的系数 |
| Coarse Spatial Token | 对低频系数逆变换后得到的粗空间位置 |
| Hybrid Token | 不同表示类型拼接，例如全局主干 + 局部信息 |

这里直接对应 Braco 的 Learnability 贡献。即使保留的信息等价：

$$
Z_1 = \bar Z,\qquad Z_2 = A\bar Z
$$

两种 token 的结构含义也可能不同，从而改变下游模型的优化难度。因此，Token 数量相同，不代表压缩接口等价。

### 4. Spatial Structure：是否保留空间结构？

这是 Output Representation 的一个独立子维度。例如：

- **原始 patch 子集**：保留部分原始空间位置，但网格可能变得不规则。
- **粗空间网格**：保留规则的相对空间排列。
- **DCT 系数**：保留频率坐标，不再对应单个局部 patch。
- **Latent queries**：具有 learned slot 身份，但不一定有明确空间位置。

这个区别直接影响 counting、OCR、spatial reasoning、visual grounding 等任务。Braco 引入 basis-coordinate embedding，正是因为频率 token 不再拥有原始 patch 的空间身份。这一维度比单纯的「是否使用 DCT」更加基础：它讨论的是压缩后的视觉信息如何被 LLM 理解和定位。

---

## 二、第二层：Compressor 凭什么判断哪些信息重要？

这一层属于 **Information Selection / Decision Design**。

### 5. Importance Signal：根据什么保留信息？

| 判断信号 | 基本假设 | 典型机制 |
| --- | --- | --- |
| Attention | 高 attention 的 token 更重要 | CLS attention、LLM attention |
| Similarity / Redundancy | 相似特征可以合并或删除 | Token similarity、Clustering |
| Diversity / Coverage | 保留集合需要覆盖不同语义 | DivPrune、CDPruner 的 DPP |
| Energy / Frequency | 信息集中在特定频率或能量方向 | DCT、频域截断 |
| Learned Score | 可以从数据中学会如何挑选 | TokenLearner-style scorer |
| Query Relevance | 用户提问决定哪些信息重要 | QueCC、CDPruner |
| Task Loss / Utility | 以任务表现衡量删掉某个 token 的影响 | Task-aware learned selection |
| Uncertainty / Difficulty | 难样本可能需要更高 token 预算 | 自适应预算方法 |

同样是 pruning，两个方法可能完全不一样。例如 VisionZip 依赖视觉编码器中的 attention 来挑选 dominant tokens，并用 merging 保留部分上下文信息；而 CDPruner 联合 token similarity 与当前 instruction relevance，再通过 DPP 选择具有条件多样性的子集。所以一个 Pruning 论文最核心的创新，往往不在于执行删除操作，而在于 Importance Signal 的定义。

### 6. Conditioning：压缩决策依赖什么？

这一轴应当进一步细分，不能只使用 task-independent / task-dependent 两个标签：

| 分类 | 压缩时需要什么信息 | 同一图片换问题后是否可能变化 |
| --- | --- | --- |
| Fixed Rule | 固定索引、固定变换、固定预算 | 不变 |
| Image-conditioned | 当前图像的特征、attention 或 scorer | 通常不变 |
| Query-conditioned | 当前图像 + 当前用户问题 | 可能变化 |
| Task-conditioned | 已知任务类型、任务目标或专用任务标识 | 视任务是否变化 |
| History-conditioned | 多轮历史、已观察证据或 agent 状态 | 可能变化 |

这里有三个容易混淆的词：

- **Input-independent**：某个操作或选择规则不依赖当前输入内容。例如 Braco 的 DCT 基和低频截断位置是固定的，但 Braco 的 residual scorer 仍然依赖图像，因此整个 Braco 并不是 image-independent。
- **Query-independent / Text-agnostic**：压缩时不使用当前问题（例如 VisionZip 和 Braco），但仍可根据当前图片动态生成不同输出。
- **Task-agnostic**：方法不专门针对单一任务设计或训练，与 query-independent 并不等价（一个不读取当前 query 的方法，仍可能是在 VQA 数据上训练得到的）。

Query-independent Compressor 可以让同一图片的压缩表示在多个不同问题之间复用；而 query-conditioned 方法可能在单个问题上更有针对性，但每次问题改变时，可能需要重新计算条件压缩结果。这并非说所有 query-conditioned 方法都无法缓存（例如 QueCC 可以缓存某些静态 prompt 表示）——真正需要区分的是哪些计算依赖图片、哪些依赖问题，以及二者组合的压缩输出能否复用。

---

## 三、第三层：Compressor 怎么训练？需要学习多少东西？

这一层属于 **Training / Parameterization Design**。

### 7. Parameter-free vs Learnable

关注问题：Compressor 自身是否引入额外可训练参数？

| 类型 | 含义 | 示例 |
| --- | --- | --- |
| Parameter-free | 压缩操作本身没有额外学习参数 | DCT 截断、基于固定规则的 pruning |
| Lightweight Learnable | 只有小型 scorer、pooling 或 embedding 参数 | Braco |
| Heavy Learnable | 包含较复杂的 cross-attention、resampler 等模块 | 一些 query-based resampler |

Parameter-free 不等于完全没有计算开销。例如计算 token 相似度、做矩阵分解、动态排序，虽然没有新增参数，仍然可能很耗时。

### 8. Training-free vs Retraining-required

这个维度与前一个独立：

| 类型 | 含义 |
| --- | --- |
| Training-free | 不重新训练模型，直接应用压缩方法 |
| Calibration-only | 只需要少量无标签统计或参数校准 |
| Projector-only Tuning | 冻结主干，只微调 projector 等接口 |
| Compressor Training | 学习压缩器及相关接口参数 |
| End-to-end Fine-tuning | 压缩器与部分或全部下游模型联合微调 |

Fourier Compressor 的压缩模块是 parameter-free，但 Fourier-LLaVA 的完整方案仍进行了两阶段训练——原因在于即使 DCT 截断没有参数，压缩后的视觉表示分布也发生了变化，原来的 VLM 不一定能够直接适应。相反，VisionZip 既提供 training-free 使用方式，也提供额外微调 projector 的版本。

**记录要点**：压缩器有没有参数？是否需要训练？究竟更新了 Vision Encoder、Projector、Compressor、LLM 中的哪些部分？

### 9. Hard Selection vs Soft Aggregation

| 决策形式 | 特点 | 示例 |
| --- | --- | --- |
| Hard Selection | 直接选某些 token，丢弃其他 token | Top-K、DPP subset selection |
| Soft Aggregation | 对多个 token 加权汇聚 | Attention pooling |
| Sparse Aggregation | 连续权重但大量权重严格为零 | Sparsemax pooling |
| Structured Truncation | 按预设坐标或频率规则截断 | DCT low-frequency block |

这直接涉及可微分性、优化稳定性与实际硬件执行成本。例如 Braco 的 residual 分支用 sparsemax 产生稀疏权重，而 CDPruner 的最终 subset selection 属于离散选择。但不要将 hard 与 training-free 画等号：离散选择可以由训练好的 scorer 决定，而连续 pooling 也可以由固定公式计算。

---

## 四、第四层：预算如何分配？压缩器能节省多少实际计算？

这一层属于 **Budget Control / System Efficiency**。

### 10. Fixed Budget vs Adaptive Budget

传统方法通常预先规定 $K = 16$，不管图片简单还是复杂，都输出 16 个 token。更细的预算策略分类：

| 预算策略 | 分配方式 |
| --- | --- |
| Fixed-K | 所有样本保留同样数量 |
| Input-adaptive K | 根据图片复杂度调整 |
| Query-adaptive K | 根据用户问题调整 |
| Region-adaptive | 对不同区域分配不同 token 数 |
| Multi-scale Allocation | 在全局、局部、不同分辨率之间分配预算 |
| Stage-wise Allocation | 不同模型层使用不同 token 预算 |

Braco 已经涉及了预算分配，但它的主实验采用预先指定的 backbone / residual 配比。如果让这个比例根据输入变化，便进入另一个研究问题：

$$
K = K_b(I, Q) + K_r(I, Q)
$$

即给定图像 $I$ 和可能存在的 query $Q$，如何动态决定全局与局部信息各用多少 token。

### 11. Compression Granularity：按什么粒度压缩？

| 粒度 | 压缩对象 |
| --- | --- |
| Patch-level | 图像内部的 patch tokens |
| Region-level | 物体或空间区域 |
| Frame-level | 删除、选择或合并视频帧 |
| Spatiotemporal | 同时考虑空间与时间冗余 |
| Multi-view | 不同裁剪、不同分辨率视觉视图 |
| Sequence / Layer-level | LLM 中已展开的视觉 token 或不同层的视觉表示 |

例如视频 100 帧 × 576 tokens，可能有两种方案：

- 保留所有 100 帧，每帧压缩到 16 tokens。
- 只保留 20 个关键帧，每帧保留 80 tokens。

最终都是 1600 tokens，但两者丢掉的信息完全不同：前者可能损失单帧细节，后者可能损失时间动态。因此，单独看压缩率不足以描述一个方法。

### 12. Cost Scope：优化什么成本？

Compressor FLOPs、LLM FLOPs、实际推理延迟并不是同一个指标。可以将成本拆成：

$$
T_{\mathrm{total}}
=
T_{\mathrm{vision}}
+
T_{\mathrm{compress}}
+
T_{\mathrm{project}}
+
T_{\mathrm{prefill}}
+
T_{\mathrm{decode}}
$$

这是概念上的串行分解；实际实现中还可能存在流水线或重叠执行。

| 优化目标 | 关注点 |
| --- | --- |
| Encoder Compute | 减少视觉编码阶段的计算 |
| Compressor Overhead | 压缩本身不能太昂贵 |
| LLM Prefill | 缩短输入序列 |
| Decode Latency | 降低生成阶段开销 |
| KV Cache Memory | 缩短视觉上下文对应的 KV |
| Throughput / Batch | 单 GPU 同时处理更多请求 |
| Training / Adaptation Cost | 模型适配是否需要昂贵重训 |

这就是为什么 FLOPs 最低，不一定 latency 最低。对系统研究而言，除了计算复杂度，还需要考虑内存访问、GPU kernel、batch size、动态索引和算子融合。

### 13. Reusability：同一个图像的压缩结果能否复用？

考虑多轮问答场景：用户先问“这张图片里有什么？”，接着问“左边的杯子是什么颜色？”，再问“杯子旁边有多少物体？”。

- 若 Compressor 不依赖 query，通常可以复用第一次的压缩视觉表示。
- 若压缩决策依赖 query，则不同问题可能需要生成不同的压缩表示。

因此一个 Compressor 的实际成本应当考虑摊销成本：

$$
C_{\mathrm{amortized}}
=
\frac{C_{\mathrm{shared}}}{N_{\mathrm{queries}}}
+
C_{\mathrm{per\ query}}
$$

这提出了一个不同于单次 VQA accuracy 的设计目标：压缩结果是否具有跨问题、跨轮次复用价值？Braco 的 prompt-independent 设计天然适合探索这个方向，但论文没有直接测量多轮缓存收益。

---

## 五、第五层：一个 Compressor 怎么证明自己好？

这一层属于 **Evaluation / Deployment Constraints**，同样是研究设计空间的一部分。

| 维度 | 可以怎么分类 | 为什么重要 |
| --- | --- | --- |
| Task Coverage | General VQA、OCR、Grounding、Spatial Reasoning、Video | 不同任务需要的信息密度不同 |
| Compression Regime | Moderate / Aggressive / Extreme | 某方法在 128 token 有效，不一定在 4 token 有效 |
| Model Compatibility | Model-specific / Model-agnostic | 是否依赖 CLS、attention map、特定 projector |
| Deployment Constraint | FlashAttention 兼容、固定形状、动态索引、硬件限制 | 理论上简单，不代表容易部署 |
| Robustness | Prompt shift、Domain shift、不同 encoder、不同随机种子 | 检验方法是否依赖特定实验分布 |
| Evaluation Fairness | Training-free 比较、共同重训、等 token、等 FLOPs、等 latency | 控制条件不同，方法排名可能变化 |

以 **Evaluation Fairness** 为例：Braco Table 1 采用的是 Matched Token Budget（所有方法保留相同数量的 token），但这不等于 Matched Compute Budget——例如 QueCC 与 Braco 都保留 16 个 token，但压缩器开销明显不同。这意味着可以设计三种不同的公平比较：

- **等 token 比较**：谁能在 16 token 下保持最高准确率？
- **等 FLOPs 比较**：给每个方法相同的总计算预算，谁能达到最高准确率？
- **等 latency 比较**：所有方法都必须在 40 ms 内完成推理，谁的准确率最高？（这甚至可能需要每个方法选择不同的 $K$。）

而且任务分布也会影响结论。例如 *Inference Optimal VLMs Need Fewer Visual Tokens and More Parameters* 的实验表明，在其视觉推理任务设置下，更大的 LLM 配合更少的视觉 token 往往具有计算优势；但在 OCR 类任务中，保留更多视觉 token 反而更加重要。这说明压缩预算、任务类型和 LLM 大小应该一起考虑，不能把“压得越少越好”当成通用目标。

---

## 六、把项目中的论文放进同一个 Design Space

下面是按这些维度整理的简化矩阵（描述的是论文主要实现与训练设置，不意味着每篇论文的所有可选配置都相同）：

| 方法 | 核心操作 | 条件信息 | 参数与训练 | 输出表示 |
| --- | --- | --- | --- | --- |
| VisionZip | Attention selection + similarity merging | 图像相关，文本无关 | 默认 training-free；可微调 projector | 保留的原始 token + merged tokens |
| CDPruner | Conditional DPP pruning | 图像 + 当前 instruction | Training-free | 原始 token 子集 |
| Fourier Compressor | DCT truncation + iDCT | 固定频率规则 | 压缩器 parameter-free；整体可重训 | 粗空间 token |
| QueCC | Query-based convolutional cross-attention | 图像 + 当前 query | Learnable；需要训练 | Query-conditioned 聚合 token |
| Braco | DCT backbone + learned sparse pooling | 图像相关，当前 query 无关 | Lightweight learnable；需要训练 | 低频主干 + 空间 residual tokens |

还有 **EmbedLens**：它的主要贡献并不是提出一个与上面方法同级别的完整压缩器，而是通过 probing 分析视觉 token 中哪些携带有效语义。这类工作实际上是在研究哪些 Importance Signal 更可信，能够为之后的压缩方法设计提供依据。

压缩方法可以在某些维度上相同，在其他维度上完全不同：例如 Fourier Compressor 和 Braco 都使用 DCT，但在可训练性、残差信息、输出坐标组织方面不同；VisionZip 和 CDPruner 都可以 training-free，但前者不依赖当前 query，后者依赖。

---

## 七、最值得优先关注的设计维度交互

1. **Representation × Learnability**：相同的保留子空间，换一种 token 表示为什么会改变优化？Braco 已经证明这个问题值得研究，进一步可以问：什么样的 token 组织最适合不同的 projector、LLM 或视觉任务？
2. **Importance Signal × Task Requirement**：高频信息在一般 VQA 中可能冗余，在 OCR、计数和定位任务中却可能非常关键。是否存在一种比 energy、attention、similarity 更能预测任务损失的信息保留标准？这需要用可控的任务干预来验证，而不能只看整体 benchmark 分数。
3. **Adaptive Budget × Global / Local Allocation**：Braco 的总预算分为全局低频主干和局部空间分支，但目前主要使用预设配比。如果图片是低细节场景，应当增加全局信息预算，还是进一步降低总预算？如果包含大量小文字，又应该如何分配？这能够形成明确的消融实验。
4. **Query Conditioning × Multi-turn Reuse**：Query-conditioned 方法可能为单次问题保留更精准的视觉证据，但它也可能增加重复压缩成本。能否构建可缓存的通用视觉主干，再针对当前问题追加少量动态 token？它是否能同时改善单次准确率和多轮摊销成本？（新颖性仍需进一步查新。）

---

## 八、Visual Token Compressor 设计卡片

| 维度 | 选项 / 记录项 |
| --- | --- |
| 压缩位置 | Vision-side / Pre-projector / Post-projector / LLM-internal |
| 压缩操作 | Selection / Merging / Pooling / Resampling / Transform / Hybrid |
| 判断依据 | Attention / Similarity / Diversity / Energy / Learned Score / Query |
| 条件依赖 | Fixed / Image-adaptive / Query-conditioned / Task-conditioned |
| 输出表示 | Patch / Merged / Latent / Coefficient / Coarse Grid / Hybrid |
| 训练属性 | Parameter-free? Training-free? 哪些模块更新？ |
| 预算策略 | Fixed-K / Adaptive-K / Region-wise / Stage-wise |
| 信息目标 | Global semantics / Local evidence / OCR / Grounding / Temporal |
| 系统属性 | Encoder / Compressor / Prefill / Decode / KV / Caching |
| 验证方式 | Matched Tokens / FLOPs / Latency；OOD / Multi-turn / Robustness |

**核心视角转变**：从「这篇论文用了什么压缩技术」，转向「它在设计空间中做出了哪些选择，这些选择解决了什么冲突，还有哪些组合没有被充分验证」。

---

## 九、审读 Compressor 的五项通用追问与归因边界

阅读或设计任何视觉 token 压缩器时，除填写上方设计卡片外，优先核查五项决定结论边界的问题：

1. **几何与跨层身份能否迁移？** 输入变为非方形、多视图或动态分辨率后，每个输出 token 的位置、覆盖区域与跨层身份（如 M-RoPE / DeepStack）是否仍说得清？仅张量形状 `[K, D]` 一致并不够。
2. **谁在适配谁？** 压缩器能否低成本接入现有 VLM，还是必须连同 projector、LLM 全参及逐预算独立权重一起重训？评估经济性时须区分「现成 VLM 加速」「从头训固定预算 VLM」「单权重服务多预算」三类场景。
3. **宣称的机制是否真的被测到？** 残差、高频、显著性、语义等词，是否有对应实现对象的可观测量与干预实验，而非仅凭组合涨分反推机制成立？
4. **答案是否必须穿过视觉瓶颈？** 外部 OCR 提示、文本先验或题目模板提供了多少旁路信息？改变图中决定答案的局部细节时，模型答案能否随之改变？
5. **省下的资源是否是真实瓶颈？** 同一个 $K$ 对上下文容量、单请求 prefill 延迟、多轮复用与训练成本含义不同，须在目标工作负载下核对实际瓶颈。

> **归因边界（表示 × 选择规则 × 适配耦合）**：实验观测到的优势通常属于「特定表示 × 配套选择规则 × 训练协议」的联合系统（例如 DCT 配合固定低频块截断 vs Haar 缺少树形选择），避免将受限规则下的组合胜出外推为某类表示的普遍优势。
