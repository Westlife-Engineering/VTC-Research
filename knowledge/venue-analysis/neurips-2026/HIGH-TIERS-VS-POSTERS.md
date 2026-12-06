# 同届 Spotlight 和 Poster 如何证明贡献

以下为按研究问题配对的正文核读（primary-paper）。第一组比较图像 VLM 中的表征和剪枝，第二组检查系统主张的计时边界。这里按机制选择对照，展示层级的频次比较另用分层样本。作者 PDF 版次、章节和表图随文列出。官方展示层级可按论文身份查回。[全候选身份与官方决定](data/catalog-screened.jsonl) · [分层抽样与读数](data/stratified-results.md)

## 在同一份视觉证据上，改变什么才会改变答案？

**Braco，Spotlight。** 作者分别检验保留的子空间能装下多少信息，以及模型能否读出这份信息。固定 9 个输出 token，纯变换、混合、纯空间的归一化平均分分别为 89.8、93.2、92.0。相同三组的压缩模块耗时分别为 0.289、1.067、1.077 ms。混合方案在同槽数下提高了分数，也改变了相对纯变换的运行成本。Fig. 5c 另测坐标旋转，p.6 Eq. 11 给出局部空间残差在低相干变换基中的能量上界。项目的频域方向可以直接用作者的混合方案比较质量和耗时。[Braco，arXiv:2609.35232v2，p.9 Fig. 5](https://arxiv.org/pdf/2609.35232v2#page=9) · [p.20 Table 6](https://arxiv.org/pdf/2609.35232v2#page=20)

**QViD，Spotlight。** 作者从同一个文本 query 与视觉 key 构成的矩阵出发，比较直接按列范数打分与按主奇异方向打分。固定 LLaVA-1.5-7B 和 64 个视觉 token，Table 4a 的五项归一化均值为 70.3% 和 91.1%。这张表能区分“只需文本条件输入”和“还需提取低秩交互结构”两种解释。它没有把效果归因于多给了位置或换了宿主。正文以矩阵构造、谱观测和干预为主。核过的方法、消融与附录没有提出对下游回答正确性的定理保证。[QViD，arXiv:2610.33215v1，pp.4–5、9 Table 4、附录 C–D](https://arxiv.org/pdf/2610.33215v1#page=9)

**PACE，Poster。** 同样可以在普通海报中找到能区分解释的实验。Table 3 在自有 2B 宿主上固定最终保留比例，比较均匀分配和 Pareto 分阶段分配。25% 档位的 MMBench 为 68.2 和 70.7。这个实验隔离了层间调度相对均匀方案的作用；两条路径的中间序列长度不同，不能据最终保留数推出等算力。Table 5 中，25% 档位在 H20、batch 1 下，PACE 相对完整模型的 prefill 为 99.6 对 127.8 ms，decode 为 77.3 对 77.4 ms/token。主张落在 prefill、缓存和质量，batch 1 的解码几乎持平。[PACE，arXiv:2610.24005v3，pp.8–9 Tables 3、5](https://arxiv.org/pdf/2610.24005v3#page=8)

**TACT-KV，Poster，缓存压缩。** 作者用定理预测三维医学视觉缓存里均匀分配与按谱分配的失真比，并以实测值检查预测。p.8 Table 4 改变变换轴和分配方案，p.9 Tables 6–7 分别报告内存、吞吐与相同 batch 的解码延迟。这个案例适合检验“定理天然对应更高展示”的直觉。其操作对象是缓存系数精度，计量的预算是比特，不能与 64 个视觉 token 的题目横排分数。[TACT-KV，arXiv:2611.07593v1，p.4 Theorem 1、pp.8–9](https://arxiv.org/pdf/2611.07593v1#page=8)

## 同样写“加速”，计时的起止点可以差很多

**AdaCodec，Spotlight，是用整会摘要才补回的高展示视频实例。** 它按内容选择完整参考帧，对其他帧主要编码运动和预测残差。p.9 Table 6 用固定 GOP 长度和动态块划分分别检查参考帧的选择与视觉块对齐。p.8 Table 4 是同硬件和生成设置下的另一组证据，预测编码构建另需 0.12 s。将这笔开销计入首 token，仍比 RGB 基线快；峰值内存从 34.6 GB 增至 36.5 GB。p.7 的等 token 结果还涉及帧率变化，解读时要注明模型多看了哪些帧。这个案例同时支持端到端速度和跨帧利用研究，也展示了同一策略在显存指标上的代价。[AdaCodec，arXiv:2606.02569v1，pp.7–9 Tables 3–6、附录 E](https://arxiv.org/pdf/2606.02569v1#page=8)

| 论文及核读位置 | 具体测量或对照 | 可以据此判断什么 |
| --- | --- | --- |
| QViD，Spotlight，附录 F Table 9 | LLaVA-1.5-7B、A100-80GB、64 个 token，QViD、V2Drop、完整模型延迟分别是 80.1、77.7、100.1 ms。相同 token 下 QViD 的打分有额外成本。 | 比完整模型快，同时比同预算 V2Drop 慢。速度优势取决于对手。[原表](https://arxiv.org/pdf/2610.33215v1#page=17) |
| Braco，Spotlight，p.8 Table 2 | 16 个 token，分别在 projector 前后量压缩模块。前端 Braco 与 QueCC 为 1.073 对 17.864 ms。整条推理链另见 Table 1 的 prefill 指标。 | 模块延迟和模型 prefill 分开记，16.6 倍对应压缩模块。[原表](https://arxiv.org/pdf/2609.35232v2#page=8) |
| ViCO，Poster，pp.7–8 Tables 3–4 | Table 3 对比随机压缩、图级路由和块级路由；Table 4 测 LLM 首 token 吞吐，用 32 线程发送 2,000 个请求。 | 此项覆盖语言模型端，若提出编码器早压，应另计 ViT、路由、重排和首 token 总时间。[原表](https://arxiv.org/pdf/2510.12793v2#page=8) |
| InfiniteVL，Poster，pp.9–10 Figs.5–6、Table 3 | 分别测离线 prefill、流式输入和解码，消融全注意力占比、线性层与训练阶段。 | 把长上下文速度归因到视觉 token 操作前，还要固定架构和训练；该论文提供混合架构对手。[原图表](https://arxiv.org/pdf/2512.08829v2#page=10) |
| TPRL，Poster，p.13 Table 4 | 192 档位 TPRL 延迟 26.7 ms，SparseVLM 为 26.0 ms。表中还报告平均质量及缓存量，TPRL 的星号标记动态预算。 | 要证明新训练策略改善质量与真实成本的折中，应对齐实际预算分布并包含训练代价。[原表](https://arxiv.org/pdf/2603.13394v1#page=13) |
| ReToken，Poster，pp.6–9 Fig.4、Tables 5–8 | 每个查询从缓存取回相关帧，区分可定位证据和分散证据，对照 key/value 及一次、两次推理。 | 逐题选择可带来收益或伤害。多轮共享缓存方向须记录题目类型、跨问复用和数据搬运。[作者版本](https://arxiv.org/pdf/2607.28627v2#page=9) |
