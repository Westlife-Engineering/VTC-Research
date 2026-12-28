# 多图输入里，位置变化怎样影响缺陷判断

[E001 报告](../experiments/E001-routing-adaptation/REPORT.md) · [R4 位置与文字分解](../experiments/E001-routing-adaptation/records/BRIDGE-AUDIT.md) · [X1 轴向干预](../experiments/E001-routing-adaptation/records/SPATIAL-INTERVENTION.md)

2026-12-28，literature partial。以多图顺序、M-RoPE、压缩后位置保留、图内与图文相互作用为线索，检索早期与近期原文。以下为 primary-paper，按所列原文范围核读。代码 unchecked，未核验作者性能复现，本次不以搜索命中情况判断首创性。

## 分离图像顺序与位置编码

[Tian 等，Identifying and Mitigating Position Bias of Multi-image Vision-Language Models](https://arxiv.org/pdf/2503.13792v1#page=3)，核读 arXiv v1，2025-03-18，PDF p.3 §3.1、图 2 相关实验。选择交换图像顺序不会改变语义真值的多图题，比较多次重排后的准确率范围及预测不一致。E001 的正常参考和待检图角色不同，任意互换会同时改变任务含义。可以保持待检图最后，只打乱等角色的正常图。进一步控制待检选点和同一组向量，才能区分第二张图的信息与格式。

[Pair-Decoupled Rotary Position Embeddings: Resolving Cross-Image Phase Collisions and 2D Collapse in Vision-Language Models](https://arxiv.org/pdf/2612.06572v1#page=3)，arXiv 预印本 v1，2026-12-03，PDF pp.3–4 §3.2、§4 表 1、表 2 及跨图碰撞分析。按注意力双方是否来自同一视觉片段选取旋转方式。跨图移位干扰实验把相似物体放在先前目标的象限，在 Qwen2.5-VL-7B 上对照重置平面坐标与保留空间跳变。其设置还改变了旋转频带的使用。R5 同格复用图内坐标可能改变跨图关联，不能假设完全重置位置总能改进结果。我们也没有复现该文的成对旋转算子。

## 分离图内、图文与合并位置

[Disentangling Multimodal Rotary Positional Embedding in Vision-Language Models](https://arxiv.org/html/2611.13334v1#S3.SS3)，arXiv 预印本 v1，2026-11-09，HTML §3.3 式 12 和表 1、§4.2 表 2、§4.3 表 3–4，访问 2026-12-28。分别在图文注意力和图内注意力中去掉图像各格之间的平面坐标差。预训练 Qwen3-VL 的干预实验中，作者观察到去掉图内差异显著损害定位，去掉图文的空间差异影响较小。独立训练中后者还可能降低细粒度定位误差。这些设置涉及图像内各位置的相对关系，和把一整张图连同后续文字共同平移的作用不同。

[PPE: Positional Preservation Embedding for Token Compression in Multimodal Large Language Models](https://arxiv.org/pdf/2510.22936v2#page=5)，ICLR 2026 论文，核读 arXiv v2，2026-02-05，PDF p.5 §3.2 式 5–6、p.6 §4.1。用旋转维度的不同子集保留合并前多个位置，选择离聚类中心较近的成员。论文默认设置为 Qwen2.5-VL-3B-Instruct 的有监督适配。E001 的普通组内均值只取一个原位置，组内混合不保证每个来源位置都可恢复。先在相同分组及内容下改变锚点，再决定多位置表示是否值得额外实现与同训。

## 针对当前结果的推断

workspace-inference。R4 在正常标题中只增加两个 M-RoPE 空位时，参考、待检、问题与回答位置同时平移，它们之间的相对位置都没动。剩余解释包括前缀对后续表征的影响和数值舍入。单张图内相对坐标对识别有用与上述前缀效应可以同时成立。

- R6 先加全序列平移作数值对照。用同一个位移依次越过最开头的控制标记、系统提示、用户前缀、正常图、待检图、问题。位置变了但输入向量、因果次序与长度完全相同。相邻切点比较缩小影响范围，不直接推断哪个注意力头在读。
- 在同一标题切点，拆开时间轴与平面轴，再分高度和宽度。单张静态图也占用时间轴旋转维度。不同轴分配到不同频带，轴向效应尚不能证明模型理解了时间或方位。
- X1 只对待检图做图内坐标反射、因果顺序改变或两者并用。X2 真正反射像素并重算视觉塔，包括只反射正常图的对照。若原位反射足以改变报警，方向分差却只随真实像素转移，优先追踪视觉塔和重新选点。再以反射后强制沿用原选点映射的方式分开二者。
