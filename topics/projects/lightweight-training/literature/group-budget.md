# 固定预算下，让不同区域占用不同数量的视觉token

2026-12-28 · E001 · 已查经典与较新相邻方法。下列文献的阅读进度为 partial，除特别说明外均为 primary-paper。未核对作者代码或复现数值。查阅日期 2026-12-28。

## 哪些思路已有先例

- Ronen、Levy、Golbert，[Vision Transformers with Mixed-Resolution Tokenization](https://arxiv.org/pdf/2304.00287v2#page=3)，[CVPR 2023 Workshop ECV](https://openaccess.thecvf.com/content/CVPR2023W/ECV/papers/Ronen_Vision_Transformers_With_Mixed-Resolution_Tokenization_CVPRW_2023_paper.pdf)，实读 arXiv v2 的 PDF pp.3–4，§3.2、Fig.5。图像进入标准 Transformer 前，以四叉树给显著区域更高分辨率。逐次挑重要区域细分，特征版比较局部图像与模糊版本的语义表示误差。其输入端分辨率改变了视觉编码工作量。E001 的冻结视觉塔先处理完整图像，只在语言入口分配预算。
- Li 等，[AQuaUI: Visual Token Reduction for GUI Agents with Adaptive Quadtrees](https://arxiv.org/pdf/2605.19260v1#page=4)，arXiv v1，2026-05-19 预印本。PDF pp.3–4，Fig.1、§3.2、§3.3 开头。按灰度方差和区域面积决定是否继续细分，也讨论梯度判据，叶子默认保留中心代表，另以历史截图辅助划分。此处参考始终为同机位预指定正常图，不继承视频或界面历史。
- Meng 等，[FoveaTree: Information-Density Trees for Query-Guided Visual Token Pruning in Video Large Language Models](https://arxiv.org/html/2610.16744v1#S2.SS3)，arXiv v1，2026-10-12 预印本。核对 HTML §§2.2–2.4、Fig.4、Fig.6，PDF 未能打开。MGDE 用归一化浅层特征的合并失真，按分裂增益逐步展开，利用所得区域大小决定舍弃、均值或保留。ATP 再依据文字注意力沿树剪枝。**这与 M4 的失真分组直接重叠**。把四叉树、特征失真或多分辨率本身写成新方法会遗漏已有工作。
- Balaji 等，[Query-adaptive Recurrent Tokenization](https://arxiv.org/pdf/2610.22957v2#page=4)，arXiv v2，2026-10-26 预印本。PDF p.4，Fig.2、§3 和 §3.1。根据文本对冻结视觉特征的相关性筛选，再按重建覆盖情况扩展可学习槽。这个例子同时改变任务条件、表示和总数，提醒在比较区域分配时锁定实际视觉token 数和训练曝光。

[Quadtree Partitioning-based Visual Token Pruning for MLLMs Considering Information Density](https://ieeexplore.ieee.org/document/11396917) 仅 screened，检索到题目，未读取可核对正文。方法细节、版本与正式出处仍待查。以上范围不足以宣称首创。

## 对 E001 的影响

workspace-inference。优先检验一个具体问题。固定 64 个待检视觉token 时，把 相对于正常参考的偏离当作失真损失的权重，是否比只按同图向量方差、只按偏离方差、在错误位置加相同权重更有用？[M4](../experiments/E001-routing-adaptation/records/TREE-POOL.md)从 16 个 4×4 根出发，在 4→2→1 三级里动态规划，恰做 16 次分裂。对每张图的实际入口数量固定，不需要读取问题或增加适配训练。均值和峰值共用区域与峰值坐标，同图 wide 负责独立检查区域覆盖约束的代价。分组最优只针对明确定义的代价，峰值取原向量与均值误差目标并不相同。

若观察到收益，先比同代价的逐次贪心切分，再从浅层或投影前张量提取结构，分清偏离权重、树的优化方式和读取层各自贡献。若只改变报警或模型未读出更细的局部，回到具体属性、交叉位置与同题换图。训练区的前景系数只能用于解释信号。
