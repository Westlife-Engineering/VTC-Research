# 预算适配来自训练分布，还是同图见过两种预算

2026-12-28 · Tier 1 · partial。接续[训练依据](training-and-routing.md)、[跨课题索引](../../../../knowledge/research-reuse.md)和[全景](../../../../knowledge/landscapes/2026-vtc-landscape.md)。查阅以下原文所列部分，未复现外部方法。服务于 [A5](../experiments/E001-routing-adaptation/records/BUDGET-CROSSOVER.md) 和 [K4](../experiments/E001-routing-adaptation/records/KEY-DEPTH-AUDIT.md) 的解释边界。

## 可以核对的先例

**primary-paper** · [Rescuing Your Pruning: Rethinking Visual Token Pruning and Post-Training Recovery in MLLMs](https://arxiv.org/abs/2610.33688v1)，2026 arXiv v1 预印本，10 月 24 日上传。出版状态未另认定。

- [PDF 第 4 页 Training Protocol](https://arxiv.org/pdf/2610.33688v1#page=4)对语言模型内部剪枝更新语言模型，选择操作处停止梯度。保留剪枝前的位置。其他插入位置可连视觉端更新。与本地冻结宿主、只更新视觉残差投影有实质差别。
- [第 7–8 页式 2、表 2 及其下分解](https://arxiv.org/pdf/2610.33688v1#page=7)区分原模型低预算、全量适配后低预算、低预算适配后低预算、全量适配后全量。原模型到全量适配再低预算的增益与低预算适配额外增益须分开。[A2](../experiments/E001-routing-adaptation/records/ADAPTATION-FACTOR.md)另比较同一权重在两种部署下的差中差。两个量的参照不同。
- [第 18–19 页表 7 和前文](https://arxiv.org/pdf/2610.33688v1#page=19)在 Qwen2.5-VL-7B 语言模型内用 PACT。训练保留比例 10%、20%、40% 相互部署，匹配点的 ATR 在相应列最高。10% 训练转 40% 的 ATR 相对匹配点低 3.9 点，反方向低 6.2 点。ATR 为四组相对未压缩模型的保留率平均，见[第 5 页](https://arxiv.org/pdf/2610.33688v1#page=5)。不能把这些点数换成本地工业三问正确率。

**primary-paper** · [Matryoshka Multimodal Models](https://arxiv.org/abs/2405.17430v2)，此处查 2024 arXiv v2，7 月 29 日版，不据此认定会议。其[PDF 第 4–5 页 §3、式 3.2](https://arxiv.org/pdf/2405.17430v2#page=4)用逐级均值池化构建多种大小的表示，同图多个尺度的自回归损失取平均。这同时改变了同一图获得的监督次数和训练的预算范围。A5 固定每次出现只取一种预算，另按每件两次出现的对应关系对照。

**primary-paper** · [An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference Acceleration for Large Vision-Language Models](https://arxiv.org/abs/2403.06764v3)，FastV，ECCV 2024 接收，所读 arXiv v3。其 [PDF 第 7–8 页 §4.1、图 5](https://arxiv.org/pdf/2403.06764v3#page=7)在指定解码层按注意力排序，后续层去掉尾部视觉token。K4 在同一长度和预先给定的核心集合上干预可读时段，文字从起始层就不能直接读取额外键。两种路径都涉及早期额外计算，适用的机制和成本不同。

## 还需要本地识别什么

**workspace-inference**　若某个预算的训练只短时改变“无缺陷”的竞争力，先宽后窄和先窄后宽会给出不同误报，去空唯一的具体属性却可能相近。这与同图跨预算一致性、训练量或选择本身都可能混淆。优先检验保持每步预算分布、训练顺序、题目和总曝光相同，只让第二遍工件换到另一种预算，是否能提升两种部署中的实际三问或具体属性。再对比按整段切换和始终固定，分开近期适应。未据有限检索主张首创。
