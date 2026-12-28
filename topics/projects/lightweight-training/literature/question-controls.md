# 同一张图换选项，与同一道题换图

2026-12-28 · E001。文献 partial，核查下列正文段落，访问日期均为 2026-12-28。未检查作者代码或复现。

## 哪些控制已有前例

- **primary-paper** · Goyal 等，[Making the V in VQA Matter: Elevating the Role of Image Understanding in Visual Question Answering](https://arxiv.org/pdf/1612.00837v3#page=4)，CVPR 2017。核查 arXiv v3，PDF p.4，§3、Fig.3。作者让标注者在相似图像中选择一道问题依旧成立、答案却不同的第二张图，再独立标注。这支持同题互补图的设计。相近产品、机位和同一参考可以减少背景变化，不能保证只有一个视觉因素改变。
- **primary-paper** · Atabuzzaman、Asgarov、Thomas，[Benchmarking and Mitigating MCQA Selection Bias of Large Vision-Language Models](https://aclanthology.org/2025.emnlp-main.1703.pdf#page=5)，[EMNLP 2025 正会](https://aclanthology.org/2025.emnlp-main.1703/)。会议版 PDF pp.5–6，印刷页 33552–33553，§5、Fig.4、式 (4)–(5)。以空模板和任务相关输入估计候选偏好，再按置信度修正推理分数。E001 保留模型首次回答，把复序均分、去掉无缺陷项或重定阈值均列为额外诊断。多问一次改变部署成本。
- **primary-paper** · Wang 等，[Models See More Than They Say: The Answer Bottleneck in Multimodal Language Models](https://arxiv.org/pdf/2612.36278v1#page=5)，arXiv v1，2026-12-22。[条目 Comments](https://arxiv.org/abs/2612.36278v1) 自述 ICLR 2027 接收，此处引用预印版。PDF pp.4–6，§§3.2、4.1。作者比较了同一任务的开放生成和给候选作答，另在受损输入下恢复指定层的视觉状态，区分表征含有证据和最后回答使用证据。E001 的单字母回答不能说明自由生成能同样给出位置和类型。

## 如何把先验与视觉证据分开

workspace-inference。[无图先验](../experiments/E001-routing-adaptation/records/PRODUCT-PRIOR.md)显示类型的部分预测可由产品和机位解释。同图换序时，中间视觉输入保持相同，选择题本身的字母和上下文在变。让有相同正确语义的两次预测在语义上接近，可能改善稳定性，也可能学成两次都报无缺陷。故 [J1](../experiments/E001-routing-adaptation/records/MENU-TRAIN.md) 固定每件六问，直接把语义一致性与仅改顺序比较，另看扣去否定项后是否对真属性保持偏好。

[现有同机位异类型图对](../experiments/E001-routing-adaptation/records/ATTRIBUTE-RESPONSE.md)在原开发题上没有逐字相同的题面。复序到意义只能对齐输出的解释，无法抵消输入问题变化。[O5](../experiments/E001-routing-adaptation/records/SWAP-PANEL.md)在开发阶段固定完整文字和选项。J2 进一步检验在训练阶段把这类对照送入损失是否有益。同一对图的真实回答分别为 a、b 时，要求第一张图上 a 相对 b 的分差高于第二张图。若本就相同的两张阴性图也被鼓励分开，或换图后只是两边都报警，应否定增强视觉辨认这一解释。单独列出不同图的相对排序、两图各自首选、候选内并列和去掉否定项后的结果。
