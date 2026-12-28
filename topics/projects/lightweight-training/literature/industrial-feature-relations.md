# 从 AD-Copilot 反推 Routing，哪些特征值得一起保留？

2026-12-28 · Tier 1 · 定向核读（partial） · [E001 的 B6 备选](../experiments/E001-routing-adaptation/ROUTING.md#从工业模型学习选区) · [数据边界](../experiments/E001-routing-adaptation/DATA.md#从哪些图起步)

**先找原生 Qwen 容易混淆、AD-Copilot 能分开的局部外观。** 例如同一部件上的细划痕和正常接缝。固定疑点以后，哪一小块额外信息能帮助模型分清它们？这会直接决定有限的行数该给疑点内部、边缘还是另一处参照。

## 旧实验给出的限制

在 [E002 设计组](../../efficient-industrial-vtc/experiments/E002-defect-context/EQUAL-K.md#L20)，冻结 7B，672² 单图经完整视觉塔后留 72/576 行，无正常参考。S0 相对 VisionSelector [缺陷格召回从 29.27% 升到 87.58%](../../efficient-industrial-vtc/experiments/E002-defect-context/results/design-equal-k/contrasts.csv#L28)，可见缺陷多答对 17 题，正常件少答对 17 题。另看[两圈局部参照的四臂比较](../../efficient-industrial-vtc/experiments/E002-defect-context/results/decisions/secondary-01.csv)，按 `factorial-near1/2` 汇总，40 项未确立跨批方向，8 项缺样本。[复核限制](../../efficient-industrial-vtc/experiments/E002-defect-context/REPORT.md#L65)包括可交换行数不足。这些是旧协议的 local-measurement。E001 有正常参考，需重新验证。

## 文献怎样改变实验

下表为 primary-paper，末列为 workspace-inference。HTML 用章节、图表或公式定位。

| 核读范围 | 原文发现或方法 | 可借用的对照 |
|---|---|---|
| [AD-Copilot，2026 预印本 v2，§IV-B、表 I、VII、VIII](https://arxiv.org/html/2603.13779v2) | Stage 2 同时适配图像编码器、比较编码器和语言模型。转给 3B 的是比较模块，MMAD 异常判别召回上升、精确率略降 | 先比两套 ViT，再在 AD-Copilot 内单独改变比较支路。跨模型差异还包含数据和联合训练影响 |
| [Representational similarity analysis，Frontiers in Systems Neuroscience 2008，图 2–3](https://www.frontiersin.org/journals/systems-neuroscience/articles/10.3389/neuro.06.004.2008/full) | 用同一批刺激之间的距离关系比较不同表征空间 | 两模型各自比较同一组图块，再查哪些配对从相似变成可分。避免假定同编号通道含义相同 |
| [ReConPatch，WACV 2024，v3 图 2、式 1–6、表 S3](https://arxiv.org/html/2305.16713v3) | 两对特征距离相同，仍可按共享近邻区分。表 S3 中混合相似度的检测优势很小，分割最高值来自单用成对相似度 | 控制原有余弦距离后再查共享近邻。这里的近邻指特征相似的图块，可能相隔很远 |
| [AnomalyDINO，WACV 2025，v3 附录 B.1–2、图 8–9](https://arxiv.org/html/2405.14529v3#A2) | 电缆缺了应有的颜色，多出一根蓝线，每小块仍能在正常图找到匹配。正常胶囊转动露出文字也可引发误报 | 同时查哪些本应出现的参照没找到对应物。换正常件和姿态，排查参考图覆盖不足 |
| [Mechanisms of Object Localization in Vision-Language Models，CVPR 2026，v1 PDF pp.3–4，表 1](https://arxiv.org/pdf/2605.19792#page=3) | 在 LLaVA 和 InternVL 的目标框定位中，移除目标区域比随机移除损伤更大，外扩后损伤进一步增加 | 扩圈同时增加干预量。须用等量随机区域作对照，并分开观察精确定位、象限和类型 |
| [Grounding Isn’t Knowing，2026 预印本 v2，PDF pp.6–7，§§4.3–4.4、图 5](https://arxiv.org/pdf/2608.23074v2#page=6) | 在以双物体场景为主的空间关系题中，Qwen2.5-VL 和 InternVL3 可从目标之外的特征读出位置。目标和外围冲突时，更依赖目标 | 用仅局部不同的一对图交叉替换特征，区分外围携带的缺陷信息与外围自身提供的结构参照。细划痕和类型题仍待验证 |
| [MVP: Multi-View-Guided Token Pruning for Vision-Language Models，EMNLP 2026，正式版 PDF pp.4–6，印刷 pp.47057–47059，图 4–5、式 2–6](https://aclanthology.org/2026.emnlp-main.2066.pdf#page=5) | 冻结模型，按多种选区的成功与失败给格子分配软监督。失败集合里也可能留有关键格 | 借用多选区真实作答，不训练该文的打分网。先把共同入选看作关联，再用等量交换查关键格 |
| [Causal Attribution via Activation Patching，2026 预印本 v3，§4.5、图 5](https://arxiv.org/html/2603.13652v3#S4.SS5) | 在 ImageNet 上分析 CLIP-L/14 不同层内外区域的信息混合，逐层比较干预位置 | 对同一组真实图跟踪全局注意力块前后。用同层换格和等量随机格查看响应范围 |
| [Pathways of Visual Information Flow in Vision-Language Models，2026 预印本 v2，§4.2、表 4](https://arxiv.org/html/2607.03358v2#S4.SS2) | Qwen3-VL-4B 在一些关系题上对图像到文本的通路更敏感，屏蔽首答位置直读时仍有其他路径 | 分别挡住题干读图、首答位置读图，再联合屏蔽，检验本实验的两个 7B 模型 |
| [Ansight，2026 预印本 v1，§4.4](https://arxiv.org/html/2612.29796v1#S4.SS4) | 用模型自身生成答案计算梯度乘激活，比较不同重要性信号对原有答案的保留 | 这里改用模型自身分数最高的合法候选，只在小批与注意力排序对照，另看真实答题得失 |

## 哪些观察能支持选点规则

- **比较支路。** 同一模型内把待检比较行换成自比值，可检验利用真实参照的收益。其余视觉行和语言侧仍可跨图读取，不能据剩余优势归因到 ViT。
- **原始格与比较行。** [AD-Copilot 图 6](https://arxiv.org/html/2603.13779v2)展示了任务间注意力分配差异。将两图原始行和两组比较行分开统计，先查问题依赖，再通过分层遮断直接读取和真实换格检验效果。
- **错误与反例。** AnomalyDINO 的案例提示局部匹配会漏掉组合问题，正常参考覆盖不足也会制造误报。E002 的三类复盘由本项目拟定。按救回、丢失和不变件同时核对，保留不能解释的案例。

[当前 E002 计划](../experiments/E002-model-guided-routing/PLAN.md)首轮使用真实工件与原生 Qwen 等预算实答。受控图拼接仅作为解释信息传播的文献背景。
