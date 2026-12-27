# 空间键值缩减与分类标记的近邻工作

2026-12-27 北京时间访问 · DINO20 · [本支实验](TREE.md)

各行按原文限定章节局部核查（`partial`）。文献栏为 `primary-paper`，本地比较栏为 `workspace-inference`。PDF 页从 1 起，HTML 按章节编号定位。外部代码与资源 `unchecked`，执行 `not-run`，最近结果 `n/a`。这里只定位算子和对照，不能据此评定首创性。

| 文献与原文定位 | 本地比较 |
|---|---|
| Wang 等，[Pyramid Vision Transformer: A Versatile Backbone for Dense Prediction Without Convolutions](https://openaccess.thecvf.com/content/ICCV2021/papers/Wang_Pyramid_Vision_Transformer_A_Versatile_Backbone_for_Dense_Prediction_Without_ICCV_2021_paper.pdf#page=4)，ICCV 2021 会议版 PDF 3–4，印页 571–572，§3.3 图 4、式 (1)–(3)。SRA 让查询保留原始长度，用空间重排和线性投影缩减键值。 | 全查询、较短键值已有先例。本次从固定权重的 DINOv2 中按空间位置抽样或等权池化，没有新增训练投影。 |
| Fan 等，[Multiscale Vision Transformers](https://openaccess.thecvf.com/content/ICCV2021/papers/Fan_Multiscale_Vision_Transformers_ICCV_2021_paper.pdf#page=5)，ICCV 2021 会议版 PDF 3、5，印页 6826、6828，§3.1 图 3、§3.2 Key-Value pooling。Q、K、V 可分开池化，K 和 V 的步幅一致，单独缩短两者保持查询输出长度。 | 本次 mean 同样不改变输出格数。池化在 norm1 后、K/V 投影前。没有引入新的下采样阶段，原分辨率的前馈网络仍是成本项。 |
| Kubaty 等，[Vision Transformers Through the Looking Glass: Seeing at Pixel Resolution with Frozen Weights](https://arxiv.org/html/2611.41047v1#S2)，arXiv:2611.41047v1 预印本，2026-11-30，§2 Steps I–III、图 4、式 (1)–(4)。SeeFine 以步幅 1 执行原始 patch 投影，每个稠密查询只读所属相位及共享的 CLS，CLS 读所有相位的键和自己。 | 本次直接在常规不重叠的 14 像素 patch 格上按行列奇偶分相位。没有像素级密集投影。DINO20b 所有查询读同一稀疏键集。DINO20e 才按查询所属相位分组，因此既有自键也跨相位隔离。 |
| [SeeFine 同一 HTML 版本](https://arxiv.org/html/2611.41047v1)，补充材料 §1.2 式 (1)、算法 1、表 3，§1.5 Shared class token and mass correction。作者把独立 CLS 无/有补偿记作 I0/I1。各相位初始 CLS 相同，以后独立更新。共享 CLS 的 S0 无补偿，SB 对 patch 查询中的 CLS 键和 CLS 自查询同时补偿。DINOv2-S/14 原生表有 37×37 个位置。 | 此处沿用相同记号，只读各相位恢复到原位的 patch 特征。不使用论文的分类或解释指标。I0/I1 各相位独立保留完整的残差及 CLS 更新，S0/SB 每层只有一个 CLS。X0 把可见组改成相反相位，H0 仅分对角两组。这两项是本地对照。 |

**补偿与反例（workspace-inference）。** [本地实现](../../thincontext/grouped.py) 读取固定模型的 image_size=518、patch_size=14，独立检查参考位置数 1369。对于能看到 n 个空间键的查询，向可见 CLS 键的 softmax 前 logit 加 `log(n/1369)`。896² 对应 4096 个原 patch，四分组的每个 patch 看 1024 键。I1 的独立 CLS 亦看 1024 个空间键，SB 的唯一 CLS 看 4096 个。因此同一层不同查询可出现符号相反的修正。修正只在等 logit 下保证份额，不保证与原模型的注意力分布相同。S0 和 X0 的 Q/K/V 长度相同，X0 同时改变自键和可见局部邻域，不能将差异全部归给自注意力对角线。

本次经 Web 关键词检索 `spatial-reduction attention`、`MViT key-value pooling`、`frozen ViT phases shared class token` 后读取所列原文。未核查所有论文修订、其他同类方案和代码细节。实验未复现原论文的训练、评测或性能。
