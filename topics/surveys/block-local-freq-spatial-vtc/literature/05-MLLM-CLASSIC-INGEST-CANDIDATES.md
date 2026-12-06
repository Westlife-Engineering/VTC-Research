# 经典来源候选与正式入库核对

## 2026-12-02 入库验收

当日选定 15 篇。12 篇由本路完成原件归档、精读及主题整合，2 篇复用方向 3 已完成的唯一来源，1 篇因原件获取受阻保留登记。

- [S056 JPEG-CNN](../../../../../MLLM/wiki/papers/vision/representation/JPEG-CNN.md) · [S057 Learning-in-the-Frequency-Domain](../../../../../MLLM/wiki/papers/vision/representation/Learning-in-the-Frequency-Domain.md) · [S058 RGB-No-More](../../../../../MLLM/wiki/papers/vision/representation/RGB-No-More.md) · [S059 DCFormer](../../../../../MLLM/wiki/papers/vision/representation/DCFormer.md) · [S060 DocPedia](../../../../../MLLM/wiki/papers/architecture/visual-interfaces/DocPedia.md)
- [S061 DynamicViT](../../../../../MLLM/wiki/papers/vision/representation/DynamicViT.md) · [S062 TokenLearner](../../../../../MLLM/wiki/papers/vision/representation/TokenLearner.md) · [S063 QuadTree-Attention](../../../../../MLLM/wiki/papers/vision/representation/QuadTree-Attention.md) · [S064 Dynamic-Grained-Encoder](../../../../../MLLM/wiki/papers/vision/representation/Dynamic-Grained-Encoder.md)
- [S065 WaveCNet](../../../../../MLLM/wiki/papers/vision/representation/WaveCNet.md) · [S066 DCT-Mask](../../../../../MLLM/wiki/papers/vision/representation/DCT-Mask.md) · [S067 Frequency-Aware-Token-Reduction](../../../../../MLLM/wiki/papers/vision/representation/Frequency-Aware-Token-Reduction.md)

复用 [S078 Wave-ViT](../../../../../MLLM/wiki/papers/vision/representation/Wave-ViT.md) 和 [S082 LLaVA-UHD](../../../../../MLLM/wiki/papers/architecture/visual-interfaces/LLaVA-UHD.md)。方向 1 同时复用上列 S061 与 S062。各论文均只有一份登记身份。

S068 *Saliency enabled compression in JPEG framework*（IET Image Processing，2018）已在[出版商正文](https://doi.org/10.1049/iet-ipr.2017.0554)核对 §§2–5 与表2。出版商原件及作者公开稿下载均未取得可归档字节，出现 HTTP 403、TLS 连接失败或超时。按库规保留 `unread / pending` 和空原件清单。取得正式 PDF、作者存档稿或可保全的出版商正文后可续办。

共享主题见[分辨率与 token 预算](../../../../../MLLM/wiki/vision/Resolution-and-Token-Budget.md)。S063 归档固定 arXiv v2，其 PDF 标注 ICLR 2022 发表；OpenReview 副本未做字节比对。

## 筛选时的身份与版本


2026-12-02 初次核对时，MLLM 的 source-registry.json 与 wiki/index.md 各含 S001–S055，ID 集合一致。SHA-256 分别为 `65523a264f9d47658441995482d7c65d15944d5849b7268686bf0ec017ce7ce7`、`f517760a7cea2879785c9c19d264f73de468a9ab3e428eafc581afbb8def7350`。以下 15 项均按题名、作者、官方身份/DOI/arXiv、版本与别名递归排重，当时均无唯一来源页。LLaVA-UHD 有 S001 背景转述，LLaVA-1.5、NeXT 与 UHD 属不同来源。用户随后授权本路正式入库，动笔前复读实时 registry，跨路线同一来源采用单一 ID 和写者。

| 正式题名与作者 | 标识与版本 | 建议归属、选择理由 |
|---|---|---|
| [Faster Neural Networks Straight from JPEG](https://papers.neurips.cc/paper/2018/file/7af6266cc52234b5aa339b16695f7fc4-Paper.pdf) · Lionel Gueguen, Alex Sergeev, Ben Kadlec, Rosanne Liu, Jason Yosinski | `neurips:7af6266cc52234b5aa339b16695f7fc4`；NeurIPS 2018，早期 ICLR workshop（OpenReview S1ry6Y1vG，署名有变化）同工作；DOI 未确认 | vision/representation · 压缩域 CNN 的预载测速 |
| [Learning in the Frequency Domain](https://openaccess.thecvf.com/content_CVPR_2020/papers/Xu_Learning_in_the_Frequency_Domain_CVPR_2020_paper.pdf) · Kai Xu, Minghai Qin, Fei Sun, Yuhao Wang, Yen-Kuang Chen, Fengbo Ren | `arxiv:2002.12416`；CVPR 2020，v4，DOI 10.1109/CVPR42600.2020.00181；24S/24D 为配置 | vision/representation · 统一频带与源像素分辨率 |
| [RGB No More: Minimally-Decoded JPEG Vision Transformers](https://openaccess.thecvf.com/content/CVPR2023/papers/Park_RGB_No_More_Minimally-Decoded_JPEG_Vision_Transformers_CVPR_2023_paper.pdf) · Jeongsoo Park, Justin Johnson | `arxiv:2211.16421`；CVPR 2023，v2；JPEG-Ti/S | vision/representation · 已有 JPEG 的块到原生 patch 接口 |
| [Discrete Cosin TransFormer: Image Modeling From Frequency Domain](https://openaccess.thecvf.com/content/WACV2023/papers/Li_Discrete_Cosin_TransFormer_Image_Modeling_From_Frequency_Domain_WACV_2023_paper.pdf) · Xinyu Li, Yanyi Zhang, Jianbo Yuan, Hanlin Lu, Yibo Zhu | `doi:10.1109/WACV56688.2023.00543`；WACV 2023，正式题名保留 Cosin；与 DctViT 不同 | vision/representation · 块大小、阶数与同算量空域对照 |
| [Wave-ViT: Unifying Wavelet and Transformers for Visual Representation Learning](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136850324.pdf) · Ting Yao, Yingwei Pan, Yehao Li, Chong-Wah Ngo, Tao Mei | `arxiv:2207.04978`；ECCV 2022，v1，DOI 10.1007/978-3-031-19806-9_19 | vision/representation · 子带移入通道后 KV 再降采样 |
| [DocPedia: unleashing the power of large multimodal model in the frequency domain for versatile document understanding](https://scis.scichina.com/en/2024/220106.pdf) · Hao Feng, Qi Liu, Hao Liu, Jingqun Tang, Wengang Zhou, Houqiang Li, Can Huang | `arxiv:2311.11810`；SCIS 67, 220106 (2024)，v4，DOI 10.1007/s11432-024-4250-y | architecture/visual-interfaces · 文档任务等槽与等像素两组对照 |
| [LLaVA-UHD: An LMM Perceiving Any Aspect Ratio and High-Resolution Images](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11080.pdf) · Zonghao Guo, Ruyi Xu, Yuan Yao, Junbo Cui, Zanlin Ni, Chunjiang Ge, Tat-Seng Chua, Zhiyuan Liu, Gao Huang | `arxiv:2403.11703`；ECCV 2024，DOI 10.1007/978-3-031-73010-8_23，v1 的作者顺序及名单有变化；与续作分开 | architecture/visual-interfaces · 高分原图分片后共享重采样 |
| [DynamicViT: Efficient Vision Transformers with Dynamic Token Sparsification](https://proceedings.neurips.cc/paper/2021/file/747d3443e319a22747fbb873e8b2f9f2-Paper.pdf) · Yongming Rao, Wenliang Zhao, Benlin Liu, Jiwen Lu, Jie Zhou, Cho-Jui Hsieh | `arxiv:2106.02034`；NeurIPS 2021，v2；T-PAMI 扩展 2207.01580 本次单列版本关系 | vision/representation · 逐层路由与物理行数 |
| [TokenLearner: Adaptive Space-Time Tokenization for Videos](https://proceedings.neurips.cc/paper_files/paper/2021/file/6a30e32e56fce5cf381895dfe6ca7b6f-Paper.pdf) · Michael S. Ryoo, AJ Piergiovanni, Anurag Arnab, Mostafa Dehghani, Anelia Angelova | `arxiv:2106.11297`；NeurIPS 2021，arXiv v4 题名 What Can 8 Learned Tokens Do for Images and Videos? | vision/representation · 软掩码池化的祖先算子 |
| [QuadTree Attention for Vision Transformers](https://openreview.net/pdf?id=fR-EnKWL_Zb) · Shitao Tang, Jiahui Zhang, Siyu Zhu, Ping Tan | `arxiv:2201.02767`；ICLR 2022，v2，OpenReview fR-EnKWL_Zb | vision/representation · 注意力边稀疏与输出槽区别 |
| [Dynamic Grained Encoder for Vision Transformers](https://proceedings.neurips.cc/paper_files/paper/2021/file/2d969e2cee8cfa07ce7ca0bb13c7a36d-Paper.pdf) · Lin Song, Songyang Zhang, Songtao Liu, Zeming Li, Xuming He, Hongbin Sun, Jian Sun, Nanning Zheng | `arxiv:2301.03831`；NeurIPS 2021，v1 于2023补登；DGE / vtpack | vision/representation · 可变 query 密度与重排 |
| [Wavelet Integrated CNNs for Noise-Robust Image Classification](https://openaccess.thecvf.com/content_CVPR_2020/papers/Li_Wavelet_Integrated_CNNs_for_Noise-Robust_Image_Classification_CVPR_2020_paper.pdf) · Qiufu Li, Linlin Shen, Sheng Guo, Zhihui Lai | `arxiv:2005.03337`；CVPR 2020，v2；WaveCNet 扩展 2107.13335 同谱系 | vision/representation · 子带、噪声与丢高频的条件 |
| [DCT-Mask: Discrete Cosine Transform Mask Representation for Instance Segmentation](https://arxiv.org/pdf/2011.09876v3) · Xing Shen, Jirui Yang, Chunbo Wei, Bing Deng, Jianqiang Huang, Xiansheng Hua, Xiaoliang Cheng, Kewei Liang | `arxiv:2011.09876`；CVPR 2021，v3；Xian-Sheng Hua / Xiansheng Hua 为不同版本拼法；DCT-Mask R-CNN | vision/representation · 输出端 ROI 形状与阶数 |
| [Frequency-Aware Token Reduction for Efficient Vision Transformer](https://papers.neurips.cc/paper_files/paper/2025/file/30e15e5941ae0cdab7ef58cc8d59a4ca-Paper-Conference.pdf) · Dong-Jae Lee, Jiwan Hur, Jaehyun Choi, Jaemyung Yu, Junmo Kim | `arxiv:2511.21477`；NeurIPS 2025，v1，DOI 10.52202/085713-1144 | vision/representation · 空间 DC 与显著原 token 对照 |
| [Saliency enabled compression in JPEG framework](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/iet-ipr.2017.0554) · Kumar Rahul, Anil Kumar Tiwari | `doi:10.1049/iet-ipr.2017.0554`；IET Image Processing 12(7), 1142–1149 (2018)，DOI 年段为2017 | vision/representation · 自适应量化的历史先例 |

PDF、题名页和出版记录优先保全。首十项回答核心机制，后五项补充可变粒度、噪声和输出端边界；两批均进入本次授权范围。版本差异尤其影响 UHD：会议版 672×1008/8项任务/+5.7 TextVQA，早期作者稿 672×1088/9项/+6.4，不合并数字。
## 2026-12-02 正式认领

用户授权三路分别入库；实时来源登记是 ID 与所有权依据。本路在共享互斥体内重读登记后认领 S056–S068，由同一执行者处理原件和来源页。另两篇采用方向3已认领的 S078 Wave-ViT、S082 初代 LLaVA-UHD。与方向1重合的 DynamicViT、TokenLearner 分别只用本路 S061、S062。文件写入、完成状态和 ID 分配分别验收。最终结果见 [权威状态](../history/versions/STATUS.md)。
