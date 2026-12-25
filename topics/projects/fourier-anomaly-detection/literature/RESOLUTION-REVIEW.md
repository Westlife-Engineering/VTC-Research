# 高清工业图像进入模型后，还剩多少细节？

**工业异常检测的输入分辨率、特征网格与推理代价**　｜　2026-12-25　｜　Tier 1 文献研究 · Tier 2 静态代码核查

[核心结论](#part1) · [输入总表](#part2) · [代码链路](#part3) · [两库专项](#part4) · [分辨率消融](#part5) · [计算代价](#part6) · [实验建议](#part7) · [版本与复查](#audit)

<a id="part1"></a>

## Part 1　核心结论与建议

**保留 672² 作为历史对照。主实验增加一个同样花 576 个合并后视觉位置、保持宽高比的版本。** 对 4224×1056 的 Sheet Metal，这个版本是 1344×336。只换这一步，就能在相同 ViT patch 数、相同 LLM 视觉长度下，比较两种采样几何对划痕识别的影响。再增加视觉预算，才容易分清收益来自几何还是细节。

| 决策 | 证据与判断 |
|---|---|
| 领域里常见的实际尺寸 | 本次定向样本中，经典整图 CNN 多为 224–320，DINO/CLIP 和工业多模态模型多在 336–518，另有短边 672、方形 768、报警后短边 896。高分辨率专项常先在原图取窗，再把每窗缩到 448–518。见[总表](#part2)。 |
| 真正用原图的有多少 | 总表中 18 条选定的可追踪路径里，1 条明确按文件原宽高整图编码，即 FCA 的原图配置，限纹理数据。另有 3 条直接在原图切窗再缩块，HiAD 在指定高清画布上切块。样本由研究问题筛选，不能估计全领域占比。 |
| 672² 在什么位置 | 单张已有 45.16 万像素，比 448² 多 125%，比 518² 多约 68%。它落在常见整图预算的较高端，但仅有 Sheet Metal 原始像素数的 10.12%。同一个 672，AnomalyDINO 对长图按短边定标，Qwen 历史路径固定成正方形，成本差异很大。 |
| MVTec AD 2 要不要上原图 | **保留原始文件，安排近原尺寸对照，先测等比和半宽半高。** 原论文 PatchCore 私测 AU-PRO@5% 在 256²、512²、半宽半高为 28.8、41.9、62.3。Sheet Metal 单类为 15.2、27.3、72.4。最后一步同时改变了非方图比例和像素数。全尺寸相对半尺寸的增益仍待测。 |
| Real-IAD 用哪个版本 | **主线用 1024 包，Raw 只做同工件同视角配对。** 官方 UniAD 代码读 1024 再缩至 224，Dinomaly 读 1024 再缩裁至 392。HiAD 用 Raw 的三个小缺陷类、仅俯视、统一 2048²。现有对照支持优先测这三个类，尚不足以支持全库切 Raw。 |
| 最值得借鉴的实现 | 用 [ISVL 与 RoBiS](#tiles) 检查长条图覆盖，用 [HiAD](#hiad) 建全覆盖多尺度参照，用 [AnomalyDINO 和选择性复看](#bank) 研究正常库开销。对前置筛选，先统计被选区域漏掉了多少完整缺陷。后置压缩单独看 prefill、解码与端到端节省。 |

**读表约定。** 宽×高，方图简写为边长²。代码表中的尺寸来自静态追踪，网格、面积和代价单位由源码参数推算。图像级写 I，像素级写 P。AP 是平均精确率，AU-PRO@5% 和 @30% 分别把区域重叠曲线积分到误报率 0.05 和 0.30。所有百分制性能数字按各自来源保留口径。以下命令与参数均为 `unverified`，本次未运行模型、建库或训练。

<a id="part2"></a>

## Part 2　主流方法真实输入分辨率总表

证据等级评的是**这一行对应的公开配置**。A 表示官方命令、配置、变换、模型入口足以静态定尺寸。B 表示核到了官方核心代码，历史命令、依赖、配置分支或结果归属还有缺口。C 为论文或第三方。D 为未确认线索。A 也不溯及未归档的历史运行。代码链接中的长哈希为所核版本。

下表按每条代表路径计一次。只统计 01–18，优先选择可以辨认取图几何和编码尺寸的公开程序，跨数据集复用同一入口只计一次。02 等编号是表内索引。M 表示 MVTec AD，V 表示 VisA，A2 表示 MVTec AD 2，R 表示 Real-IAD。M 与 V 原图因类别而异，[Real-IAD 论文表 1](https://arxiv.org/html/2403.12580v1#S3.T1) 给出的代表尺度分别为 700–1024 和 960–1562，具体输入以文件头为准。

| # | 方法、年份与主干 | 数据与文件来源 | 解码后的几何操作 | 单次编码输入 → 局部网格或语言位置 | 核查结果及依据 |
|---|---|---|---|---|---|
| 01 | PatchCore 2022 · WRN50 | M 正常训练集 | 短边 256，中心裁 | 224² → 28²、14² | A · [基础命令](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/README.md#L26-L30)，另有 320 |
| 02 | RD4AD 2022 · WRN50 | M | 直接正方形，同尺寸中裁 | 256² → 64²、32²、16² | A · [固定入口](https://github.com/hq-deng/RD4AD/blob/6554076872c65f8784f6ece8cfb39ce77e1aee12/main.py#L61-L86) |
| 03 | SimpleNet 2023 · WRN50 | M | 短边 329，中裁 | 288² → 36²、18² | B · [脚本](https://github.com/DonaldRR/SimpleNet/blob/351a2b8d4e8cfc944dbccbf9bc6ceda930c6f26b/run.sh#L12-L30) 与论文 224 冲突 |
| 04 | UniAD 的 Real-IAD 官方基线 2024 · EfficientNet-B4 | R 1024 | 全图拉方 | 224² → 14² | B · [配置](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/experiments/RealIAD-full/config.yaml#L84-L88) 与论文 256 冲突 |
| 05 | AnomalyGPT 2024 · ImageBind-Huge | M CLI | 短边 224，中裁 | 224² → 16²，另取全局向量 | B · [CLI 与网页不同](https://github.com/CASIA-LMC-Lab/AnomalyGPT/blob/f21c51b93de1094440172051e48f114fb630a389/code/model/ImageBind/data.py#L79-L130) |
| 06 | MMAD LLaVA-NeXT-34B 2025 · CLIP-L/14 | MMAD 文件 | 长边 512 JPEG，再短边 336，中裁 | 336² → 24² | B · [标准 processor 分支](https://github.com/jam-cc/MMAD/blob/88870f725f18c37b054b28f123d0f368fe29c1ba/evaluation/examples/LLaVA_Query/llava_query.py#L223-L263) |
| 07 | Dinomaly 2025 · DINOv2-B/14-reg | R 1024 | 448²，中裁 | 392² → 28² → 评分 256² | A · [作者脚本](https://github.com/guojiajeremy/Dinomaly/blob/a61959d3d0e53aa8f3002f7788427aa27d4ecdd2/dinomaly_realiad_uni.py#L69-L106) |
| 08 | AnomalyDINO 2025 · DINOv2-S/14 | M、V | 短边 448，右下裁齐 14 | 短边 448 → 短轴 32 格 | B · [另有 672](https://github.com/dammsi/AnomalyDINO/blob/f2ff08e94a8c760e15f72a338c668e0ee52001f2/src/backbones.py#L93-L133) |
| 09 | MMAD InternVL2 2025 | MMAD 文件 | 强制单块，拉方 | 448² → 32² → 256 | B · [覆盖 max_num](https://github.com/jam-cc/MMAD/blob/88870f725f18c37b054b28f123d0f368fe29c1ba/evaluation/examples/Transformers/internvl_query.py#L127-L146) |
| 10 | MMAD Qwen-VL-Chat 2025 | MMAD 文件 | 原路径交模型，拉方 | 448² → 32² → 256 个查询向量 | B · [调用](https://github.com/jam-cc/MMAD/blob/88870f725f18c37b054b28f123d0f368fe29c1ba/evaluation/examples/Transformers/qwen_query.py#L68-L124) |
| 11 | ReinADNet 2025 · WRN50 | ReinAD | 短边 512，中裁 | 512² → 128² 等 | B · [入口](https://github.com/MUI2234/ReinAD/blob/4eb5bffe07366dde96b92614202f5b0d01ee7108/test.py#L100-L109)，图分聚合有分歧 |
| 12 | AnomalyCLIP 2024 · CLIP-L/14 | M、V | 518²，同尺寸中裁 | 518² → 37² | A · [修订脚本](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/test.sh#L14-L17)，模型名含 336 |
| 13 | AnomalyVFM 2026 · RADIO-L/16 | R 单视角，包未锁 | 直接拉方 | 768² → 48² → 96² | B · [主分支](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/test.py#L382-L428) |
| 14 | FCA 2024 · WRN50 | M 五纹理类 840²–1024² | 保留文件尺寸 | 原图 → 105²–128² | A · [9×9 在特征上](https://github.com/TArdelean/AnomalyLocalizationFCA/blob/afe8326790de30f33cf0e91db7c099bdc6608a84/README.md#L33-L45) |
| 15 | ISVL 2025 · DINOv2-L/14-reg | A2 Sheet Metal | 原图 8×2 均分，每块 528² | 16×448² → 每块 32² | B · [按类别分路](https://github.com/ISVL119/isvl/blob/a7e52877b466935551c21bdfbb275cf3f305eeec/1_image_splitter.py#L287-L325) |
| 16 | RoBiS 2025 · DINOv2-B/14-reg | A2 八类 | 原图 1024 窗，零补边 | 每窗 518² → 37² | A · [公开测试命令](https://github.com/HUST-SLOW/RoBiS/blob/c318cf430eaaea6e6f51783a0321d755dd79600c/scripts/robis.sh#L7-L13)，私测成绩另列 |
| 17 | ISVL++ 2026 · DINOv3-H+/16 | A2 八类 | 原图 1024 窗，末窗贴边 | 每窗 512² → 32² | B · [448 参数未裁图](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/mvtec2_dataset.py#L272-L296) |
| 18 | HiAD 2025/26 · PatchCore | MVTec-2K，另查 R 三类 Raw | 2048² 画布，局部、上下文和缩略图 | 每视图 512² → 64²、32² | B · [可核默认命令](https://github.com/cnulab/HiAD/blob/785c3cded86ca2b534b08e3818c3f54d715a274c/runs/run_patchcore.py#L25-L45)，逐表命令未锁 |

**如何数。** 01–13 是常规整图缩放或裁剪，按最终边长或规定短边分组，224–320 有 5 条，336–392 有 2 条，448–518 有 5 条，768 有 1 条。14 保留整图，15–17 在源坐标取窗，18 用多尺度画布。672 是 08 的另一个设定，未重复计。后文的动态封顶、触发式二次编码、论文对照和其他脚本单独讨论，均不改变这个分母。整图原尺寸、原图取局部后缩放、从高清文件读图后全局下采样分别回答不同问题。

<a id="part3"></a>

## Part 3　沿代码追到模型与评分器

### 3.1　经典路径，缩放、裁边和评分网格

**PatchCore**　Roth 等，[Towards Total Recall in Industrial Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf#page=5)，CVPR 2022，PDF p.5 §4.1。论文的 256² → 224² 在方图上成立。[sample_training.sh](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/sample_training.sh#L6-L27) 指定 WRN50、layer2/3、邻域 3、最近邻 1、近似贪心抽库。`--resize 256 --imagesize 224` 在 [MVTecDataset](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/src/patchcore/datasets/mvtec.py#L74-L104) 中实际是 PIL RGB → 整数 Resize 定短边 → 中心裁。正常库与查询共用几何，mask 同裁。若把 4∶1 长图送进这段代码，会得到 1024×256，再保留中心 224²，只看原宽的 21.875%、原面积的 19.14%。这是几何推演。

[特征抽取和对齐](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/src/patchcore/patchcore.py#L91-L144) 将 14² 粗层邻域对齐到 28²。[最近邻距离](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/src/patchcore/patchcore.py#L203-L226) 形成 784 个分数，[RescaleSegmentor](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/src/patchcore/common.py#L185-L208) 双线性升到裁后尺寸并高斯平滑 σ=4。[评估脚本](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/bin/load_and_evaluate_patchcore.py#L149-L169) 和 [指标函数](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/src/patchcore/metrics.py#L28-L53) 对图、像素分别算 AUROC。mask 的 Resize 未指定最近邻，转整数时软边可能损失。另一个 366→320 处方有 40²/20² 两层，WRN50 建库比例也从 10% 改到 1%，两套发布结果不用于估计纯分辨率效应。

**RD4AD 与 RD++**　Deng、Li，[Anomaly Detection via Reverse Distillation From One-Class Embedding](https://openaccess.thecvf.com/content/CVPR2022/papers/Deng_Anomaly_Detection_via_Reverse_Distillation_From_One-Class_Embedding_CVPR_2022_paper.pdf#page=6)，CVPR 2022，pp.6–7，印刷 9742–9743。`python main.py` 将 256 传两次，[RGB 和 GT](https://github.com/hq-deng/RD4AD/blob/6554076872c65f8784f6ece8cfb39ce77e1aee12/dataset.py#L9-L23) 均缩方，等大中裁不丢边。[WRN 输出](https://github.com/hq-deng/RD4AD/blob/6554076872c65f8784f6ece8cfb39ce77e1aee12/resnet.py#L233-L246) 是前三尺度，[测试](https://github.com/hq-deng/RD4AD/blob/6554076872c65f8784f6ece8cfb39ce77e1aee12/test.py#L25-L107) 逐尺度取 1−cos，双线性升到 256² 后相加、σ4 平滑，GT 阈值 0.5，图分取最大。第四层虽有计算，未作为第四张评分图。Tien 等 [Revisiting Reverse Distillation for Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2023/papers/Tien_Revisiting_Reverse_Distillation_for_Anomaly_Detection_CVPR_2023_paper.pdf#page=6)，CVPR 2023，§4.2，B。[inference.py](https://github.com/tientrandinh/Revisiting-Reverse-Distillation/blob/7f2ceb7c87e602617b8600e1a498f7ef7f5247d6/inference.py#L25-L35) 的 `--image_size` 默认 256。[训练](https://github.com/tientrandinh/Revisiting-Reverse-Distillation/blob/7f2ceb7c87e602617b8600e1a498f7ef7f5247d6/dataset/dataset.py#L32-L72) 与[测试](https://github.com/tientrandinh/Revisiting-Reverse-Distillation/blob/7f2ceb7c87e602617b8600e1a498f7ef7f5247d6/dataset/dataset.py#L120-L139) 的 RGB 都写死 OpenCV 256²。单改命令行会让 mask 尺寸和 RGB 有分离风险。

**SimpleNet**　Liu 等，[SimpleNet: A Simple Network for Image Anomaly Detection and Localization](https://openaccess.thecvf.com/content/CVPR2023/papers/Liu_SimpleNet_A_Simple_Network_for_Image_Anomaly_Detection_and_Localization_CVPR_2023_paper.pdf#page=5)，CVPR 2023，p.5，印刷 20406，§4.1。论文给 256→224、无增强。[bash run.sh](https://github.com/DonaldRR/SimpleNet/blob/351a2b8d4e8cfc944dbccbf9bc6ceda930c6f26b/run.sh#L12-L30) 传 329→288。[Dataset](https://github.com/DonaldRR/SimpleNet/blob/351a2b8d4e8cfc944dbccbf9bc6ceda930c6f26b/datasets/mvtec.py#L84-L122) 按短边缩放、中裁，mask 同几何。[特征](https://github.com/DonaldRR/SimpleNet/blob/351a2b8d4e8cfc944dbccbf9bc6ceda930c6f26b/simplenet.py#L228-L286) 将 layer3 对齐到 layer2，[判别器](https://github.com/DonaldRR/SimpleNet/blob/351a2b8d4e8cfc944dbccbf9bc6ceda930c6f26b/simplenet.py#L586-L612) 取负分并还原空间图，[上采样和平滑](https://github.com/DonaldRR/SimpleNet/blob/351a2b8d4e8cfc944dbccbf9bc6ceda930c6f26b/common.py#L77-L120) 输出裁后大小。两种口径分别对应 784 和 1296 个局部分数。未找到将刊版每张表绑定到该脚本的历史日志。

| 追加核查，未计入 18 行 | 输入与评分路径 | 来源和等级 |
|---|---|---|
| PaDiM，Defard 等，ICPR Workshops 论文集 2021 | M 短边/缩放名义值 256 后中裁 224，热图双三次恢复、σ4。随机裁 224 和 ±10° 属于错位专项 Rd-MVTec | C · [PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization，v1 §IV-B](https://arxiv.org/html/2011.08785v1#S4.SS2)，未锁官方实现 |
| FastFlow，Yu 等，2021 预印本 | ResNet18/WRN50 用 256² 三尺度，DeiT 384² 第 7 块 24²，CaiT 448² 第 40 块 28² | C · [FastFlow: Unsupervised Anomaly Detection and Localization via 2D Normalizing Flows，v2 §4.7 表 6](https://arxiv.org/html/2111.07677v2#S4.T6)，骨干也变了 |
| UniAD，You 等，NeurIPS 2022 | M 用 224²，RGB 双线性，GT 最近邻，融合步长 16，14² 差值再上采样 | A · [A Unified Model for Multi-class Anomaly Detection](https://arxiv.org/abs/2206.03687)，[配置](https://github.com/zhiyuanyou/UniAD/blob/a5b9d9d20c2aae680fa00fe5088616b611e05f3c/experiments/MVTec-AD/config.yaml#L20-L101) · [变换](https://github.com/zhiyuanyou/UniAD/blob/a5b9d9d20c2aae680fa00fe5088616b611e05f3c/datasets/base_dataset.py#L51-L63) · [重建](https://github.com/zhiyuanyou/UniAD/blob/a5b9d9d20c2aae680fa00fe5088616b611e05f3c/models/reconstructions/uniad.py#L35-L75) · [评估](https://github.com/zhiyuanyou/UniAD/blob/a5b9d9d20c2aae680fa00fe5088616b611e05f3c/tools/train_val.py#L267-L307) |
| DeSTSeg，Zhang 等，CVPR 2023 | `python eval.py --gpu_id 0 --num_workers 16`，正方 256，RGB/GT 双线性，GT 再阈值，学生教师 64²、32²、16²，融合到 64² 后升 256。训练有按类旋转及合成 | A · [DeSTSeg: Segmentation Guided Denoising Student-Teacher for Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2023/papers/Zhang_DeSTSeg_Segmentation_Guided_Denoising_Student-Teacher_for_Anomaly_Detection_CVPR_2023_paper.pdf)，[常量](https://github.com/apple-aiml-research/ml-destseg/blob/f168ba576e0a917ae5e037b677e7d37b741ea3d8/constant.py#L18) · [数据](https://github.com/apple-aiml-research/ml-destseg/blob/f168ba576e0a917ae5e037b677e7d37b741ea3d8/data/mvtec_dataset.py#L35-L100) · [融合](https://github.com/apple-aiml-research/ml-destseg/blob/f168ba576e0a917ae5e037b677e7d37b741ea3d8/model/destseg.py#L94-L157) · [评价](https://github.com/apple-aiml-research/ml-destseg/blob/f168ba576e0a917ae5e037b677e7d37b741ea3d8/eval.py#L44-L84) |
| EfficientAD，Batzner、Heckler、König，WACV 2024 | M、V、LOCO 工业图缩方 256。PDN 关闭 padding 后评分格 56²，带 padding 的设计为 64²。512² 另见教师蒸馏。第三方补四格再双线性回 GT | C · [EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies，v3 技术附录表 6–8](https://arxiv.org/html/2303.14535v3) · [第三方 PDN](https://github.com/nelson1425/EfficientAD/blob/fcab5146f84ae17597044ad5ddf1656ccf805401/common.py#L64-L101) · [第三方推理](https://github.com/nelson1425/EfficientAD/blob/fcab5146f84ae17597044ad5ddf1656ccf805401/efficientad.py#L262-L316) |

### 3.2　保留源图、插值位置编码和图内窗口

**FCA，零样本原图特例。** Ardelean、Weyrich，[High-Fidelity Zero-Shot Texture Anomaly Localization Using Feature Correspondence Analysis](https://openaccess.thecvf.com/content/WACV2024/papers/Ardelean_High-Fidelity_Zero-Shot_Texture_Anomaly_Localization_Using_Feature_Correspondence_Analysis_WACV_2024_paper.pdf#page=5)，WACV 2024，pp.5–7，§3.4、§4.1、表 3–5。`python main.py dataset=mvtec fe=wide sc=fca image_size=original tile_size=[9,9]` → [读取原图](https://github.com/TArdelean/AnomalyLocalizationFCA/blob/afe8326790de30f33cf0e91db7c099bdc6608a84/op_utils.py#L28-L41)（同尺寸插值）→ [WRN50 截至 layer2](https://github.com/TArdelean/AnomalyLocalizationFCA/blob/afe8326790de30f33cf0e91db7c099bdc6608a84/feature_extractors.py#L90-L99) → [在同图特征上统计、滑动、折回](https://github.com/TArdelean/AnomalyLocalizationFCA/blob/afe8326790de30f33cf0e91db7c099bdc6608a84/sc_methods.py#L83-L144)。9×9 的单位是 stride 8 特征格。1024² 文件编码为 128²×512，WFT 512² 为 64²。无参考库。[评价](https://github.com/TArdelean/AnomalyLocalizationFCA/blob/afe8326790de30f33cf0e91db7c099bdc6608a84/evaluation/evaluate_experiment.py#L157-L209) 把低格热图插值到 GT，再共同去边，[M 配置](https://github.com/TArdelean/AnomalyLocalizationFCA/blob/afe8326790de30f33cf0e91db7c099bdc6608a84/conf/dataset/mvtec.yaml#L3-L7) 每边去 100，WFT 去 50。保留源图编码仍可能排除边缘评分。原实现 `fold` 用方形输出，长图移植先核高宽。

**AnomalyCLIP，零样本跨域。** Zhou 等，[AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection](https://arxiv.org/html/2310.18961v12)，ICLR 2024，修订稿附录 B/C。[脚本](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/test.sh#L14-L36) 传 `--features_list 24 --image_size 518`，[test.py](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/test.py#L31-L48) 加载 `ViT-L/14@336px` 并采用[自定义变换](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/utils.py#L14-L24)。RGB 双三次缩方、同大中裁，GT 也缩放，阈值 0.5。[视觉塔](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/AnomalyCLIP_lib/AnomalyCLIP.py#L326-L372) 的卷积实际产出 37²，24² 预训练位置参数双线性插值到 37²。[去 CLS、还原到 518、σ4、分类与定位评分](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/test.py#L80-L146)。[作者修订说明](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/README.md#L7-L15) 涉及多层输出问题，表内 A 指现行脚本。

**WinCLIP，两个尺度的窗口。** Jeong 等，[WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_CVPR_2023_supplemental.pdf#page=2)，CVPR 2023，补充 p.2 §B，C。VisA 沿长轴滑动边长等于短边的正方窗，步长至多 0.8 倍短边，分别编码到 240²，跨窗取平均。每块 ViT-B/16+ 有 15² 格，内部还有 2×2、3×3 patch 窗口，另取全局 CLS。Few-shot 利用正常特征。若长宽比正好 4，端点都覆盖且取最大步长，至少 5 窗、288,000 像素、1125 个基础格，内部窗口计算另计。

**AnomalyVFM，像素评分另降一档。** Fučka、Zavrtanik、Skočaj，[AnomalyVFM – Transforming Vision Foundation Models into Zero-Shot Anomaly Detectors](https://arxiv.org/html/2601.20524v2)，CVPR 2026，§5.2。公开 [RADIOv2.5-L](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/models/radio.py#L12-L42) 取 768²，patch 16，[测试入口](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/test.py#L382-L428) 构造 48² 特征、一级上采样和 96² GT，[图分来自 summary，预测 mask 单独对齐](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/test.py#L186-L215)。[Real-IAD](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/datasets/real_iad.py#L19-L47) 用单视角 JSON，未由目录锁死文件包。[作者说明](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/README.md#L235-L259) 公开结果与论文有差异，[其他主干训练命令](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/README.md#L297-L306) 还用 672。零样本指目标域未提供正常参考，模型经历过跨域训练。

<a id="bank"></a>

### 3.3　Few-shot 正常库与选择性高清复看

**AnomalyDINO。** Damm 等，[AnomalyDINO: Boosting Patch-Based Few-Shot Anomaly Detection with DINOv2](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf)，WACV 2025，表 2–3、图 3。[作者命令](https://github.com/dammsi/AnomalyDINO/blob/f2ff08e94a8c760e15f72a338c668e0ee52001f2/README.md#L43-L62) 取 1/2/4/8/16-shot、三个 seed，`--preprocess agnostic`。[入口](https://github.com/dammsi/AnomalyDINO/blob/f2ff08e94a8c760e15f72a338c668e0ee52001f2/run_anomalydino.py#L29-L69) 和 [backbone](https://github.com/dammsi/AnomalyDINO/blob/f2ff08e94a8c760e15f72a338c668e0ee52001f2/src/backbones.py#L93-L133) 让短边到 448 或 672，BICUBIC 后从右和下裁去不足 14 的余数，最多各 13 像素。方图 1024 或 2304 个末层 patch。4∶1 长图若按短边 672，则 2688×672、9216 格。Torch Hub 加载未锁历史 revision。

[正常图](https://github.com/dammsi/AnomalyDINO/blob/f2ff08e94a8c760e15f72a338c668e0ee52001f2/src/detection.py#L60-L112) 与[查询](https://github.com/dammsi/AnomalyDINO/blob/f2ff08e94a8c760e15f72a338c668e0ee52001f2/src/detection.py#L140-L191) 共用几何。正常端可旋转扩增，特征归一化后入 FAISS。前景掩码作用在编码后，影响检索规模。距离按掩码回填，图分用最高约 1% 均值。[定位图](https://github.com/dammsi/AnomalyDINO/blob/f2ff08e94a8c760e15f72a338c668e0ee52001f2/src/utils.py#L25-L30) 双线性回读取尺寸、σ4，[后评估](https://github.com/dammsi/AnomalyDINO/blob/f2ff08e94a8c760e15f72a338c668e0ee52001f2/src/post_eval.py#L304-L351) 用对应 GT 和 AU-PRO@30%。计时在 GPU 同步后止于检索与回填阶段，建库、落盘、恢复图和评分应另列。

**先报警再复看。** Chen、Yu，[Budgeted Memory Updates and Selective High-Resolution Refinement for Few-Shot Industrial Anomaly Detection](https://arxiv.org/pdf/2612.16943v1#page=3)，2026 预印本 v1，pp.3–6，图 1、3，表 1、3、4，B。仅 VisA 六类 960 张，未在 A2 验证。[正式命令](https://github.com/snowgoose1975/Few-Shot-Industrial-Visual-Anomaly-Detection/blob/3dbc6d749ec0aaf29782d47979c8e8489b889509/REPRODUCE.md#L32-L54) → [run_course_v2.sh](https://github.com/snowgoose1975/Few-Shot-Industrial-Visual-Anomaly-Detection/blob/3dbc6d749ec0aaf29782d47979c8e8489b889509/AnomalyDINO/tools/run_course_v2.sh#L29-L41) 选择 `threshold_iter --full-frame` 与 `--pixel-variant routed`，不能套用其他模式的固定触发率。

1. [三个短边共用支持集](https://github.com/snowgoose1975/Few-Shot-Industrial-Visual-Anomaly-Detection/blob/3dbc6d749ec0aaf29782d47979c8e8489b889509/AnomalyDINO/tools/run_adaptive_resolution.py#L390-L417)。先用 448 给全部查询打分，224 只核验低分候选正常图，最多每类每轮纳入 1 张，3 轮，每张 256 个描述符。
2. [更新 448 库并重评分](https://github.com/snowgoose1975/Few-Shot-Industrial-Visual-Anomaly-Detection/blob/3dbc6d749ec0aaf29782d47979c8e8489b889509/AnomalyDINO/tools/run_adaptive_resolution.py#L159-L263)。最终过阈的图才用原始支持库在短边 896 **整图再编码**，仅替换热图。[恢复和评价](https://github.com/snowgoose1975/Few-Shot-Industrial-Visual-Anomaly-Detection/blob/3dbc6d749ec0aaf29782d47979c8e8489b889509/AnomalyDINO/tools/run_adaptive_resolution.py#L443-L530) 保留 448 报警结果。若 448 漏报，896 没有机会纠正图级决策。
3. [作者逐档记录](https://github.com/snowgoose1975/Few-Shot-Industrial-Visual-Anomaly-Detection/blob/3dbc6d749ec0aaf29782d47979c8e8489b889509/reports/course_v2/admission_by_shot.csv#L1-L5) 中每档 2880 图次，1/2/4/8-shot 分别触发 1959/1498/1651/1684 次，即 68.02%/52.01%/57.33%/58.47%。1-shot 另有 103 次 224 核验。忽略末端对齐，平均查询面积约为单次 448 的 `1 + 4×1959/2880 + 0.25×103/2880 = 3.73` 倍，已经很接近每张直接做 896 的 4 倍，且需预建三套库。

**正常参考也可以显式成对输入。** Wang 等，[ReinAD: Towards Real-world Industrial Anomaly Detection with a Comprehensive Contrastive Dataset](https://papers.neurips.cc/paper_files/paper/2025/file/1bdcb065d40203a00bd39831153338bb-Paper-Datasets_and_Benchmarks_Track.pdf#page=7)，NeurIPS 2025 D&B，pp.7–8。ReinADNet 是参考对比检测器，测试库是 ReinAD。[1-shot 配置](https://github.com/MUI2234/ReinAD/blob/4eb5bffe07366dde96b92614202f5b0d01ee7108/test.py#L100-L109) → [测试图和 GT](https://github.com/MUI2234/ReinAD/blob/4eb5bffe07366dde96b92614202f5b0d01ee7108/datasets/ReinADtest.py#L55-L86) 与[参考特征](https://github.com/MUI2234/ReinAD/blob/4eb5bffe07366dde96b92614202f5b0d01ee7108/extract_ref_features.py#L112-L150) 短边 512、中裁 512，GT 最近邻。WRN 局部 128²/64²/32²，关系特征 64²/32²/16²，输出到 512²。论文图分用 max，[验证入口](https://github.com/MUI2234/ReinAD/blob/4eb5bffe07366dde96b92614202f5b0d01ee7108/validate.py#L79-L88) 却关闭 max，[聚合](https://github.com/MUI2234/ReinAD/blob/4eb5bffe07366dde96b92614202f5b0d01ee7108/utils.py#L129-L155) 取最高 20% 均值。表 5 两者 I-AUROC 为 71.2 和 68.0。同样输入下，评分器本身足以改变结论。

<a id="mllm"></a>

### 3.4　MMAD 的多图入口与 Qwen2.5-VL

Jiang 等，[MMAD: A Comprehensive Benchmark for Multimodal Large Language Models in Industrial Anomaly Detection](https://proceedings.iclr.cc/paper_files/paper/2025/file/d91ffbe9c126765755ff52d36b715683-Paper-Conference.pdf#page=7)，ICLR 2025，pp.7–8 §4.1、表 2–3。[会期附近使用说明](https://github.com/jam-cc/MMAD/blob/88870f725f18c37b054b28f123d0f368fe29c1ba/README.md#L66-L87) 和现行脚本需要分开读。刊版包括 Qwen-VL-Chat、InternVL2-8B/76B、LLaVA-NeXT-34B，1-shot 默认随机正常参考，1-shot+ 检索参考。[公开计分](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/helper/summary.py#L40-L120) 的异常判别对正常、异常两组平均，再按任务和数据源汇总。QA 题没有共同的像素热图评分步骤。

| 入口 | 真正送进视觉塔的路径 | 一张参考加一张查询，未计文字和通用分隔符 |
|---|---|---|
| InternVL2 | [dynamic_preprocess 与 load_image](https://github.com/jam-cc/MMAD/blob/88870f725f18c37b054b28f123d0f368fe29c1ba/evaluation/examples/Transformers/internvl_query.py#L63-L108) 默认最多 12 块，[实际调用](https://github.com/jam-cc/MMAD/blob/88870f725f18c37b054b28f123d0f368fe29c1ba/evaluation/examples/Transformers/internvl_query.py#L127-L146) 对每图写死 1。单块 448²，块数大于 1 才追加缩略图。README 例为 1B。参见 [1B pixel shuffle](https://huggingface.co/OpenGVLab/InternVL2-1B/blob/0d75ccd166b1d0b79446ae6c5d1a4a667f1e6187/modeling_internvl_chat.py)、[8B](https://huggingface.co/OpenGVLab/InternVL2-8B/blob/6fb9ad6924f69424e57fab2ab061d707688f0296/config.json)、[76B 配置](https://huggingface.co/OpenGVLab/InternVL2-Llama3-76B/blob/83e64d2bc2575f21a9e6093f6979c6111ef62b03/config.json) | 2×1024 patch，空间重排 0.5 后 2×256 行。附加专家图另算 |
| Qwen-VL-Chat | [wrapper](https://github.com/jam-cc/MMAD/blob/88870f725f18c37b054b28f123d0f368fe29c1ba/evaluation/examples/Transformers/qwen_query.py#L68-L124) 传路径，生成的 JPEG 变量未进该模型。[visual.py 的 encode](https://huggingface.co/Qwen/Qwen-VL-Chat/blob/f57cfbd358cb56b710d963669ad1bcfb44cdcdd8/visual.py#L336-L430) 和 [配置](https://huggingface.co/Qwen/Qwen-VL-Chat/blob/f57cfbd358cb56b710d963669ad1bcfb44cdcdd8/config.json) 指向 448² 双三次、patch14 | 2048 patch，Resampler 的学习查询合计 512 行。每行能聚合远处特征，不宜当成固定 2×2 邻域 |
| LLaVA-NeXT-34B | [共用 JPEG 函数](https://github.com/jam-cc/MMAD/blob/88870f725f18c37b054b28f123d0f368fe29c1ba/evaluation/examples/GPT4/gpt4v.py#L51-L72) 等比把长边改成 512，INTER_AREA，JPEG 后再 PIL。[脚本](https://github.com/jam-cc/MMAD/blob/88870f725f18c37b054b28f123d0f368fe29c1ba/evaluation/examples/LLaVA_Query/llava_query.py#L225-L263) 在无 forward 的 processor 上直接 preprocess。[模型配置](https://huggingface.co/liuhaotian/llava-v1.6-34b/blob/bcfd034baf2adae65c3230edb25777d7922a31ce/config.json) 虽有 AnyRes，[CLIP 配置](https://huggingface.co/openai/clip-vit-large-patch14-336/blob/a2ab452d41e630fda015a7ad3e9751aa74081239/preprocessor_config.json) 此路短边 336 再中裁 | [塔取 patch](https://github.com/LLaVA-VL/LLaVA-NeXT/blob/bce12e479bc4dfee2b9c50c88137b01ff51bd483/llava/model/multimodal_encoder/clip_encoder.py#L35-L79) 共 1152 个。[该上游单块 unpad 分支](https://github.com/LLaVA-VL/LLaVA-NeXT/blob/bce12e479bc4dfee2b9c50c88137b01ff51bd483/llava/model/llava_arch.py#L407-L412) 每图另有一个换行向量，合计 1154。论文环境未锁 |
| Qwen2.5-VL-7B | [2025-07-08 追加](https://github.com/jam-cc/MMAD/commit/08f81dd972a53bc698dee42fb49fc4349eefba73)。[消息](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/Transformers/qwen2_5_vl_query.py#L93-L134) 为每张图给路径。[先 utils 再 processor](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/Transformers/qwen2_5_vl_query.py#L49-L75)，[显式限额](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/Transformers/qwen2_5_vl_query.py#L137-L161) 每图 50,176–1,003,520 像素 | 合并后每图目标范围 64–1280，双图名义上限 2560，按每张实际形状相加。默认模型 ID 前缀与官方不同，且[导入 GPT4V](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/Transformers/qwen2_5_vl_query.py#L22-L26) 与公开 GPT4 目录不符，未验证命令可运行 |

**Qwen 的三层尺寸控制，MMAD 的 Qwen2.5-VL 增补入口为 B。** 以下用 Qwen/Qwen2.5-VL-7B-Instruct 的 [preprocessor_config.json](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/preprocessor_config.json)、[config.json](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/config.json) 与 Transformers v4.51.3 做静态示例。两个 JSON 均由链接所列的固定 revision 直接回读。视觉塔共 32 层，窗口边长 112，索引 7、15、23、31 用全局注意力。配置记录的 `transformers_version` 为 4.41.2，本文追踪的是 v4.51.3 实现，历史 MMAD 运行环境未锁定。

1. **调用者。** 已有实验 [E001 reshape](../../efficient-industrial-vtc/experiments/E001-lightweight-routing/ivt/route.py#L45-L52) 对常规臂先双三次缩至 672²，专门的 resize 臂按像素面积和原始比例各轴对齐 28。[prepare](../../efficient-industrial-vtc/experiments/E001-lightweight-routing/ivt/model.py#L77-L120) 直接把 PIL 列表交 processor，再从 `image_grid_thw` 读回实际长度并核对视觉向量。普通双图时参考也缩至 672²，[缩图双图对照](../../efficient-industrial-vtc/experiments/E001-lightweight-routing/ivt/ablate.py#L53-L82) 则固定参考 576 行。
2. **工具层。** 若使用 [qwen-vl-utils](https://github.com/QwenLM/Qwen3-VL/blob/96588727e44c78b25ba03ea03b8e12f7e64fd0da/qwen-vl-utils/src/qwen_vl_utils/vision_process.py#L56-L140)，`fetch_image` 按 `resized_height/width` 或像素上下限对齐。所核[默认值](https://github.com/QwenLM/Qwen3-VL/blob/96588727e44c78b25ba03ea03b8e12f7e64fd0da/qwen-vl-utils/src/qwen_vl_utils/vision_process.py#L25-L28) 为 4–16384 个单元。[Qwen3-VL 的说明](https://github.com/QwenLM/Qwen3-VL/blob/96588727e44c78b25ba03ea03b8e12f7e64fd0da/README.md#L424-L436) 要传 patch 16，对齐 32，已完成 resize 时建议关 processor 再缩放。Qwen2.5 用 14，对齐 28。应用层可以完全跳过 utils。
3. **HF 层。** 模型配置给 3136–12,845,056 像素，即 4–16384 个 28² 单元。[smart_resize](https://github.com/huggingface/transformers/blob/5f4ecf2d9f867a1255131d2461d75793c0cf1db2/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py#L56-L85) 函数签名中的 1280 只是独立默认值，[初始化](https://github.com/huggingface/transformers/blob/5f4ecf2d9f867a1255131d2461d75793c0cf1db2/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py#L132-L166) 和[实际调用](https://github.com/huggingface/transformers/blob/5f4ecf2d9f867a1255131d2461d75793c0cf1db2/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py#L247-L299) 会传生效配置。先四舍五入到 28 倍数，超上限时按面积平方根等比缩再向下取整，不足下限则反向并向上取整。真实长宽比有舍入误差。先经过工具层时，要从它的输出再算一次。

静图时间维补齐到 2 帧组成一个时间单元，`grid_thw = (1,H/14,W/14)`。processor 输出展平 patch 行，每行 `3×2×14×14=1176` 个标量。[视觉塔](https://github.com/huggingface/transformers/blob/5f4ecf2d9f867a1255131d2461d75793c0cf1db2/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L496-L551) 用 patch embedding、二维旋转位置编码、窗口及全局注意力，最后 2×2 merger。[文本端占位符](https://github.com/huggingface/transformers/blob/5f4ecf2d9f867a1255131d2461d75793c0cf1db2/src/transformers/models/qwen2_5_vl/processing_qwen2_5_vl.py#L156-L174) 取各图 `prod(grid_thw)/4`。输入的 14² 和合并的 28² 是采样间隔，注意力让每个输出能访问更大上下文。

| 交给处理器的图 | 模型配置宽上限下的尺寸 | ViT 网格 / patch 数 | merger 网格 / 行数 | 若改为每图最多 1280 行，尺寸 / 行数 |
|---|---|---|---|---|
| 448² | 448² | 32² / 1024 | 16² / 256 | 448² / 256 |
| 672² | 672² | 48² / 2304 | 24² / 576 | 672² / 576 |
| 1024² | 1036² | 74² / 5476 | 37² / 1369 | 980² / 1225 |
| 2048² | 2044² | 146² / 21316 | 73² / 5329 | 980² / 1225 |
| 4224×1056 | 4228×1064 | 302×76 / 22952 | 151×38 / 5738 | 1988×476 / 1207 |

以上为 `estimate`，按 v4.51.3 对原文件直接处理。1024² 和 2048² 两张方图在窄上限下**进入同一个 35² 网格**。若参考与查询各为同样的长条图，宽上限为 11,476 行，窄上限 2414 行。只记录 JSON 的原图路径，无法复查这个差异。保留原图后右下补齐 28 和等比近似对齐也应分列，前者可保留原像素但必须屏蔽补边。

### 3.5　工业 MLLM 中，哪些运算发生在裁剪前

- **AnomalyGPT，B。** Gu 等，[AnomalyGPT: Detecting Industrial Anomalies Using Large Vision-Language Models](https://ojs.aaai.org/index.php/AAAI/article/download/27963/27945#page=6)，AAAI 2024，pp.5–7，印刷 1936–1938。[test_mvtec.py](https://github.com/CASIA-LMC-Lab/AnomalyGPT/blob/f21c51b93de1094440172051e48f114fb630a389/code/test_mvtec.py#L104-L151) 从训练正常图取支持集，查询和参考[短边 224 中裁](https://github.com/CASIA-LMC-Lab/AnomalyGPT/blob/f21c51b93de1094440172051e48f114fb630a389/code/model/ImageBind/data.py#L79-L130)，网页 demo 则直接拉方。测试 GT 独立缩方，非方图或中裁时须复查视野。[ImageBind](https://github.com/CASIA-LMC-Lab/AnomalyGPT/blob/f21c51b93de1094440172051e48f114fb630a389/code/model/ImageBind/models/imagebind_model.py#L154-L166) patch14，8/16/24/32 层各 16²。[少样本分支](https://github.com/CASIA-LMC-Lab/AnomalyGPT/blob/f21c51b93de1094440172051e48f114fb630a389/code/model/openllama.py#L584-L687) 还有查询重编码、跨参考最大余弦、四层融合与 224² 图。Vicuna 接收[一个全局图向量](https://github.com/CASIA-LMC-Lab/AnomalyGPT/blob/f21c51b93de1094440172051e48f114fb630a389/code/model/openllama.py#L259-L271) 和学习的异常图提示。热图 max 的 AUROC 与文本 Yes/No 正确率分开。
- **Triad，公开 OneVision 分支 B，刊版另一骨干的消融 C。** Li 等，[Triad: Empowering LMM-based Anomaly Detection with Expert-guided Region-of-Interest Tokenizer and Manufacturing Process](https://openaccess.thecvf.com/content/ICCV2025/papers/Li_Triad_Empowering_LMM-based_Anomaly_Detection_with_Expert-guided_Region-of-Interest_Tokenizer_and_ICCV_2025_paper.pdf#page=4)，ICCV 2025，§3.5、表 6。[读取原图](https://github.com/tzjtatata/Triad/blob/7e50dfd93b3403f1ad95c49166678c197933b1c8/llava_eval/evaluate.py#L254-L265) → [传尺寸及专家图](https://github.com/tzjtatata/Triad/blob/7e50dfd93b3403f1ad95c49166678c197933b1c8/llava_eval/simple_model_worker.py#L59-L91) → [取框](https://github.com/tzjtatata/Triad/blob/7e50dfd93b3403f1ad95c49166678c197933b1c8/LLaVA-NeXT/llava/mm_utils.py#L387-L494)。热图以 min+0.9×极差取轮廓，合并后最多四块，从原图裁。`randomroi` 是 384² 全局加 0–4 个 384² 局部，上限 737,280 像素，[SigLIP](https://github.com/tzjtatata/Triad/blob/7e50dfd93b3403f1ad95c49166678c197933b1c8/LLaVA-NeXT/llava/model/multimodal_encoder/siglip_encoder.py#L150-L166) 每块 27²，最多 3645 patch。`anyres_max_9_randomroi` 还会先做 AnyRes。[塔后池化](https://github.com/tzjtatata/Triad/blob/7e50dfd93b3403f1ad95c49166678c197933b1c8/LLaVA-NeXT/llava/model/llava_arch.py#L379-L431) 可使多 ROI 分支降至 13²/块。无 mask 的参考可能随机裁 1–4 块。[脚本](https://github.com/tzjtatata/Triad/blob/7e50dfd93b3403f1ad95c49166678c197933b1c8/scripts/eval_triad_1shot_v_gpu_dataset_expert_prod.sh#L15-L21) 的 `myriad2` 和[解析器](https://github.com/tzjtatata/Triad/blob/7e50dfd93b3403f1ad95c49166678c197933b1c8/llava_eval/evaluate.py#L157-L161) 枚举冲突。具体 checkpoint 分支未确认，需另计专家耗时。
- **AnoPrune，C。** So 等，[AnoPrune: Training-Free Normality-Guided Token Pruning for Industrial Anomaly QA](https://arxiv.org/html/2612.05432v1#S4.SS1)，2026 预印本 v1，§4.1、附录 A.1/A.4。[公开快照](https://github.com/AIM-SKKU/AnoPrune/tree/78bfaba16bf71d6505d10c37aad86a4f8fe6ddda) 仅见 README。Qwen2.5-VL 参考和查询各 64–1280 合并行。InternVL3 最多 12 个 448² 局部加缩略图，若取满为 2,609,152 像素、按 patch14 计 13,312 格/图。不可把该协议套给 MMAD 原 InternVL2。
- **AnomalyPruning，C。** Ma 等，[AnomalyPruning: Crop-Adaptive and Attention-Distilled Token Pruning for Industrial Anomaly Detection with Large Multimodal Models](https://arxiv.org/html/2612.40326v1#S5)，2026 预印本 v1，图 3–4、表 1。[初始公开树](https://github.com/HUST-SLOW/AnomalyPruning/tree/daf92f7be0fcacc1d37cecc692a3e1643393df2d) 只有说明和许可证。LLaVA-OneVision 将等比缩放补边后的局部切块与全局视图分别过完整 SigLIP，384²/729 格，视觉塔后、投影前剪一次，LLM 第 2 层后再剪一次。Base-only 与 Base+Local 也改变了总编码面积。

### 3.6　专门做高清的模型仍有尺寸取整

**VarAD，B。** Cao、Yao、Luo、Shen，[VarAD: Lightweight High-Resolution Image Anomaly Detection via Visual Autoregressive Modeling](https://arxiv.org/html/2412.17263v1)，IEEE TII 2025，21(4)，3246–3255，数值描述查 v1 §IV、图 5。论文统一写 1024²，图 5 档位为 256、512、768、1024。[README](https://github.com/caoyunkang/VarAD/blob/0158a78420832680db4985d738957ebb1c6996e0/README.md#L23-L44) 的 `python main.py --image_size 512 --model dinov2_vits14` 在 [参数解析后](https://github.com/caoyunkang/VarAD/blob/0158a78420832680db4985d738957ebb1c6996e0/main.py#L198-L211) 先执行 `14*(size//14)`，四个名义档依次变成 **252、504、756、1022**，即 18²、36²、54²、73² patch。[训练和测试](https://github.com/caoyunkang/VarAD/blob/0158a78420832680db4985d738957ebb1c6996e0/main.py#L48-L71) 共用 [RGB 双三次方形、GT 最近邻、等大裁剪](https://github.com/caoyunkang/VarAD/blob/0158a78420832680db4985d738957ebb1c6996e0/model/VarAD/trainer.py#L66-L81)。[Dataset](https://github.com/caoyunkang/VarAD/blob/0158a78420832680db4985d738957ebb1c6996e0/dataset/base.py#L271-L313) 调变换后交给 [DINO tokenizer](https://github.com/caoyunkang/VarAD/blob/0158a78420832680db4985d738957ebb1c6996e0/model/VarAD/dino_vision_tokenizer.py#L140-L155)，[预测残差](https://github.com/caoyunkang/VarAD/blob/0158a78420832680db4985d738957ebb1c6996e0/model/VarAD/anomaly_mamba.py#L111-L137) 分层取余弦差、上采样到修正尺寸、均值、σ4。[DINO 封装](https://github.com/caoyunkang/VarAD/blob/0158a78420832680db4985d738957ebb1c6996e0/model/VarAD/tokenizer_backbones/dino/model.py#L10-L52) 使用本机 Torch Hub 路径并插值位置编码，[默认抽取第 4、8、12 层](https://github.com/caoyunkang/VarAD/blob/0158a78420832680db4985d738957ebb1c6996e0/model/VarAD/tokenizer_backbones/dino/model.py#L145-L157)。未锁刊版实际使用的版本或其余方法的取整策略。文中 HRIAD 实验未计 PRO。

**QFCA，A 对发布的 QFCA+ 配置。** Ardelean、Rückbeil、Weyrich，[Quantized FCA: Efficient Zero-Shot Texture Anomaly Detection](https://reality.tf.fau.de/publications/2025/ardelean2025quantized/ardelean2025quantized.pdf#page=5)，VMV 2025，p.5 表 1。[示例](https://github.com/TArdelean/QuantizedFCA/blob/758ca47b6adbc02d068c1fa122fc34d2ae1ca5a9/README.md#L45-L53) 显式 `image_size=[1024,1024] tile_size=[9,9]`。[OpenCV 后双线性](https://github.com/TArdelean/QuantizedFCA/blob/758ca47b6adbc02d068c1fa122fc34d2ae1ca5a9/src/op_utils.py#L39-L57) 会放大 840² 文件。[WRN layer2](https://github.com/TArdelean/QuantizedFCA/blob/758ca47b6adbc02d068c1fa122fc34d2ae1ca5a9/src/feature_extractors.py#L105-L118) 产生 128²。[量化直方图](https://github.com/TArdelean/QuantizedFCA/blob/758ca47b6adbc02d068c1fa122fc34d2ae1ca5a9/src/binned_fca.py#L40-L67) 取代逐窗排序，+ 版再用 PCA 残差。[恢复及去边](https://github.com/TArdelean/QuantizedFCA/blob/758ca47b6adbc02d068c1fa122fc34d2ae1ca5a9/src/evaluation/evaluate_experiment.py#L157-L209) 与 FCA 相似。这个固定 1024 和 FCA 原图配置的区别在低于 1024 的文件上最清楚。

<a id="part4"></a>

## Part 4　从 MVTec AD 2 和 Real-IAD 反查实际协议

### 4.1　MVTec AD 2 的八种几何与私测边界

Heckler-Kram、Neudeck、Scheler、König、Steger，[The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection](https://doi.org/10.1007/s11263-026-02743-0)，IJCV 134(4)，2026。[官方主页与代码工具入口](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2) 提供 Dataset、提交检查和测速工具。下文表号与所有基准数字按实际精读的 [arXiv v1，2025，PDF p.6 表 4](https://arxiv.org/pdf/2503.21622v1#page=6) 和 pp.7–11、14–15，未把期刊扩展实验混入。

全库 8004 张。训练和验证仅正常图。`test_public` 有 GT，私测常规光与混合光分开。2026 [VAND 工业赛道](https://github.com/cvpr-vand/vand-2026/blob/25b437d6063894a9b8fc62affc4352d25483b6da/tracks/industrial/README.md#L36-L71) 收 float16 连续图与 0/255 二值图，以两私测集 **SegF1 名次的平均** 排序。[挑战榜](https://benchmark.mvtec.com/vand-leaderboard) 本次未取得可核对的实时行，下面按作者提交报告列数。不能把本地最佳阈值 F1、服务器固定阈值 SegF1、AU-PRO 三者混排。

| 类别 | 文件宽×高 | 原论文半宽半高名义值 | RoBiS 窗数 | ISVL 2025 测试划分 | ISVL++ 窗数 | HiAD 论文 S21 写作 Original 的尺寸 |
|---|---|---|---:|---|---:|---|
| Can | 2232×1024 | 1116×512 | 3 | 4×2 | 3 | 2048×1024 |
| Fabric | 2448×2048 | 1224×1024 | 9 | 2×2 | 6 | 2048×2048 |
| Fruit Jelly | 2100×1520 | 1050×760 | 6 | CPR 另路 | 6 | 2048×1536 |
| Rice | 2448×2048 | 1224×1024 | 9 | 4×4 | 6 | 2048×2048 |
| Sheet Metal | 4224×1056 | 2112×528 | 10 | 8×2 | 10 | 4096×1024 |
| Vial | 1400×1900 | 700×950 | 4 | CPR 另路 | 6 | 2048×1536，方向待核 |
| Wall Plugs | 2448×2048 | 1224×1024 | 9 | 整图交主分支 | 6 | 2048×2048 |
| Walnuts | 2448×2048 | 1224×1024 | 9 | 2×2 | 6 | 2048×2048 |

窗数是从下节代码推算的**每张**次数。HiAD 列照录 [v2 PDF p.26 表 S21](https://arxiv.org/pdf/2508.12931v2#page=26)。表内 Original 表示该实验的高清设置，八类中没有一组数值与官方文件宽高完全相同。Vial 轴顺序和是否旋转尚无对应命令。原论文 §4.1 规定 RD/RD++ 各边向下取 32 倍数，Sheet Metal 半尺寸对应 2112×512。原论文 PatchCore 关闭中裁以保留边缘，使用三骨干 ensemble、384 维、约 1% 抽库。把原 PatchCore 的 224 中裁移到这里会改掉基线。

<a id="tiles"></a>

### 4.2　同一张 4224×1056，三种真实切法

**ISVL，按类别定块。** [ISVL119 的 VAND 3.0 提交入口](https://github.com/ISVL119/isvl/blob/a7e52877b466935551c21bdfbb275cf3f305eeec/submitv2.sh#L1-L15) 与[私测分支](https://github.com/ISVL119/isvl/blob/a7e52877b466935551c21bdfbb275cf3f305eeec/submitv2.sh#L72-L104) 使用 `bash submitv2.sh`。六类走 `isvl.py --phase val`，另两类走 `test_new.py`。`val` 在这里承接私测目录，[目录重排](https://github.com/ISVL119/isvl/blob/a7e52877b466935551c21bdfbb275cf3f305eeec/1_restructure_mvtec_dataset.py#L12-L34) 可验证。`--resize 640` 出现在合成数据命令，不能当成另两类最终视觉输入。

- [网格切割](https://github.com/ISVL119/isvl/blob/a7e52877b466935551c21bdfbb275cf3f305eeec/1_image_splitter.py#L61-L75) 直接用 PIL 坐标，不重叠。[Can、Fabric](https://github.com/ISVL119/isvl/blob/a7e52877b466935551c21bdfbb275cf3f305eeec/1_image_splitter.py#L167-L229)、[Rice、Sheet Metal](https://github.com/ISVL119/isvl/blob/a7e52877b466935551c21bdfbb275cf3f305eeec/1_image_splitter.py#L246-L325)、[Wall Plugs、Walnuts](https://github.com/ISVL119/isvl/blob/a7e52877b466935551c21bdfbb275cf3f305eeec/1_image_splitter.py#L335-L375) 分配不同。Sheet Metal 训练同时有长轴四分、8×2 及整图，评测取 16 个 528² 块。
- [模型参数](https://github.com/ISVL119/isvl/blob/a7e52877b466935551c21bdfbb275cf3f305eeec/isvl.py#L437-L439) 写 448/392，但 [get_data_transforms](https://github.com/ISVL119/isvl/blob/a7e52877b466935551c21bdfbb275cf3f305eeec/mvtec2_dataset.py#L20-L31) 未消费中裁尺寸，实际每块 448²。[推理](https://github.com/ISVL119/isvl/blob/a7e52877b466935551c21bdfbb275cf3f305eeec/isvl.py#L336-L367) 读取批内第一张块的原大小作为回填目标，平滑后[接回整图](https://github.com/ISVL119/isvl/blob/a7e52877b466935551c21bdfbb275cf3f305eeec/2_image_reconstruction.py#L149-L158)。一张长图总计 3,211,264 输入像素，16,384 个 patch14 位置。缺陷跨接缝时，模型看不到隔壁块的上下文。

**RoBiS，固定步长加黑边。** Li、Jiang、Ai、Zhou，[RoBiS: Robust Binary Segmentation for High-Resolution Industrial Images](https://arxiv.org/html/2505.21152v1)，CVPR 2025 VAND 3.0 Track 1 技术报告，§2–4。作者另有[比赛仓](https://github.com/xrli-U/RoBiS/tree/93b031698df828f13ab79bfb6c5bf30b8e4d6e65)，以下指后续 HUST-SLOW 发布版。

1. `bash scripts/robis.sh` 显式 `test_public`、1024、0.1、518/518、200 epochs、batch 16。[主入口](https://github.com/HUST-SLOW/RoBiS/blob/c318cf430eaaea6e6f51783a0321d755dd79600c/examples/robis_main.py#L115-L132) 串联裁图、检测、合并、二值化、SAM 和本地评价。[OpenCV 切图](https://github.com/HUST-SLOW/RoBiS/blob/c318cf430eaaea6e6f51783a0321d755dd79600c/models/modules/_swin_cropping.py#L18-L47) 用整数步长 921，每轴 `ceil((L−1024)/921)+1`。长图 x 起点 0/921/1842/2763/3684，y 起点 0/921。第二排只有 135 行实图，最右列只有 540 列，剩下补零。
2. [图像变换](https://github.com/HUST-SLOW/RoBiS/blob/c318cf430eaaea6e6f51783a0321d755dd79600c/datasets/mvtec_ad_2.py#L36-L58) 训练可加亮度增强，测试缩方，518 后同尺寸中裁。[DINOv2-reg](https://github.com/HUST-SLOW/RoBiS/blob/c318cf430eaaea6e6f51783a0321d755dd79600c/models/INP_models/vit_encoder.py#L19-L33) 使用 14 像素 patch，[第 2–9 索引](https://github.com/HUST-SLOW/RoBiS/blob/c318cf430eaaea6e6f51783a0321d755dd79600c/models/robis.py#L61-L72) 分两组，[去 CLS/寄存器再重排](https://github.com/HUST-SLOW/RoBiS/blob/c318cf430eaaea6e6f51783a0321d755dd79600c/models/INP_models/uad.py#L60-L89)。每块 37²，十块 **2,683,240 像素、13,690 patch**，黑边也参与编码。
3. [test](https://github.com/HUST-SLOW/RoBiS/blob/c318cf430eaaea6e6f51783a0321d755dd79600c/models/robis.py#L147-L190) 逐组算余弦差，升 518，平均再降 **256²**、高斯平滑、整批结果归一化。[合并](https://github.com/HUST-SLOW/RoBiS/blob/c318cf430eaaea6e6f51783a0321d755dd79600c/models/modules/_merging.py#L23-L74) 用[四分之一边长窗口](https://github.com/HUST-SLOW/RoBiS/blob/c318cf430eaaea6e6f51783a0321d755dd79600c/models/modules/_merging.py#L88-L104)，步长 230，重叠平均，得到 **1056×264**。每一步的 921/4 与 230 有取整差。论文 §2.3 描述原图坐标融合，当前代码在缩小坐标系完成这一段。
4. [SAM-Finer](https://github.com/HUST-SLOW/RoBiS/blob/c318cf430eaaea6e6f51783a0321d755dd79600c/models/modules/_SAM_Finer.py#L111-L137) 先把 RGB 对到二值图大小，有框才调用 SAM，最多三框，前述像素数未包含 SAM。[本地评价](https://github.com/HUST-SLOW/RoBiS/blob/c318cf430eaaea6e6f51783a0321d755dd79600c/utils/eval.py#L47-L103) 对 GT 最近邻、预测双线性到 518²，取最佳 F1，[PRO 截止 0.3](https://github.com/HUST-SLOW/RoBiS/blob/c318cf430eaaea6e6f51783a0321d755dd79600c/utils/eval.py#L120-L137)。私测表 1–2 的 SegF1 为 51.00/46.52，AU-PRO@5% 为 67.25/59.65。公开表 3 的 F1-max 在仅增强、仅切窗、两者同时用时为 31.8、33.6、35.5。只有同表同增强的 31.8→35.5 可看切窗增量。

**ISVL++，末窗贴边。** [VAND 4.0 Regular 作者材料](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/README.md#L22-L54)，2026，RTX 4090 24 GB。`bash reproduce_result.sh` → [预处理、合成、逐类训练和测试](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/reproduce_result.sh#L1-L30) → [选阈值、HQ-SAM、提交](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/reproduce_result.sh#L32-L48)。

- [默认窗 1024、期望重叠 0.2](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/split_crop.py#L136-L161)。[get_start_positions](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/split_crop.py#L8-L50) 在能整除时直接无重叠，否则按名义 819 步长求窗数，再在 0 和末端之间等距取整。只有不够一窗才复制边缘。长图 x=0/800/1600/2400/3200，y=0/32。**纵向重叠 992/1024=96.875%**，不能按名义 20% 估成本。
- [整图仅复制进训练](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/copy_images.py#L6-L46)。普通训练 RGB 加光照变化，另有合成缺陷。[私测遍历两目录](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/mvtec2_dataset.py#L351-L408) 且用假零 mask 占位，不可就地当作真值。[默认 512/448](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/isvl_train_and_test++.py#L931-L956) 向下对齐 16 后进入[变换](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/isvl_train_and_test++.py#L612-L629)，`isize` 未裁图。DINOv3 ViT-H+/16 取[八层](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/isvl_train_and_test++.py#L61-L70)，[按 patch_size 还原](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/models/uad2.py#L146-L171) 为 32²。总计 **2,621,440 像素、10,240 patch**。
- [残差与分割头](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/isvl_train_and_test++.py#L515-L565) 合成并平滑后，双线性回每窗有效大小，[重叠平均](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/isvl_train_and_test++.py#L342-L423)。[测试调用](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/isvl_train_and_test++.py#L887-L907) 中 256 传给统计用的 `stats_resize_mask`。另有[按框调用 HQ-SAM](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/SAMHQ-Finer.py#L331-L353)，总成本未闭合。作者还记录了跨 GPU 阈值有差异，未据此推测榜单次序。

这两种十窗设计都读取 10,485,760 个窗口像素位，约为文件的 2.35 倍。RoBiS 将一部分花在补零，ISVL++ 将一部分花在重复区域。**原始坐标取窗、实际送塔面积、有效无重复覆盖率要分别报告。**

### 4.3　Real-IAD 的样本、视角与磁盘版本

Wang 等，[Real-IAD: A Real-World Multi-View Dataset for Benchmarking Versatile Industrial Anomaly Detection](https://arxiv.org/html/2403.12580v1)，CVPR 2024，v1 §3、表 1、图 3、§4 实验设置。[官网 Data](https://realiad4ad.github.io/Real-IAD/) 列出 `realiad_1024` 约 53 GB 与 `realiad_raw` 约 507 GB。前者为下采样版。传感器 3648×5472，发布文件经历裁取，论文给约 2000–5000 级。30 类、151,050 张，俯视加四个斜视。一个异常工件在某个相机上可没有可见缺陷，S（工件）、I（视图）和 P（像素）的正例定义须各自保留。

**腾讯官方 UniAD 样例。** 论文写统一 256²，仅 PatchCore、PaDiM 追加 224 中裁。公开样例只覆盖 UniAD，不能回推其余方法。

1. [作者命令](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/README.md#L63-L94) 分 `RealIAD-C1` 与 `RealIAD-full`，在对应目录执行 `train_torch.sh 8 0,1,2,3,4,5,6,7`。[C1](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/experiments/RealIAD-C1/config.yaml#L6-L84) 使用 `realiad_jsons_sv`，[多视角](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/experiments/RealIAD-full/config.yaml#L6-L84) 使用普通 JSON。两者均为 **1024 文件 → 224²**。切 Raw 只改读取目录，模型仍会收到 224²。
2. [实际派发 explicit](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/datasets/data_builder.py#L16-L23) → [按 JSON 逐图取样](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/datasets/explicit_dataset.py#L92-L182) → [OpenCV](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/datasets/image_reader.py#L10-L26) → PIL RGB/L → [训练和测试](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/datasets/base_dataset.py#L27-L66) RGB 双线性，mask 最近邻。[EfficientNet-B4 第 1–4 级 → MFCN stride 16](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/experiments/RealIAD-full/config.yaml#L141-L165) → 14² → [重建差 L2、双线性回 224](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/models/reconstructions/uniad.py#L92-L96)。
3. [图分和导出](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/tools/train_val.py#L270-L318) 先 16² 均值池化再取最大，保存逐图异常图、分数和 mask 路径。[ADEval](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/README.md#L96-L114) 用正则剥离相机编号聚合。README 示例的 `RealAD-full` 与目录 `RealIAD-full` 拼写有差异。未锁外部 ADEval 的历史版本和最终像素对齐。这里的多视角支持发生在数据与计分层，网络每次仍处理独立图。

**Dinomaly。** Guo 等，[Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Dinomaly_The_Less_Is_More_Philosophy_in_Multi-Class_Unsupervised_Anomaly_CVPR_2025_paper.pdf)，CVPR 2025，§4.4。`python dinomaly_realiad_uni.py --data_path ../Real-IAD` → [1024 路径与普通 JSON](https://github.com/guojiajeremy/Dinomaly/blob/a61959d3d0e53aa8f3002f7788427aa27d4ecdd2/dataset.py#L114-L163) → [RGB、GT 统一缩 448 后中裁 392](https://github.com/guojiajeremy/Dinomaly/blob/a61959d3d0e53aa8f3002f7788427aa27d4ecdd2/dataset.py#L19-L32)。方图仅保留约 76.56% 面积。首次 mask 缩放使用变换默认插值。[ViT-B/14-reg](https://github.com/guojiajeremy/Dinomaly/blob/a61959d3d0e53aa8f3002f7788427aa27d4ecdd2/models/vit_encoder.py#L34-L52) 用[步长 14](https://github.com/guojiajeremy/Dinomaly/blob/a61959d3d0e53aa8f3002f7788427aa27d4ecdd2/dinov2/layers/patch_embed.py#L65-L79)、[绝对位置双三次插值](https://github.com/guojiajeremy/Dinomaly/blob/a61959d3d0e53aa8f3002f7788427aa27d4ecdd2/dinov2/models/vision_transformer.py#L179-L245)，取索引 2–9 分两组，[去特殊向量](https://github.com/guojiajeremy/Dinomaly/blob/a61959d3d0e53aa8f3002f7788427aa27d4ecdd2/models/uad.py#L37-L80) 为 28²。[评估参数](https://github.com/guojiajeremy/Dinomaly/blob/a61959d3d0e53aa8f3002f7788427aa27d4ecdd2/dinomaly_realiad_uni.py#L188-L192) 和 [evaluation_batch](https://github.com/guojiajeremy/Dinomaly/blob/a61959d3d0e53aa8f3002f7788427aa27d4ecdd2/utils.py#L347-L409) 将图恢复至裁后大小，再以双线性降到 256²，GT 最近邻到 256²、按正值二值化，平滑预测后平均最强 1% 取图分。训练脚本默认 5 万步，作者另发的 10 万步权重未与本入口绑定。

| 补充协议 | 与输入有关的决定 | 仍需核实 |
|---|---|---|
| Guo 等 [Dinomaly2: A Unified Framework for Unsupervised Image Anomaly Detection](https://arxiv.org/html/2510.17611v3)，2026 修订预印本，B | [命令](https://github.com/guojiajeremy/Dinomaly2/blob/d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17/README.md#L179-L184) 中 R 448→392、Variety 280→280。[代码](https://github.com/guojiajeremy/Dinomaly2/blob/d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17/dinomaly_multiview.py#L63-L93) 标准 R 读 1024，Variety 指 raw。[按工件装载](https://github.com/guojiajeremy/Dinomaly2/blob/d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17/dataset.py#L372-L503) 后[展开视角分别编码](https://github.com/guojiajeremy/Dinomaly2/blob/d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17/utils.py#L249-L345)，再聚合 | [预处理](https://github.com/guojiajeremy/Dinomaly2/blob/d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17/prepare_data/preprocess_realiadvar_mp.py#L36-L54) 生成 Variety 1024，但入口没指过去。[枚举目录](https://github.com/guojiajeremy/Dinomaly2/blob/d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17/dinomaly_multiview.py#L313-L316) 又使用 Variety JSON 名。[图/物 top 1%](https://github.com/guojiajeremy/Dinomaly2/blob/d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17/dinomaly_multiview.py#L225-L227) 与 §4.1.3 的 0.1% 有差异 |
| Tang 等 [DuoAD: Leveraging \[CLS\] Dual Characteristics for Training-Free Few-Shot Anomaly Detection](https://arxiv.org/pdf/2607.23924v1#page=13)，2026 预印本，p.13，B | [默认 1024，可选 Raw](https://github.com/inventec-ai-center/DuoAD/blob/33ae1d2de6202ff8ffbfc7464077930c4e5b6ccb/eval.py#L39-L88)，[按相机建正常库](https://github.com/inventec-ai-center/DuoAD/blob/33ae1d2de6202ff8ffbfc7464077930c4e5b6ccb/src/ad_pipelines/pipelines/pipeline_patchead.py#L1176-L1238)。论文 DINOv2/14 配 448，DINOv3/16 配 512，都是 32²。Real-IAD 评分统一 224，预测双线性、GT 最近邻 | [DINOv2 封装](https://github.com/inventec-ai-center/DuoAD/blob/33ae1d2de6202ff8ffbfc7464077930c4e5b6ccb/src/ad_pipelines/models/model_dinov2.py#L144-L187) 关闭中裁，未传尺寸时还关闭 resize。[README 例](https://github.com/inventec-ai-center/DuoAD/blob/33ae1d2de6202ff8ffbfc7464077930c4e5b6ccb/README.md#L89-L103) 不能推定自动 448。另见 [DINOv3 网格](https://github.com/inventec-ai-center/DuoAD/blob/33ae1d2de6202ff8ffbfc7464077930c4e5b6ccb/src/ad_pipelines/models/model_dinov3_vit.py#L43-L83) |
| Li 等 [FastRef: Fast Prototype Refinement for Few-shot Industrial Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_FastRef_Fast_Prototype_Refinement_for_Few-shot_Industrial_Anomaly_Detection_CVPR_2026_paper.pdf#page=6)，CVPR 2026，C | p.6 给 R 上 AnomalyDINO+ 的 448 短边、1/2/4-shot | [作者入口](https://github.com/liyufei25/FastRef) 本次未取到可追踪实现，包版本未锁 |

<a id="hiad"></a>

### 4.4　HiAD 把全图、多尺度上下文和局部都算了多少次

Zhang、Xu、Zhou，[Towards High-Resolution Industrial Image Anomaly Detection](https://arxiv.org/pdf/2508.12931v2#page=7)，2025 首稿，2026 v2，[作者记录 TIP 接收](https://github.com/cnulab/HiAD/blob/785c3cded86ca2b534b08e3818c3f54d715a274c/README.md#L34-L40)。PDF pp.7–10、26。**MVTec-2K 与 VisA-2K 是合成高清基准，MVTec AD 2 是独立采集的新库。** RealIAD-2K 从 Raw 取 bottle_cap、mint、usb_adaptor 的俯视图，作者按微小缺陷选择，统一到 2048²。[数据指引](https://github.com/cnulab/HiAD/blob/785c3cded86ca2b534b08e3818c3f54d715a274c/data/README.md#L25-L52) 和[制作脚本](https://github.com/cnulab/HiAD/blob/785c3cded86ca2b534b08e3818c3f54d715a274c/data/create_realiad2k.py#L9-L45) 按清单复制文件，分辨率变换发生在读取时。

以下具体算 [README 例](https://github.com/cnulab/HiAD/blob/785c3cded86ca2b534b08e3818c3f54d715a274c/README.md#L76-L87) `python runs/run_patchcore.py --data_root data/MVTec-2K --category bottle --gpus 0,1`，用作复查 2K 默认几何的入口。RealIAD-2K 论文尺寸相同，逐表运行命令未随结果锁死。

- [训练、测试 HRSample](https://github.com/cnulab/HiAD/blob/785c3cded86ca2b534b08e3818c3f54d715a274c/runs/run_patchcore.py#L114-L172) 均传 2048，[读入](https://github.com/cnulab/HiAD/blob/785c3cded86ca2b534b08e3818c3f54d715a274c/hiad/utils/split_and_gather.py#L95-L149) RGB 和 mask 按配置重采样，mask 最近邻。[切窗](https://github.com/cnulab/HiAD/blob/785c3cded86ca2b534b08e3818c3f54d715a274c/hiad/utils/split_and_gather.py#L277-L346) 将 `ds_factors=[0,1]` 变成倍率 1、2。512 主块无重叠，共 4×4。每块还关联一个 1024 上下文，缩到 512。另有 512 全局缩略图。
- [test_in_device](https://github.com/cnulab/HiAD/blob/785c3cded86ca2b534b08e3818c3f54d715a274c/hiad/utils/device.py#L228-L243) 为每个主块附上下文，并[逐索引推理](https://github.com/cnulab/HiAD/blob/785c3cded86ca2b534b08e3818c3f54d715a274c/hiad/utils/device.py#L302-L324)。[融合函数](https://github.com/cnulab/HiAD/blob/785c3cded86ca2b534b08e3818c3f54d715a274c/hiad/detectors/base.py#L266-L326) 再执行上下文 embedding，裁对齐区域、插值、等权融合。只有 4 个不同的 1024 区域，但这条路径按 **16 次**计。默认共 `16+16+1=33` 张 512²，即 **8,650,752 像素，2.0625 倍 2048² 画布**。若独立缓存四个上下文，理论下界为 21 张，需另验数值和缓存成本。
- [配置](https://github.com/cnulab/HiAD/blob/785c3cded86ca2b534b08e3818c3f54d715a274c/configs/patchcore.yaml#L1-L6) 取 WRN layer2/3、3×3 邻域、10% 库、1024 维。[训练抽库、测试检索](https://github.com/cnulab/HiAD/blob/785c3cded86ca2b534b08e3818c3f54d715a274c/hiad/detectors/hr_patchcore.py#L119-L220) 各主块以 64² 网格打分。O2O 分区的 16 张局部图和 1 张全局图约有 69,632 个最近邻查询位置。上下文在特征层融合，不能把全部 33 张都再当作独立检索图。
- [拼回画布](https://github.com/cnulab/HiAD/blob/785c3cded86ca2b534b08e3818c3f54d715a274c/hiad/trainer/trainer.py#L195-L227) 后[全局图双线性放大、逐点取大、归一化与 σ4](https://github.com/cnulab/HiAD/blob/785c3cded86ca2b534b08e3818c3f54d715a274c/hiad/detectors/base.py#L206-L241)。[评分](https://github.com/cnulab/HiAD/blob/785c3cded86ca2b534b08e3818c3f54d715a274c/hiad/utils/metrics_gpu.py#L143-L172) 预测双线性、GT 最近邻到 **512²**，AUPRO 使用 FPR 0.3、200 阈值。可视化 1024 与评分 512 分开。对 A2 表 S21，未见能把同一入口、测试分区、服务器评分三者锁在一起的材料，保留原表 PRO 名称。

<a id="part5"></a>

## Part 5　分辨率消融与性能证据

本节除 5.5 外均为 **primary-paper，作者报告**。分数为百分制，比较仅在同一来源、同一任务内进行。各表没有合并成跨论文排名。未给配对置信区间的差值用于描述趋势。

### 5.1　A2 最有用的对照是同一方法下的三列

原论文 v1 [p.10 表 7](https://arxiv.org/pdf/2503.21622v1#page=10)、[p.15 表 10–11](https://arxiv.org/pdf/2503.21622v1#page=15)。每格是 **常规私测 / 混合光私测**，均为 AU-PRO@5%。前两列固定方图，末列变成分类别尺寸，恢复接近原比例。每档按对应输入设置开展实验，不能直接解释为固定 checkpoint 仅改变推理像素。

| 方法，八类均值 | 256² | 512² | 半宽半高 |
|---|---:|---:|---:|
| PatchCore | 28.8 / 26.0 | 41.9 / 35.8 | 62.3 / 52.6 |
| RD | 26.4 / 25.0 | 37.3 / 34.0 | 53.7 / 49.5 |
| RD++ | 27.1 / 25.2 | 39.5 / 36.4 | 55.3 / 46.8 |
| EfficientAD-S | 30.8 / 19.2 | 40.0 / 25.3 | 50.8 / 33.5 |
| MSFlow | 24.3 / 11.9 | 39.2 / 18.9 | 58.2 / 29.0 |
| SimpleNet | 21.1 / 13.7 | 32.0 / 21.2 | 45.7 / 34.1 |
| DSR | 20.3 / 17.4 | 25.0 / 18.8 | 仅 Rice，16.0 / 13.5，无全类均值 |

| PatchCore 分产品 | 256² | 512² | 半宽半高 | 常规集末档比 512² 高多少个百分点 |
|---|---:|---:|---:|---:|
| Can | 4.7 / 4.6 | 8.4 / 7.0 | 12.8 / 10.2 | +4.4 |
| Fabric | 11.0 / 12.0 | 23.7 / 23.5 | 69.0 / 59.1 | +45.3 |
| Fruit Jelly | 46.7 / 46.7 | 64.9 / 64.8 | 71.5 / 70.8 | +6.6 |
| Rice | 25.6 / 18.5 | 33.6 / 15.5 | 47.8 / 28.9 | +14.2 |
| Sheet Metal | 15.2 / 13.0 | 27.3 / 24.1 | 72.4 / 54.0 | +45.1 |
| Vial | 62.2 / 59.1 | 72.6 / 68.4 | 75.8 / 72.2 | +3.2 |
| Wall Plugs | 12.8 / 9.9 | 34.0 / 21.3 | 68.4 / 53.7 | +34.4 |
| Walnuts | 51.8 / 44.5 | 70.5 / 61.4 | 80.4 / 71.6 | +9.9 |

**为何优先选 Fabric、Sheet Metal 和一类反例。** 两者末档都上升约 45 点，Fabric 原比例仅 1.20，长条畸变解释不了所有收益。Vial 增量小。Rice 混合光先降 3.0 点，DSR 在 Rice 常规集从 512² 到半尺寸也从 20.5 降到 16.0。应交叉检查低对比异物、织物纹理、划痕和照明变化。[缺陷图例 pp.16–18](https://arxiv.org/pdf/2503.21622v1#page=17) 可用于定义事前分层，不能由类别平均值推出某种缺陷的召回率。

**代价。** [§4.2.3、§4.3.3、图 6，pp.9、11](https://arxiv.org/pdf/2503.21622v1#page=11) 在 Rice 上比较 256²、512²、1224×1024。RTX 2080 Ti，FP32，batch 1，从传至 GPU 前到异常图返回 CPU，通常预热 1000 次、测 1000 次，PatchCore 另按约 200 图计。最大档 PatchCore 约 2 秒/图，SimpleNet 超出可用显存。图的显存是峰值 **reserved** MiB。表 11 仍有 SimpleNet 成绩，未从这台计时卡的 OOM 推断作者没做质量评估。

### 5.2　Real-IAD 小缺陷和高清分支的真实增量

HiAD [v2 表 III，p.9](https://arxiv.org/pdf/2508.12931v2#page=9)，RealIAD-2K 三类俯视。每格依次为 **I-AUROC / P-AUROC / P-AP / P-F1-max / PRO**。同一行的 256→512 是低分辨率路径，1024→2048 是高清框架内变化，512→1024 还切换了系统。

| 方法 | 256² 无 HiAD | 512² 无 HiAD | 1024² 有 HiAD | 2048² 有 HiAD |
|---|---|---|---|---|
| PatchCore | 84.58 / 97.71 / 10.10 / 18.22 / 83.98 | 91.44 / 99.51 / 25.53 / 33.43 / 95.09 | 95.50 / 99.73 / 35.64 / 40.24 / 97.21 | 98.37 / 99.89 / 45.16 / 47.34 / 99.10 |
| Dinomaly | 85.63 / 98.30 / 12.71 / 17.87 / 86.26 | 88.95 / 98.91 / 19.37 / 29.12 / 93.10 | 92.01 / 99.55 / 23.60 / 32.22 / 96.34 | 94.26 / 99.86 / 39.62 / 40.88 / 99.23 |
| DeSTSeg | 74.32 / 94.70 / 14.52 / 25.13 / 60.92 | 86.21 / 98.69 / 33.09 / 40.43 / 81.64 | 88.19 / 98.86 / 46.91 / 50.04 / 90.44 | 93.50 / 99.46 / 54.67 / 53.96 / 95.55 |

同一高清系统 PatchCore 从 1K 到 2K，P-AUROC 只涨 0.16，P-AP 却涨 9.52。这里的 1K 是**作者从三类高清源构造的检测尺度**，未做两个发行包的同 ID 文件对照。HiAD 的 Dinomaly 使用 DINOv3-B/16（表 II），与原 Dinomaly 脚本配置不同。

同文 [表 S21](https://arxiv.org/pdf/2508.12931v2#page=26) 的 A2 Dinomaly 从 512² 到分品类高清系统，均值 I-AUC 69.47→80.10，P-AP 28.30→34.52，P-F1 34.69→39.31。Sheet Metal P-AP 19.91→45.80，Fruit Jelly 48.68→48.27，Wall Plugs 2.66→2.61。高清全覆盖仍有退步类别。

[表 VI，p.10](https://arxiv.org/pdf/2508.12931v2#page=10) 给出方法级资源数据，RTX 4090 24 GB、batch 1。下列时间是 1 卡 / 4 卡的秒数，显存是峰值张量 GB，跨卡求和。未将其绑定为上述三个具体产品的同图测速。

| HiAD 组件 | 2K 时间 | 4K 时间 | 2K → 4K 峰值张量 |
|---|---:|---:|---:|
| DeSTSeg | 0.84 / 0.49 | 3.23 / 1.79 | 0.85 → 1.95 |
| Dinomaly | 0.97 / 0.64 | 3.38 / 1.81 | 2.93 → 5.69 |
| PatchCore | 2.51 / 0.91 | 9.96 / 3.54 | 表中未给 |

### 5.3　哪些提高有用，哪些趋平或反降

| 同篇对照 | 结果 | 怎样解释 |
|---|---|---|
| RD4AD，M，表 1–2，128→256 | I-AUROC 96.5→98.5，P-AUROC 97.0→97.8，PRO 89.9→93.9。Screw 图分 91.1→97.0。Transistor 三项 99.5→96.7、97.6→92.5、85.2→78.0 | 相同模型家族的分产品反例。未有成对计时 |
| AnomalyDINO-S，1-shot，表 2–3，短边 448→672 | M 的 I-AUROC/P-AUROC/P-F1/PRO 从 96.5/96.3/57.9/91.7 到 96.6/96.8/60.2/92.7。V 从 85.6/97.5/41.9/90.7 到 87.4/97.8/45.1/92.5 | 两库定位 F1 的绝对变化均大于图 AUROC。正常和查询同时变大 |
| [Dinomaly 补充表 A2](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Guo_Dinomaly_The_Less_CVPR_2025_supplemental.pdf)，M，裁后 280/336/392/448 | 前三档 I-AUROC 均 99.6。P-AP 65.21/67.22/69.29/69.24，AUPRO 93.57/94.24/94.79/94.76，MACs 53.7/77.1/104.7/136.4 G | 392 后计算继续增加。直接 448 和 512→448 两路 AUPRO 95.60/94.76、P-AP 68.09/69.24，视野对排序有影响 |
| [Dinomaly2-B v3 表 22](https://arxiv.org/html/2510.17611v3)，M，224/280/336/392/448/518 | I-AUROC 99.7 后稳定 99.8。P-AP 65.2/66.7/68.0/69.3/70.3/70.3，P-PRO 93.3/94.2/94.4/94.8/95.1/94.9 | 448→518 未见 P-AP 增益。0.2 点回落未给显著性 |
| FCA 表 3–5，M 纹理，320→文件原尺寸 | PRO@30% 95.46→97.18，P-AUROC 97.74→98.73，I-AUROC 99.21→99.58。WFT 的 PRO 73.54→89.57 | 窗长 3→9 联动。A5000 上 320/1024 的 FCA 中位 0.71/1.07 秒，kNN 3.97/392 秒 |
| QFCA 表 1，M 纹理，512→1024 | PRO 97.08→97.13，P-AUROC 98.77→98.72，像素 F1 68.91→71.88，14→57 ms | A5000，特征窗也要核对。[计时实现](https://github.com/TArdelean/QuantizedFCA/blob/758ca47b6adbc02d068c1fa122fc34d2ae1ca5a9/src/main.py#L43-L82) 排除读图与写盘。表中普通 QFCA 与带 PCA 的 + 版分开 |
| Rolih 等，[Divide and Conquer: High-Resolution Industrial Anomaly Detection via Memory Efficient Tiled Ensemble](https://arxiv.org/html/2403.04932v1)，2024 v1，§4–5，图 5–8，C | VisA PCB3 上 PaDiM 的 256→512 定位改善明显，小异常占比较高的产品获益更突出。M 上 RD 的基础单模型更好 | 关闭中裁，ResNet18，三 seed。512 画布上 4 个不重叠或 9 个重叠 256 块，各处理 262,144/589,824 像素。V100S 计切、推、拼，逐模型换入增加延迟 |

**质量和速度同时有数值的两组。**

- Rolih、Fučka、Skočaj，[No Label Left Behind: A Unified Surface Defect Detection Model for all Supervision Regimes](https://arxiv.org/html/2508.19060v1#S4.T8)，[J. Intelligent Manufacturing](https://doi.org/10.1007/s10845-025-02680-8)，2025 在线，表 8–9。SuperSimpleNet 在 VisA 256→512，I-AUROC 93.6→95.4，AUPRO 87.4→91.4。256/512/1024 的推理时间 9.5±0.1 / 16.2±0.3 / 46.0±0.1 ms，105 / 61.6 / 21.7 FPS，显存 413.1 / 542.0 / 1551.6 MB。[公开入口](https://github.com/blaz-r/SuperSimpleNet/blob/98ab4d5fbdcdef528fafbc42e4b5ee15f08f5a7d/eval.py#L225-L269) 默认 256，[特征提取](https://github.com/blaz-r/SuperSimpleNet/blob/98ab4d5fbdcdef528fafbc42e4b5ee15f08f5a7d/model/feature_extractor.py#L25-L55) 将 32²、16² 层上采样至 64² 后评分。B。1024 只有效率，未锁表中专用启动命令和全部计时边界。
- Liang、Osorio Rivera，[Reproducing INP-Former: Reconstructing Intrinsic Normal Prototypes for Industrial Anomaly Detection](https://arxiv.org/html/2611.01230v1)，2026 复现预印本，表 8、10–11，C。M 上 ViT-B/14 224→196、336→294、448→392 三档，I-AUROC 99.21/99.63/99.67，P-AUROC 97.97/98.28/98.45，P-AUPRO 92.07/94.04/94.95，L4 上 85.3/50.1/25.0 FPS，11.7/20.0/40.0 ms。ViT-S 同 392 达 94.39 P-AUPRO、13.8 ms。论文 batch 1 预热 50 测 200，仅 forward。[脚本](https://github.com/garasnote/Repro-INPFormer/blob/1bb8f733f484deec68abcba3bcdcf0f84540f331/inference_benchmark.py#L56-L101) 用随机张量，默认 20/100。另表 8 的 A2 测试称整图 392、热图回源，6 原型时公开/私测/混合光 AU-PRO@5% 为 26.67/34.51/28.46。[公开光照分析](https://github.com/garasnote/Repro-INPFormer/blob/1bb8f733f484deec68abcba3bcdcf0f84540f331/lightshift_analysis.py#L95-L110) 则调用 [448→392 中裁](https://github.com/garasnote/Repro-INPFormer/blob/1bb8f733f484deec68abcba3bcdcf0f84540f331/dataset.py#L19-L32)，[另设评分 256](https://github.com/garasnote/Repro-INPFormer/blob/1bb8f733f484deec68abcba3bcdcf0f84540f331/lightshift_analysis.py#L215-L228)，未将这一脚本认作私测生成命令。

### 5.4　局部复看、问答和剪枝中的混杂因素

| 来源 | 同文变化 | 因果边界 |
|---|---|---|
| 选择性 896，表 1、3、4 | VisA 1-shot，更新 448 库后同阈值 FPR 48.07→26.46%，召回 94.22→90.17%。联合系统 P-AUROC 97.67→98.46。RTX A6000，352.5→212.3 ms，峰值 allocated 120.5→304.7 MiB | CPU FAISS 换 GPU Torch，计读图和打分，排除初次建库、恢复图及指标。缺同一更新库下 448-only 与路由图的独立比较。图 3 有正常轮廓和纹理高响应 |
| Triad 表 6，LLaVA-1.6-Mistral-7B | M 上无制造上下文的微调对照中，AnyRes→专家 ROI，小缺陷准确 90.9→95.5，正常准确 82.9→72.8，总准确 79.8→85.0 | 有筛选、视野和面积变化。小缺陷子组准确率不能当成原像素连通域召回 |
| AnoPrune §4、附录 A.4、B.1 | MMAD 五任务，Qwen2.5-VL-7B 双图 2432→327 视觉行，prefill 404→90 ms，作者总时 690→422 ms，48.8→23.3 TFLOPs，均分 66.41→68.93 | RTX A6000，计时 200 图，预处理结束到答案 logits，含塔、专家和选择。无方位提示时 67.33。13.4% 是进入语言模型的保留率 |
| AnomalyPruning 表 1 | A100，M 上剪枝 70%，ACC 91.18→91.01，BACC 87.02→87.24，TTFT 910.31→294.69 ms，KV 392.52→75.81 MiB | MMAD 分支用 VisA 蒸馏、其余三源图级分类。CPU 计时起点未锁。没有七项同协议的像素预算曲线 |

**目前直接缺少的测量**是 Qwen2.5-VL-7B 在两个目标库上，保持同一 checkpoint、同图同参考、同 prompt、同阈值规则且仅改变分辨率的 QA、微小缺陷召回、峰值显存和端到端时间联表。上述数据足以选择敏感类别和对照，仍无法指定 Qwen 的最佳边长。

### 5.5　回到本项目的记录

以下为 `local-measurement` 历史归档，未重新执行。[E007 冻结条件](../../industrial-visual-routing/experiments/E007-native-resolution-routing/configs/frozen.md)、[逐配置表](../../industrial-visual-routing/experiments/E007-native-resolution-routing/results/table1_same_config.csv)、[结果与区间](../../industrial-visual-routing/experiments/E007-native-resolution-routing/results/REPORT.md)、[分片](../../industrial-visual-routing/experiments/E007-native-resolution-routing/runs/index.csv)。微小子集按原图 mask 面积占比不足 0.25% 划分。同一批已见图曾参与路由选择。原尺度同时改变宽高比、网格和语言长度。

| 测试集、配置 | 672² → 按原尺寸对齐，I-AUROC / AP | 微小检出数 | 正常误报数 |
|---|---|---|---|
| VisA 全量 D | 76.41 / 81.00 → 81.04 / 85.09 | 287→309 / 722 | 47→41 / 962 |
| VisA P61_160510 | 82.61 / 85.18 → 85.55 / 88.68 | 337→350 / 722 | 33→43 / 962 |
| M 全量 D | 90.32 / 95.34 → 89.75 / 95.23 | 73→73 / 123 | 18→18 / 467 |
| M P61_160510 | 92.14 / 96.17 → 91.51 / 95.81 | 87→77 / 123 | 7→23 / 467 |

VisA 的 P61 微小增量 95% 区间为 [−12,+53] 张，M 的正常误报增量为 [+5,+27] 张。P61 从固定 192 改成约三分之一，VisA 实际 624–648，M 为 208–456。全量 D 能部分剥离选点变化，仍无法剥离尺度和比例。更大网格增加正常极值出现机会是待检假设，误报数据本身无法定位到纹理。

[E001 配对时间与质量](../../efficient-industrial-vtc/experiments/E001-lightweight-routing/REPORT.md) 与[源表](../../efficient-industrial-vtc/experiments/E001-lightweight-routing/results/README.md) 在 gpu41 的 MMAD 双图短答中，从内存 RGB 计到末个 ID 回主机。每臂 1472 次请求，质量用正向 736 题。DIV 72 的 P50 990.0→884.8 ms，分段均值视觉塔两侧均约 585 ms、prefill 308.74→200.85 ms，峰值 allocated 两侧均 18,178,380,800 字节。等比面积缩放、边长系数 0.8 对应 357–384 行，单独配对节时 16.17%，DIV 72 为 10.62%。两项卡号不同，不能用绝对时间相减。DIV 72 有 30 题改对、41 题改错。这些数据支持把**直接缩图**列为主要竞争对照。

<a id="resolution-choice"></a>

### 5.6　分辨率会改变方法排名吗？千问该选哪一档？

**会。** [Dinomaly2 v3 表 22](https://arxiv.org/html/2510.17611v3) 在 MVTec AD 上比较缺陷定位得分（像素 AP，越高越好）。这是该文报告的各尺寸实验，未锁定同一权重只改测试输入。

| 方法 | 256×256 | 320×320 | 384×384 |
|---|---:|---:|---:|
| ReContrast | **60.2** | **61.8** | 57.7 |
| ViTAD | 55.3 | 61.3 | **62.5** |

低分辨率有多种理由。[PatchCore 附录 C.3、图 S4](https://arxiv.org/html/2106.08265v2) 明说选 224 便于对比前人，另测 288、360、448 与多个邻域大小，检测收益逐渐饱和。[MVTec AD 2 图 6](https://arxiv.org/pdf/2503.21622v1#page=11) 则显示最大档 Rice 上 PatchCore 约 2 秒一张、SimpleNet 显存不足。未披露的试验无法据此推断。

**千问的实用范围。** [Qwen2.5-VL-7B 官方模型卡](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct#image-resolution-for-performance-boost) 举例每图 256–1280 个合并后视觉 Token，用于权衡性能和成本。没有给出工业任务的最佳点。以下两篇是 2026 年预印本的通用视觉问答实验。

- Zhao 等，[Not All Error Yields to Scale](https://arxiv.org/html/2610.01640v1)，§2.2、附录表 6。含 Qwen2.5-VL-7B，保持比例，将长边从 224 分六档升到 2048，固定模型自身的处理器，记录实际 Token 数。
- Zhou 等，[Do Vision-Language Models Already Know When They Need More Pixels?](https://arxiv.org/html/2612.25938v1)，表 4、15、17。Qwen2.5-VL-7B 在 ChartQA 从原图像素量的 25% 增到 50%，均分 66.46→78.02，269 题变好、47 题变差。先降到 25% 再放大到相同编码预算也有 74.11 分。可用这一对照分辨原生细节与放大重编码的贡献。

**实验建议。** 同批图、同一参考、固定模型，等比测查询图 256、576、1225 行，另留原像素对照。先在开发集按定位、误报和耗时选主档，再公布各档结果。

<a id="part6"></a>

## Part 6　高清处理方案如何改变计算代价

### 6.1　把原图上的缺陷投影到评分网格

下面是 `estimate`。设一个局部窗覆盖原图宽 w、高 h，缩到 W×H。忽略插值边缘效应，原图 d 像素宽的竖线变成 dW/w 像素，横线厚度变成 dH/h。评分格在输入上步长 s，换回原图的两轴间距为 sw/W 和 sh/H。中裁还要记下原点偏移。落在视野之外的缺陷只能靠其他视图覆盖。

| 4224×1056 上厚 3 px 的线 | 输入中竖线宽 / 横线厚 | Qwen 合并前网格 → 合并后 | 合并后一格的原图间距 |
|---|---:|---|---|
| 拉成 672² | 0.48 / 1.91 px | 48×48 → 24×24 | 176×44 px |
| 等比 1344×336 | 0.95 / 0.95 px | 96×24 → 48×12 | 88×88 px |
| 等比 2016×504 | 1.43 / 1.43 px | 144×36 → 72×18 | 58.7×58.7 px |
| 原像素补至 4228×1064 | 3 / 3 px | 302×76 → 151×38 | 28×28 px，右下有补边 |

等比方案改善一轴也会牺牲另一轴，所以应按线方向和最小厚度分层。小于一格的缺陷仍可改变特征，能否保留下来取决于对比度、相位、滤波核和背景。可以先做一个无需模型的诊断。对原图连通域及其邻近正常环带，在各档缩放前后测亮度与颜色对比、梯度峰值和掩码像素存活率。把“最近邻下采样使 GT 为空”“RGB 对比度衰减”“模型漏检”分别计数。复原到原尺寸评分时保留原 GT，不能把消失的 GT 从分母删除。

### 6.2　整图、多视图和前后置压缩的账怎么算

对静图 Qwen2.5-VL，统计每个**实际编码**的视图，含缩略图、参考图、重复窗和二次复看。对齐后面积之和为 ΣWH，进塔行数为 ΣWH/196，合并后为 ΣWH/784。若第 i 图经过后置路由只留下 Kᵢ 行，LLM 的视觉部分为 ΣKᵢ，另计图像起止标识、位置描述、文本与生成。ViT 对不同视图分开注意，整图与多图即使总 patch 一致，注意力成本仍会不同。下表固定一张查询，未含参考。

| 查询路径，均为设计估算 | 总编码像素 | 进 ViT | merger 产生 | 送 LLM |
|---|---:|---:|---:|---:|
| 672² 或 1344×336 | 451,584 | 2,304 | 576 | 576 |
| 同一输入，merger 后选 | 451,584 | 2,304 | 576 | 192 或 72 |
| 896×224 全局 + 5 个 224² 局部 | 451,584 | 2,304 | 256 + 5×64 | 576，另计多图标识 |
| 全图补边至 4228×1064 | 4,498,592 | 22,952 | 5,738 | 5,738 或后置 K |
| 原图四个连续 1056² 方块，每块补至 1064² | 4,528,384 | 23,104 | 5,776 | 5,776，另计多图标识 |

第三行从原图直接取 5 个互不重叠的 224² 窗，最多只让 **5.62%** 的原图面积享有逐像素细节，其余区域由全局图负责。若把窗口换成 448² 再缩至 224²，可看 22.50% 的源面积，采样间距也翻倍。四块全覆盖的做法能限制单次显存和注意力范围，边界两侧缺少共同上下文。加重叠时应逐窗求和，用窗口并集计算覆盖率。对边长 L、窗宽 t、步长 u、末窗贴边的规则，单轴窗数是 max(1, 1 + ceil((L−t)/u))。零补边等其他规则要按代码另算，见 [4.2](#tiles)。

整张补边长图相对 672²，patch 行数约 9.96 倍，单个全局注意力层的两两位置数约 99.2 倍。窗口层、MLP、访存、打包和内核实现有不同增长规律。以一张固定 672² 正常参考为例，查询从 576 选到 192 或 72 时，两图的总视觉行数从 1152 降至 **768 或 648**，两图仍要先处理 4608 个 patch。若外部库只用于算分且不进提示，则另计查库成本，不能再给 LLM 加 576 行。

| 方法 | 能省在哪一步 | 必须核算或验证的部分 |
|---|---|---|
| 直接缩图、保持比例、抗混叠 | 从第一个 patch 起降低成本 | 全图都降采样。直接缩图应先于复杂路由成为对照 |
| 金字塔、全覆盖切块、滑窗 | 控制每次峰值，复用固定尺度主干 | [HiAD](#hiad) 有多级上下文。记录每级去重后的视图数、总面积、峰值、拼缝和融合时间 |
| 前景掩码、按需复看 | 编码前跳过背景，或减少高档调用率 | 从完整深层特征得到的掩码只能省后续步骤。触发式方案均摊为首遍成本 + 触发率 × 触发样本平均追加成本，另报尾延迟 |
| 信号或参考差分选窗 | 候选生成足够便宜时可省高清 ViT | 计原图解码、配准、滤波、候选合并、拷贝。按纯正常图测误触发，按缺陷连通域测漏窗 |
| 浅层提前剪枝 | 跳过后续视觉层的部分行 | 前几层仍看完整图。保留 2×2 合并单元及其坐标，验证窗口重排、位置编码、变长内核是否真跳算 |
| 塔后路由、压缩正常库 | 分别节约语言端与检索端 | 前者不省首轮视觉塔，后者有建库、索引更新和近邻误差。两者都要报告相同输入下的质量变化 |

**频域证据的适用范围。** Thomine 等，[Single-Layer Distillation with Fourier Convolutions for Texture Anomaly Detection](https://openaccess.thecvf.com/content/WACV2025/papers/Thomine_Single-Layer_Distillation_with_Fourier_Convolutions_for_Texture_Anomaly_Detection_WACV_2025_paper.pdf)，WACV 2025，SingleNet 公开实现 B。[配置](https://github.com/SimonThomine/SingleNet/blob/f2833882cc119a20bc0bf329d1f40d27f738f5a3/config.yaml#L1-L12) 默认 224²，[测试](https://github.com/SimonThomine/SingleNet/blob/f2833882cc119a20bc0bf329d1f40d27f738f5a3/testBest.py#L45-L65) 先 `infer(image)`，再对师生特征调用 `fourierTransformST`，cutoff 为 10。该操作发生在特征提取之后。前置频域选窗仍要证明在相同原图覆盖面积下，选得比均匀采样、梯度和正常参考差分更准。周期纹理、低对比污染和规则边缘可分别导致高响应误报与低响应漏检。

### 6.3　参考图数量和分辨率会相乘

0-shot 可以没有目标域正常库。1-shot 和 few-shot 可把支持图直接拼入提示，也可离线提取向量。Full-shot 的 PatchCore 类方法还需处理大量正常样本。蒸馏、重建类把正常分布学进权重，推理时未必再查库。**shot 数只能描述目标域样本使用，无法单独确定测试分辨率或在线成本。**

设每个相机有 m 张正常图，每图增强 a 次，每次 N 个位置，保留比例 ρ，分别存 L 层、每层 d 维、每元素 b 字节。该相机每层约有 B = maNρ 个向量，存储约 L×B×d×b，跨相机累计求和。查询 Q 个位置、逐层全量比对约需 L×Q×B 次向量相似度，每次成本随 d 增长。拼层、共享投影、稀疏前景和分块求近邻会改变实现成本。

| DINOv2-S/14 方图示例，4 张参考 | 每图位置 | 每层库向量 | 单层 FP32、384 维 | 每次查询的位置对 |
|---|---:|---:|---:|---:|
| 448² | 1,024 | 4,096 | 6 MiB | 4,194,304 |
| 672² | 2,304 | 9,216 | 13.5 MiB | 21,233,664 |
| 896² | 4,096 | 16,384 | 24 MiB | 67,108,864 |

这是无增强、无筛选、参考与查询同尺度的 `estimate`，未计索引、临时矩阵和模型。448→672 建库位置增至 2.25 倍，查询对数增至 5.06 倍。固定 448 库时查询对数只增至 2.25 倍，但同类纹理的采样尺度会错开。优先比较同尺度库、固定低分库、按相机分库和固定总向量数的 coreset。再测 PCA、低精度和近似近邻，记录内存、建库时长、召回近邻的比例及小缺陷漏报。检索可按块取 top-k，避免把整张相似度矩阵常驻显存。

<a id="part7"></a>

## Part 7　下一轮实验先解决哪几个问题

以下是 `workspace-inference`，供选择实验范围。没有启动计算，也没有锁定实验协议。

### 7.1　先用最少的比较分开几何、像素数和文件版本

1. **A2 第一组先选 Sheet Metal、Fabric、Rice、Vial。** 前两类在原表中对末档敏感，Rice 给出混合光反例，Vial 的增幅较小。预算允许再加 Can 这个低分难类，最终报告覆盖八类。第一轮跨类共享像素预算，宽高随图变。把每类半宽半高作为文献对照。若独立开发集显示类别间收益斜率可复现，再考虑按类设上限，并与同一平均成本的统一规则比较。
2. **R 先固定 1024 包和单俯视。** 第一轮选 bottle_cap、mint、usb_adaptor，另从其余类按事先固定的规则抽对照。用工件 ID、视角、方向和可见范围配对 Raw，先让两个包都走相同输出尺寸，检查压缩、裁切或插值差异。再在同一批 Raw 文件上扫分辨率。列出匹配失败、尺寸不符和缺标计数。最后才扩五视角，报单视角、同工件聚合两列和每件总成本。
3. **先做视觉判别，再做语言端。** 固定 Qwen2.5-VL-7B-Instruct 版本、读层、评分器、归一化和参考 ID。导出压缩前的异常图和图分，分别读合并前与合并后特征。仅把通过筛选的配置送到相同提示与解码设置下做问答。A2/R 上自建二分类、像素定位和 MMAD 原题各用自己的协议。

| 设计档位 | 正方形 | 4∶1 长图 | 查询 patch / 合并行 | 要隔离的因素 |
|---|---|---|---:|---|
| 低成本 | 448² | 896×224 | 1024 / 256 | 直接缩图能否满足要求 |
| 历史对照 | 672² 拉方 | 同样拉到 672² | 2304 / 576 | 复现旧入口，保留原插值核 |
| 主对照 | 672² | 1344×336 | 2304 / 576 | 等面积改宽高比 |
| 高档 | 1008² | 2016×504 | 5184 / 1296 | 同比例增像素，显式允许至少 1296 行 |
| 原图参照 | 1024²→1036²，2048²→2072² | 4224×1056→4228×1064 | 依次 5476 / 1369、21904 / 5476、22952 / 5738 | 只补右下，不插值。记录有效域及跨边界格 |

非 4∶1 图像在 28 的倍数里枚举宽高，先限制实际面积不超预算且接近目标，再最小化宽高比误差，记录利用率与实际形变。另做保比例缩放后补边，测舍入影响。固定 1280 行的复现支路单列，不在高档表里混用。只补边的实验要避免 processor 再次缩放，逐图核对 `image_grid_thw`。屏蔽纯补边位置，注明边界混合格及视觉注意力受补边的影响。原图装不下时记录 OOM，再独立评估切块路径。

### 7.2　如何比较前置、浅层与后置路由

| 比较 | 固定条件 | 改变量及判定 |
|---|---|---|
| 全图缩放曲线 | 同一文件、参考、分数头、整图视野 | 先做 256、576、1296 行，敏感类别补半尺寸和原像素。画每类质量对实际耗时曲线 |
| 只改语言预算 | 同一高分输入、同一完整视觉塔、同一份路由前特征 | 查询全行、192、72。对照均匀空间抽取、原有路由。加上参考行数，报告语言端和总耗时 |
| 只改前置选窗 | [6.2](#part6) 的 256 行全局 + 320 行局部，固定窗数、尺寸、覆盖与坐标提示 | 均匀、随机多种子、梯度、参考差、频域。另做只看全局、只看局部。GT 选窗只供事后估算可达上限 |
| 只改剪枝位置 | 相同高清源、相同最终 K、位置与合并规则 | 记录浅层停止点、逐层真实行数、索引重排和实际跳过的算子，比较塔后同 K。先验证不剪时与原模型一致 |
| 比系统成本 | 同硬件、并发、精度、后端和质量目标 | 固定实际端到端时间或显存上限，比较直接缩图、全覆盖切块、选择性高清和混合方案。不同视图数时另报提示长度 |

参考设置先做 **1-shot 固定正常图**，查询变档时参考固定 576 行。再给关键档做参考与查询同尺度、只查离线库、0-shot 和 4-shot。禁用参考时同时移除依赖正常库的得分项，单独标明变化。多参考以工件为采样单位，至少换几组固定支持集，报告组间波动。若在 CPU 缓存图、GPU 缓存视觉特征或复用语言前缀，各自独立计时。支持集预编码按冷启动和实际复用次数摊销。

### 7.3　什么结果足以继续投入

- **数据和阈值。** 按工件分组，所有相机、分辨率、图块和问答留在同一侧。训练正常图建库，另留正常校准集，隔离已见测试。A2 公开集若用于挑方案，明确列为开发数据，保留未参与选择的评估样本。私测常规光、混合光分别列。阈值先按相同目标正常误报率校准，再冻结，另报沿用旧阈值的漂移。
- **空间和任务。** 按原始 GT 连通域面积、最小厚度、方向、边缘距离和光照分组。兼报 E007 的图级面积比 <0.25% 子集。候选覆盖报任意命中、覆盖至少一半和完全漏窗。最终定位在去补边、反变换、拼接后的原坐标计算，另保留官方评分网格。报告 I-AUROC/AP、P-AUROC/AP、固定阈值 F1、规定积分域的 AU-PRO、固定误报下的微缺陷召回、正常误报数与分母。QA 逐题配对，分列改对、改错和无效输出。
- **统计和计时。** 同一工件配对，按工件重采样估计差值区间，各类单列再宏平均。记录预热、同步、批量、输入顺序与输出 token。分解读盘解码、缩放或滤波、取窗、传输、视觉塔、建库或查库、路由、prefill、解码和热图复原。另测不插同步点的端到端 P50/P95、吞吐、峰值 allocated/reserved 与主机内存。MACs、FLOPs 和时间分别填列，注明乘加口径。
- **投入顺序。** 如果 576 行等比已经消除主要退化，先保留简单入口。如果高档只改善像素定位，把高清计算留给定位支路。若高档确有收益而均匀局部已能恢复大部分收益，优先采用均匀窗。若连 GT 选窗在同预算下都无改善，先排查局部上下文和评分器。频域方案只有在独立样本上比同面积空间基线少漏、正常误报可接受且计入筛选成本后仍有收益，才值得扩展。

<a id="audit"></a>

## 版本、证据和复查方式

- **检索与阅读。** 资料核对日 2026-12-25。从数据集主页、论文表格、VAND 提交及作者仓库反查，另按微小缺陷、整图、切块、局部复看、多尺度和正常库查找。以 2021–2026 年公开研究为主，含早期预印本和之后修订版。按具体章节、表格与代码路径选读（`partial`），总表是定向样本。AdaCLIP、VCP-CLIP、FE-CLIP、ANoCo 及 Qwen3-VL 在上述工业库的正式命令与最终网格保留为 D，未纳入统计。跨领域类比未作为工业效果证据。
- **来源口径。** 直接读取的论文表格为 `primary-paper`。论文转引其他工作的成绩仅作 `secondary-relay`。代码写明仓库、版本、文件及行号，正文中的参数与分支为静态源码事实。由参数推导的网格、窗数、存储和面积属 `estimate`。取舍、可能机制和实验设计为 `workspace-inference`。仅 5.5 所引原有运行归档列作 `local-measurement`。
- **版本复查。** 点击行号链接可在相应 commit 追到命令与变换。先看入口如何覆盖默认值，再查数据路径、构造参数、processor 和输出对齐。对有完整版本与函数定位的路径，`core-path-verified` 只覆盖所列代码段。只有作者说明的按 `docs-browsed`，论文独有的按 `unchecked`。公开仓库当前入口、论文原始运行和第三方实现分开标注。未归档的历史依赖版本、启动参数和服务器提交物仍有不确定性。
- **执行边界。** 本次资源 `unchecked`，执行 `not-run`，最近运行 `n/a`。复查脚本片段按原仓库相对路径阅读。未安装依赖、获取权重或数据集、跑基准或提交排行榜。后续若进入实测，建议每张图保留文件版本、原尺寸、参考 ID、变换矩阵、窗坐标、补边、实际网格、各层行数、评分尺寸及时间分解。
