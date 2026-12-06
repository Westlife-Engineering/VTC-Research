# Phase 3 独立静态审核

2026-12-02。审核覆盖算子调用、五个固定 Qwen 配置、预算与工业评测、12 篇候选的原件和排重。代码与宿主结论可进入 Phase 4 综合，候选可进入 A4 终审。试验资源仍为 `requirements-listed`，执行为 `not-run`。Phase 5 写入由 A4 通过后触发。

## 源码和形状

| 核对项 | 原证据及结论 | 状态 |
| --- | --- | --- |
| PyWavelets 与 pytorch_wavelets | 前者 `dwt_coeff_len` 给常用边界模式的逐轴公式，periodization 为向上取半。后者 `DWTForward/Inverse` 用多级分组滤波，DTCWT `forward` 首级复制奇数尾边，后续低通遇未整除 4 则首尾各加一格。默认高频有 6 个方向和 2 个实分量，正常偶格的二维冗余约四倍，补齐后按真实系数形状记账。两者形状和裁边条款与说明一致。 [PyWavelets 固定源码](https://github.com/PyWavelets/pywt/blob/c3cd0a001c33e345219626b46c43d19e7acc0c22/pywt/_dwt.py#L82) · [DWT 固定源码](https://github.com/fbcotter/pytorch_wavelets/blob/9a0c507f04f43c5397e384bb6be8340169b2fd9a/pytorch_wavelets/dwt/transform2d.py#L20) · [DTCWT 固定源码](https://github.com/fbcotter/pytorch_wavelets/blob/9a0c507f04f43c5397e384bb6be8340169b2fd9a/pytorch_wavelets/dtcwt/transform2d.py#L87) | `verified` |
| ptwt、Kymatio 与 lifting | ptwt 的常规卷积级联边界枚举含 periodic，输入 dtype 检查只放行 FP32/FP64。Kymatio 固定输入 shape，最短轴须 ≥ 2^J。Torch 后端的 `Pad.build` 用反射补齐和极端等长分支，`rfft` 在当前 torch 路径把输入 dtype 传给 `view_as_complex`。CDF lifting 示例直接交错切分，奇偶轴需先对齐。编译图和取整标准兼容留到执行核对。 [ptwt 类型与模式](https://github.com/v0lta/PyTorch-Wavelet-Toolbox/blob/dd2d6f5dffa29625fa443256618484c21f3ab5c7/src/ptwt/constants.py#L26) · [Kymatio shape](https://github.com/kymatio/kymatio/blob/50d7461db6111eb4b20d32e670a5556d4da6134f/kymatio/scattering2d/frontend/base_frontend.py#L19) · [Torch FFT 路径](https://github.com/kymatio/kymatio/blob/50d7461db6111eb4b20d32e670a5556d4da6134f/kymatio/scattering2d/backend/torch_backend.py#L134) · [lifting 交错切分](https://github.com/uladzislau-varabei/torch-wavelet-lifting/blob/37a6c7dad63f216ec65d5cd8ec02b23a89483188/wavelets/utils.py#L92) | `verified` |
| Wave-ViT 奇数网格 | 旧文把奇格失败点写成 IDWT 回到原 H×W 的 reshape。固定提交 `WaveAttention.forward` 先按 IDWT 自己的输出宽高展平，随后同原网格注意输出拼接才失配。修订已到位，且补明一部分层的 `sr_ratio` 卷积还会改变 K/V。 [展平和拼接](https://github.com/YehLi/ImageNetModel/blob/0b4302e0b10ff12013b03b799dda50393efa69a9/classification/wavevit.py#L203) | `verified` |
| WaveCNet 与 Fast WTConv | WaveCNet `pool_only=True` 保留 stem stride 2，再进 WaveCNet Downsample。Fast WTConv CUDA 头有 BF16 存储和转换分派，内部算术转 FP32。作者的 Haar 加速口径限指定设备、核大小、精度与旧 WTConv 对照。 [WaveCNet stem](https://github.com/LiQiufu/WaveCNet/blob/e54922f5a79237b7946da07669910336709c5e9e/models_dwt/resnet.py#L153) · [Fast WTConv dtype](https://github.com/BGU-CS-VIL/WTConv/blob/4a84da2218924b3973de2235d641f2ecf969c346/fast_wtconv/cuda_haar/haar_common.cuh#L47) · [作者性能说明](https://github.com/BGU-CS-VIL/WTConv/blob/4a84da2218924b3973de2235d641f2ecf969c346/fast_wtconv/README.md#performance) | `verified` |
| WaveZip | 源码栏保留 `unchecked`。可引用的方法层级是 arXiv v2 §3 和附录，按时间 Haar、空间 db4 和恢复网格解释。 [固定原文](https://arxiv.org/html/2607.23265v2) | `pending-check`，限源码 |

五个模型的官方配置逐一对照，2.5 的视觉深度 32、宽度 1280、patch 14、合并后步长 28，3B/7B 投影宽 2048/3584。3-VL 2B/4B 的视觉配置为 24×1024，旁路层索引是 5、11、17，投影宽 2048/2560。8B 为 27×1152，旁路层 8、16、24，输出宽 4096。三种 Qwen3-VL 的 patch 均为 16，合并后步长 32。 [2.5-3B 配置](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/config.json) · [2.5-7B 配置](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/config.json) · [3-2B 配置](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/89644892e4d85e24eaac8bacfd4f463576704203/config.json) · [3-4B 配置](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/ebb281ec70b05090aa6165b016eac8ec08e71b17/config.json) · [3-8B 配置](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/config.json)

2.5 的窗索引按 2×2 merged block 重排，主路在 projector 后逆排。3-VL 主路先做 patch 级 LayerNorm，三路 DeepStack 在拼块后做 LayerNorm，按同一视觉 mask 分别加到语言块 0/1/2 的输出。固定版本中，2.5 生成在未给位置时组合一轴文本及三轴 M-RoPE，3-VL 生成入口把位置清空并在 forward 重建。后续若真实接入，必须分别验证稀疏坐标、占位同序、旁路、cache、`rope_deltas` 与连续解码。 [2.5 窗口](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L365) · [2.5 生成](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L1516) · [3-VL 源码](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)

独立复算 672×896 输入例。2.5 得 24×32、N=768、40% 向上取整 K=308，periodization 的 LL 为 192。3-VL 得 21×28、N=588、K=236、LL=154。在 3-VL 例中使用存储长度 10 的对称延拓，低频格为 15×18=270，超过 40% 全预算。20% 的上限分别为 154 和 118，两个示例均容不下一级完整 LL。约束来自形状计算，适用前提是后 merger 的逐行格与所列边界模式。03 的三个本地链接均存在，代码、配置与评分入口共列出 16 个全长 SHA。

## 工业数据抽查

- KolektorSDD2 的官方 246 正和 2085 负训练样本、110 正和 894 负测试样本、约 230×630 及使用许可一致。MVTec AD 2 的公开与私有标签边界、八场景及 AU-PRO 在像素 FPR 0.05 截断均与原文一致。VisA 的 12 类、10821 图、双层标注、归档名和许可证与 AWS 数据卡一致。 [Kolektor 发布页](https://www.vicos.si/resources/kolektorsdd2/) · [MVTec AD 2 论文 §4.2](https://link.springer.com/article/10.1007/s11263-026-02743-0) · [VisA 数据卡](https://registry.opendata.aws/visa/)
- CSB v2 的原图、真值和裁块形态与数据登记一致。CrackSeg9k v1 §3 列出的 9255 张及 90/5/5 指发布划分，附录 A 的作者 benchmark 使用分层 90/10，复述 benchmark 时应另报。论文附录 B 明确发布处理到 400²。03 将这组数限定在发布形态，分桶要求与母图绑定。 [CSB 数据登记](https://research.tue.nl/en/datasets/cracks-in-steel-bridges-csb-dataset-data-underlying-the-publicati-2/) · [CrackSeg9k v1 §3 和附录](https://arxiv.org/pdf/2208.13054v1#page=18)
- RealGauges 用整表与时序绑定，Pointer-10K 有方向向量及非商用许可；MeasureBench 明列 `evaluator_kwargs`，部分任务按数值区间与单位判定。DialBench §5.1 的 `Rel` 是相对读数误差，文中称 angular，03 将它列作读数代理，真实角误差另以几何标注计算。角误差回绕、原图/resize 后线宽、同图和同母件关联均有明确计算边界。工业元数据、数据字节和评分入口实跑仍按 03 挂起。 [RealGauges 作者页](https://www.jjcvision.com/projects/gauge_reading.html) · [Pointer-10K 官方仓](https://github.com/DrawZeroPoint/VectorDetectionNetwork#the-pointer-10k-dataset) · [MeasureBench 数据卡](https://huggingface.co/datasets/FlagEval/MeasureBench) · [DialBench v1 §5](https://arxiv.org/html/2511.21982v1#S5)

## 12 篇动态排重与版本

直接读取 MLLM schema v1 登记表共 93 项、Wiki 索引、七篇种子实际页面和原件路径。12 个候选逐一查正规化标题、正式 DOI、简称、目标路径，并对 139 个现有 Raw PDF 以字节长度过滤后比 SHA-256。未发现已存在的同一身份、同名目标文件或逐字节副本。12/12 个缓存均可打开，实际页数与 SHA-256 和 05 一致。四个建议落点主题当前存在，11 篇研究论文归 `vision/representation`。C06 的 survey 原件及唯一页目标另查为未占用。三组各 4 篇，候选内无交叉分配。最终入库前由主进程重读最新登记表。

| 要点 | 原始定位、修订与复核 | 状态 |
| --- | --- | --- |
| C06 类型 | Selesnick 等的 IEEE SPM 原件 p.1 自称 tutorial，正式来源题名和 DOI 一致。05 改为 `survey`，指定 `raw/surveys/` 和 `wiki/surveys/`，引用其自有说明图时注明用途，被综述论文另按原身份。 [镜像原件 p.1](https://www.math.ucdavis.edu/~saito/data/summer08/selesnick-baraniuk-kinsbury-cwt.pdf#page=1) · [正式 DOI](https://doi.org/10.1109/MSP.2005.1550194) | `verified` |
| C10 题名 | 2002-11 作者稿首页与 2004 卷期正式题名相差 `Piecewise`，线上发表日期 2003-11-14。05 现已区分实际原件与卷期身份。 [作者版 p.1](https://candes.su.domains/publications/downloads/CurveEdges.pdf#page=1) · [Wiley 出版记录](https://onlinelibrary.wiley.com/doi/abs/10.1002/cpa.10116) | `verified` |
| C16 物理页序 | 已看作者稿的逆序标题页，实际位于文件第 29 页。与 Elsevier 1996 卷期题名和作者相符。 [作者版 p.29](https://cm-bell-labs.github.io/who/wim/papers/lift1.pdf#page=29) · [正式出版记录](https://www.sciencedirect.com/science/article/pii/S1063520396900159) | `verified` |
| 其余正式身份 | C02/C03/C11/C12/C17/C19/C20 对照出版商登记至 Crossref 的 DOI 题名和卷期。C09 由作者所在 Illinois 的研究记录与缓存首页交叉核实，C13 由作者所在 Vienna 研究记录和 arXiv v1 原件核实，正式 ACM 42(1) 与缓存版本分列。 [C09 正式身份](https://experts.illinois.edu/en/publications/the-contourlet-transform-an-efficient-directional-multiresolution/) · [C13 正式身份](https://ucrisportal.univie.ac.at/en/publications/shearlab-3d-faithful-digital-shearlet-transforms-based-on-compact/) | `verified` |

本次核验支持既有主题之间的来源分工。各条 `integrated_topics` 以实际主题正文的定义、比较、条件或纠错为准。正式入库的学术阅读范围、实际主题改写和结构健康检查在 Phase 5 验收。
