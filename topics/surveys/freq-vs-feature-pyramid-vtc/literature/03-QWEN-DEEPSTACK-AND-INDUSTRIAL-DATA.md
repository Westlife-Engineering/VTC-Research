# Qwen 视觉接口与工业检验资产

**Qwen3-VL 的原生 DeepStack 横跨深度，所有抽取点共享同一个 patch 网格。** 以固定版本 Transformers 为核查对象。本文日期为 2026-12-02，状态为 Tier 2 静态核查。模型配置的 revision 标识读取的配置快照，所有原始输出均来自源码或论文；运行环境、权重、数据、评测器尚未组成就绪系统。

## 五个检查点与两条数据流

下面的层号均为 Python 零基索引，表中每个 revision 链接对应官方 config.json。图像空间 stride 以实际处理后的像素计算。

| Instruct 模型 | 视觉塔和步幅 | 原生取层、语言注入 | 配置快照 |
|---|---|---|---|
| Qwen2.5-VL-3B | 32 blocks，patch14，2×2 Merger；合并前/后 stride14/28 | 全注意层 7/15/23/31，其余窗口；只取最终输出给 LLM | [66285546d2b821cf421d4f5eb2576359d3770cd3](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/config.json) |
| Qwen2.5-VL-7B | 同上 | 同上；项目如取中层须自建旁路 | [cc594898137f460bfe9f0759e9844b3ce807cfb5](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/config.json) |
| Qwen3-VL-2B | 24 blocks，patch16，2×2 Merger；stride16/32 | [5,11,17]，各自 merger；依次在语言块 0/1/2 **之后**相加 | [89644892e4d85e24eaac8bacfd4f463576704203](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/89644892e4d85e24eaac8bacfd4f463576704203/config.json) |
| Qwen3-VL-4B | 24 blocks，patch16，2×2 Merger | [5,11,17]，注入次序同上 | [ebb281ec70b05090aa6165b016eac8ec08e71b17](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/ebb281ec70b05090aa6165b016eac8ec08e71b17/config.json) |
| Qwen3-VL-8B | 27 blocks，patch16，2×2 Merger | **[8,16,24]**，注入次序同上 | [0c351dd01ed87e9c1b53cbc748cba10e6187ff3b](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/config.json) |

Qwen2.5-VL 的窗口是 112 像素宽，对应 8×8 个 patch 或 4×4 个 merger 单元；全局/窗口注意的切换改变可见区域，空间格仍等长。Qwen3-VL 主视觉输出在语言块 0 前替换图像占位；三个中间层的独立 merger 对齐到同样的图像位置，语言块 1/2/3 首次消费前一块输出后加上的支流。四组 N×d 特征意味着四条数值来源，语言序列只占 N 个图像槽。实现与报告的“前三层”简写应以加法的位置区分。[Transformers v4.57.1 Qwen2.5-VL](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py) · [同版 Qwen3-VL](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)

## 可复用的对照实现

代码状态 `core-path-verified` 仅覆盖下表列出的入口；Dense Connector 仅读仓库文档。固定提交可以点击查看实际文件，各仓的模型改动、权重与任务后端需另作集成。

| 实现 | 固定 commit / 文件 | 读到的功能 |
|---|---|---|
| TokenPacker | [771a16e7462c3afb908a0c429513ba43f709f2c1](https://github.com/CircleRadon/TokenPacker/blob/771a16e7462c3afb908a0c429513ba43f709f2c1/llava/model/multimodal_projector/builder.py) | TokenPacker.forward/divide_feature，双线性生成粗 Q、分组并投影多层 K/V。 |
| Matryoshka MM | [ec30cd37f54934789501c6bf78ddc59e950b8d9a](https://github.com/mu-cai/matryoshka-mm/blob/ec30cd37f54934789501c6bf78ddc59e950b8d9a/llava/model/llava_arch.py) | LlavaMetaForCausalLM.matryoshka_vis_token_process，reshape 后 avg_pool2d，再回语言序列。 |
| Dense Connector | [0f8936c47bd785eaaa23ba498b465a0bf026e3b8](https://github.com/HJYao00/DenseConnector/blob/0f8936c47bd785eaaa23ba498b465a0bf026e3b8/README.md) | README 列 STI/SCI/DCI 与 AnyRes 变型。此行 docs-browsed。 |
| MMFuser | [2d296fc378214a638d69c5db40362e891d6c7ba5](https://github.com/yuecao0119/MMFuser/blob/2d296fc378214a638d69c5db40362e891d6c7ba5/llava/model/multimodal_projector/ms_cross_attn.py) | MSCrossAttnBlock.forward 与同目录 builder.build_vision_projector，源码依赖 MSDeformAttn，编译环境未验。 |
| S² | [9c008a37540e761f53574b488979db6e49a64312](https://github.com/bfshi/scaling_on_scales/blob/9c008a37540e761f53574b488979db6e49a64312/s2wrapper/core.py) | forward，bicubic 改图尺寸、split/merge，再用 area 对齐输出并通道拼接。 |
| FastVLM | [6f7b13179bbc81e6aa7d921bc7c6335c43904778](https://github.com/apple-aiml-research/ml-fastvlm/blob/6f7b13179bbc81e6aa7d921bc7c6335c43904778/llava/model/multimodal_encoder/mobileclip_encoder.py) | MobileCLIPVisionTower.forward_images/feature_select，核官方视觉特征到序列出口，延迟须在目标后端重测。 |

## 工业数据选用和隔离

这里列 13 项基准或数据来源。未下载数据，各入口的论文、官方数据卡及仓库访问日为 2026-12-02；明确版本号者照录，未固定数据字节的入口均为静态元数据。`Resources: requirements-listed`。拟议的留类、留线、留型号均应先检查元数据是否提供该 ID。材料没有该字段时，只能描述实际可做的隔离。

| 基准 / 入口 | 标注与可回答的问题 | 划分、访问及主要限制 |
|---|---|---|
| [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) | 15 类、5354 张、正常/异常与像素掩码；测图级拒收、像素定位和小面积分桶 | 正常训练、同类正常/异常测试。留整类另建协议；公开非商业研究条款。 |
| [MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2) | 八场景、极小目标与照明变化，公开子集带掩码；适合测像素宽度×分辨率和 AU-PRO@0.05（像素级 FPR 截断） | 正常 train/val，公开及私测分开，后者评分服务；CC BY-NC-SA 4.0。固定误报率零件召回另在可标定子集测。 |
| [MVTec LOCO AD](https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad) | 5 类 3644 张，结构和逻辑异常；sPRO 适应逻辑缺陷。用于检查保细节时全局关系是否退化 | 官方训练正常，区分结构与逻辑子组，按原件绑组；同类协议。 |
| [VisA / AWS](https://registry.opendata.aws/visa/) | 12 类 10821 张，图级与像素标注，含四种 PCB | CC BY 4.0，VisA_20220922.tar 与官方 split CSV，1-class/2-class 协议分开。MMAD 复用了本库底图。 |
| [Real-IAD](https://realiad4ad.github.io/Real-IAD/) | 30 类，约 15 万张，物件五视角、异常 mask；推荐样件级 recall@FPR 与像素 AP | 按件绑五视角，按类/产线另验。1024 版约 53GB（官方列量级），仅登记；下载和授权条件另核。 |
| [DeepPCB](https://github.com/tangsanli5201/DeepPCB) | 1500 对 PCB 的模板与待测图、6 类框，可测小框 AP；作者 scorer 的匹配 IoU >0.33 | 原稿 1000/500；HTA-Det 分作 1200/150/150。按板和模板来源分组；包含人工缺陷、限科研。不能当作真实焊点虚焊的充分验证。 |
| [KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/) | 约 230×630 表面图，划痕/小点，356 正、2979 负 | 官方 train 正 246/负 2085，test 正 110/负 894；CC BY-NC-SA 4.0。若缺线号，只称同源生产表面测试。 |
| [AutoVI](https://zenodo.org/records/10459003) | 汽车装配线六任务，3950 图，专家标注；测试真实生产成像中的人为故障 | 1530 train/2420 test，CC BY-NC-SA 4.0；公开元数据未核得厂号/线号，跨厂验证待定。 |
| [MMAD](https://openreview.net/pdf/8aa3adee6094aea85a72cb545bacff4023e6af1f.pdf) | 8366 图、39672 道选择题，测缺陷描述/位置/成因等问答 | 由四套母库衍生，按原图绑定问题，并联合母库去重；答题准确率与像素定位分别报。 |
| [Howells 实表视频](https://openaccess.thecvf.com/content/CVPR2021W/MAI/papers/Howells_Real-Time_Analogue_Gauge_Transcription_on_Mobile_Phone_CVPRW_2021_paper.pdf#page=7) | 六种实表与视频序列，含针角/读数；适合报角 MAE、返回帧覆盖 | [原始数据](https://www.jjcvision.com/projects/gauge_reading.html) CC BY-NC 4.0，六表每表三段；原版与 WACV 2024 修订标注不能混用；整表或整视频留出，邻帧不跨组。可用量程是否已给需单列。 |
| [DialBench / RPM10K](https://github.com/Event-AHU/DialBench/tree/7ea4d87a5445f656e20b88ec37705129996c18ec) | 10730 盘面样本，文本读数标注，按量程容差计分；[§5.1](https://arxiv.org/html/2511.21982v1#S5) 所谓角偏差按读数相对误差公式计算，表 5 有同格多层近邻 | 8730 训练/2000 持出（validation/test 的段落命名不同），论文按实例隔离；按型号外推前复核型号字段。代码许可与数据许可分别核对。 |
| [MeasureBench](https://huggingface.co/datasets/FlagEval/MeasureBench) | 真实 1272、合成 1170，测数值与单位；真实盘面含钟，可提 speedometer 子集 | 数据卡 CC BY-SA 4.0。保留官方复合评分与单独 MAE；移除了部分低清/遮挡样本，不能代表夜间车载视频。评测[固定提交](https://github.com/flageval-baai/MeasureBench/tree/d5bb8652dbde6b1b5507f89d37f73993af28b830)。 |
| [SyncG](https://doi.org/10.57967/hf/8201) | 20000 合成表盘，1920×1080，盘框、针 mask/角、刻度与数字框；可控制针宽及光照 | 原 16000/4000 按索引。机制实验应按模板、种子族留出；最终迁移留真实表与未见型号。 |

**计量落地。** 召回的阈值只用正常 dev 样件估计，预先规定样件级 FPR，再冻结阈值在未见组测实际 FPR 与召回；多视角先规定样件聚合规则。缺少物理标定时以像素宽和占比报告，亚毫米数值需相机标定或像素/mm 信息。仪表先统一同一物理单位，跨量程用满量程误差，另列无读数、解析失败、单位错误与覆盖率。保留车系/型号字段的可用性、工业原始图到问答图的对应关系及数据使用条款为 Tier 3 前置核验项。
## 源码回查与移植边界

代码证据为 `core-path-verified`，限 v4.57.1 指定符号的静态数据流。Qwen2.5 两尺寸视觉深度×宽度均为 32×1280，最终投影宽 2048/3584；Qwen3 的 2B、4B、8B 分别是 24×1024、24×1024、27×1152，所有主/支路投影宽分别为 2048、2560、4096。模型配置与代码标签分别固定，未加载权重。

| 代码位置 | 读到的行为及其约束 |
|---|---|
| Qwen2.5 的 [Qwen2_5_VisionTransformerPretrainedModel.get_window_index/forward](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L336-L464) 与 [PatchMerger](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L107-L120) | 窗口顺序重排并同步位置，全注意层按完整时间片处理，merger 后恢复网格顺序。先对每 patch 做 RMSNorm，再拼四个向量并投影。若取归序前的中间态，须显式复原位置。报告 v1 p.4 表1 的视觉 FFN 为 3456，固定 3B/7B config 为 3420，模型构造读 config。[报告](https://arxiv.org/pdf/2502.13923v1#page=4) |
| Qwen3 的 [Qwen3VLVisionModel.forward](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L568-L753) 与 [Qwen3VLVisionPatchMerger](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L93-L106) | 学习的 48×48 绝对位置表插值到实际网格，再与二维视觉 RoPE 配合；各 block 用整幅时间片。主路先做 LayerNorm(C)，支路先拼四向量再 LayerNorm(4C)，各自 4C→4C→D。直接互换不同 merger 会掺入归一化差异。 |
| [Qwen3VLTextModel.forward / _deepstack_process](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L848-L883)；[视觉特征切分与 masked_scatter](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L1050-L1175) | 共享视觉布尔掩码，在选定语言层的输出写入同长度支流。原图 grid 为 (t,h,w)，processor 生成 t·h·w/4 个占位；逐图切分同公式，scatter 前校验数量。 |
| [Qwen3VLModel.get_rope_index](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L916-L1013) 与 [prepare_inputs_for_generation](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L1375-L1414) | 原生逻辑枚举稠密 (t,h/2,w/2)；生成入口会重设 position_ids。把异构槽伪装成 1×K 会改写空间几何。接口适配要覆盖实际 generate、prefill 和后续解码。 |
| [Qwen2.5 位置](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L1079-L1119) 及 [Qwen3 处理器](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3_vl/processing_qwen3_vl.py#L185-L234) | 前者语言端[分段 M-RoPE](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L545-L587) [16,24,24]，后者语言端[交错 M-RoPE](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L278-L316) [24,20,20]；逐图实际槽和原图坐标须同步记录。 |

**可做的最小移植。** 首先在原生矩形格算好主路、三条支路和位置。用同一个 post-merger 原格索引 gather 四路及其坐标，按图重建占位和 mask，检查 cache_position、rope_deltas 及下一 token 的位置。融合产生的新粗槽另指定空间锚点，记录坐标与上游支撑；若各支路取点不同，就显式 scatter 到共同槽或为各路增加索引。只补零仍要为保留的序列位置付计算成本。该改动的形状、数值及真实节时均为 `unverified`。
