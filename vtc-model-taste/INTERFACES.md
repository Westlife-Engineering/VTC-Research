# 视觉接口、评测接入与压缩方法适配

2026-12-03 · Tier 1 / Tier 2 静态核查。宿主代码路径、方法移植和评测框架注册是三种独立证据。下表以公开 checkpoint 为样例。宿主的已查核心链路为 code `core-path-verified`，具体移植按表内标记，资源 `unchecked`，执行 `not-run`。网格与 token 数公式来自配置和源码，示例是手算。

## 视觉接口矩阵

**跨底座最易复用的切点是宿主完成原生视觉变换之后、首次语言层之前。** LLaVA-1.5 的固定格便于复跑旧方法。NeXT、OneVision 和 InternVL 要按视图管理 token；Qwen2.5-VL、Qwen3-VL、Qwen3.5 要同时保留原生视觉网格与供语言侧使用的位置。Qwen3-VL 的三路 DeepStack 和 Qwen3.5 的循环状态各自改变压缩接入条件。

| 样例模型 | 图像如何变成语言输入 | 位置、旁路与移植位置 |
| --- | --- | --- |
| **LLaVA-1.5-7B** · HF 转换版 | CLIP ViT-L/14@336，取倒数第二层，去 CLS 后每图 \(24\times24=576\)；1024 维经 MLP 投到 Llama/Vicuna 的语言嵌入。HF 处理器按网格扩占位再注入；原生 fork 可先保留一个图像 sentinel，再在模型内展开。 | 语言侧沿宿主一维序列。对规则格做 Fourier 或池化可放在 projector 前。对任意 token 子集，建议在视觉选择后保留合法占位、掩码与生成位置。旧 fork 的绝对起点只适用于特定 prompt 模板。 [配置][l15config] · [LlavaProcessor.replace_image_token][l15proc] · [LlavaModel.get_image_features / get_placeholder_mask][l15impl] |
| **LLaVA-NeXT / 1.6 Mistral-7B** · HF 转换版 | 每个 336 视图仍为 \(24\times24\)。原图先选配置中的目标分辨率和 tile 布局，额外保留全局视图。投影后把局部 tiles 拼二维画布、按原图比例 unpad，并在每行末尾加 `image_newline`。局部多 tile 支路，若 unpad 后是 \(h\times w\)，占位数为 \(576+h(w+1)\)。 | Mistral 一维位置；评测前锁定 Vicuna/Mistral/Qwen 变体及原生/HF 格式。每 tile 稀疏选点会破坏原生 `view`；若在 pack 后裁剪，要区分 base、局部 patch 和 newline。 [配置][lnconfig] · [LlavaNextModel.pack_image_features][lnimpl] · [LlavaNextProcessor._get_number_of_features][lnproc] |
| **LLaVA-OneVision Qwen2-7B-OV** · HF 转换版 | SigLIP-384/14、末层全取，单视图 \(27\times27=729\)，1152→3584。AnyRes 图像沿全局视图 + 局部 unpad 网格 + newline pack，`anyres_max_9` 可对局部网格插值缩小。HF 多图单视图支路用 \(729+1\)；视频对每帧视觉格池化后连成序列，末尾追加一个 newline。 | Qwen2 文本骨干用一维位置。记录实际 resize、内容类型及 newline；视频首段与静态图片的 token 数公式分别核对。只修改 ViT 输出长度会影响图像 pack 或视频池化。 [配置][lovconfig] · [LlavaOnevisionModel.pack_image_features][lovimpl] · [get_video_features][lovvideo] · [处理器图像分支][lovproc] |
| **LLaVA-OneVision-1.5 4B** · 独立系列 | RICE-ViT/14，原生分辨率，视觉 2D RoPE。当前 HF 集成按帧加入 CLS，编码后去 CLS，\(2\times2\) patch merger 输出 Qwen3 语言宽度 2560。每个视觉单元按处理后的 `image_grid_thw` 取 \(THW/4\)，有效静态空间步长 28 px。 | HF 实现 `get_image_features` 分图、`get_placeholder_mask` 校验、`forward` scatter，语言侧默认一维位置。原生 checkpoint 发布自定义类和 auto_map，HF 转换版走另一实现。原始 patch 顺序为 merge order。后 merger 做任意长度子集时需重建占位和分段。 [原生训练仓库][lo15repo] · [原生模型配置][lo15native] · [HF 转换配置][lo15config] · [HF VisionModel / get_image_features][lo15impl] · [HF scatter 与位置][lo15pos] |
| **Qwen2.5-VL-3B-Instruct** | 动态矩形按 \(14\times2=28\) 对齐，视频底层时间 patch 为 2。ViT 进行 window/full attention，\(2\times2\) merger 后逆转 window 排序，输出语言宽度 2048。每单元 \(K=T(H/2)(W/2)\)，其中 \(T,H,W\) 是预 merger 网格。 | 语言三轴 M-RoPE；视频时间轴还使用秒间隔。推荐保留原 `grid_thw` 供 ViT，后 merger 保留每单元索引或另建小格，随物理序列同步 `mm_token_type_ids`、占位、mask、逻辑位置与 `rope_deltas`。 [配置][q25config] · [预处理配置][q25image] · [处理器占位][q25proc] · [窗口、merger 与逆排序][q25vit] · [get_rope_index][q25rope] · [图像分段和校验][q25split] |
| **Qwen3-VL-4B-Instruct** | 动态矩形对齐 \(16\times2=32\)，图像/视频仍以实际 \(THW/4\) 槽进入语言侧。4B checkpoint 的视觉层索引为 `[5,11,17]`，各有专用 merger，三路分段对齐主路；该配置的投影宽度 2560。 | Interleaved M-RoPE。视频处理器加入时间戳文本，语言位置按每帧段处理。DeepStack 在语言 decoder blocks 0、1、2 后，对同一 `visual_pos_masks` 加视觉残差。对四路统一执行同一个保留索引；新格压缩还须定义四路同序输出。只压主路会导致形状错误、错配或改变具体实验臂。 [配置][q3config] · [视觉分支][q3vit] · [语言注入][q3stack] · [图像/视频联合槽位][q3join] · [处理器][q3proc] · [get_rope_index][q3rope] |
| **Qwen3.5-4B** | 视觉 patch 16、时间 patch 2、空间 merge 2，语言宽度 2560。仍有动态矩形、视觉坐标及语言三轴位置。4B 配置的 `deepstack_visual_indexes=[]`，该稠密实现的视觉返回主路。 | 32 层按三层 Gated DeltaNet、一层全注意力交替，共 24/8。全注意力层有逐位置 K/V，GDN 层更新卷积和循环状态。首次语言 prefill 前删槽可同时改写两类层的输入；运行中的删槽手术还涉及状态定义，无法从注意力层 K/V 序列长度直接推导。 [配置][q35config] · [视觉路径][q35vit] · [get_rope_index / compute_3d_position_ids][q35rope] · [GatedDeltaNet][q35state] · [层分派][q35layer] |
| **InternVL3-8B / InternVL3.5-8B** · 官方 GitHub 格式 | 动态切 tile，每 tile 448²，14 px patch。去 CLS 后 \(32\times32\)；`pixel_shuffle` 用 0.5 比例聚合为空间 \(16\times16\)、通道 4 倍，再 MLP 投到 3584（3 的 Qwen2）或 4096（3.5 的 Qwen3）。每实际 tile 256 槽；多 tile 通常另加 1 张全图 thumbnail。 | 语言侧由 `chat` 按 `num_patches_list` 展开 `<IMG_CONTEXT>`，`generate` 以替换整组掩码位置注入。按 tile 压缩、跨 tile 拼图压缩和 thumbnail 保留是不同策略；可变槽必须同步替换计数。3.5-Flash 是带 ViR 的另外一组 checkpoint。 [3 配置][i3config] · [3.5 配置][i35config] · [3 pixel_shuffle / extract_feature][i3impl] · [3.5 chat/generate][i35impl] · [切图实现][i3tiles] · [3.5 官方卡][i35card] |
| **Gemma 4 E4B-it** | patch 16，二维视觉位置，\(3\times3\) 池化。原生 `max_soft_tokens` 是配置上限，官方档位 70、140、280、560、1120。该 checkpoint 的 `image_seq_length=280`，按比例 resize 并以 48 px 倍数对齐；有效 patch 位从真实网格和 `image_position_ids` 去 padding 得到，processor 按实际池化后计数展开视觉占位。 | E4B 语言层有 PLE（逐层嵌入输入）及滑窗/全注意力层。PLE 由 token 恒等和语言主嵌入投影构造，区别于从多层 ViT 提取的旁路视觉向量。若重建序列，优先保留合法 token IDs 让 PLE 原生重算；自传输入嵌入须按该实现一致处理 PLE。入口保留图像边界。 [模型配置][g4config] · [处理配置][g4procconfig] · [预算和二维位置][g4image] · [注入与 PLE][g4impl] · [官方预算文档][g4doc] |

## 两档正式 checkpoint

档位按发布方型号名归类。同一档位可以同时列出该家族常用尺寸。下表锁定 checkpoint 修订，前表的处理尺寸、层索引、语言宽度等数值只对应各自样例配置。

| 家族 | 2B–4B | 7B–9B |
| --- | --- | --- |
| LLaVA-1.5 | 官方型号目录中无此档。 [模型目录][l15zoo] | [官方 Vicuna 7B][l15native]，或前表 [HF 转换版][l15config]。 |
| LLaVA-NeXT / 1.6 | 经典 1.6 官方型号目录中无此档。 [模型目录][l15zoo] | [官方 Mistral 7B][lnnative]，或前表 [HF 转换版][lnconfig]。 |
| LLaVA-OneVision | 官方发布为 0.5B / 7B / 72B，此档空缺。 [官方发布目录][lovzoo] | [官方 Qwen2 7B OV][lovnative]，另有前表的 [HF 转换版][lovconfig]。 |
| LLaVA-OneVision-1.5 | [官方 4B Instruct][lo15native]；[HF 转换版][lo15config]。 | [官方 8B Instruct][lo15native8]。 |
| Qwen2.5-VL | [官方 3B Instruct][q25config]。 | [官方 7B Instruct][q25config7]。 |
| Qwen3-VL | [官方 2B Instruct][q3config2]、[4B Instruct][q3config]。 | [官方 8B Instruct][q3config8]。 |
| Qwen3.5 | [官方 2B][q35config2]、[4B][q35config]。 | [官方 9B][q35config9]。 |
| InternVL3 | [官方 2B][i3config2]。 | [官方 8B][i3config]。 |
| InternVL3.5 | [官方 2B][i35config2]、[4B][i35config4]。 | [官方 8B][i35config]。 |
| Gemma 4 | [官方 E2B-it][g4config2] 为 2.3B effective、含嵌入 5.1B；[E4B-it][g4config] 是名义 E4B，实为 4.5B effective。 | 官方无独立 7B–9B 型号；同一个 E4B-it 的含嵌入体量为 8B。资源核算引用 total，模型计算口径保留 effective。 [Google 模型卡][g4sizes] |

## 原生评测入口

lmms-eval 固定 `096b24900e109fb52916e4c7f12ae41dc3913dc0`，VLMEvalKit 固定 `80641245e29fc4a97e538ad5ce85d1bba3ccc1cd`。下表记录注册与模型入口，正式对照还需固定 `pretrained`、adapter（含 Chat 或 Simple）、依赖、图像预处理、frame 与生成预算、thinking 与解码设置。 [lmms 模型注册][lmms] · [VLMEvalKit 注册][kit]

| 宿主 | lmms-eval | VLMEvalKit |
| --- | --- | --- |
| LLaVA-1.5 | `llava` 默认作者 Vicuna 7B 路径；`llava_hf` 默认 HF 7B 转换。 [原生类][lmmsl15] · [HF model_map][lmmslhf] | `llava_v1.5_7b` → `vlm.LLaVA`。 [注册][kitllava] |
| LLaVA-NeXT | `llava_hf` 以 checkpoint config 的 `llava_next` 选择 `LlavaNextForConditionalGeneration`；指定 Mistral 或 Vicuna。 [HF model_map][lmmslhf] | `llava_next_mistral_7b`、`llava_next_vicuna_7b` 等。 [注册][kitllava] |
| LLaVA-OneVision | 原生 `llava_onevision` 默认 `lmms-lab/llava-onevision-qwen2-7b-ov`；HF 路径可走 `llava_hf` 的 `llava_onevision` 分派。 [原生类][lmmslov] · [HF model_map][lmmslhf] | `llava_onevision_qwen2_7b_ov`（原生）、`llava-onevision-qwen2-7b-ov-hf`（HF）。 [注册][kitllava] |
| LLaVA-OneVision-1.5 | `llava_onevision1_5` 有 Simple/Chat，默认原生 8B，Simple 用 `AutoModelForCausalLM` 与 remote-code processor。HF 原生集成版 4B 的入口需单独验证。 [Simple][lmmslo15] · [Chat][lmmslo15chat] | `LLaVA-OneVision-1.5-8B-Instruct` → `LLaVA_OneVision_1_5`；本快照列出这个 8B 专用别名。 [注册][kitllava] |
| Qwen2.5-VL / Qwen3-VL | `qwen2_5_vl`、`qwen3_vl` 均有 Simple/Chat。前者 wrapper 默认模型为 3B，后者按配置分派 dense/MoE 等类。两种适配器须分别记录实际预处理与生成参数。 [Qwen2.5 Simple][lmmsq25] · [Qwen3 Simple][lmmsq3] | `Qwen2.5-VL-3B-Instruct`、`Qwen3-VL-4B-Instruct` 等。 [Qwen2.5 注册][kitq25] · [Qwen3 注册][kitq3] |
| Qwen3.5 | `qwen3_5` 提供 Simple/Chat，Simple 默认 4B，继承 Qwen3-VL 适配器并选该架构。 [Simple][lmmsq35] · [Chat][lmmsq35chat] | 本快照有 `Qwen3.5-27B`、`35B-A3B`、`122B-A10B`、`397B-A17B` 等预设。4B 需单独挂接该类与参数并验证。 [注册][kitq35] |
| InternVL3 / InternVL3.5 | `internvl3` 和 `internvl3_5`，分别默认官方 8B；后者继承前者。保留 `trust_remote_code` 修订和逐图原生 tiling。 [InternVL3][lmmsi3] · [InternVL3.5][lmmsi35] | `InternVL3-8B`、`InternVL3_5-8B`，还提供另一 `Thinking` 配置，须分别固定后端与模式。 [注册][kiti3] |
| Gemma 4 | `gemma4` Simple 的缺省模型是 31B，E4B 需显式指定。 [适配器][lmmsg4] | `Gemma4-E4B-it` → `vlm.Gemma4`。 [注册][kitg4] |

## 压缩方法的现成路径

**作者路径**指已核仓库存在模型接入。**移植**指另外维护的变体，计入不同实现。**论文**指报告有该宿主实验，公开代码范围另核。空缺统一记为此次指定快照未核到，尤其是新宿主上的同名移植。

| 方法 | 已查宿主和代码边界 | 换底座时影响复现的点 |
| --- | --- | --- |
| **FastV** | 作者仓库有 LLaVA-1.5 原生及旧 HF fork。旧 HF `LlamaModel.fastv_forward` 接收显式视觉起点和长度。另有 AngelSlim 的 Qwen2.5-VL 第三方对照，目前静态核到说明和配置入口。 [作者 README][fastvread] · [Llama 路径][fastvmodel] · [AngelSlim 对照入口][angel] · [FastV 配置][angelfastv] | 注意评分层需要实际可用的 attention，量延迟时锁定 eager/SDPA/FA 路径。同名的 token mask、物理 gather、静态 KV 剪枝要分别标注。迁 Qwen3-VL 先验证剪枝层前后的 DeepStack mask，迁 3.5 需定义哪些全注意力层提供分数及 GDN 状态如何处置。 |
| **DivPrune** | 作者在 LLaVA-1.5 通过 `LLaVAMetaForCausalLM.DivPrune` 选子集，当前代码选的是样本 0 的一段视觉 embedding，分数矩阵由余弦距离构造，按排序索引短缩输入。README 另给 LLaVA-1.6 效率路径。Qwen2.5-VL 为作者指向的 **MMTok 社区移植**，`SELECTION_METHOD=divprune` 后由同一索引裁视觉行与三轴位置。Gemma 4 为作者链接的 **VTBench 社区移植**，有 DivPrune 选择与 Gemma 注入实现。 [作者文档][dvpread] · [作者 gather][dvpgather] · [Qwen 移植源码][dvpmmtok] · [Gemma 选择器][dvpvt] · [Gemma 注入][dvpg4] | 旧代码的固定 prompt 分段、单图和多 batch 顺序要重审。VTBench 注入的 `pooler_output` 是裸 Tensor，而本页 Transformers 的原生返回按图切分并在注入端做 `torch.cat`。社区代码还写死 14px 的 dummy 输入，E4B 的实际 patch 是 16px。当前组合的插桩接口存在静态不匹配。 [当前 Gemma 注入][g4impl] |
| **VisionZip** | 作者提供 LLaVA 的 `visionzip(model, dominant, contextual)` patch、另有视频路径及 Qwen2.5-VL 作者移植。Qwen2.5 的 README 限 batch=1，`qwen2_5vl_visionzip.py` 在文本模型调用前重新构造主序列和位置。 [LLaVA 路径][vzipread] · [Qwen2.5 README][vzipqread] · [Qwen2.5 token 与位置][vzipq] | 显著性排序、代表位置与 contextual 聚合后继承的位置须随入口核实。既有 CLIP patch 依赖所选视觉 attention/hidden-state，换到 SigLIP、RICE 或有 merge-order 的底座要另查。 |
| **SparseVLM / SparseVLM+** | 作者 LLaVA-1.5 fork 有层内文本引导稀疏代码，原始/后续版本与 attention backend 可不同。ICML §4.1 加测 Mini-Gemini 和 **Qwen2-VL**；此次核验路径落在作者 LLaVA fork，发布说明还指向 VideoLLaVA 独立分支。论文 Qwen2-VL 与本表 Qwen2.5-VL 是不同宿主。 [作者版本与命令][svlmread] · [modelling_sparse_llama.py][svlmcode] · [ICML 论文 §4.1][svlmpaper] | 记录每次层内稀疏时的图像上下文长度、回收 token、位置和逐层 KV。模型演化或 FlashAttention 选路后重核文本分数来源与实际 gather。 |
| **Fourier Compressor** | 作者的 LLaVA-1.5 图像路径用 `apply_to_llava` 在 vision tower 与 projector 间压缩规则格。公开 Qwen2-VL / Qwen2.5-VL 分别有 `apply_to_qwen2_vl` / `apply_to_qwen2_5_vl`，在原生 merger 后做矩形小格 DCT/iDCT，并同步 processor 槽位。公开 LLaVA 多预算 checkpoint 与 Qwen 0.67 权重另列。 [作者模型与环境][fread] · [LLaVA hook][fllava] · [Qwen hook][fqwen] · [矩形处理][fhelpers] · [处理器改动][fproc] | 历史 Qwen demo 对应 Transformers 4.51.3。原网格用于 ViT，语言侧小格另记；LLaVA dense 权重临时打补丁与匹配预算的适配权重分臂。Qwen3-VL 的主支 + 三路旁路、Qwen3.5 两类层与当前 processor 都需单列验证。 |
| **Braco** | 作者主复现链定位 LLaVA-v1.5-7B，训练 compressor / projector，再做指令适配。LLaVA overlay 的 `encode_images` 经 projector，`BracoCompressor` 内实现变换骨架及空间槽。示例从训练 checkpoint 读取预算。 [作者训练和推理][brread] · [LLaVA overlay][brllava] · [compressor][brcode] | 保留具体预算及坐标参数化、\(K\) 槽组成、训练臂。当前作者路径可作为 LLaVA-1.5 极端预算对照；原生分辨率、其他骨干和多路注入仍需独立适配证据。 |

## 可判定的工程验收

- **限定因果切点。** 对旧方法同预算对照，固定视觉 resize、encoder 与原生 merger，再对齐第一次进入 LLM 的视觉位置数。原生低分辨率另作系统级对照，记录它在 ViT 前节省的成本。层内方法报告 `K(layer)` 与最终保留量。全局图、thumbnail、newline、图像起止符逐项报告。
- **记录实际网格。** 例如原生 Qwen2.5-VL 的处理后静态图为 \(448\times672\)，原格 \((1,32,48)\)，原生 merger 后 \(16\times24=384\)；同样的处理尺寸在 Qwen3-VL/3.5 对应 \(14\times21=294\)。这两个数都依赖于处理后的高度和宽度。输入图、adapter 的像素预算与实际 `grid_thw` 应留在同一条记录。
- **稀疏子集与小格重建用不同位置逻辑。** 原生坐标子集的 \((t,h,w)\) 可跳号，应携带逐图保留索引、视觉顺序和后继文本逻辑位置口径。矩形重建要记录输出格与其所代表的原格范围。物理 cache 槽、逻辑位置和 decode 的 delta 按实际调用重新核算。先测真正非方形、双图、左 padding batch、多步 decode，再声明支持这些路径。
- **测实际节省。** 在无压缩和压缩臂同时记录每阶段 shape、保留的轴序、每个媒体输入的占位匹配、DeepStack 各旁路形状、逐层 cache 或 recurrent state。发布速度需明确 encoder、compressor、prefill、首 token、decode 的计时边界，并固定模型输出长度与 kernel。开启 attention 诊断的运行和墙钟基准应分别标记。
- **旧工作复跑和新宿主验证各有可落脚的入口。** LLaVA-1.5 适合比对作者代码与极端定长图格，Qwen2.5-VL 适合动态矩形与公开 Fourier 权重，Qwen3-VL 用于考验多层并行视觉注入，Qwen3.5 用于检验当前混合解码器。InternVL3.5 与 Gemma 4 分别增加 tiling 与原生预算上限这两项外部验证；架构差异使它们适合作第二宿主而非直接合并分数。以上为工程判断，具体质量、速度和依赖兼容性待授权执行。

[l15config]: https://huggingface.co/llava-hf/llava-1.5-7b-hf/blob/b234b804b114d9e37bb655e11cbbb5f5e971b7a9/config.json
[l15proc]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/llava/processing_llava.py#L63-L69
[l15impl]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/llava/modeling_llava.py#L123-L193
[lnconfig]: https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf/blob/2424fdd47412fccc66d91719126b420e9fbd7065/config.json
[lnimpl]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/llava_next/modeling_llava_next.py#L242-L309
[lnproc]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/llava_next/processing_llava_next.py#L71-L123
[lovconfig]: https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf/blob/bd59bb6b49b85cd397030e121a920dabea0cb734/config.json
[lovimpl]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/llava_onevision/modeling_llava_onevision.py#L245-L312
[lovvideo]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/llava_onevision/modeling_llava_onevision.py#L505-L566
[lovproc]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/llava_onevision/processing_llava_onevision.py#L74-L152
[lo15repo]: https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-1.5/tree/581a28ff3dfbb1f92dd587c556c2f3ea71154af7
[lo15native]: https://huggingface.co/lmms-lab/LLaVA-OneVision-1.5-4B-Instruct/blob/7a59d7ab7da20f858f8c392089bf5ed299b7fb74/config.json
[lo15config]: https://huggingface.co/Deep-VLM/LLaVA-OneVision-1.5-4B-Instruct-hf/blob/a0e80894787a0f0eb801dd4dfd5ad2a15a09902b/config.json
[lo15impl]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/llava_onevision1_5/modeling_llava_onevision1_5.py#L390-L497
[lo15pos]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/llava_onevision1_5/modeling_llava_onevision1_5.py#L579-L609
[q25config]: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/config.json
[q25image]: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/preprocessor_config.json
[q25proc]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/qwen2_5_vl/processing_qwen2_5_vl.py#L51-L75
[q25vit]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L422-L491
[q25rope]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L934-L1046
[q25split]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L1069-L1168
[q3config]: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/ebb281ec70b05090aa6165b016eac8ec08e71b17/config.json
[q3vit]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L652-L722
[q3stack]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L805-L850
[q3join]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L1178-L1242
[q3proc]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/qwen3_vl/processing_qwen3_vl.py#L73-L127
[q3rope]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L918-L1001
[q35config]: https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json
[q35vit]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L1198-L1285
[q35rope]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L1442-L1652
[q35state]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L555-L793
[q35layer]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L935-L990
[i3config]: https://huggingface.co/OpenGVLab/InternVL3-8B/blob/853e3a797a661694b1b8ece0cb72dc2b23e3dac9/config.json
[i35config]: https://huggingface.co/OpenGVLab/InternVL3_5-8B/blob/9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79/config.json
[i3impl]: https://huggingface.co/OpenGVLab/InternVL3-8B/blob/853e3a797a661694b1b8ece0cb72dc2b23e3dac9/modeling_internvl_chat.py#L168-L202
[i35impl]: https://huggingface.co/OpenGVLab/InternVL3_5-8B/blob/9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79/modeling_internvl_chat.py#L264-L354
[i3tiles]: https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/096b24900e109fb52916e4c7f12ae41dc3913dc0/lmms_eval/models/simple/internvl3.py#L87-L152
[i35card]: https://huggingface.co/OpenGVLab/InternVL3_5-8B/blob/9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79/README.md
[g4config]: https://huggingface.co/google/gemma-4-E4B-it/blob/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c/config.json
[g4procconfig]: https://huggingface.co/google/gemma-4-E4B-it/blob/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c/processor_config.json
[g4image]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/gemma4/image_processing_gemma4.py#L203-L276
[g4impl]: https://github.com/huggingface/transformers/blob/361580dc5400f3777177a02c0f825a7de7f65b67/src/transformers/models/gemma4/modeling_gemma4.py#L2367-L2422
[g4doc]: https://huggingface.co/docs/transformers/v5.8.0/en/model_doc/gemma4
[lmms]: https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/096b24900e109fb52916e4c7f12ae41dc3913dc0/lmms_eval/models/__init__.py#L36-L176
[kit]: https://github.com/open-compass/VLMEvalKit/blob/80641245e29fc4a97e538ad5ce85d1bba3ccc1cd/vlmeval/config.py
[kitllava]: https://github.com/open-compass/VLMEvalKit/blob/80641245e29fc4a97e538ad5ce85d1bba3ccc1cd/vlmeval/config.py#L1050-L1120
[kitq25]: https://github.com/open-compass/VLMEvalKit/blob/80641245e29fc4a97e538ad5ce85d1bba3ccc1cd/vlmeval/config.py#L2015-L2035
[kitq3]: https://github.com/open-compass/VLMEvalKit/blob/80641245e29fc4a97e538ad5ce85d1bba3ccc1cd/vlmeval/config.py#L1476-L1511
[kitq35]: https://github.com/open-compass/VLMEvalKit/blob/80641245e29fc4a97e538ad5ce85d1bba3ccc1cd/vlmeval/config.py#L1640-L1684
[kiti3]: https://github.com/open-compass/VLMEvalKit/blob/80641245e29fc4a97e538ad5ce85d1bba3ccc1cd/vlmeval/config.py#L1314-L1380
[kitg4]: https://github.com/open-compass/VLMEvalKit/blob/80641245e29fc4a97e538ad5ce85d1bba3ccc1cd/vlmeval/config.py#L2301-L2307
[lmmsl15]: https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/096b24900e109fb52916e4c7f12ae41dc3913dc0/lmms_eval/models/simple/llava.py#L47-L103
[lmmslhf]: https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/096b24900e109fb52916e4c7f12ae41dc3913dc0/lmms_eval/models/simple/llava_hf.py#L34-L102
[lmmslov]: https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/096b24900e109fb52916e4c7f12ae41dc3913dc0/lmms_eval/models/simple/llava_onevision.py#L66-L143
[lmmslo15]: https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/096b24900e109fb52916e4c7f12ae41dc3913dc0/lmms_eval/models/simple/llava_onevision1_5.py#L23-L105
[lmmslo15chat]: https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/096b24900e109fb52916e4c7f12ae41dc3913dc0/lmms_eval/models/chat/llava_onevision1_5.py
[lmmsq25]: https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/096b24900e109fb52916e4c7f12ae41dc3913dc0/lmms_eval/models/simple/qwen2_5_vl.py#L160-L236
[lmmsq3]: https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/096b24900e109fb52916e4c7f12ae41dc3913dc0/lmms_eval/models/simple/qwen3_vl.py#L34-L84
[lmmsq35]: https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/096b24900e109fb52916e4c7f12ae41dc3913dc0/lmms_eval/models/simple/qwen3_5.py
[lmmsq35chat]: https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/096b24900e109fb52916e4c7f12ae41dc3913dc0/lmms_eval/models/chat/qwen3_5.py
[lmmsi3]: https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/096b24900e109fb52916e4c7f12ae41dc3913dc0/lmms_eval/models/simple/internvl3.py#L222-L308
[lmmsi35]: https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/096b24900e109fb52916e4c7f12ae41dc3913dc0/lmms_eval/models/simple/internvl3_5.py
[lmmsg4]: https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/096b24900e109fb52916e4c7f12ae41dc3913dc0/lmms_eval/models/simple/gemma4.py#L38-L83
[fastvread]: https://github.com/pkunlp-icler/FastV/blob/d1659729b5bf1be225e99ee15783deeea80f63b1/README.md#L95-L207
[fastvmodel]: https://github.com/pkunlp-icler/FastV/blob/d1659729b5bf1be225e99ee15783deeea80f63b1/src/FastV/llava-hf/transformers/src/transformers/models/llama/modeling_llama.py#L970-L1108
[angel]: https://github.com/Tencent/AngelSlim/blob/9f3a890737f4cd9988aa65418cfdbcc7e2e181c6/README.md#L843-L889
[angelfastv]: https://github.com/Tencent/AngelSlim/blob/9f3a890737f4cd9988aa65418cfdbcc7e2e181c6/configs/qwen2_5_vl/pruning/fastv_r0.9.yaml
[dvpread]: https://github.com/vbdi/divprune/blob/799e2d950aa01ba7860907f5a6d86061f885dca6/README.md#L28-L58
[dvpgather]: https://github.com/vbdi/divprune/blob/799e2d950aa01ba7860907f5a6d86061f885dca6/LLaVA/llava/model/llava_arch.py#L365-L386
[dvpmmtok]: https://github.com/Ironieser/MMTok/blob/8e2686836ed5bbe05d064f1d1c20e50c73c70b94/mmtok/qwen/qwen2_5_VLmodel_mmtok.py#L151-L224
[dvpvt]: https://github.com/radosc/vtbench/blob/6c244410edb5523053cafed9bdd39d6af763da57/compressors/divprune.py#L30-L83
[dvpg4]: https://github.com/radosc/vtbench/blob/6c244410edb5523053cafed9bdd39d6af763da57/models/gemma4/backend.py#L258-L351
[vzipread]: https://github.com/JIA-Lab-research/VisionZip/blob/8f86b55c6f000eb033e6912538af2dd7dcb30502/README.md#L118-L156
[vzipqread]: https://github.com/JIA-Lab-research/VisionZip/blob/8f86b55c6f000eb033e6912538af2dd7dcb30502/Qwen2_5_VL/README.md
[vzipq]: https://github.com/JIA-Lab-research/VisionZip/blob/8f86b55c6f000eb033e6912538af2dd7dcb30502/Qwen2_5_VL/qwen2_5vl_visionzip.py#L1915-L1970
[svlmread]: https://github.com/Gumpest/SparseVLMs/blob/a9e71427220c4cacb6afb5a96d23cfb43142e0c3/README.md
[svlmcode]: https://github.com/Gumpest/SparseVLMs/blob/a9e71427220c4cacb6afb5a96d23cfb43142e0c3/llava/model/language_model/modelling_sparse_llama.py
[svlmpaper]: https://openreview.net/pdf/d487fc63ba4127ddc8221bb5477e83012acb8198.pdf#page=5
[fread]: https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/README.md#L41-L159
[fllava]: https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/llava/monkey_patch.py
[fqwen]: https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/qwen_vl/monkey_patch.py
[fhelpers]: https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/qwen_vl/helpers.py
[fproc]: https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/qwen_vl/processor_patch.py
[brread]: https://github.com/zrrraa/Braco/blob/05ef563f7720ca29bd5f58e081e141489d955bea/README.md#L55-L108
[brllava]: https://github.com/zrrraa/Braco/blob/05ef563f7720ca29bd5f58e081e141489d955bea/integrations/overlays/llava/llava/model/llava_arch.py#L159-L169
[brcode]: https://github.com/zrrraa/Braco/blob/05ef563f7720ca29bd5f58e081e141489d955bea/src/braco/compressor.py#L301-L351
[l15zoo]: https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/docs/MODEL_ZOO.md#llava-v16
[l15native]: https://huggingface.co/liuhaotian/llava-v1.5-7b/blob/4481d270cc22fd5c4d1bb5df129622006ccd9234/config.json
[lnnative]: https://huggingface.co/liuhaotian/llava-v1.6-mistral-7b/blob/f13b6254afb9d96a82e6f568d7a01101923b3ed9/config.json
[lovzoo]: https://llava-vl.github.io/blog/2024-08-05-llava-onevision/
[lovnative]: https://huggingface.co/lmms-lab/llava-onevision-qwen2-7b-ov/blob/0b07bf7565e244cf4f39982249eafe8cd799d6dd/config.json
[lo15native8]: https://huggingface.co/lmms-lab/LLaVA-OneVision-1.5-8B-Instruct/blob/e137910552d616eb0f7305147ca054311a90c542/config.json
[q25config7]: https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/config.json
[q3config2]: https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/89644892e4d85e24eaac8bacfd4f463576704203/config.json
[q3config8]: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/config.json
[q35config2]: https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json
[q35config9]: https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json
[i3config2]: https://huggingface.co/OpenGVLab/InternVL3-2B/blob/899155015275a9b7338c7f4677e19c784e0e5a21/config.json
[i35config2]: https://huggingface.co/OpenGVLab/InternVL3_5-2B/blob/7d7bd7bcc35b77b391883ebd7f9686cfa0e25cc0/config.json
[i35config4]: https://huggingface.co/OpenGVLab/InternVL3_5-4B/blob/481f6e32467eab4e922ccd7fd6cf420441a62331/config.json
[g4config2]: https://huggingface.co/google/gemma-4-E2B-it/blob/4adf15748de9e1a0097b6274cee9c15836c41c37/config.json
[g4sizes]: https://huggingface.co/google/gemma-4-E4B-it/blob/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c/README.md
