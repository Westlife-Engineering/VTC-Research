# 首日探针　同样的放大区域，DCT 还能多读对什么

**可行性判断。** 单卡 24 GB、权重和切片已在本地、候选读出与 scorer 已接好时，Qwen2.5-VL-3B 的冻结小切片可作分钟级首筛。今天完成的是静态核查，候选 runner 尚待实现。T=3 保留。分钟数只指已热环境中的一次小切片；实现、下载、首次编译和足以检验非劣性的正式评测另计。全部配置和命令 `unverified`；候选代码 `unchecked`，资源 `requirements-listed`，执行 `not-run`，最近运行 `n/a`。

## 同图、同题、同实际槽的最小比较

1. **先核接线。** 单卡 BF16、batch=1、单图无 pad、同模板贪心、每题最多 12 个新 token。原图经同一 processor 保长宽比，初筛将原语言槽数限制在 256–576。保存原始像素尺寸、处理后尺寸、原 `grid_thw`、patch 合并前后长度和 SHA。先在 native 3B 用未改路径与 K=L 的旁路比较输入 IDs、三轴位置、首步 logits 和连续两个解码步。以相同后端重复 dense 的数值差作为误差参考，同精度贪心结果须一致；否则先修 runner。
2. **预先选图。** 从 TextVQA val（无外部 OCR 提示）、DocVQA val、GQA balanced testdev 各按图或文档 ID 哈希挑 2 个不同组，共 6 组，每组 1 题；横/竖都要有，记录不足的桶和实际分母。先按可见尺寸和问题类型筛，不按 dense 能否答对入组。开发、独立验证和未来训练的图/文档不交叠；保留图像、问题、真值及评测版本清单。诊断小字对照另做同布局仅改一笔的图对及带条纹诱饵的控制，不并入真实任务分数。
3. **第一轮只扫两档。** 固定 K=23 和 64（一低一中）；把易算的 2×2 做全，即单位坐标/内容形变 × 区域平均/DCT，加入**同形变、同槽锚的抗混叠 Lanczos-3**。形变臂共享同一张全分辨率特征重采样结果、抗混叠前处理、有效采样位置、整数 M-RoPE、文本偏移和轻接口（此轮恒等）。部分列按各行自身宽度划分面积池化单元，部分行交换两轴，按各列自身高度划分。Lanczos 使用同一单元中心和两轴尺度，按局部目标 footprint 扩核，固定边界延拓并归一权重，登记实际核宽。单位变形有自己的几何锚，和形变臂的差衡量整个几何修改。每题每档 5 臂，共 60 次短答，另有 6 次 dense 参照。条件允许再加同坐标直接点采样，不据此取代抗混叠强对照。
4. **读出两项答案。** 在每题上分别计算形变 DCT 减形变池化/Lanczos 的质量差，以及 DCT 相对池化的优势在形变前后改变多少。TextVQA 按多答案共识，DocVQA 按 ANLS，GQA 按归一化 EM；逐任务列五臂原始分和 dense 原分。用预登记的满分/非满分阈值列逐题错→对、对→错，两种方向都列，同时保留连续分差。位置、范数、局部字符对在保留频带的可区分性、原图锚覆盖/碰撞和错误字符串用于解释。首轮 6 组只读个案与可重复故障，不报有统计把握的题库胜率。
5. **按错误扩大范围。** 在同一冻结宿主上加 9/16/36/97/144/256 及横竖桶；先和官方 Fourier 0.67 做原配方回放，再在该检查点**内部**开关幅值校准、粗格/原格位置与候选。0.67 是每轴比例，逐图给出实际 $K_0$，所有平行臂取同一 $K_0$。绝对得分不用于比较不同权重的算子优劣。加入源像素缩图（记录实际槽和像素，形状限制导致槽数不同时单列）、真/错位密度、紧排行 DCT/QR，在 $6\times12,K=31$ 等部分条带上专测。Qwen3 再加三路注入的 shape、顺序和坐标检查；在独立子集中测 RefCOCO 或有坐标真值的单图题确认布局。

**可证伪的停线。** 合成常量、错位映射、K/L、归一位置或 dense 续接不对，判实现故障。真实字符对在 merger 输出已分不出，说明这一位置缺少该类证据。小样本的负结果只会降低优先级；如果经等曝光的配对验证后，同变形池化/强重采样已经解释读字收益，布局、延迟和跨预算折损也没有独立优势，则终止方法路线。正向首筛只够支持轻适配试验。最终使用 [方法裁决中的专训折损容差](../literature/02-METHODS-AND-VERDICT.md)；两种归因及部署成本分开报。

## 固定资产与尚缺的实现

访问日 2026-12-01，以下 revision 仅表示公开接口或文件版本。公开数据集、目标 GPU、运行环境和本地快照尚未联合核验。

| 资产 | 固定 revision 与检查边界 |
| --- | --- |
| Qwen2.5-VL-3B-Instruct，native 对照 | `66285546d2b821cf421d4f5eb2576359d3770cd3`，hidden size 2048；部署时记录实际加载的两分片及 processor 配置。[HF 固定树](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3) |
| Fourier-Qwen2.5-VL-3B-0.67，适配权重参照 | `efa34af7f4a8a63503d700e5e8595235960f8a67`，两分片；用作者配比复核后才改轴比。[HF 固定树](https://huggingface.co/whyisverysmart/Fourier-Qwen2.5-VL-3B-0.67/tree/efa34af7f4a8a63503d700e5e8595235960f8a67) |
| Fourier 官方压缩和演示 | `3e30ffa8dd24fde54f1326cacf217529344f6a16`，`compress`、`compress_visual_output`、`patch_processor`、`examples/infer_qwen2_5_vl.py::main`。现有 CLI 只提供逐轴比例。类级补丁与 native 分进程，分权重重复编码和缓存。[固定 CLI](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/examples/infer_qwen2_5_vl.py) |
| Qwen2.5 提取与解码，静态核心路径已核 | Transformers v4.57.3 `47b0e478f324b54f177ea7998a0791870fdd0324`，`Qwen2_5_VisionTransformerPretrainedModel.forward` 经 merger 与逆窗口排列；模型 `get_image_features`、`get_rope_index`、`prepare_inputs_for_generation`。从原生 3B 提取 raster 特征。官方 Fourier 旧集成用 4.51.3，另按[种子配方](../../../projects/fourier-backbone-landscape/designs/reproduction-playbook.md)建隔离臂；本轮未验证不同 Transformers 版本可共用补丁。[固定 HF 实现](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py) |
| Qwen3 DeepStack 静态支路 | Transformers v4.57.3 `47b0e478f324b54f177ea7998a0791870fdd0324`，`Qwen3VLModel.get_image_features` 及 `Qwen3VLTextModel._deepstack_process`；扩展用 Qwen3-VL-4B-Instruct `ebb281ec70b05090aa6165b016eac8ec08e71b17`，抽取层索引 5/11/17、隐藏宽 1024、各自 merger 后 2560 维。[模型配置](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/ebb281ec70b05090aa6165b016eac8ec08e71b17/config.json)。[固定源码](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L861) |
| 切片和 scorer | [TextVQA](https://huggingface.co/datasets/lmms-lab-encoder/textvqa/tree/9c0699cd19768ac5ab97568f6b3cbac4c0062884)、[DocVQA](https://huggingface.co/datasets/lmms-lab-encoder/DocVQA/tree/539088ef8a8ada01ac8e2e6d4e372586748a265e)、[GQA](https://huggingface.co/datasets/lmms-lab-encoder/GQA/tree/a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8)，revision 在树链接中。lmms-eval `05842777298da5a9b2e1aea3a50518e79a420786`，复用 `textvqa/utils.py`、`docvqa/docvqa_val.yaml` 与 `gqa/gqa.yaml`。断言 ID 唯一、数量相等、排序配对、预测非空；另报截断数。[任务实现](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/05842777298da5a9b2e1aea3a50518e79a420786/lmms_eval/tasks) |

待实现的 runner 应在每个 arm 的独立进程内，用首次 native 视觉前向缓存该宿主的 $L\times d$ 特征。构建 K 个物理占位并替换其 embeddings，通过显式三轴 position_ids、注意力 mask、连续 cache_position 做 prefill；逐步走 forward、写入真实 past_key_values 和显式逻辑位置，每个生成步校验 delta。复用的是图像特征、变形及频谱；同一 K、不同问题也应按实际文本前缀重建 KV。冷启动和温缓存计时各报一次，后者不能充作单次端到端时间。逐行输出 image/doc ID、question ID、宿主 SHA、臂、实际输入像素/K、源/压缩坐标摘要、解码长度、得分、峰值和阶段耗时；原始预测落重资产运行目录，轻量清单锁版本。

**真实入口示例（unverified）**。以下为已有上游仓库的 Linux 命令模板。工作目录为固定 Fourier 仓根，三个环境变量分别指向已备的原生快照、Fourier 快照和同一图像。比率 1 会跳过官方压缩补丁，另一条使用原 2/3 逐轴接口。两条命令仅用于回放参照臂；候选尚无现成 CLI。

```bash
python examples/infer_qwen2_5_vl.py --model "$QWEN3B_SNAPSHOT" --image "$PROBE_IMAGE" --query "Read the largest word." --ratio 1 --max-new-tokens 12 --max-pixels 451584
python examples/infer_qwen2_5_vl.py --model "$FOURIER3B_SNAPSHOT" --image "$PROBE_IMAGE" --query "Read the largest word." --ratio 0.6666666666666666 --max-new-tokens 12 --max-pixels 451584
```

## 24 GB 的边界与扩展路径

**容量和分钟数（estimate）。** 3B 宿主含视觉模块的 BF16 权重约 7.51 GB（约 7.0 GiB）。一次只驻留一个 checkpoint。按 36 层、2 个 KV 头、head dim 128、K/V 各 2 bytes，每物理槽 KV 约 36 KiB，800 槽约 28 MiB。576×2048 的 BF16 merger 输出约 2.25 MiB/图。权重、KV、暂存全长输入、ViT/FFT/采样中间张量、SDPA 与分配器合计暂按 **9–14 GiB** 估，须以实际峰值替换。避免输出各层 attention、长回答以及把两套权重放上同一卡。[模型 config](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/config.json) · [权重体积与加载说明](../../../projects/fourier-backbone-landscape/designs/reproduction-playbook.md)

按 66 次短答，假设每次 0.3–2 秒，几何/日志另给约 20–120 秒，热路径约 **1–5 分钟**。每个解码步约需遍历数 GB 的语言权重，在假设有效带宽 150–500 GB/s 的硬件上，纯权重读取约十几至几十毫秒，外加 prefill、若干解码步、调度与同步。该估计假定几何算子已向量化、真值与图像本地可取；首次 8 条计时后更新估算。逐次记录 CPU 解码/预处理、H2D、视觉、形变与变换、LLM prefill、解码、总请求时间，GPU 区段同步，报输出长度、实槽与同配置质量。若同臂同图的端到端成本未测，先导只回答机制，资源仍登记为 requirements-listed。

| 级别 | 实验范围（未来方案，unverified） | 会改变路线的结果 |
| --- | --- | --- |
| **40–80 GB，轻适配** | 冻结 native 3B，从恒等残差低秩接口起步，例如 rank 16、2048 维、两矩阵合计 65,536 个参数（不含偏置）。预先固定 16/36/64/144/256 档、数据序与总更新，使用缓存视觉特征、梯度检查点、microbatch 1 与梯度累积。在同一初始化跑共享变形 DCT、同形变池化/带限缩放、单位坐标 DCT、专训两种投入账；固定预算训练的外推单列。开发集检查未见整数、横纵比、梯度冲突，封存集只用锁定版本。若加 LLM LoRA，所有比较臂匹配 rank、层位、数据和步数。 | 逐档共享折损、训练工时和发布权重全部可见；16/36 与 144 的失败边界可区分。过不了等形变空间臂、训练后仍无实用收益则止损。 |
| **多卡，完整对打** | 先在 Qwen2.5 统一宿主与完整数据集，等实际槽、等本地评分协议对 VisionSelector、DiFiT、原生视觉缩图；Qwen3 独立训练/测量，保持三路 DeepStack。扩展到 OCRBench、RefCOCO 与常规图 QA，锁数据版本和模型快照。另在 LLaVA 的可用档复核 Braco、Fourier、MQT、FMVR、M³、QueCC、TokenPacker、VisionZip，按每图/每图块分表，区分已训发布系统与匹配训练的重实现。 | 在满足任务质量下限的点比较真实端到端时间、峰值显存、等簇配对区间、首次与追加问答的成本，以及训练工时和模型族存储。若收益仅在单一方图或带 OCR 提示的格子出现，收窄适用范围。 |

**接线注意。** TextVQA 的 EvalAI 实现会改写答案列表，逐臂用同一原件的独立副本。GQA 固定 `testdev_balanced_instructions/testdev` 配置与问答 ID。各臂共享一份有序清单；每个配置分别取前 N 条会使配对受数据顺序影响。正式运行卡还须补实际 GPU/驱动、库版本、设备分配、快照哈希与日志位置。进程退出或任何臂缺预测，记录失败阶段，先补齐再比较。

Qwen2.5 的匹配 runner 显式设 greedy、repetition_penalty=1，对照和候选共用同一解码策略，识别配置中的两个 EOS（151645、151643）。Qwen3 用缓存主特征时须显式给 text model 视觉 mask 和全部三份 DeepStack 读出，仅传 inputs_embeds 会跳过视觉注入；四行位置张量的首行为连续物理文本位置，后三行为逻辑 M-RoPE，增量文本不重复加视觉特征。GQA 的 `gqa_process_docs` 会自行读取图像表；切片器须将图像和指令两个配置锁在同一 revision，先按 ID 连接后再解码图像。[Qwen2.5 固定生成入口](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L1516) · [Qwen3 位置及支路](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L828) · [GQA 图像读取](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/05842777298da5a9b2e1aea3a50518e79a420786/lmms_eval/tasks/gqa/utils.py)
