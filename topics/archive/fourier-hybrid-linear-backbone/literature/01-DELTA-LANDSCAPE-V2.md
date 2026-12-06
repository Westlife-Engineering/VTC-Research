# V2 增量版图｜大宿主、长视觉证据与可训练记忆

## 先看三个会改变选题的数字

**同一条 128K 输入，未压缩的视觉 Full KV 可以是 4、8 或 2.5 GiB。** 依次对应 Qwen3.5-9B、27B、35B-A3B；按 batch 1、BF16 KV、128×1024 个 merger 后位置、全层保留计算。三者均为 3∶1 GDN/GQA，层数和 KV 头数却不同。给每请求规定独立缓存上限，才会形成可复现的容量压力。80 GB 卡能装下若干 GiB 的 KV；“GDN 在某一长度必然饱和”仍是研究问题。[五档账本](02-SCALE-METHODS-AND-VERDICT-V2.md)

**长视频压缩已有不同层次的强方案。** Spool 维持原生混合 VLM 的时间滑窗；ReKV 在 CPU/磁盘保留历史，回答时检索；FreshMem 融合频域历史与稀疏细节；TACT-KV 对已生成的视觉 KV 分频量化。新方法既要胜过同训练量的空间模型，也要说明固定总字节后，它比这些策略多保住了哪种跨页、跨帧证据。V1 的 CAR、δ-Vision、InfiniteVL 及状态编辑证据直接继承。[V1 台账](01-LANDSCAPE-AND-PRIMITIVES.md)

**与候选最接近的同宿主工作是 DeltaS。** 它在未知问题的视频流中，用 GDN 状态变化给 Full KV 排序，覆盖了“状态指导缓存”的宽命题。FreshMem 提供递归频带和稀疏细节，AdaCodec 提供预测性残差。候选必须证明在首个 Full 层之前由原生状态读回频带、并据此保存残差，胜过同字节显式表和保留原位置值。[DeltaS v1 §3、Table 2](https://arxiv.org/pdf/2609.27470v1#page=3) · [三项方法逐项对照](02-SCALE-METHODS-AND-VERDICT-V2.md)

## 七个公开宿主的静态核验

访问 2026-12-01。配置、官方索引及源码为一手资产；下表字节换算属 `workspace-inference`，不是设备实测。“载荷”是权重索引的 total_size（十进制 GB，部分含 MTP），权重需全存，可训练/激活量另计。Qwen 原生上限是文本与视觉共享的位置上限；表内 128K 含义是 131,072。全部 `Resources: requirements-listed; Execution: not-run; Latest: n/a`。主宿主为 **9B**，27B 用于稠密规模复核，35B-A3B 用于 MoE 迁移。

| 官方配置、索引所在 revision | 层、宽度与头 | 原生长度 / 分片 / 载荷 | V2 用途 |
|---|---|---|---|
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json) | 32 层=24 GDN+8 Full；D=4096，FFN=12288；Full Q/KV=16/4、头宽 256；GDN 键/值头=16/32、每头 128×128、conv 4 | 262144 / 4 / 19.306 GB | 首选，改原生写入和 Full 可寻址证据 |
| [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/blob/81a287ca484a5e71148f5beb7f367bb5286d70f9/config.json) | 64=48+16；D=5120，FFN=17408；Q/KV=24/4×256；GDN=16/48×128×128、conv 4 | 262144 / 11 / 55.563 GB | 更强的 Full KV 压力 |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json) | 40=30+10；D=2048；Q/KV=16/2×256；GDN=16/32×128×128、conv 4。256 个路由专家取 8，1 个共享专家，中间宽均 512 | 262144 / 14 / 71.904 GB | 稀疏 FFN，显存按全权重记 |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json) | 64=48+16，Q/KV=24/4×256、GDN 16/48×128×128，D=5120；language_model_only=false，有视觉配置 | 262144 / 18 / 55.563 GB | 后续开放视觉变体；此 checkpoint 配置为 qwen3_5_text，不套用 Qwen3.8-Flash-Next 报告的 QSA |
| [InfiniteVL-LongSFT](https://huggingface.co/hustvl/InfiniteVL-LongSFT/blob/7b2679ba5cd3f6bb9d116182f6d7fd7bec9cf926/config.json) | 36 层、D=2048，Full 16/2；定制 GDN 见下。M-RoPE，`use_sliding_window=true`、窗口 8192，config `use_cache=false` | 128000（小于 128 Ki 个位置）/ 2 / 8.817 GB | V1 对手的具体配置，规模低于 9B；单独核运行时窗口是否生效 |
| [DeepSeek-VL2-Small](https://huggingface.co/deepseek-ai/deepseek-vl2-small/blob/6033e16432a1d771cf9fe4a6f894ff5e5e1459af/config.json) | 27 个 MLA 层，D=2048，16 个头；64 个路由专家取 6，无 GDN | 4096 / 4 / 32.297 GB | 对照 MLA 张量布局；不具备所需原生长上下文 |
| [DeepSeek-VL2 Main](https://huggingface.co/deepseek-ai/deepseek-vl2/blob/f363772d1c47f4239dd844015b4bd53beb87951b/config.json) | 30 个 MLA 层、32 个头（从源码默认补足，0–29 层索引可复核），D=2560；72 个路由专家取 6，无 GDN | 4096 / 8 / 54.960 GB | 同上，作机制参照；不得据此宣称本方法已支持 128K MLA |

稠密 Qwen3.5 的 Code 继承 `core-path-verified`；35B 的 [MoE 源文件](https://github.com/huggingface/transformers/blob/aad13b87ed59f2afcfaebc985f403301887a35fc/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py) 核实 `Qwen3_5MoeGatedDeltaNet`、专家、router 与 shared_expert_gate。DeepSeek [默认配置](https://github.com/deepseek-ai/DeepSeek-VL2/blob/ef9f91e2b6426536b83294c11742c27be66361b1/deepseek_vl2/models/configuration_deepseek.py)及[缓存实现](https://github.com/deepseek-ai/DeepSeek-VL2/blob/ef9f91e2b6426536b83294c11742c27be66361b1/deepseek_vl2/models/modeling_deepseek.py) `DeepseekV2Attention.forward` 缓存 k_pe 和 compressed_kv，`DeepseekV2FlashAttention2.forward` 缓存展开的 K/V；同一份权重的每槽开销随执行分支变化。新 3.8 权重仅 `docs-browsed`。新增论文下表默认 `primary-paper / Literature: partial`，仅列出的章节已核；未专列的代码、资源为 `unchecked`。

## 长视频与可训练递归的增量证据

| 工作、所读版本 / 定位 | 解决了什么 | 本路线要解释的差异 |
|---|---|---|
| StreamTTT，2026 预印本，[v4 pp.7–8 Fig.3、Tables 2–3](https://arxiv.org/pdf/2608.13416v4#page=8) | 流式 VLM 联训有界滑窗与并行 TTT 历史记忆。4K–32K 窗，VideoMME-Long 较 SWA-only 约增 10–14 分；在可覆盖整段的 64K EgoSchema 上，TTT 60.8，SWA-only 66.8。 | “Full 受限时固定态有用”已有直接视觉实证。强对照须给空间模型同一窗口、训练与容量；另外开放 Full 观察差距是否缩小。 |
| Spool，2026 预印本，[v1 §3–4、p.10 Table 1](https://arxiv.org/pdf/2611.23228#page=10) | 缓存输入决定的分帧仿射转移，组合/逐出历史帧，原生混合 VLM 滑窗；已算上游表征固定时，层内逐出可精确。时间指标是在线 p95 TTFT。 | 它解决近期窗口更新，本路线关注窗口外仍被提问的旧证据。必须同报总缓存和查询等待。 |
| InfiniPot-V，[作者 v1 §3 Fig.2，§4.2 Tables 2–3](https://arxiv.org/html/2506.15745v1) | 问题未知时在固定 KV 上限下维护窗口，保护近期帧，按旧键的相似性及 value 范数压缩；Qwen2-VL-7B 6K vs 50K 比较的 Video-MME long 为 53.44 vs 55.00。 | 强空间/时间自适应控制；总体均值接近仍可掩盖老证据损失。 |
| ReKV，[v1 §3 Fig.2 Eqs.1–3、§4.5 Table 5](https://arxiv.org/html/2503.00540v1) | 层内按 query 和块键检索历史 KV，将完整历史卸载到 CPU/磁盘。作者一小时 A100 工况列约 18.8 GB/h 外存。 | 查询引导的回填已有先例；若本方法保留了可重读原图、CPU 缓存或索引，须全额计费。 |
| StreamingVLM，[v1 §2.1–2.2 Figs.3–4、§3.2](https://arxiv.org/html/2510.09608v1) | 视觉短窗、文字长窗与 sink，重映射位置，用重叠片段训练匹配流式推理。 | 控制文本提供的历史摘要和训练时段，分开测纯视觉及字幕条件。 |
| LongVU，[v1 §3.1–3.3 Fig.2、§4.5 Table 3](https://arxiv.org/html/2410.17434v1) | 帧间 DINO 相似性、文字条件分辨率分配及时间相似性去重；8K 实际入口与原采样帧数分别计算。 | 问题可见性和视觉前端不同，作为相同空间配额下的竞争性选择器。 |
| Video-XL，CVPR 2025，[正式版 §3、Fig.2](https://openaccess.thecvf.com/content/CVPR2025/papers/Shu_Video-XL_Extra-Long_Vision_Language_Model_for_Hour-Scale_Video_Understanding_CVPR_2025_paper.pdf)；[v1 §2.2、§4](https://arxiv.org/html/2409.14485v1) | 段尾可学习 gist 槽吸收信息后释放原 KV，以不同压缩倍率训练。 | 长达数千帧是输入工况，并非 Full 层同时保留相同数量的位置。 |
| Gated DeltaNet-2 / Stable GDN-2，[v2 §3.1 Eqs.8–11、§3.3](https://arxiv.org/html/2605.22791v2) / [v1 §3–4、§5.2 Table 3](https://arxiv.org/html/2611.34051v1)，后者为 2026 预印本 | GDN-2 已解耦通道级遗忘、擦除和写入；后续工作指出非正规擦除算子在长序列可能放大状态，提出对称擦除和受衰减约束的写入。 | 独立门控已不是独有机制；必须与同参数空间门比较。优先保留原生收缩更新，不由长输入自动推断稳定。 |
| Elastic TTT / FSM，ECCV 2026，[v1 §2.3 Eqs.4–6、§4.1 Table 1](https://arxiv.org/html/2604.07350v1) | 用重要性和 EMA 锚点保护快权重；4D 视图合成已验证抗遗忘。 | 保护旧记忆的目标已有实证；额外锚点、训练规模及任务和冻结 GDN 不同。 |

### 状态扩容、训练迁移与多页强对手

| 增量工作 / 版本、定位 | 可借的机制与证据边界 |
|---|---|
| [Titans v1](https://arxiv.org/html/2501.00663v1)，NeurIPS 2025，p.7 §3.1–3.2 Eqs.11–14、pp.13–14 Table 2；[TTT v3](https://arxiv.org/html/2407.04620v3)，ICML 2025，pp.7–8 §2.4–2.5、p.14 §3.2 | Titans 用带遗忘/动量的可更新记忆；TTT 把线性或 MLP 快权重当状态，以批内并行的 dual form 更新。文本检索证据不能替代长视觉问答；符号 α 在 Titans 与 GDN 中的保留含义相反。 |
| [LaCT v1](https://arxiv.org/html/2505.23884v1)，ICLR 2026，pp.4–6 §3.1–3.4、Table 1 | 大 chunk、快权重、局部窗口与上下文并行。长视频实验含生成，不能把生成长度当作问答工作点。 |
| [DeltaProduct v7](https://arxiv.org/html/2502.10297v7)，NeurIPS 2025，p.6 §5.1 Fig.4、p.33 App. C.3.5 | 每逻辑位置多次低秩写入；可展开成并行 kernel 支持的序列。增加写入步数的代价必须与门控模型同时记账。 |
| [MOHAWK v1](https://arxiv.org/html/2408.10189v1)，NeurIPS 2024，§4–5 Tables 4–5；[LoLCATs v1](https://arxiv.org/html/2410.10254v1)，ICLR 2025，pp.7–8 §3.3/Table 3；[MambaInLlama v1](https://arxiv.org/html/2408.15237v1)，ICLR 2025，p.4 Fig.1/Alg.1、Table 7 | 分层 mixer 对齐、attention 输出拟合加 LoRA、从 QKV 初始化并逐层替换，分别给出训练替代路径。用相同对齐/蒸馏训练空间对照。老宿主及大规模蒸馏训练量不能充当 9B GPU·h 定价。 |
| [长文档管线实证 v1](https://arxiv.org/html/2609.29933v1)，2026 预印本，p.4 Table 1、App. I/M；[STC v1](https://arxiv.org/html/2512.00891v1)，CVPR 2026，§3–4 Tables 2–3 | 前者在相同 Qwen3.5-27B 比较全页与 top-20 页面检索（平均输入各约 30K、34K）；后者跨视觉编码、预填充和流式缓存压缩。高分辨率多页必须加入“先选页再读”的空间/检索强基线。 |

上表几项的出版身份：LongVU 为 ICML 2025，InfiniPot-V 为 NeurIPS 2025，ReKV 为 ICLR 2025，StreamingVLM 为 ICLR 2026；表内版本是实际核读的作者稿，同一工作只计一项。新增长文档实证与 StreamTTT 为预印本。

**默认后端的差异。** InfiniteVL 的 9 个 SWA 层使用 8,192 槽、2×128 KV，窗口 BF16 上界 72 MiB；另有 27 个 16×128×256 的递归态与短卷积。配置位置上限 128000、LongSFT 训练 32K，不能把另一 sparse 变体的工况挪来。须显式启用缓存，定制 `StaticCachePrealloc` 分派 SWA/线性层。[固定模型卡与代码树](https://huggingface.co/hustvl/InfiniteVL-LongSFT/tree/7b2679ba5cd3f6bb9d116182f6d7fd7bec9cf926)。DeepSeek 默认类用 latent=512、RoPE=64、NoPE=128、value=128；官方脚本配 Transformers 4.38.2 的 eager 路径，每层每槽 BF16 1,152 B，且会显式成形注意力矩阵。指定 FA2 的展开路径，K 和补齐的 V 各宽 192，每层每槽为 $2×192×2×h$ B。Small 的 h=16、main h=32。这是两种持久缓存格式，不以激活专家数推算。[固定源码及分派](https://github.com/deepseek-ai/DeepSeek-VL2/blob/ef9f91e2b6426536b83294c11742c27be66361b1/deepseek_vl2/models/modeling_deepseek.py) · [依赖版本默认逻辑](https://github.com/huggingface/transformers/blob/v4.38.2/src/transformers/modeling_utils.py)

## 频域、压缩 KV 与索引：12 项增量原语

| 正文版本与定位 | 实际操作、边界及最强对照 |
|---|---|
| FreshMem，NeurIPS 2026，[v2 §3.2 Fig.2 Eqs.3–9、App. A/D](https://arxiv.org/html/2602.01683v2) | 溢出帧进入衰减的复相频率记忆，高范数残差另存，事件采样与质心合并后在 projector 前整合。它已有频率历史＋细节双路。App. A 的 Qwen2-VL AVA 子集改善伴随 17→20 GB 显存。该工作以 HTML 全文定位。 |
| TACT-KV，NeurIPS 2026，[v1 pp.3–5 Fig.2、pp.8–9 Tables 5–6、App. H](https://arxiv.org/pdf/2611.07593v1) | 在已成形视觉 K/V 的三维格上做 DCT、按频箱分配比特，解码时融合反变换，保留逻辑位置及 dense prefill。医学体积、视频均有证据；单请求字节、最大并发吞吐、视觉任务损失应分开。 |
| WaveZip，2026 预印本，[v2 pp.3–5 §3.2 Fig.2](https://arxiv.org/pdf/2607.23265v2#page=4) | 时间小波分解的是帧与问题的相关性曲线以分配预算；空间小波作用于视觉特征。逆变换后仍走共享入口。已见问题的对照不能直接纳入未知问题的打分。 |
| Fre-Res，2026 预印本，[v2 pp.4–6、11、18，Fig.2/Table 3/App. E](https://arxiv.org/pdf/2605.16366v2#page=4) | I 帧提供空间锚，P 帧残差沿时间做 DCT，cross-attention 注入。冻结底座轻量适配已经可行；系统表的 129622 vs 46102 槽及 TTFT 从 embeddings 准备好后计时。 |
| AttentionPack，CVPR 2026，[正式版 §3 Fig.3、§4.5 Table 6](https://openaccess.thecvf.com/content/CVPR2026/papers/Ilhan_Attention-aware_Inference_Optimizations_for_Large_Vision-Language_Models_with_Memory-efficient_Decoding_CVPR_2026_paper.pdf#page=4) | 跨头 SVD，先存因子，再按累计 attention 为各位置分配解压秩。“query 相关分级读取”不能单独立项。 |
| RDTok，2026 预印本，[v1 pp.1–4 Fig.1/4](https://arxiv.org/pdf/2610.00204v1) | 通道 PCA 加整数 DP 分配每槽比特，位置保留，同图换问验证缓存复用。码率分母是视觉特征，不是 LLM KV。 |
| FlashCache，CVPR 2026，[正式版](https://openaccess.thecvf.com/content/CVPR2026/html/Yang_Revisiting_Multimodal_KV_Cache_Compression_A_Frequency-Domain-Guided_Outlier-KV-Aware_Approach_CVPR_2026_paper.html)；[v2 pp.4–5、13 Table 8](https://arxiv.org/pdf/2511.16786v2#page=13) | 以低频重建 KV 为参照寻找 outlier，保留原位置。MileBench 的 5% 保留工作点有检索子项提高，也有明显回落，高频显著性不能保证对题有用。 |
| TransMLA，NeurIPS 2025，[正式版 pp.4–7、App. C](https://proceedings.neurips.cc/paper_files/paper/2025/file/75d13a472f570755af2a4ae4ac3d6724-Paper-Conference.pdf#page=4)；MHA2MLA，ACL 2025，[正式版 PDF pp.3–7、15](https://aclanthology.org/2025.acl-long.1597.pdf#page=3) | 前者在兼容 RoPE 的子空间旋转及合频，再做共享低秩；后者保留部分旋转维，联合分解 NoPE K 与 V。位置旋转频率、视觉时空频率、通道压缩秩各有物理意义。 |
| Qwen3.8-Next QSA，[报告 v1 pp.5–9 §2.1.2 Fig.3–6](https://arxiv.org/pdf/2608.30320v1#page=5)；DeepSeek-V4.1-Flash，[报告 v1 pp.9–12、19–20](https://arxiv.org/pdf/2609.19969v1#page=9) | QSA 用当前层 hidden 投影 indexer，四个位置合一键，查原位置 KV；V4.1 在层间共享索引或 KV。二者均未证明用视觉 GDN 状态选频块有效。QSA module 加速与 V4.1 global KV 字节均非全系统口径。 |
| SPECTRA，[v1 pp.5–8 §3](https://arxiv.org/pdf/2608.07915v1#page=5)；SPECTRA-Flash 的 [9B 固定实现](https://github.com/nokia-applied-research/SPECTRA/blob/8827350a8ba920a459960317edd691069c18dff6/spectra/flash/vllm/qwen35.py) / [作者结果](https://github.com/nokia-applied-research/SPECTRA/blob/8827350a8ba920a459960317edd691069c18dff6/docs/results.md) | 同宿主 Full 层 FP8 latent 512 + RoPE 64，尾窗及开头保留精确记录。32→约 4.6 KiB/token 是 attention KV。LongBench 文本保真来自 Transformers 参考；vLLM 扩展只支持 TP=1、language-model-only 等条件，大 batch 吞吐与单请求首问不能互换。Code `core-path-verified`（上述 SHA，`patch/_check/SpectraFlashQwenAttention.forward`），视觉端口需另实现，官方 [delta 权重清单](https://huggingface.co/morriszjm/Qwen3.5-9B-SPECTRA-Flash/tree/59549930e1069dd6bb036104ba23703616bdab27) 已固定，未加载。 |

窗口内新增的三种竞争路径为混合视频滑窗 Spool、已训练的 SWA+状态 StreamTTT、同 Qwen3.5-9B 压缩 Full KV 的 SPECTRA-Flash 文本实现；WaveZip 和 TACT-KV 再限定视觉频率与量化的先例。首发在窗外的工作可作近邻，不作为当期新增计数。

**强空间控制可从这些工作构造。** STC 的因果时空去重可同时减少 ViT 与 LLM 的工作；比较时分离视觉前端节省。PURA（2026 预印本）把空间候选与时间回溯冗余图结合。COMPACT（2026 预印本）用带坐标的簇原型和可训练 refinement 压缩；两者适合在 9B 宿主以相同配额和训练量复现。上述均需统一迁移，不能把原表作为本实验的测量。[STC §3、Tables 1–3](https://arxiv.org/html/2512.00891v1) · [PURA §3、Tables 1/3](https://arxiv.org/html/2611.34521v1) · [COMPACT §3、Tables 1–3](https://arxiv.org/html/2611.36139v1)

**外置页表的先例。** PReM（2026 预印本）在冻结视觉模型外训练约 256 KiB 的可写多槽关联记忆；保留视觉缓冲区，查询时用状态改写非视觉前缀的 KV。§3 Fig.2 和附录训练协议区分写入和读取。它的 8×A100 约 6.5 小时是 Qwen3-VL-8B、64 帧训练写入上限的作者工况，不能直接当作 9B 原生长上下文训练用时。它使“外置小表加等成本普通视觉缓存”成为实质对手。[PReM v1 §3、App. A](https://arxiv.org/html/2609.23601v1#S3)
