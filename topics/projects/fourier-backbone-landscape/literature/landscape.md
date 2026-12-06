# 哪些视觉压缩方法真正使用了频域变换？

本专题以整张视觉特征网格逐通道执行二维正交变换、固定低频截断、小网格逆变换为结构参照 V0。阅读一篇方法时先追踪送给下游的张量，再记录真实减少的是入口槽、层内位置、帧、KV 字节还是训练时的损失。以下检索截点为 **2026-11-30**。

## 阅读入口

六会主表按输出分为 **3 项变换主干**（单图入口 2、视频历史记忆 1）和 **11 项谱信号近邻**（10 项有全文方法卡，SWIFT 仅初筛）。另列 **2 项变换缓存表示** TACT-KV、AttentionPack。近期预警共 7 个工作族，其中 5 个严格命中，另有 RDTok 特征码率、S²Prune 空间高通两个边界。后文分表的分母均可按此复算。

| 研究问题 | 应先看哪些工作 | 记录什么预算 |
|---|---|---|
| 同一图像压到很少入口槽时，额外空间支路能贡献多少？ | Fourier Compressor（结构参照）、Braco（系数/粗格加空间槽） | 实际送入第一层 LLM 的视觉槽数，连同微调配方 |
| 视频的频域历史、帧间配额与整帧选择有什么区别？ | FreshMem（历史表示）、WaveZip（窗内预警）、WFS-SB（按问句选帧） | 历史记忆配额、逐帧槽数与读取帧数分别记 |
| 频谱如何改变保留位置或预算？ | CLSE、QViD 在 LLM 层内选槽；PruneSID、AgilePruner、SpecFlow 在视觉接口选点或聚合；SparseVLM、METEOR 以矩阵秩调配预算；SWIFT 待全文 | 第一次裁减的位置、实际入口 K、逐层 K 与额外摘要槽 |
| 解码缓存变小是因为丢弃位置，还是因为改变编码？ | FlashCache、MuKV 保留原 KV 中的一部分；TACT-KV、AttentionPack 编码缓存内容 | 位置数、位宽/秩、实际缓存字节分别记，另查首轮 prefill |

## 12 维横向对比总表

> 本节汇总下文全部单篇 12 轴卡，便于一眼横向扫描设计空间空档；精确页码、表号、引用快照与源码限制见各单篇卡。缩写：`Proj`=Projector，`NI`=未核，`NR`=原文未报，`NA`=不适用。

### 表 A · 变换主干（3）、变换缓存边界（2）与频域变换预警/窗外（3）

| 方法 · 分区 | 1 粒度 | 2 通道 | 3 混合交叉 | 4 预算与甜点 | 5 位置与分底座微调（LLaVA / Qwen） | 6 参量/成本 | 7 收益阶段 | 8 跨问复用 | 9 输出与 PE | 10 选频规则 | 11 基与校准 | 12 底座与模态 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Fourier Compressor**<br>六会核心 · ECCV'26 · `V0` | 全图 2D（可非方；视频逐帧） | 全通道统一 | 无（纯粹 `V0`） | LLaVA 固定 `36/64/144/256`；Qwen 轴比 `2/3`（均 236） | LLaVA Proj 前（Proj 1ep→Proj+LLM LoRA r128 2ep，冻 ViT）；Qwen2/2.5 Merger 后（全开 ViT+Merger+LLM 2ep） | 算子 0 参；v1 8 Ada6000+100 A100 GPU·h；Qwen NR | Prefill TTFT（-31.2%）+ KV（-86.4%）；decode NR | Query 无关（推断可复用，实测 NR） | 小格 iDCT 粗格；LLaVA 展平 / Qwen 改 `grid_thw`+占位 | 固定左上低频矩形 | 正交 DCT-II（FFT 加速）；无显式 `√(L/K)` 校准 | LLaVA-1.5 7/13B、Qwen2-2B、Qwen2.5-3B；单图+MVBench |
| **Braco**<br>六会核心 · NeurIPS'26 | 24×24 全图 2D（附录含 336² tiles） | 全通道共享 2D 基；旁路读全通道 | DCT + TokenLearner 式 sparsemax 空间池化（源码池化原 `X`） | 极低固定 `4/9/16/25`（固定 `C²+S`） | LLaVA Proj 前（两阶段 558k+665k，阶段二开 LLM 全参，逐 K 单训）；无原生 Qwen-VL（仅 Qwen2.5 语言骨干） | 轻可学 scorer+PE（总数 NR）；K16 55.2 A100 GPU·h | 视觉→Prefill（67.3→40.6ms，模块 1.07ms）；decode NR | Query 无关（推断可复用，实测 NR） | 4/9/16 系数、25 论文 iDCT（脚本默认 false）+ 极坐标 PE + 空间槽 | 固定左上 `C×C`；空间权重图像自适应 | 正交 DCT-II（对照 Haar/DFT）；Eq.37 Norm / 代码默认关 | LLaVA-1.5-7B、高分 Vicuna、Qwen2.5-3B 语言骨干；单图 |
| **FreshMem**<br>六会核心 · NeurIPS'26 | 滑窗溢出帧 1D 时间轴复数递推 | 逐维时间复相；旁路按 L2 范数 | MFM 频率记忆 + 高范数残差 + 事件聚类/质心合并 STM + 短窗 | 固定历史容量（SW5/MFM15/STM40、16 频带、残差 10%） | 入 LLM 投影前；Qwen2-VL-7B/InternVL2 免训为主，另分别适配 ViT/Proj/LLM；无 LLaVA 适配 | 算子 0 参；适配沿 StreamForest（详情 NR） | 流式定容换质量（AVA 耗时 81→95m、显存 17→20GB） | 视频前缀无关当前问（未测多问） | 逆合成+残差+事件/近期实值槽；M-RoPE NR | 预设对数多尺度 `ω` + 衰减 `γ=0.9` | 时间指数递推/IDFT（非标准正交） | Qwen2-VL-7B、InternVL2/3.5、DeepSeek-VL2；流式/离线视频 |
| **TACT-KV**<br>缓存边界 · NeurIPS'26 | 视觉 KV 3D `S×H×W`（体/时空） | 逐维 3 轴 DCT，K/V 分别估方差 | 3 轴 DCT + 水位分比特 + gain-shape 量化 + tile 融合注意力 | `1/2/3/4 bit`/标量（逻辑槽数不变） | LLM 层 visual KV（prefill 后写入）；LLaVA-OV / Qwen2.5 / Qwen3 均免训 | 0 新参，免训 | Decode 显存缩 6.9–7.6×、最大 batch 8×（不省 prefill） | 同前缀共享缓存（医学多标签） | cache 存频域码，读时 tile 反量化+IDCT 回原位 | 按频 bin 方差反向水位分比特（0 bit 置零） | 3 轴正交 DCT-II + gain-shape 码本（原尺寸还原） | MedGemma/Hulu-Med、Qwen2.5/3-VL、LLaVA-OV；3D CT+视频 |
| **AttentionPack**<br>缓存边界 · CVPR'26 | 每层视觉 KV `T×(HD)` 矩阵 | 合并 heads×channels 跨通道 rSVD，K/V 分开 | 截断 SVD 因子 + 解码累计注意力动态定解压秩 + 融合 kernel | 压缩秩 `32/64`（图）/`64/128`（视频），位置不变 | prefill 后压缩/decode 重构；LLaVA-1.5、初代 QwenVL、Qwen3-VL-8B 均免训 | 0 新参，免训 | 大 batch decode 吞吐 +60%（单样本可慢至 30%） | 支持多问共享 cache，每步解压秩动态 | 存 SVD 因子，注意力前重构原位 KV | 最大奇异方向编码 + 注意力控解压秩 | 数据相关 rSVD 正交子空间 | LLaVA-1.5 7/13B、初代 QwenVL、Qwen3-VL-8B、VideoLLaVA；图+视频 |
| **WaveZip**<br>窗内预警 · 2607 | 时间 1D DWT + 帧内 2D DWT + 双线性缩放 | 子带门控广播到全通道 | 冻结 BLIP-ITM + 帧差滤帧 + 高频门控 + 双线性空间池化 | 整段留 `10–25%`，按帧动态 `n_m` | Proj 前；LLaVA-OV / LLaVA-Video / Qwen2.5-VL 均免训 | 0 新参（外挂冻结 BLIP-ITM），免训 | Prefill+总时延（20% 下 2.25s，BLIP 0.35s、小波 0.04s） | 帧特征可缓存；主输出 Query 相关 | IDWT 后双线性插值空间格；Qwen PE NR | 全 LL + 门控 LH/HL/HH 高频 | Haar（时）+ db4（空）；原格 IDWT 再插值 | LLaVA-OV/Video-7B、Qwen2.5-VL；仅视频 |
| **RDTok**<br>位率预警 · 2610 | 逐 token 独立编码（槽数 `N` 不变） | 跨通道 PCA 正交投影（512×2560） | PCA 率失真 + 整数 DP 逐 token 分比特 + 均匀量化 | `256/384/512 bits/token`（物理槽 `N` 不变） | 视觉塔输出存储→解码送冻结 Qwen3-VL；32 图拟合 PCA（无 LLaVA） | VLM 0 新参；32 图 PCA 拟合 | 仅存储/传输码率（DP 58ms，不缩 prefill/decode） | Query 无关（实测跨问 KL） | 存量化系数，解码回原 `N` 槽 | PCA 方差水位 + token 间 DP 分配 | 拟合正交 PCA + `±4σ` 均匀量化 | Qwen3-VL 4B/8B；ChartQA + COCO Caption |
| **Fre-Res**<br>窗外补查 · 2605 | GoP 内帧间残差 1D 时间 DCT | 全维独立时间 DCT | I/P 残差 + 局部能量滤锚 + masked cross-attn 吸收 + gates | 分层预算（Compact 1280；1min 长视频约 46k） | 入 LLM 前；Qwen2-VL / Qwen3-VL 冻结主干仅训轻量 adapter/absorber/gates（无 LLaVA） | 轻量新增模块（总数/数据/GPU·h NR） | H100 1min 视频 TTFT 较帧式 Fourier 7.84→1.68s；decode NR | Query 无关（推断可复用，实测 NR） | 动静锚 + 频谱摘要 + raw（不做密集 iDCT，Qwen PE NR） | 保留前 `K` 时频系数 + P 能量阈值 | 1D DCT-II + 学习 gates 平衡量级 | Qwen2-VL 2/7B、Qwen3-VL 4/8B；MVBench+长视频 |

### 表 B · 六会谱信号近邻（11，含 SWIFT 初筛）与近期预警/窗外对照（6）

| 方法 · 分区 | 1 粒度 / 2 通道 | 3 混合交叉与输出机制 | 4 预算与口径 | 5 位置与分底座适配（LLaVA / Qwen） | 6 参量/训练 | 7 收益 / 8 复用 | 9–11 谱信号与基 | 12 底座与模态 |
|---|---|---|---|---|---|---|---|---|
| **SparseVLM**<br>六会 · ICML'25 | LLM 早层 text×vision 注意力矩阵（跨通道投影） | 文本 rater 注意力排序 + 矩阵秩定删槽数 + 可选 DPC 聚类回收 | LLaVA `192/128/64`（层内动态）；Qwen2 动态/400–600 | LLM decoder 层内；LLaVA-1.5 / Video-LLaVA / Qwen2-VL 均免训 | 0 参，免训 | CUDA 57.8→36.5ms；Query 相关不可跨问复用 | SVD 数值秩定 `N_prune`，输出原槽+回收槽 | LLaVA-1.5、Qwen2-VL、Mini-Gemini、Video-LLaVA；图+视频 |
| **METEOR**<br>六会 · ICCV'25 | 多视觉塔逐层 token×channel 联合 SVD | 离线期望秩分塔/层配额 + 视觉选槽 + 跨塔去冗余 + 文本裁剪 | 融合 576→LLM 均 `242/126` | 多塔 EAGLE（非原版 LLaVA/Qwen）：Proj 558k→SFT 全参 1–1.8M；末段免训 | 算子 NR；底座两阶段全训 | 吞吐 +46%、TFLOPs -49%；首段可复用、末段 Query 相关 | 离线期望矩阵秩配额，输出空间选槽/融合特征 | EAGLE-X4（Vicuna/Llama3）、Cambrian-1；单图含 OCR/文档 |
| **FlashCache**<br>六会 · CVPR'26 | prefill 后视觉 KV 1D 序列轴；全通道汇总误差 | DCT 低通重建差判 outlier + 高频能量分层配额 → 保留原 KV | 缓存留存率 `5–80%`（非入口 K） | full prefill 后 KV 驱逐；LLaVA-OV-1.5 / Qwen2.5-VL 7/32B 免训 | 0 参，免训 | 64K 缓存 3.42→0.34GB、总时 43.5→25.3s（不省 prefill）；复用 NI | 正交 1D-DCT+原长 iDCT 误差 + Parseval 能量 | LLaVA-OV-1.5、Qwen2.5-VL 7/32B；多图/高分/视频 |
| **MuKV**<br>六会 · CVPR'26 | patch/frame/segment 三粒度 KV 序列；跨 D 平均（实现轴 NI） | K 谱幅 + 末层注意力融合 TopK 存历史 KV，在线按问重排检索 | 离线 59K/300 帧；在线 8.3K/问 | 离线 prefill 建稀疏历史 KV；LLaVA-OV 0.5/7B 与 Qwen3-VL 免训 | 0 参，免训 | 降离线存储与在线检索/解码；离线 Query 无关可复用，在线按问 | FFT 谱幅 + 注意力融合，输出原 KV 条目 | LLaVA-OV 0.5/7B、Qwen3-VL；长流视频 |
| **AgilePruner**<br>六会 · ICLR'26 | 全图 `N×D` 联合特征 Gram 谱 | 视觉注意力排序 + 有效秩 erank 动态调相似去重阈值 | LLaVA 固定 `128/64/32`（附录含动态总数）；Qwen `512/256` | pre-LLM；LLaVA-1.5/NeXT、Qwen2.5-VL-7B 均免训（LLaVA 训练集标定均值） | 0 参，仅校准均值 | 省 prefill+KV（erank 约 3.4–3.65ms）；图像条件未测跨问 | 奇异值归一熵 `erank` 控阈值，输出原 embedding | LLaVA-1.5 7/13B、NeXT-7B、Qwen2.5-VL-7B；单图含 OCR/Chart |
| **PruneSID**<br>六会 · ICLR'26 | pre-LLM token 矩阵联合 SVD（PSCA） | 主成分分组 + 组内 cosine NMS + 按组规模分额（可选动态总 K） | LLaVA `192/128/64`；NeXT `640/320/160`；Qwen `33/22/11%` | pre-LLM；LLaVA-1.5/NeXT、Qwen2/2.5-VL-7B、Video-LLaVA 免训 | 0 参，免训 | NeXT 160 槽 E2E 254→89ms；图像条件未测跨问 | 右奇异向量 PSCA 分组排序，输出原 token | LLaVA、NeXT、Qwen2/2.5-VL、Mini-Gemini、Video-LLaVA；图+视频 |
| **SpecFlow**<br>六会 · ICML'26 | 特征 kNN 图扩散 + 还原 `H×W` 四叉树 | 图热核平滑重要性 + 四叉树分区配额 + 可选 2 摘要槽 | LLaVA `192/128/64`（源码默认含 2 sink 总仍 K）；Qwen `192/128/64` | pre-projector；LLaVA-1.5/NeXT、Video-LLaVA、Qwen2.5-VL 免训 | 0 参，免训 | K64 E2E 0.397→0.229s（压缩器 2.9ms）；Query 无关（未实测） | 图热扩散软谱滤波，输出原槽+2 摘要 | LLaVA-1.5/NeXT、Qwen2.5-VL、Video-LLaVA；图+视频 |
| **CLSE**<br>六会 · ECCV'26 | 单图/逐帧 2D-FFT（全通道独立 FFT 后汇总） | 高通逆变换测相邻层变化打分 + 原槽剪枝 + 可选文本注意力/DPC 合并 | LLaVA `192/128/64`；Qwen2 `33/22/11%`；视频 `194` | LLM 早层内；LLaVA-1.5/NeXT、Qwen2-VL 7/72B、InternVL2.5 免训 | 0 参，免训 | LLaVA 192 槽首 token 41.9→27.8ms；基础层内状态依赖上下文（复用 NI） | 2D-FFT 高通原长 iFFT 跨层变化，输出原 hidden/DPC 槽 | LLaVA、Qwen2-VL 7/72B、InternVL2.5、Video-LLaVA；图+视频 |
| **QViD**<br>六会 · NeurIPS'26 | LLM 层内各 head 的 `query×vision` QK 矩阵 SVD | pre-RoPE QK 交互矩阵 top-r 右奇异向量参与度选原槽 | LLaVA `192/128/64`；Qwen2 `33/22/11%`；视频 `10–30%` | LLM 层 3 内；LLaVA-1.5/OV、Video-LLaVA、Qwen2-VL-7B 均免训 | 0 参，免训 | 64 槽 FLOPs 8.86→2.53T、吞吐 8.6→10.4 img/s；Query 相关不可复用 | QR-SVD 分解 QK 交互矩阵，输出原 hidden 槽 | LLaVA-1.5/OV、Qwen2-VL-7B、Video-LLaVA；图+视频 |
| **WFS-SB**<br>六会 · CVPR'26 | 1D 时间标量序列（BLIP-2 ITM 问句×帧相关） | 小波细节带找语义边界 + 片段重要性过滤/分额 + MMR 选整帧 | 整帧数 `8/16/32/64`（非视觉槽数） | ViT 前整帧获取；LLaVA-OV/Video、Qwen2.5-VL、InternVL3 均免训 | 0 参（外挂冻结 BLIP-2） | 减送入帧数（ITM 打分 19.4s、DWT≈0s）；Query 相关不可复用 | db4 小波最粗细节带定边界，输出原始整帧 | LLaVA-OV/Video、Qwen2.5-VL 3–72B、InternVL3；长视频 |
| **SWIFT**<br>六会 · ECCV'26 · `screened` | 摘要称矩阵分解残差 + 空间窗口（全文受限 NI） | 摘要称 FAI 高频残差 + SWI 窗内选槽（细节待全文） | NI | 摘要提及 LLaVA 与 Qwen2.5-VL-3B（训练/插点 NI） | NI | 面向边缘端（实测 NI） | 矩阵分解高频残差（待全文核实） | 摘要提 LLaVA、Qwen2.5-VL-3B（待核） |
| **ST-Pruner**<br>预警 · WACV'27 | 全图/单 view 联合 `N×D` rSVD | `√σ` 加权谱分 × 冻结 CLIP 文本反向相似度选原槽（Qwen 仅谱支） | LLaVA `192/128/64`；Qwen `512/256/128`（1008²） | pre-projector；LLaVA-1.5/NeXT、Video-LLaVA、Qwen2.5-VL 免训 | 0 参，免训 | V100 NeXT 2880→320 生成 728→224ms；谱单支可复用、融合后按问 | rSVD `√σ` 加权左奇异参与度，输出原槽 | LLaVA-1.5/NeXT、Qwen2.5-VL-7B、Video-LLaVA；图+视频 |
| **SVD-Prune（扩展）**<br>预警 · WACV'27 | 全局视觉矩阵 SVD（encoder/decoder 各算） | 累计谱能量定秩 `m` + 左奇异统计 leverage 选原槽 | LLaVA `192→16`；初代 QwenVL `1024→256` | encoder / decoder / hybrid 分插点；LLaVA 7/13B、初代 QwenVL 免训 | 0 参，免训 | RTX3080 576→16 总时 930→222.6ms（剪枝 24.7ms）；encoder 路图像条件 | 截断 SVD 统计 leverage，输出原槽 | LLaVA-1.5 7/13B、初代 QwenVL、OpenVLA；图+VLA |
| **MedSTP**<br>预警 · WACV'27 | token-side PCA + 全通道 2D 网格 Sobel | 主子空间增量选槽 × 有界 Sobel 边缘乘子 | 固定保留率（主表 10%） | Merger 后 pre-LLM；Lingshu-7B 与 Qwen3-VL-8B 均免训 | 0 参，免训 | A100 10% prefill 34.6→21.4ms、E2E 80.1→74.7ms；未测跨问 | PCA 子空间支持度 + Sobel 乘子，输出原槽 | Lingshu-7B、Qwen3-VL-8B；2D 医学 VQA |
| **S²Prune**<br>预警边界 · WACV'27 | 灰度像素 2D 离散 Laplacian + LLM 早层状态 | 像素高通方差分配区域预算 + 格内 ERC 局部 top1（FFT 仅消融） | Qwen `128/64/32`；LLaVA-OV `160/80/40` | LLM Layer 0 后、Layer 1 前；Qwen2.5-VL-7B、LLaVA-OV-7B 免训 | 0 参，免训 | RTX5090 64 槽 prefill 57.0→28.7ms、KV 31.5→4.5MB；配额可复用、ERC 依上下文 | 空间四邻 Laplacian 方差定额，输出原 hidden 槽 | Qwen2.5-VL-7B、LLaVA-OV-7B；单图 |
| **E-AdaPrune（v2）**<br>预警 · 2603/07 | 全视觉矩阵 rSVD 奇异值能量 | 累计能量达阈值 `τ` 的秩决定逐图总 `K`，外接现有选择器 | 对齐平均 `K`（逐图动态总 `K`） | 依所接 FastV/PDrop/VisionZip 位置；LLaVA 7/13B/NeXT、Qwen2.5-VL-3B 免训 | 0 参，免训 | 较 VisionZip 静态 +8ms/图；预算图像条件，复用随底层算子 | rSVD 能量阈值定逐图 `K`，输出随底层算子 | LLaVA-1.5/NeXT、Qwen2.5-VL-3B；单图 |
| **PromPrune**<br>窗外对照 · 2603 | 全图视觉特征矩阵奇异谱熵（联合通道） | 谱熵在固定总 `K` 内动态分配显著槽与视觉 DPP 覆盖槽 | LLaVA `128/64/32`；NeXT `640/320/160`；Qwen `512/256/128` | pre-LLM；LLaVA-1.5/NeXT、Qwen2.5-VL-7B（固定 1296）免训 | 0 参，免训 | NeXT 320 prefill 高于部分对手但 F1 更高；图像条件未测跨问 | 奇异谱熵分额 + 显著/DPP 原槽 | LLaVA-1.5/NeXT、Qwen2.5-VL-7B；单图 |

## 检索覆盖与去重

主进程另行扫描了 2024–2026 六会实际举办的 15 届题录。下表为标题筛查输入行数，第三方题录可含投稿、撤稿与拒稿，官方日程也可能收录 Findings 或重复展示。行数只描述访问范围。正式收录资格仍逐篇查会议或出版记录。

| 目录 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|
| NeurIPS | 4,830 | 6,212 | 9,142 |
| ICLR | 7,407 | 3,827 | 5,469 |
| ICML | 2,610 | 3,527 | 6,341 |
| CVPR | 2,716 | 2,872 | 5,023 |
| ICCV | 无该届 | 2,728 | 无该届 |
| ECCV | 2,387 | 无该届 | 2,834 |

题录取自固定索引，以及 ICLR 2025/26、CVPR 2026、ECCV 2026、NeurIPS 2026 的官方目录。标题初筛将变换家族词（Fourier、wavelet、frequency、spectral/spectrum、cosine transform、singular value、orthogonal、low rank、token parameterization）与 token、多模态、视觉语言、KV、视频记忆/理解、3D 大模型词相交。算法在标题中没有出现的工作通过作者稿正文、六会站内补检、引用链及本地卡片的机制字段召回。引用数按检索日和索引标识解释，同一工作可以有独立出版与预印本记录。[固定题录](https://github.com/papercopilot/paperlists/tree/6a411a913f80d4ddca813ce35e479949357b2f73) · [ICLR 2025](https://iclr.cc/virtual/2025/papers.html) · [ICLR 2026](https://iclr.cc/virtual/2026/papers.html) · [CVPR 2026](https://cvpr.thecvf.com/virtual/2026/papers.html) · [ECCV 2026](https://eccv.ecva.net/virtual/2026/papers.html) · [NeurIPS 2026](https://neurips.cc/Downloads/2026)

**两个易误收的检索结果。** NeurIPS 2024 的 PiToMe 确有 LLaVA VQA 实验，但 §3.2 Eq.4 的运行时选分是 token 间余弦相似度经阈值变换后的均值。保持图拉普拉斯谱是其理论分析目标，适合作为合并机制的邻居。FMVR 确有频率调制和弹性视觉预算，出版方将其收入 CVPR **Findings**，可作为同期外圈的对照。两者均按各自身份保留检索轨迹。前者为 `primary-paper`，后者的卷别以出版社元数据为准。[PiToMe §3.2，Eq.4](https://arxiv.org/html/2405.16148#S3.SS2) · [FMVR 出版记录](https://openaccess.thecvf.com/content/CVPR2026F/html/Pan_Frequency-Modulated_Visual_Restoration_for_Matryoshka_Large_Multimodal_Models_CVPRF_2026_paper.html)

## 引用数快照

2026-11-30 以 arXiv DOI 查询 OpenAlex Works API，下面是该 Work ID 返回的 cited_by_count。不同版本的独立索引并列，不相加。0 表示该索引返回零，待查项以缺失处理。主干数量低于筛选上限，全部保留。

| arXiv | OpenAlex 记录 | 引用数 | 索引更新日 |
|---|---|---:|---|
| 2508.06038 | [W4416175532](https://openalex.org/W4416175532) | 13 | 2026-11-25 |
| 2609.35232 | [W7214776511](https://openalex.org/W7214776511) | 0 | 2026-11-25 |
| 2602.01683 | [W7127301285](https://openalex.org/W7127301285) | 3 | 2026-11-24 |
| 2611.07593 | [W7225408340](https://openalex.org/W7225408340) | 0 | 2026-11-25 |
| 2607.23265 | [W7171523099](https://openalex.org/W7171523099) | 2 | 2026-11-25 |
| 2610.00204 | [W7215708092](https://openalex.org/W7215708092) | 0 | 2026-11-25 |
| 2605.16366 | [W7161745893](https://openalex.org/W7161745893) | 0 | 2026-11-25 |
| 2602.23153 | [W7131901047](https://openalex.org/W7131901047) | 2 | 2026-11-28 |
| 2511.16786 | [W4416593064](https://openalex.org/W4416593064) | 6 | 2026-11-25 |
| 2605.22269 | [W7162078186](https://openalex.org/W7162078186) | 15 | 2026-11-25 |
| SWIFT 出版 DOI | [W7212279364](https://openalex.org/W7212279364) | 0 | 2026-11-22 |
| 2603.00512 | [W7133362550](https://openalex.org/W7133362550) | 25 | 2026-11-29 |
| 2410.04417 | [W4403346092](https://openalex.org/W4403346092) | 644 | 2026-11-29 |
| 2507.20842 | [W7160125469](https://openalex.org/W7160125469) | 10 | 2026-11-25 |
| 2603.23914 | [W7140572156](https://openalex.org/W7140572156) | 1 | 2026-11-27 |
| 2603.01236 | [W7133296884](https://openalex.org/W7133296884) | 18 | 2026-11-27 |
| 2603.09480 | [W7134924069](https://openalex.org/W7134924069) | 36 | 2026-11-28 |
| 2607.10640 | [W7168276596](https://openalex.org/W7168276596) | 2 | 2026-11-29 |
| 2606.24165 | [W7165774468](https://openalex.org/W7165774468) | 4 | 2026-11-25 |
| 2610.33215 | [W7223877611](https://openalex.org/W7223877611) | 1 | 2026-11-25 |
| 2610.38303 | [W7224862437](https://openalex.org/W7224862437) | 0 | 2026-11-25 |
| 2611.02284 | [W7225142039](https://openalex.org/W7225142039) | 0 | 2026-11-26 |
| 2604.11530 | [W7154241879](https://openalex.org/W7154241879) | 1 | 2026-11-26 |
| 2610.22751 | [W7222977155](https://openalex.org/W7222977155) | 1 | 2026-11-25 |
| 2609.01224 | [W7206178728](https://openalex.org/W7206178728) | 2 | 2026-11-25 |
| 2603.14892 | [W7138182710](https://openalex.org/W7138182710) | 3 | 2026-11-25 |
| 2603.05950 | [W7134271819](https://openalex.org/W7134271819) | 8 | 2026-11-24 |

MuKV 等通过 DOI 重试取得记录。按题名搜索及部分施引列表返回 HTTP 429，补检改走原文引用及公开引用图。

## 变换主干与字节压缩边界

访问和查询日 2026-11-30。Tier 1 文献与少量 Tier 2 源码静态证据。范围内执行一律 `not-run` / 最近结果 `n/a`，资源 `unchecked`。本文页码是 PDF 1-based。局部定向全文复核标 `partial`，NR 仅指已核相应段落未报告；不能用结果表的底座名字反推参数、微调或接口。正文原论文方法及结果标 primary-paper，以下分流、机制差分与外推边界标 workspace-inference。

### 核心工作身份

| 分区 | 论文身份 | 首次公开 / 精确实读版本 | 依据 |
|---|---|---|---|
| 六会 · 核心槽/历史表示 | Fourier Compressor，Huanyu Wang 等，ECCV 2026 已出版 | 2025-08-08 原名 Fourier-VLM，2508.06038v1/v2/v3 合并；v3 2026-05-18，15p；出版社 pp.284–300。另验 MLLM 17p 本地稿 SHA256 36d5c203872da636b799b768e0a712c6880b82e7c14a5c066b927ba2444ee701，字节同一性未知 | [出版章](https://link.springer.com/chapter/10.1007/978-3-032-37035-8_16) · [v3](https://arxiv.org/pdf/2508.06038v3) · [历次公开](https://arxiv.org/abs/2508.06038) |
| 六会 · 核心槽/历史表示 | Beyond Selection: Token Parameterization for Extreme Visual Token Compression（Braco），Rui Zhong 等，NeurIPS 2026 录用 | 2026-09-28，2609.35232v2（09-29，26p）；作者 Comments 与项目称 Spotlight，官方 Downloads 同名且链接为 poster 入口，展示类型字段各自留原信息 | [官方目录](https://neurips.cc/Downloads/2026) · [作者版本](https://arxiv.org/abs/2609.35232v2) · [v2](https://arxiv.org/pdf/2609.35232v2) |
| 六会 · 核心槽/历史表示 | FreshMem: Brain-Inspired Frequency-Space Hybrid Memory for Streaming Video Understanding，Kangcong Li 等，NeurIPS 2026 录用 | 2026-02-02，2602.01683v2（10-08，28p）；本地同版 SHA256 03cbae56c9f087587b1301eab7f8a9bf04f74fde0dfeed3d3761a5237f9d0e2a | [官方目录](https://neurips.cc/Downloads/2026) · [v2](https://arxiv.org/pdf/2602.01683v2) · [历次公开](https://arxiv.org/abs/2602.01683) |
| 六会 · 变换编码（视觉 KV 字节） | TACT-KV: Tri-Axis Cosine Transform for Compressing Volumetric KV Caches in Medical VLMs，Chongyu Qu 等，NeurIPS 2026 录用 | 2026-11-05，2611.07593v1，PDF 共 35 页（App. J 在 p.35）；官方目录与作者均确认录用，按一篇身份登记，字节列不能计作入口视觉槽结果 | [官方目录](https://neurips.cc/Downloads/2026) · [v1](https://arxiv.org/pdf/2611.07593v1) · [作者身份](https://arxiv.org/abs/2611.07593v1) |
| 窗内 · 核心预警 | WaveZip: Wavelet-Driven Space-Time Decoupling for Video Token Condensation，Yuhui Zeng 等，预印本 | 2026-07-25，2607.23265v2（08-03，13p）；至查询日未检到六会录用一手记录 | [身份](https://arxiv.org/abs/2607.23265) · [v2](https://arxiv.org/pdf/2607.23265v2) |
| 窗内 · 数据编码（视觉特征字节）预警 | Query Independent Variable Rate Visual Token Coding（RDTok），Hongbo Zhang 等，预印本 | 2026-09-20（arXiv 分配 2610 不等于 10 月首发日），2610.00204v1，5p；至查询日未检到六会录用一手记录 | [身份](https://arxiv.org/abs/2610.00204v1) · [v1](https://arxiv.org/pdf/2610.00204v1) |
| 窗外 · 高相关补查 | Fre-Res: Frequency-Residual Video Token Compression for Efficient Video MLLMs，Yigui Feng 等，预印本 | 2026-05-10，2605.16366v2（07-15，24p）。v1/v2 总页数相同，v1 Table 4 已拆两支路与融合，视作窗口外补查，未有足够证据按扩展稿计预警。 | [身份](https://arxiv.org/abs/2605.16366) · [v1](https://arxiv.org/pdf/2605.16366v1) · [v2](https://arxiv.org/pdf/2605.16366v2) |

合计六会确认 3 个核心槽/历史身份，另 1 个视觉 KV 变换存储身份。单图物理入口槽有两项，另一个是视频历史记忆 FreshMem。TACT-KV 按字节单列。窗内为 1 个核心 + 1 个视觉特征比特边界；已录用论文如 Braco、TACT-KV 只在六会身份记一次。未触及上限，Citations 未进入筛选决策。Fase3D 的 3D 几何分流见末节。

## 检索与引用覆盖

- 以视觉接口字段 `visual token / vision token / multimodal / VLM / MLLM` 组合 `DCT / Fourier / FFT / DFT / wavelet / DWT / Haar / frequency domain / transform coding / orthogonal basis / token parameterization / spectral compression`，补 `video / streaming / document / OCR / memory / cache / 3D`，并走官方域、参考文献、引用图的互查。Google/通用搜索语法 OR 只是召回工具，论文机制以原 PDF 核查。
- CVPR 2024、2025 使用 [2024 Accepted Papers](https://cvpr.thecvf.com/Conferences/2024/AcceptedPapers) 和 [2025 Accepted Papers](https://cvpr.thecvf.com/Conferences/2025/AcceptedPapers) 的文本定位和 CVF 逐文查询；CVPR2026 AcceptedPapers 路径失败、CVF 年目录 403，仍用 CVF 域按词检中 Fase3D、Frame2Freq、MuKV、BiGain、DUET；见各文身份。ICCV 的实际届次是 2025， [Accepted Papers](https://iccv.thecvf.com/Conferences/2025/AcceptedPapers) 确认 SIT，CVF 年目录 403，使用单文入口。
- ECCV 实际届次 2024/2026，查 [ECVA 2024 archive](https://www.ecva.net/papers.php) 与已索引作者/出版章；2026 accepted list 请求超时，Springer 正式卷/章确认 Fourier、SWIFT 和 CLSE。2024 FastV 是非频域基准，未检中核心。
- ICLR 2024/2025/2026 [2024](https://iclr.cc/Downloads/2024) · [2025](https://iclr.cc/Downloads/2025) · [2026](https://iclr.cc/Downloads/2026) ，OpenReview 组页动态仅返回 Loading；用 Downloads 和 proceedings/individual 页补。正式 2026 FreqKV、KVTC 实验为文本，VidKV 的评审稿与作者 preprint 标记见边界。ICML 2024/25/26 [PMLR 235](https://proceedings.mlr.press/v235/) · [PMLR 267](https://proceedings.mlr.press/v267/) · [2026 Downloads](https://icml.cc/Downloads/2026) 结合各年官方域词组，当前关注到的 MuKV 近邻不属 ICML，未核中槽主干。
- NeurIPS 2024/25/26 [2024](https://neurips.cc/Downloads/2024) · [2025](https://neurips.cc/Downloads/2025) · [2026](https://neurips.cc/Downloads/2026)；旧 Proceedings 大目录超时，2025 Downloads 被搜索索引但直接打开有超时，2026 Downloads 文本确认 Braco、FreshMem（行 3350）、TACT-KV（行 8057）。NeurIPS 2025 Frequency-Aware Token Reduction 为视觉分类候选。未逐页通读每届录用全文，任何零命中都只代表检索过程。
- 以 2026-05-30 至 11-30 的首发日作预警，arXiv 组合词之外查 mlsanity 的被引、相似、引用列表。引用数是 mlsanity 接入 Semantic Scholar 的图内历史快照，查询日统一 2026-11-30；该快照用于追踪相关文章。同期 OpenAlex API 独立查询见上表。
- Fourier [3，范围至 2026-10-18](https://mlsanity.com/paper/2508.06038/)。样本《Frame2Freq》《SpecEyes》《RDTok》；v2/v3 并行索引会漏 Braco 与 Fre-Res，二者原文均引用 Fourier（Braco v2 p.3 §2,p.7 Table 1,pp.10–12 References；Fre-Res v2 p.8 Table 1,p.10–11 长视频对照）。故这个 3 仅系索引展示；RDTok v1 p.5 Ref.9 确认直接回指原 arXiv。
- Braco [0，快照 2026-11-18](https://mlsanity.com/paper/2609.35232/)；FreshMem [2，2026-10-21](https://mlsanity.com/paper/2602.01683/)，查到 FOLIO 和 CurveStream；TACT-KV [0，页上数据至 2026-11-04，早于 arXiv 首发 11-05，不作实际零证据](https://mlsanity.com/paper/2611.07593/)；WaveZip [2，2026-10-21](https://mlsanity.com/paper/2607.23265/)，被引为 One Ranking, Any Budget 与 Video Evidence Indexing（候选都是时序选帧类）。[RDTok 0，2026-10-18](https://mlsanity.com/paper/2610.00204/) · [Fre-Res 0，2026-10-21](https://mlsanity.com/paper/2605.16366/) · [Fase3D 1，2026-10-22](https://mlsanity.com/paper/2602.23153/)。
- 反查邻接谱系：Fourier v3 §2.2 讨论 DocPedia、FNet、Fourier Transformer、FreqKV，继续看 §§4.2–4.3 与 JPEG 关系。Braco v2 §§2、3.4、I.2 分别定位 Fourier、TokenLearner、sparsemax；FreshMem v2 §§2、3.2.1–3.2.2 分别有 MovieChat/StreamForest、DFT [29,16,17,5]、特征范数 [48,51,11,12,10,27] 与 centroid [43]。WaveZip v2 p.3 §2 与 pp.9–10 References 索引 Wave-ViT 与视频选择路线（当前作者稿中查不到 Fre-Res 的正文引用，索引上的相似关系单列），不能把书目自动视为模块借用。TACT-KV v1 pp.2–3/10–12 查 VidKV、KVTC、FlashCache、VL-Cache。前两篇引用分析线索详见下文边界。

## 12 轴 · Fourier Compressor（读 v3 §§2–5/Tables 2–6/Figs. 1,5，另比 17p 稿与早版）

| 轴 | 记录 |
|---|---|
| 1 粒度 | 每个视觉 token 还原到 (N_h×N_w) 全图二维网格，非方形可独立指定 (C_h,C_w)；视频为帧级使用，未显示联合跨帧变换。v3 pp.6–8 §§4.1–4.3/Algorithm 1；本地 17p §4.2 p.8。 |
| 2 通道 | 每个视觉特征通道同一二维 DCT 和索引截断，无按通道筛选。v3 §§4.1–4.2。 |
| 3 混合 | DCT、左上频带及 iDCT 后直接送视觉接口，方法同 V0。代码历史锁定 SHA 3e30ffa8dd24fde54f1326cacf217529344f6a16，`compress.py::compress/compress_square`，两族补丁详见分底座。 |
| 4 预算 | LLaVA 7B 576→256/144/64/36，即各轴 24→16/12/8/6，覆盖温和到极低上边界；13B 576→144。Qwen2-VL-2B 与 2.5-VL-3B 每图均值 553→236，按粗格比例而非固定 K；比率约 2.34× 为两均值之比。视频 Qwen 平均每视频 3193→1328、LLaVA 2304→288。v3 pp.10–12 Tables 3,4,6。 |
| 5 插点和训练 | LLaVA 前投影、Qwen 后 merger，训练分别见下表。v3 p.9 §5.1 Table 2。 |
| 6 成本参数 | 压缩算子 0 learned params。LLaVA v1 的运行成本单列版本，Qwen 无 GPU·h；各族见下表。 |
| 7 收益 | LLaVA A100-40G TTFT 84.4→58.1ms、KV 312.5→42.5MB（见图，按报告 86.4%）；RTX4090 的 calflops 8.54→1.38T；DCT 独立毫秒和整个回答延迟 NR。以 TTFT 解释 31.2%，不当作 decode 吞吐。v3 p.11 Fig.5/Table 5。 |
| 8 复用 | 压缩图特征不读 query；同图压缩结果可复用是结构推断，跨问/多轮缓存实测 NR。v3 §§4.1–4.2。 |
| 9 输出/位置 | 小网格逆变换后 reshape；LLaVA 顺序展平，Qwen 固定实现改写粗网格元数据与占位符，供原位置逻辑，不能外推 Qwen3 DeepStack。v3 Algorithm 1/§5.1；固定 `integrations/qwen_vl/{helpers.py,processor_patch.py}`。 |
| 10 规则 | 左上频率矩形；边长可按图尺寸取整，频率选择对内容和问题固定。v3 §4.2。 |
| 11 基/标度 | Eq.2 的正交化 DCT-II 与对应逆，FFT 用于加速而不改变变换定义。方/非方维均可；小格 iDCT 后的显式跨尺寸幅值补偿（如 `√(L/K)` 的额外处理）在 Algorithm 1 未列，固定代码 `compress.py:compress` L44–47 在 ortho DCT→裁剪→ortho iDCT 后直接拼形。v3 §§3.1、4.2–4.3。 |
| 12 底座/模态 | LLaVA-v1.5 7B/13B、Qwen2-VL 2B、Qwen2.5-VL 3B；单图 VQA、MVBench 视频（LLaVA 7B、Qwen两型），多页文档及 Qwen3 未见实测。v3 Tables 3,4,6。 |

`primary-paper` 训练与复现细节：

| 底座 | 处理与阶段 | 预算与成本 |
|---|---|---|
| LLaVA-v1.5 7B/13B | 558k 对齐 1 epoch，仅投影；665k SFT 2 epochs，projector + LLM LoRA r=128/α=256，冻结视觉；LR 1e-3 / 2e-4，第二阶段多模态 LR 2e-5。具体 LoRA target 模块在论文 Table 2 NR。 | 证据显示发布不同预算权重，论文未说每一档是否独立从同一初始化训练。v1 作者报告 按 2h×4 Ada6000-48GB 折算 8 GPU·h、按 25h×4 A100-40GB 折算 100 GPU·h 为早版，不与 v3 36 槽运行绑定。v3 p.9 Table 2；v1 pp.5–6 §4.3。 |
| Qwen2-VL 2B / Qwen2.5-VL 3B | 原视觉 merger 后变换，600k 单图对话取自 LLaVA-NeXT，2 epochs，LLM、merger、vision encoder 各自更新，无 LoRA；Table 2 基础 LR 1e-6、多模态 1e-5、视觉 1e-6。 | 分预算独立训练及 GPU·h NR。Table 4 报两种宿主各一压缩行。Phase 3 复验确认两种宿主各有一组 0.67 专用权重及真实分片。[版本与资产](../designs/reproduction-playbook.md) |

Δ 内部为 V0 本体，额外工程细节是正交 DCT/iDCT 的 FFT 加速、矩形非方形配额、宿主接口同步。Δ 跨范式为空；宿主微调作为独立配方列，动机是减轻频域截断后的分布变化。v3 Table 3 的 7B dense/256/144/64/36 八项均分 64.6/64.6/64.6/63.3/62.1，TextVQA 58.2/56.0/54.7/52.6/51.0；所有基线分数由原论文继承，MQT TextVQA 为作者补评（Table 3 说明），不能默认全部同机复跑。Qwen2.5 3B Avg 71.1→72.6 且 TextVQA 77.6→76.1，视频 Table 6 Avg 65.2→62.9，Count 63.0→54.8。印刷页与作者稿不同：v3 Tables 2,3,4,5,6分别 p.9/10/11/11/12；17p 则 p.10/11/12/13/14。 [v3](https://arxiv.org/pdf/2508.06038v3#page=9) · [固定源码](https://github.com/whyisverysmart/Fourier-Compressor/tree/3e30ffa8dd24fde54f1326cacf217529344f6a16)

## 12 轴 · Braco（读 v2 §§2–4/App. G–J）

| 轴 | 记录 |
|---|---|
| 1 粒度 | 主表在 24×24 的单图视觉格 DCT；p.21 §J.4/Table 8 以 336×336 tiles 及全局视图处理高分输入，大输入按实际视觉序列记录。Qwen2.5 语言骨干桥接的 729/1024/3645 不视为 native dynamic merger。 |
| 2 通道 | Eq.2 和 §3.4 按二维空间正交基共享于各视觉通道；旁路 scorer 读原特征并产生每槽权重；非通道选择压缩。pp.3–6。 |
| 3 混合 | Eq.34 定义原格 (R(X)=X-P(X)) 供残差域论证；真正 Eq.13/37 求和对象是 (X_i)，不是 (R(X)_i)。scorer + 可选 normalized gradient energy + sparsemax 权重，对原视觉 X 池化，非图像空间低通误差；源码 `_spatial_residuals` 同样由 `tokens` 加权。p.6、pp.17–18 §§I.1–I.2。 |
| 4 预算 | 主表固定 4/9/16/25（144×/64×/36×/23×），(C²+S) 对应 1+3/4+5/9+7/16+9，各自固定配额、非按图改 K；p.20 Table 4。 |
| 5 插点/训练 | LLaVA-v1.5 projector 前；Table 2 也以位置边界区分其他法或控制项。分底座见下。 |
| 6 成本 | K16 两阶段 0.4+6.5 小时，8×A100 80GB 等 55.2 A100 GPU·h，p.22 Table 9。给出 scorer 结构/分段 FLOPs，论文压缩器 trainable 总参数数值在所查段落 NR；无按 Qwen 桥接分别列的数据及实训时长。 |
| 7 收益 | 单卡单图固定长度 prompt，20 warm-ups/100 次，CUDA event；主表 dense 67.25 ms→K16 40.59 ms 为从视觉编码、projector 到 LLM prefill；p.8 Table 2 模块单测 1.073 ms 及 1.389G FLOPs（K16）；decode/完整回答时延 NR。pp.7–8、22–23。 |
| 8 复用 | 输入依赖的局部池化权重仅看视觉 tokens；问题无关表示可缓存为结构推断；复用收益 NR。p.6 Eq.13。 |
| 9 输出/位置 | 统一低频子空间，加入输入无关截断基坐标 PE，按 backbone (K_b=C²) 用系数或 iDCT，再拼 (S) 空间池化槽；论文 Eq.37 写整体 Norm，实装由开关控制；K25 主表 iDCT、其他 3 档 coefficient `vanilla`。随机正交旋转用作控制；系数/混合槽的位置不等于原 patch。pp.5–6、16–17、20 Table 4。 |
| 10 规则 | 固定二维 C×C 左上低频块；残差权重图像自适应但频带本身不随样例路由。pp.5–6。 |
| 11 基/标度 | 主 DCT 正交，诊断比较 Haar/DFT/Spatial；折中公式以相同子空间控制坐标，参数化解释为 learnability；独立 `√(L/K)` 跨尺寸校准在公式/实现所查段落 NR，论文 Eq.37 对拼接结果写 Norm。固定实现默认 post_concat_norm=False；空间支路另有 LayerNorm 与缩放（[代码](https://github.com/zrrraa/Braco/blob/05ef563f7720ca29bd5f58e081e141489d955bea/src/braco/compressor.py)）。pp.5–6、App. H/I。 |
| 12 模态/底座 | 实验覆盖 LLaVA-v1.5-7B/Vicuna-7B、AnyRes 式高分单图及 Qwen2.5-3B LLM 替换；另有跨视觉编码器坐标规则校准（p.24 Table 11）；没有视频/原生 Qwen 图像栈实证。 |

| 底座 | 分列训练与用数 |
|---|---|
| LLaVA-v1.5-7B | p.22 §J.5：每 compressor / budget 独立 checkpoint。同两阶段重训协议，`blip_laion_cc_sbu_558k` 1 epoch、global batch 256、2181 steps，训练 compressor/interface 与 projector；`llava_v1_5_mix665k` 1 epoch、batch 128、5198 steps，再开放 LLM，视觉冻结；未报告 LoRA。K16 Table 9 成本见上。 |
| LLaVA 风格桥接 Qwen2.5-3B LLM / 高分 Vicuna | p.21–22 §J.4 Table 8 说明复用两阶段 recipe，未给这组 epochs/data/GPU·h 的逐项复述，未给每高分预算初始化谱；Qwen2.5-3B 是纯语言骨干。原生 Qwen2/2.5/3-VL merger、M-RoPE、DeepStack 没有已核训练配置。 |

Δ 内部：保留系数而可切换 iDCT，同保留子空间比较随机正交旋转；固定基坐标 PE 补频率表示失去的空间索引；预算相关坐标切换降低适配难度。Δ 跨范式：稀疏池化分支补固定低通对局部证据覆盖不足，利用轻量 spatial scorer + 可选梯度能量偏置并 anneal τ。p.9 Fig.5a 与 p.20 Table 6 见单独支路和等成分加法，不能把额外槽的增益当同 K 反事实；同 K=9 c2s5 93.2 vs c3s0 89.8 可同图引用。p.20 K25 官方论文 `idct`，固定脚本 `scripts/common.sh` K25 `LOW_IDCT=False`，需显式匹配；p.17 K25 95.2 vs 93.2，K16 系数 94.0 vs iDCT 90.9。论文主表数字按每任务对 dense 比再等权平均，非原分数宏平均。

原始论文 p.8 方法重训基线声明，p.7 Table 1；p.21 Table 8 分辨率/语言骨干桥接单列。固定开源 Git SHA 05ef563f7720ca29bd5f58e081e141489d955bea 的 `src/braco/compressor.py::BracoCompressor.forward/_spatial_residuals/_low_frequency_tokens`、`scripts/train_braco.sh` 来自 Phase 0 核过的路径；可重查纸面/源码差异。 [v2](https://arxiv.org/pdf/2609.35232v2#page=18) · [固定源码](https://github.com/zrrraa/Braco/tree/05ef563f7720ca29bd5f58e081e141489d955bea)

## 12 轴 · FreshMem（读 v2 §§2–4、App. A–C）

| 轴 | 记录 |
|---|---|
| 1 粒度 | 滑窗溢出的历史帧沿时间轴进入复数系数递推 (C_t[k]=γ C_{t-1}[k]+x_t e^{-jω_kt})，p.5 Eq.3；不是逐图二维空间格 DCT。每帧可编码为特征向量/沿维广播，动态分辨率细节 NR。 |
| 2 通道 | (C_t∈C^{K×D})，时间复相因子作用 (x_t) 的视觉特征维，无独立通道组或跨通道联合基；旁路按 L2 范数挑选。p.5 Eqs.3–4。 |
| 3 混合 | MFM 逆合成全局 gist，补原特征中高范数 top-k；STM 余弦分事件、时长反馈稀疏采样、相邻质心触发合并；最后和近期帧拼接并投影。p.5 Eqs.3–5、p.6 Eqs.6–9 Fig.2。FreshMem 的 residual 为高范数原特征保留，同样未做 (X−X̂)。 |
| 4 预算 | p.15 Table 7：短窗 5、MFM 容量15、STM40、频带 16、0.01–0.5、γ=0.9、残差 top10%、阈值 0.4/0.3、采样 1/16–1/4。记忆容量/频段/采样单位各异，不能相加为 K，也不能套 1–36/37–144 单图预算。实际物理入口 token 长度与同槽 dense 对照 NR。 |
| 5 插点/训练 | p.5–7 视觉特征与 memory integration 后投影入 LLM。Qwen2-VL / InternVL2 等基础行免训；Table 3 另有各自独立 ViT / Projector / LLM 适配。分底座见下。 |
| 6 成本 | 压缩器/记忆算子无学习参数；Table 3 三种独立适配引用 StreamForest 设置，当前稿自己的样本量、steps、epochs、GPU·h、LoRA 细节 NR。RTX4090/H200 为实验硬件。 |
| 7 收益 | 流式固定历史容量与质量对照；App. A p.14 Table 6 是 OV-Bench AVA 子集累计时间和峰值，Qwen2-VL-7B 81→95 min、17→20 GB、45.63→47.42，作者为性能增加付出开销；Prefill、decode 与单个压缩器时延未分别报告。 |
| 8 复用 | 更新依视频历史而非问题，重建 τ 由时间点触发，按相同已见视频前缀可讨论复用；会话多问的分步成本 NR。p.5 Eqs.3–5。 |
| 9 输出/位置 | 压缩状态为复系数与 sparse/event memories，运行时 inverse synthesis 加 residual，再与 STM/近期帧拼成供下游的实值视觉 tokens。完整 M-RoPE / 视频时间坐标映射 NR。pp.5–6 Eqs.5,9。 |
| 10 规则 | 固定预设多尺度 ω，依 Weber–Fechner/对数感知启发，γ 衰减；高范数分支做样例依赖选择；非每帧自适应截止。pp.4–5、15 Table 7。 |
| 11 基/标度 | 时间 DFT-style 指数谱递推与指定 τ 的 IDFT 合成，衰减和非标准采样下不应自动声明普通正交 DFT/精确可逆；跨格幅值校准 NR。p.5 Eqs.3,5。 |
| 12 底座/模态 | 主 Qwen2-VL-7B、InternVL2-2B；App. C Table 10 实跑 InternVL3.5-7B 与 DeepSeek-VL2-Tiny；LLaVA 各行是比较对象。在线 OV-Bench、OVO-Bench、StreamingBench，离线 MLVU、MVBench。p.6–8 Tables 1–5、p.16 Table 10。 |

| 底座 | 分列训练 |
|---|---|
| Qwen2-VL-7B | 原始免训插件行，StreamingBench 69.00→74.20；独立适配 vision→76.35 / projector→77.73 / LLM→82.31，根据作者“following StreamForest”，逐位模块和成本待外查，勿把 82.31 标为免训。 |
| InternVL2-2B | 同三种分别试验，StreamingBench base 52.08→免训58.21；ViT60.44/Projector60.82/LLM62.69，p.7 Table 3。具体参数 NR。 |
| LLaVA | 比较行，FreshMem 无 LLaVA 适配证据。InternVL3.5/DeepSeek 以 App. C Table 10 原模型与 +FreshMem 结果列，训练细节未单报。 |

Δ 内部：从空间格迁至流式历史时间递推，有限频带、时间衰减/逆合成跨时刻 gist；Δ 跨范式：保留近程未压帧、高范数稀疏细节与事件聚类、相邻质心合并，并行组成历史记忆。Table 5 OVO-Bench 52.19→54.53 以及独立 MFM 53.54、STM 53.64、SW 52.52；在本研究入核心长视频历史表示，速度及物理入口 K 不并入单图表。 [v2](https://arxiv.org/pdf/2602.01683v2#page=5)

## 12 轴 · TACT-KV（读 v1 §§2–3 / App. C–E，变换缓存边界）

| 轴 | 记录 |
|---|---|
| 1 粒度 | 视觉 KV reshape 为 S×H×W，医学切分为轴向 slice、高、宽，视频按时空网格。原处理器定义网格；异网格 padding 细节回查 App. C.2。p.3 §2.1，pp.19–21。 |
| 2 通道 | B、head 外索引，空间三轴 DCT-II 独立处理特征维；统计用于分配；K 与 V 分别估方差、分预算。pp.3–4 §§2.1–2.2。 |
| 3 混合 | 正交变换、per-layer reverse water-filling、gain-shape 量化与解码块融合。零比特丢频率 bin，保留视觉 KV 的逻辑位置数。pp.3–5 Eqs.1–8。 |
| 4 预算 | 1/2/3/4 bit 平均每视觉系数（另有 8bit 近无损），占用含 FP32 gain 与 index overhead；真正 cache MB 看 p.9 Table 6；同实际 footprint 另比 VL-Cache/FlashCache p.31 Table 26。 |
| 5 插点/训练 | LLM 各层 visual KV，在 prefill 后写 cache，decode 读取；text/chat/boundary tokens 为 bf16；MedGemma sliding-window 层绕过，Hulu-Med 每层。校准数据与训练均无，gain/codebook 编码见 §2.4。 |
| 6 成本 | 新 learned params 0，模型既有训练保持；p.19 App. C.2 的约 1500 GPU·h 汇总是评测实验量，非训练成本。 |
| 7 收益 | 后 prefill cache 体积与 decode 吞吐，tile-fused inverse path。p.9 Tables 6,7：单 RTX PRO 6000 96GiB、60 slices，cache 缩约6.9–7.6×，最大 batch 可到 8×；另列同 batch decode latency。勿把 iso-HBM 最高 batch 加速当首 token 优化。 |
| 8 复用 | 同视觉前缀，医学所有异常共享压缩 cache 分支得到 yes/no completion 评分；不是独立多轮对话评估。App. C.2 pp.19–20。 |
| 9 输出/位置 | 频域量化码在 cache；读时反量化再 IDCT 恢复该 tile，位置沿原 KV 逻辑序列。Qwen3-VL 实验不等于改变输入 DeepStack 或位置接口。pp.5、8、19–21。 |
| 10 规则 | 频率 bin 的瞬时能量/方差计算、lambda 水位与整数回补，并根据 bit=0 置零。不是固定左上角截取。pp.4–5，Theorem 1 适用于高率连续近似，与 1-bit 经验结果分开。 |
| 11 基/标度 | 三轴 separable orthonormal DCT-II，反变换为正交基转置，gain-shape scalar codebook；原逻辑空间还原，没有小尺寸 iDCT 幅值问题。pp.4–5。 |
| 12 底座/模态 | CT 的 MedGemma 1.5 4B、MedGemma 4B/27B、Hulu-Med 4B/7B/32B；Video-MME no-subtitle 四通用底座为 Qwen2.5-VL-7B、Qwen3-VL-8B、LLaVA-OneVision-7B、VideoLLaMA3-7B。p.6 Table 1、p.9 Table 5、pp.19–21。 |

LLaVA-OneVision 与 Qwen 两族均冻结官方 checkpoint，video 无额外训；各自帧/像素设置由原处理器或 App. C.2，数据用评价，不视作 adaptation。Δ 内部是 volumetric 三轴 V0 族变体、数据依赖的频率比特分配、字节码量化及按 tile 逆变换；Δ 跨范式是 decoder KV 调用、视觉与文字分路和 tile-fused 推理接口。主 Table 1 的 macro flip 是相对各 VLM bf16 预测变化，非 QA accuracy；Table 5 独立标明 Video-MME accuracy；其真实预算是 cache MB 或 bits，不折成入口 slot K。 [v1](https://arxiv.org/pdf/2611.07593v1#page=3)

## 12 轴 · WaveZip（读 v2 §§2–4/App. A–F）

| 轴 | 记录 |
|---|---|
| 1 粒度 | WTA 一维时间相关性序列，WSM 在保留帧的 (C×H×W) 特征上做单层 2D 小波，重建后双线性缩小；轴可来自宿主格，但 Qwen 动态高宽/填充规则细节 NR。pp.4–5 Eqs.9–19。 |
| 2 通道 | WSM 对空间子带的同一位置 saliency gate 广播到特征通道；无通道选择/跨通道分解。p.4 Eqs.12–15。 |
| 3 混合 | 冻结 BLIP 图文 scorer + 帧差余弦与滤帧，WTA 回到时域分帧预算；WSM 让高频重加权先改变实际送入的特征，空间插值执行槽数减少。区别于只用 DWT 打分选旧 token。p.4 Fig.2、p.5 Eqs.17–19。 |
| 4 预算 | 整段 (B=ρN_v)，保留比例 10/15/20/25%；基准 64×196=12544 orig slots/video（按附录方案，B 取整）。按帧权重以 Eq.16 取整，逐帧 (n_m) 动态；其余数补偿细节 NR，复现先验 `sum(n_m)`。pp.4–5、11。 |
| 5 插点/训练 | 模型编码后、论文称预训练 projector 前，压缩后入 LLM。LLaVA-OV/Video 冻结；Qwen2.5-VL 冻结，论文未给实际 native merger 插点或 M-RoPE 实现以佐证同位置。 |
| 6 成本 | WTA+WSM 无新训练；冻结 BLIP-ITM-LARGE-COCO（备查 BLIP-2/native similarity p.7 Table 4），训练数据、epochs/GPU·h 不适用。 |
| 7 收益 | A800 80GB 单视频单 query 全路径，串行 scorer（不 cross-query cache）；p.12 Table 7 LLaVA-Video/VideoMME 20% 的 WTA 0.03s、WSM 0.01s、scorer 0.35s、LVLM encoding 1.38s / Generation 0.48s / total 2.25s。p.8 Fig.6 固定 600 例同 protocol 报端到端和峰值。 |
| 8 复用 | 可缓存问题无关帧特征与帧差；主输出由 query 决定，换问需要重新评分、分配与重构，未测缓存。pp.3–4、11。 |
| 9 输出/位置 | IDWT 调制空间格再插值成 (n_m) 个融合特征，按时间拼在一起；保留宿主接口；Qwen 详细 position id 更新未给。pp.4–5。 |
| 10 规则 | WTA 保留低频 approximation、以帧变化门控时域 relevance 的高频细节；WSM full LL + 门控 LH/HL/HH，不是低频截断；λ=1.5。p.4 Eqs.9–15。 |
| 11 基/标度 | 默认 Haar (WTA)、db4 (WSM)，比较 Haar/db4/bior4.4，p.6 Fig.3；IDWT 回原格再双线性，未用 DCT 小格幅值。 |
| 12 底座/模态 | LLaVA-OneVision-7B、LLaVA-Video-7B、Qwen2.5-VL（Table 2 未写 B 数）；EgoSchema 500 样本、LongVideoBench、VideoMME；仅视频。 |

Δ 内部：时间／空间两种小波、保留并重加权高频、逆变换后空间重建，与 V0 的固定全图低通小网格区分。Δ 跨范式：冻结 BLIP 问题依赖相关度，帧差滤除低变化帧，重构相关度算 per-frame 动态预算、双线性空间池化。p.5 Table 1 LLaVA-OV 的 10% Avg 58.8 vs dense59.0；p.6 Table 2 Qwen2.5-VL 10% 的 Avg55.8 vs59.4，EgoSchema57.4 vs61.6 且 VisionZip61.0；LLaVA-Video 10% Avg59.0 vs60.1。p.6 正文误写 `ρ=0.2%/0.1%`，表与设置为 20%/10%。官方代码未验 `unchecked`。 [v2](https://arxiv.org/pdf/2607.23265v2#page=4)

## 12 轴 · RDTok（读 v1 §§1–4，视觉特征比特预警）

| 轴 | 记录 |
|---|---|
| 1 粒度 | 每个 visual token 独立，沿通道/feature 向量做 PCA；空间位置数保持，零价位用 PCA mean 是语义 drop 类比。p.1–2 §2.1/Fig. 1。 |
| 2 通道 | 每 token 训练拆分拟合的跨通道 (U∈R^{512×2560}) 正交投影，按系数方差分比特。p.1 Eq.1。 |
| 3 混合 | transform codec 以测量的 rate-distortion curve 作 token 间整数 DP，均匀 mid-tread 量化。剪枝两个打分臂作等比特比较。pp.1–3 Eqs.1–6。 |
| 4 预算 | 256/384/512 coefficient bits/token，另 per-token rate index 4.09 bits（256 下约1.6%，未计表列 coefficient budget）；视觉物理槽 N 不变。p.3 Table 1。 |
| 5 插点和正交训练 | 对 frozen vision tower 输出特征进行离线/编码端存储或可复用传输，解码后给 frozen Qwen3-VL，不在层内 KV；正文没说 Qwen3 DeepStack 各支路压缩方案。不微调，但在各数据 train split 32 图拟合 PCA/quantizer。pp.1–3。 |
| 6 成本 | 512×2560 basis + mean 的拟合资产；对 VLM 新可训练参数 0；拟合与量化数据32图/数据集，epoch/GPU·h NR。仅 Qwen3-VL 4B/8B float32 推理。 |
| 7 收益 | 为存储和传输编码，非入口 K 或 LLM prefill/Decode 缩减；平均 DP 58ms encoder-side，完整链路时延 NR。p.3。 |
| 8 复用 | 编码不读问题；p.4 Fig.4 使用同图两道人类问题，测跨问 held-out output KL，相同原图配额复用。 |
| 9 输出/位置 | 存量化 coef 及 rate index，解码 (ẑᵢ=Uᵀŷᵢ+μ)，N 个向量回原槽位，位置信号不作专项操纵。 |
| 10 规则 | PCA 是 learned covariance eigenspace，系数反向水位 + token 间动态 r；非空间低频矩形。 |
| 11 基/标度 | 正交 PCA K=512，±4σ 均匀量化，码率零回均值，无跨空间格缩放。pp.1–2。 |
| 12 底座/模态 | Qwen3-VL-4B、8B，ChartQA 单图图表及 COCO 图像 caption，测试每格288图；LLaVA 无报告。p.3 §3.1 Table 1。 |

Δ 内部是以 learned PCA 的通道域低秩和逐 token 可变码率取代整图低频截断；Δ 跨范式是 exact DP 分配、共享可复用的图像侧 payload。Table 1 256bits 4B/8B 图表精度 63.2/70.5（dense 75.3/76.7），同问 attention pruning 63.5/70.8；其优势需按跨问或分布保真分开。Code `unchecked`。 [v1](https://arxiv.org/pdf/2610.00204v1#page=3)

## 边界 / 分流

| 工作 | 原页与结论 |
|---|---|
| Fase3D（CVPR 2026 OA pp.23785–23794，arXiv 2602.23153） | OA PDF pp.3–5（印刷 23787–23789）§§3.1–3.3/Fig.2：几何聚类与 superpoint average pooling 先 N→M；FFT 对 Morton/Hilbert、transposed traversals 上的 1D 序列做非负可学频带乘法与 iFFT，返回同一 M，长序列窗 128/步 64/squared-Hann overlap-add；最终 M→T 是几何图的邻接加权池化，(T=256) p.5，另有 48 个密集 caption mask proposals p.6。FFT 因而进入最终合并值的上游表征，不能说只有坐标 Fourier PE 或只做排名；物理缩槽由几何流程产生。p.5 §§3.4–3.6 还有 raw xyz Fourier PE 与 LLM Fourier GFM/LoRA，主用 Qwen2.5-3B-Instruct 纯语言骨架、另测 Vicuna-1.5-7B，2 阶段 supervision/LoRA rank 768 α768，7天最多4 A100-80GB（实际 GPU·h NR）；pp.6–8 Tables1–5 ScanQA/SQA3D、ScanRefer/Nr3D。本专题将其列为三维几何桥接，物理压缩归于图合并。 [CVF 正式条目](https://openaccess.thecvf.com/content/CVPR2026/html/Mei_Efficient_Encoder-Free_Fourier-based_3D_Large_Multimodal_Model_CVPR_2026_paper.html) · [OA PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Mei_Efficient_Encoder-Free_Fourier-based_3D_Large_Multimodal_Model_CVPR_2026_paper.pdf#page=3) |
| Spectral Image Tokenizer（ICCV 2025 OA pp.17181–17190） | OA p.3–8 §§3–5 为 RGB DWT→VQ→AR 生成，单分辨率训练和 coarse-to-fine partial generation，量化重建指标、ImageNet class-conditional 日程、文本条件上采样/编辑。无 QA/理解接口实验。Supplement B.2–3 给训练与 image generation，2D RoPE 用于其 tokenizer/生成器。保留生成旁证，不入池。 [CVF 正式条目](https://openaccess.thecvf.com/content/ICCV2025/html/Esteves_Spectral_Image_Tokenizer_ICCV_2025_paper.html) · [OA PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Esteves_Spectral_Image_Tokenizer_ICCV_2025_paper.pdf#page=3) |
| DocPedia | Science China Information Sciences 2024, 67:220106，DOI 10.1007/s11432-024-4250-y；arXiv 2311.11810。以 RGB/频域高分文档为对象，是 Fourier 和 Braco 已引的领域边界，正式发表范围为期刊。 [出版条目](https://link.springer.com/article/10.1007/s11432-024-4250-y) |
| Frame2Freq | CVPR 2026，FFT 沿时间做冻结 VFM 的频域动作分类 adapter，未见输出语言理解视觉压缩。主文 §§3–4。 [CVF PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Ponbagavathi_Frame2Freq_Spectral_Adapters_for_Fine-Grained_Video_Understanding_CVPR_2026_paper.pdf) |
| MuKV | CVPR 2026 §3.3 Eqs.2–4，沿 token 序列计算 FFT 能量与注意力联合打分，实际读出选中的 KV 片段；优先近邻路。 [CVF PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Xiao_MuKV_Multi-Grained_KV_Cache_Compression_for_Long_Streaming_Video_Question-Answering_CVPR_2026_paper.pdf) |
| SWIFT | ECCV 第 XX 卷章 pp.38–54，官方摘要为 matrix-factorization residual score + 局部保留，属近邻；与 SwiftVLM 为不同身份。 [官方卷](https://link.springer.com/book/10.1007/978-3-032-37553-7?page=1) |
| FreqKV / KVTC | ICLR 2026 正式，频域缩文本 KV / PCA 编码文本 KV，入血统参考。视觉 VTC 主数据不适用。 [FreqKV](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ac4c13a5c6ec1bba68c9ce1d908321d2-Abstract-Conference.html) · [KVTC](https://openreview.net/pdf/1cef9774f0f0cf7bb9e4b167882e3ad3ef8cde16.pdf) |
| VidKV | arXiv:2503.16257，作者页标 preprint，OpenReview PDF 仅有 Under Review ICLR 2026；未找到录用证据。正常 key channel 的 FFT 1-bit、异常 key 2-bit，value 1.58bit 且部分视觉槽保留高精度；为 TACT-KV 视觉 KV 字节血统相关边界，时间在预警窗外。 [arXiv](https://arxiv.org/abs/2503.16257) · [OpenReview](https://openreview.net/pdf?id=ihZMJuLfbi) |
| Fre-Res | v2 pp.5–7 §§3.1–3.4，窗外仍需给 12 维/分底座补卡（见下方附补）。 |
| LFM（CVPR 2026 主会） | OA p.4（印刷 39178）§§3.1–3.2 Eqs.4–7：分层特征与语言相关图调 2D Fourier，逆变换返回原 h,w 并经可学 MLP projector；频谱调制本身同形，未见独立缩槽证据。可作 query-aware 选频近邻证据，主表预算无对应。 [OA 原文](https://openaccess.thecvf.com/content/CVPR2026/papers/Ouyang_Language-guided_Frequency_Modulation_for_Large_Vision-Language_Models_CVPR_2026_paper.pdf#page=4) |
| LLaVA-FA（ICLR 2026 主会） | 官方 PDF pp.4–6 §§3.1–3.3 Eqs.2、5–6：对 pretrained weight matrix 做 2D-DFT，再低秩加 PolarQuant 与可选 ODC；压缩对象为权重矩阵而非视觉序列。 [官方 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/74fc5575632191d96881d8015f79dde3-Paper-Conference.pdf#page=4) |
| FMVR（CVPR 2026 Findings） | CVF 官方 BibTeX 为 Findings pp.9726–9737，arXiv:2603.11220（2026-03-11）。AvgPool/MaxPool 的高低频近似与轻量增益嵌入多预算 Matryoshka 学习，为空间池化旁证。 [CVF 正式章](https://openaccess.thecvf.com/content/CVPR2026F/html/Pan_Frequency-Modulated_Visual_Restoration_for_Matryoshka_Large_Multimodal_Models_CVPRF_2026_paper.html) |
| SpecEyes、Frequency-Aware Token Reduction | SpecEyes arXiv:2603.23483 为工具规划的 speculative pipeline，频域压 VTC 未见；NeurIPS 2025 Frequency-Aware Token Reduction 是 ViT 分类。两者不进主分母。 [SpecEyes](https://arxiv.org/abs/2603.23483) |

## 12 轴补卡 · Fre-Res（窗外，读 v2 §§2–4、附录 D–G，v1 Table 4 比较）

| 轴 | 一手记录 |
|---|---|
| 1 粒度 | 按视频 GoP 对相同视觉位置的帧间残差各维作时轴 DCT。I-frames 由均匀骨架与帧间差异触发，P-frame 减此前最近 I-frame。同一视角或处理后网格的非方形规则没有展开。pp.5–6 §§3.2–3.4。 |
| 2 通道 | 时间 DCT 覆盖残差向量各特征维，既没做可选特征通道也没做跨通道联合分解；空间位置池化/非零能量筛与通道筛分开。p.6。 |
| 3 混合 | 原图空间锚再经局部能量过滤；频域残差分支里的 I-tokens 作为 query，对应位置附近 P-tokens 作 KV，局部 masked cross-attention 产生动态锚，加静态背景和全局平均系数摘要。RawAdapter、type embeddings、branch gates 拼接对齐。图像问题文本不直接进入这条 absorber。pp.5–6 Fig.2/§§3.2–3.5。 |
| 4 预算 | 分层 \(B_{\rm spatial}=M K_{\rm raw}\) 后留 Bsummary/Bstatic，再按组和池化位置分剩余频带，K 受 Kmax 与时间组长约束。p.19 Eqs.4–6。16 frames 图示 4096+317≈4413，与 Table 1 两个实际 compact 1280 分开；p.11 H100 为约 46k 总上下文。 |
| 5 插点 | 视觉编码后，原空间和时间频域联合在入 LLM 前，特征由 adapter 转入冻结宿主。Qwen2-VL/Qwen3-VL 分列见下；实际原生 merger 前后接口和 DeepStack 同步细节 NR。 |
| 6 训练成本 | 新增训练 raw/frequency 各 projection adapters、masked cross-attention absorber、type bindings、branch gates；冻结视觉/LLM；loss 为 autoregressive target + 可选蒸馏 + 可选 gate 正则。作者称 MVBench 通常仅用于评估。数据配置规模、trainable 参数总数、GPU·h、epoch NR。pp.18–19 App. E。 |
| 7 收益 | p.11 §4.4 Table 3 单 H100/FlashAttention2/Qwen3-VL-8B/1min×30fps，用于视觉特征形成后的 LLM TTFT：Fourier 帧式压缩 129,622 总上下文/41.68GB/7.84s vs Fre-Res 46,102/22.35GB/1.68s。附报 DCT/absorber 等视觉编码后加约0.04s，视频解码和磁盘不计；dense OOM；未看 decode。 |
| 8 复用 | 主视觉构造只依视频与预算，可按相同前缀/预算复用是 `workspace-inference`；跨问实测 NR。 |
| 9 输出/位置 | 学得的动静空间锚 + 频谱摘要 + raw branch，正文未将系数恢复到原整段高密度网格；图示 dense patch 重建仅分析显示。Qwen 原生多支路与位置规则 NR。 |
| 10 规则 | 保留最前 K 个时频系数，K 由剩余预算封顶；空间池化后阈值移除近零能量的 P 候选。p.6，p.19。 |
| 11 基/标度 | Type-II 1D DCT 沿时，跳过 dense inverse reconstruction；利用 branch gates 对齐两分支幅值，显式 DCT 归一化细节 NR。pp.6、18。 |
| 12 底座/模态 | MVBench 控制压缩比较 Qwen2-VL-2B/Qwen3-VL-4B，长视频及因果题 Qwen2-VL-7B/Qwen3-VL-8B，诊断看 Qwen2-VL 与 InternVL2 encoder；InternVL2/MiniCPM2.6/InternVL2.5 的主表首段是模型比较，下段才是受控压缩宿主实验。p.7 §4.1／p.8 Table 1；NExT-QA、LongVideoBench、EgoSchema p.9 Table 2。 |

| 底座 | 独立训练说明 |
|---|---|
| LLaVA 各族 | 无 Fre-Res 适配行。 |
| Qwen2-VL 2B/7B | App. E 通用 frozen backbone 配方 + 仅这些新增轻量模块训练。2B MVBench Compact 1280 槽，7B 视频推理不同目标预算。逐 checkpoint 独立训练/共同多预算训练未交代。 |
| Qwen3-VL 4B/8B | App. E 同类配置，未报告原生 DeepStack 改造、分支影像谱通道读取或跨宿主共享权重。4B MVBench Compact 1280，8B 长视频和 H100 压力测试。 |

Δ 内部：1D 时间 DCT 专用于真实帧间残差，截低频依组/预算而非照搬同图全通道固定频截；不做密集 iDCT，保留摘要系数。Δ 跨范式：I/P 预测结构、原空间视觉锚与局部能量选择、masked 交叉注意力注入运动证据、type embeddings/gates 与可选蒸馏。p.12 Table 4 NExT-QA：分支内 65.59 raw-only、68.47 freq-only、70.08 dual，融合下有训练状态差异；dense 71.24。pp.8、18 的 Fourier 是该文近预算重现（未额外 task-specific retrain），与原 Fourier 正式已适配主表的检查点不可互换。作者对 part 3.4 的 317 槽在 Fig.2 展示，实际 1280 Compact 落在不同 protocol。 [v2](https://arxiv.org/pdf/2605.16366v2#page=6)

## 文献阅读状态与第一阶段的资产快照

下表记录 A1 时的证据。最新资源状态以及新核到的代码、权重与不可访问的入口以[复现手册](../designs/reproduction-playbook.md)为准。

| 身份 | Literature | Code | Resources / Execution |
|---|---|---|---|
| Fourier | `partial`，v3 §§2–5/Algorithm 1/Tables 2–6/Fig.5，另查 v1 训练与版本差 | `core-path-verified` 限固定压缩器路径；LLaVA/Qwen 接入链沿用 Phase 0 固定核查 | `unchecked` / `not-run` |
| Braco | `partial`，v2 §§2–4/App.G–J | `core-path-verified` 为 Phase 0 固定记录的压缩器、LLaVA接入及训练入口；本轮回读纸面及既有固定源码定位 | `unchecked` / `not-run` |
| FreshMem | `partial`，v2 §§2–4/App.A–C | `unchecked`，当前外部作者线索未确认代码 | `unchecked` / `not-run` |
| TACT-KV | `partial`，v1 §§2–3/App.C–E | `unchecked`，论文称 supplementary code；公开可取得位置仍待 Phase 3 | `unchecked` / `not-run` |
| WaveZip | `partial`，v2 §§2–4/App.A–F | `unchecked` | `unchecked` / `not-run` |
| RDTok | `read`，v1 §§1–4、Fig.1–4/Table 1 | `unchecked` | `unchecked` / `not-run` |
| Fre-Res | `partial`，v2 §§2–4/App. D–G 与 v1 Table 4 | `unchecked` | `unchecked` / `not-run` |

Phase 2 推荐三张可比子表分别记单图物理 K、视频帧/历史逻辑预算、缓存或传输字节。所列论文表和实测均为作者一手证据。本次未运行评测；旧项目代码记录的 Phase 0 验证边界以上表为准。



## 频谱作为打分或配额信号

截至 2026-11-30，Tier 1 文献与 Tier 2 静态资料核对。正文结论均为 `primary-paper`，分类、张量边界和待核推论为 `workspace-inference`。文献条目各按工作族去重。Resources 统一 `unchecked`，Execution `not-run`，最近结果 `n/a`。页码均为 PDF 从 1 起数，会议印页另标。NR 指查阅范围内未报，NI 指相应底座、实现链或段落未核，NA 指字段不适用。新增训练消耗的 NA 表示该论文免训，已有宿主的训练数据和开销仍属底座成本。分类单位以推理时传入下游的张量为准，视觉槽数、缓存项数、低秩维度和存储字节分别记账。

## 录用浅录

| 工作族 | 会议与版本 | 方法角色 | 文献状态与入口 |
|---|---|---|---|
| FlashCache · Yaoxin Yang 等，Revisiting Multimodal KV Cache Compression: A Frequency-Domain-Guided Outlier-KV-Aware Approach | CVPR 2026 主会正式版，印 39550–39560，作者稿 arXiv:2511.16786v2（首稿 2025-11-20；v2 2026-03-05） | 1D-DCT/低通重建偏差选原 KV，DCT 高频能量给层间分额。预算是缓存条目。 | `partial`，作者稿 §§3–4、A–E，姓名、正式身份与 pp.4–8（印 39553–39557）方法和主表亦回读本地 CVF 作者接受版。 [正式条目](https://openaccess.thecvf.com/content/CVPR2026/html/Yang_Revisiting_Multimodal_KV_Cache_Compression_A_Frequency-Domain-Guided_Outlier-KV-Aware_Approach_CVPR_2026_paper.html) · [v2](https://arxiv.org/pdf/2511.16786v2) |
| MuKV · Junbin Xiao 等，MuKV: Multi-Grained KV Cache Compression for Long Streaming Video Question-Answering | CVPR 2026 正式，印 11381–11391，arXiv:2605.22269v1，首稿 2026-05-21 | patch/frame/segment 预算内，FFT 和注意力分选原 KV，后按问句检索。 | `partial`，正式版 §§3–4 Tables 1–4、补充稿待整页对照。[正式 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Xiao_MuKV_Multi-Grained_KV_Cache_Compression_for_Long_Streaming_Video_Question-Answering_CVPR_2026_paper.pdf) · [v1](https://arxiv.org/pdf/2605.22269v1) |
| AgilePruner · Changwoo Baek 等，AgilePruner: An Empirical Study of Attention and Diversity for Adaptive Visual Token Pruning in Large Vision-Language Models | ICLR 2026 会议 PDF，arXiv:2603.01236v1（2026-03-01） | 全图 token embedding 有效秩进入实际在线相似性门槛，影响注意力与多样性选择。 | `partial`，会议版 §§3、4.3、5、Apps. A–B。[会议 PDF](https://openreview.net/pdf?id=2NLkhPex1M) |
| PruneSID · Zhengyao Fang 等，Prune Redundancy, Preserve Essence: Vision Token Compression in VLMs via Synergistic Importance-Diversity | ICLR 2026，带 Published 标头的作者稿 arXiv:2603.09480v2（首稿 2026-03-10、v2 03-11） | token 轴 SVD/PSCA 作为分组与排序信号，组内去冗余并以比例配额保留原 token。 | `partial`，v2 §§3–4、Apps. A.2–3。[官方目录](https://iclr.cc/Downloads/2026#:~:text=Prune%20Redundancy%2C%20Preserve%20Essence) · [v2](https://arxiv.org/pdf/2603.09480v2) |
| SpecFlow · Zhaoyang Li 等，Spectral Heat Flow for Conservative Token Condensation in Vision-Language Models | ICML 2026，PMLR 306, 67871–67889，arXiv:2607.10640v2（首稿 07-12）同身份 | kNN 图热扩散产生选点和区域配额信号，输出原槽和可选空间摘要槽。 | `partial`，作者 v2 §§4–5、App. C；PMLR 正式元数据已核，raw PMLR PDF 访问 MIME 受限时以带 ICML/PMLR 题记的 v2 精确版定位。[PMLR](https://proceedings.mlr.press/v306/li26ce.html) · [v2](https://arxiv.org/pdf/2607.10640v2) |
| CLSE · Bin Chen 等，Spectral Evolution-Guided Token Pruning in Multimodal Large Language Models | ECCV 2026 正式，印 221–239，DOI 10.1007/978-3-032-37517-9_13；作者稿 2606.24165v1（06-23）同身份 | 逐通道 2D-FFT、高通和逆变换复位给相邻层原位槽打分，可另开合并。 | `partial`，作者 v1 §§3–4、Apps. A.4/B.2/C，出版版全文受限。 [出版章](https://link.springer.com/chapter/10.1007/978-3-032-37517-9_13) · [v1](https://arxiv.org/pdf/2606.24165v1) |
| SWIFT · Guanglai Liu、Jubo Chen、Xiaosheng Yu，Spatial-Window Integrated Frequency-Aware Token Pruning for Efficient MLLMs on Edge Devices | ECCV 2026 正式，LNCS 17020，印 38–54，DOI 10.1007/978-3-032-37553-7_3，2026-09-12 First Online | 出版摘要中的 FAI 基于矩阵分解的高频残差，SWI 窗内选槽，待正文核确。 | `screened`，进入命中浅表和待核清单，暂无可核主表。Springer 订阅预览、PDF URL 受限、ECCV video index 出现题名而 video 单页 cache miss，作者仓库首页是空仓。与 SwiftVLM 不同族。[出版章](https://link.springer.com/chapter/10.1007/978-3-032-37553-7_3) · [ECCV 视频目录](https://eccv.ecva.net/Conferences/2026/Videos#:~:text=Spatial%2DWindow%20Integrated) · [作者仓库](https://github.com/damo-lgl/SWIFT) |
| QViD · Harshithanjani Athi 等，Vision Token Pruning via Query–Vision Interaction Decomposition | NeurIPS 2026 已录用，官网 Downloads 原题对应 poster/152195，作者明确称 Spotlight；arXiv:2610.33215v1（2026-10-23）。同题另有 ICML 匿名投稿稿 UgbjqumIWe，作者匿名稿不占录用行。 | 各 head 的 pre-RoPE、pre-softmax 问句×视觉 QK 谱为 LLM 内原 token 选槽。 | `partial`，作者稿 §§3–4，Apps. B–I；会议单页与 OpenReview 单页未能取回，以官网名册锁定录用。[会议官方目录](https://neurips.cc/Downloads/2026#:~:text=Vision%20Token%20Pruning%20via%20Query%2DVision%20Interaction%20Decomposition) · [作者稿](https://arxiv.org/pdf/2610.33215v1) |

另外，CVPR 2026 AttentionPack 主会正式发表，明确属于视觉 KV **低秩存储表示**。正文 §3 使用截断 SVD 因子存储/重建，注意力分用于解压秩。AttentionPack 与对 DCT 系数做量化配比的 TACT-KV 各占缓存表示表一行，分别跟踪秩与位宽。FreshMem 的系数参与构成视频历史表示，计入变换主干。 [AttentionPack 正式版](https://openaccess.thecvf.com/content/CVPR2026/papers/Ilhan_Attention-aware_Inference_Optimizations_for_Large_Vision-Language_Models_with_Memory-efficient_Decoding_CVPR_2026_paper.pdf)

## 近期预警及窗外相关项

预警窗口 2026-05-30–2026-11-30，口径是首个公开版本或明确的窗内实质扩展。上表工作只按录用身份计。录用在六会之外的近窗工作仍可做预警，状态照实保留。

| 工作族 | 时间 / 录用证据 | 纳入判据 |
|---|---|---|
| SVD-Prune · Yvon Apedo、Martyna Poreba、Michal Szczepanski、Samia Bouchafa | 早稿 arXiv:2604.11530v1 04-13、v3 07-08（v3 标题 Beyond Attention Scores: SVD-Based Vision Token Pruning for Efficient Vision-Language Models，作者履历列 ICIP 2026 Workshop on Learning Beyond Deep Learning）；扩展稿 arXiv:2611.02284v1 11-01，作者履历列 WACV 2027 Algorithm Track 接收，会议清单查核见下。对应同工作族。 | 扩展稿增加 decoder、hybrid、QwenVL 及 OpenVLA，对谱 leverage 与插点的交叉构成直接近邻，按实质扩展列 1 项，不把早稿放进预警分母。[早稿版本历史](https://arxiv.org/abs/2604.11530) · [扩展稿](https://arxiv.org/html/2611.02284v1) · [作者履历](https://yvonapedo.github.io/#publications) |
| ST-Pruner · Intaek Shin 等，Don't Ask the LLM: Visual Token Pruning with Spectral Structure and Semantic Relevance | arXiv:2610.38303v1，10-28；作者稿首页及仓库 WACV 2027 接收。 | 视觉特征 SVD × 用独立 CLIP 文本塔编码的反向图文相似度，LLaVA 分支和 Qwen 谱单支各有证据。[v1](https://arxiv.org/pdf/2610.38303v1) · [作者仓库](https://github.com/sejong-rcv/ST-Pruner) |
| MedSTP · Mengchen Fan 等，MedSTP: Preserving Subspace and Transition Evidence for Medical VQA Token Pruning | arXiv:2610.22751，10-15 首发，WACV 2027 官网收录。 | 主导特征子空间与有界 Sobel 过渡项直接共同参与选槽，Qwen3-VL 和 Lingshu 医学 VQA 提供任务与接口边界。 [作者稿](https://arxiv.org/pdf/2610.22751) · [WACV 录用表](https://wacv.thecvf.com/Conferences/2027/AcceptedPapers#:~:text=MedSTP%3A%20Preserving%20Subspace) |
| S²Prune · Yuanyuan Jia 等，Spatially Structured Visual Token Pruning for Multimodal Large Language Models | arXiv:2609.01224v1，2026-09-01，WACV 2027 官网收录。 | 作为高威胁**边界预警**。配额使用像素域离散 Laplacian 高通响应的区域方差；FFT 能量和 erank 是真实比较的替换信号。严格“显式频域变换入主路径”定义下仅列边界；兼容“空间域高通频率代理”定义时可纳入近窗邻域。 [v1](https://arxiv.org/pdf/2609.01224v1) · [WACV 录用表](https://wacv.thecvf.com/Conferences/2027/AcceptedPapers#:~:text=Spatially%20Structured%20Visual%20Token%20Pruning) |

下列两项按版本归档。PromPrune 作为窗外参照；E-AdaPrune v2 在窗口内增加实质验证，计入预警一次。PromPrune（arXiv:2603.14892v1，03-16，未检得六会录用）以谱熵决定固定总槽内显著/覆盖比例。E-AdaPrune（arXiv:2603.05950v1，03-06，未检得六会录用）按累积奇异值平方达到阈值的秩来设逐图总 K。分别体现“固定总量的支路分配”和“总量随图改变”。[PromPrune v1](https://arxiv.org/pdf/2603.14892v1) · [E-AdaPrune v1](https://arxiv.org/pdf/2603.05950v1)

### 帧选择与相邻设计的收录边界

| 工作族 | 归档与证据 |
|---|---|
| SparseVLM · Yuan Zhang 等 · ICML 2025 · PMLR v267 印 74840–74857 | 自适应逐层删槽由 attention 子矩阵的 SVD 数值秩给出，选中槽的排名由问句 raters 给出。作者稿 v4 pp.3–5 Eq.7 / p.14 rank 计算。 [会议条目](https://proceedings.mlr.press/v267/zhang25s.html) |
| METEOR · Yuchen Liu 等 · ICCV 2025 · 正式印 21492–21504 | 按多视觉塔各层 **期望 rank** 做离线配额，原时空特征经选择、融合、再压缩。正式 pp.3–5 §§3.2–3.4。 [正式稿](https://openaccess.thecvf.com/content/ICCV2025/papers/Liu_METEOR_Multi-Encoder_Collaborative_Token_Pruning_for_Efficient_Vision_Language_Models_ICCV_2025_paper.pdf) |
| WFS-SB · Wang Chen 等，Wavelet-based Frame Selection by Detecting Semantic Boundary for Long Video Understanding · CVPR 2026 正式印 24052–24061，arXiv:2603.00512v2 同身份（2026-02-28 首发、03-17 更新） | 纳入近邻的**输入获取子组**。DWT 处理问句和候选视频帧相关性的一维标量序列，逆变换的是变化信号，留下的是整帧。预算单位是原帧数，宿主随后对帧作常规 token 化。会议版 pp.3–8 §§3–4，`partial`。 [会议条目](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Wavelet-based_Frame_Selection_by_Detecting_Semantic_Boundary_for_Long_Video_CVPR_2026_paper.html) · [会议 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Wavelet-based_Frame_Selection_by_Detecting_Semantic_Boundary_for_Long_Video_CVPR_2026_paper.pdf) |
| OneVision-Encoder · Feilong Tang 等，NeurIPS 2026，arXiv:2602.08683v3 | 编解码线索输入获取边界。§§2.1–2.2 pp.4–5 明确以 HEVC motion magnitude 与解码到**像素域**的亮度运动残差能量选 P-frame 原 RGB patch，I-frame 完整。DCT 系数或频带未作为显式选点输入，故严格定义下留在边界。§4.1 p.9 对照的是集成自训 encoder 的 Qwen3-4B **语言骨干**，约 1.5M LLaVA-NeXT 图像/视频指令样本作对齐和指令微调，另有 Qwen3-1.7B 下 LLaVA-OneVision-1.5 Stage 1/1.5 原生分辨率适配。 [v3](https://arxiv.org/pdf/2602.08683v3#page=4) · [会议目录](https://neurips.cc/Downloads/2026#:~:text=Codec%2DAligned%20Sparsity) |
| GeoCoT · Yunsong Li 等，CVPR 2026，Towards Reliable Remote Sensing Reasoning with Manifold Perspective | 正式稿 pp.3–4 §4.1、Fig.2、Eqs.1–8 先谱聚类，再按截断奇异谱重建每组原长度矩阵，按原次序连接至 Mani-MoE。p.6 Fig.3 衡量重建 SSIM 与所保奇异值，所报的秩变化没有减少 LLM 的视觉槽数。p.6 §5.2.1 为 Qwen2.5-VL-7B 的持续预训练、LoRA rank 32 的 CoT cold start、RSV-GRPO；用作特征域低秩去噪边界。 [正式 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_GeoCoT_Towards_Reliable_Remote_Sensing_Reasoning_with_Manifold_Perspective_CVPR_2026_paper.pdf) |
| SpecEyes · arXiv:2603.23483v1，ECCV 2026 作者仓库注明录用 | v1 pp.4–6 Fig.2、§3.3 Eq.12 的 top-K 是每个生成答案 token 的词表 logit，门控决定整请求是否调用 agent 工具链。此 K 不计视觉槽。 [作者稿](https://arxiv.org/pdf/2603.23483v1#page=4) · [仓库](https://github.com/MAC-AutoML/SpecEyes) |
| Frame2Freq · Thinesh Ponbagavathi 等，CVPR 2026，arXiv:2602.18977 | 时间频率 adapter 把频域调制后的同形特征残差加回 ViT；adapter 通道瓶颈和时间频带处理服务帧级 CLS 的动作识别，所阅 §§3–4 为视频分类而非多模态 visual-to-LLM 槽压缩。 [作者稿 §3](https://arxiv.org/pdf/2602.18977#page=3) |
| FMVR · Qingtao Pan 等，CVPR 2026 Findings，arXiv:2603.11220 | 单列 Findings 邻界。空间 AvgPool/MaxPool 与与输入之差构造作者称高/低频的互补分量，以轻量学习门控加强 Matryoshka 表示。其压缩来自空间池化/Matryoshka 接口，频率解释为等效空间滤波而非显式变换基。 [CVF Findings](https://openaccess.thecvf.com/content/CVPR2026F/html/Pan_Frequency-Modulated_Visual_Restoration_for_Matryoshka_Large_Multimodal_Models_CVPRF_2026_paper.html) · [作者稿](https://arxiv.org/pdf/2603.11220) |
| QSVD · Yutong Wang 等，NeurIPS 2025 | 联合 SVD 的作用对象为权重 Q/K/V 投影，配比作用于权重分解秩并降低原缓存中间宽度，列权重量化/低秩边界。 [会议条目](https://proceedings.neurips.cc/paper_files/paper/2025/hash/028ef7e68a5ea25fc26cd6abf3a5c147-Abstract-Conference.html) |
| SlowFocus · NeurIPS 2024；VIST · NeurIPS 2025；DivPrune · CVPR 2025 | SlowFocus §§3.1–3.2 的 high/low frequency 是取帧采样率。VIST 的 frequency masking 为屏蔽高词频文本词元，服务文本 in-context learning。DivPrune Fig.3 的 normalized frequency 为直方图频数，方法按特征空间 max–min 距离。 [SlowFocus 正式 PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/94ef721705ea95d6981632be62bb66e2-Paper-Conference.pdf) · [VIST 正式 PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/2f8b56543953d60f262fb2c4b85c50b3-Paper-Conference.pdf) · [DivPrune 正式 PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Alvar_DivPrune_Diversity-based_Visual_Token_Pruning_for_Large_Multimodal_Models_CVPR_2025_paper.pdf) |

## 12 轴精拆

以下各项 C1–C12 顺次对应任务书 12 轴。严格近邻 10 条完成精拆（含以帧为单位的 WFS-SB），SWIFT 另 1 条仅浅录。12 轴另含 1 条缓存表示边界 AttentionPack、4 条严格近窗预警、1 条近窗高通边界和 1 条窗外竞争方法。算子参数为 0 的判断限固定、非可训练算子公式所示的新增参数，照片、任务、输入分辨率、生成长度按原表核。

### FlashCache · CVPR 2026 · KV 条目

| 轴 | 原文证据或边界 |
|---|---|
| 1 · 空间粒度 | 对完整 prefill 后的各层视觉 K/V 在**一维视觉 token 序列轴**做 DCT。保留宿主的展平顺序，无独立的 2D 分块离散化或动态分辨率接口。 |
| 2 · 通道 | K/V 两者各自沿序列维，按头/特征坐标并行，重建误差跨特征维汇总为逐槽分。 |
| 3 · 交叉 | DCT/低通重建差作 outlier 打分，另用高频总能量设层间缓存配额，再执行原 KV 保留。 |
| 4 · 预算 | 整体缓存留存比固定，按层能量动态分额；作者 v2 Fig.5 比较 0.8、0.6、0.4、0.2、0.1、0.05。该比值不能换算成相同 LLM 入口 K。 |
| 5 · 位置与训练 | full prefill 后、decode 开始使用压缩 KV。LLaVA-OneVision-1.5-8B Instruct 与 Qwen2.5-VL-7B/32B Instruct 均做免训缓存改动，无底座解冻，且无需每预算新权重。 |
| 6 · 成本与参数 | 免训，固定算子新增参数 0；各支路训练数据、epoch、GPU·h NA。推理单 H200 141GB，FlashAttention 与 CuPy DCT。 |
| 7 · 收益 | 原图 prefill 已完成。decode KV 较短；DCT+剪裁在 prefill 末端增加一次成本。v2 p.14 Table 11 是每层预处理量级 32/64K 对应 12.45/28.12 ms，Table 12 64K 总时 43.5→25.31 s、缓存 3.42→0.34 GB，实验细节另见 App. E；不把此值当成前置视觉槽减少。 |
| 8 · 复用 | 不直接由当前 query 排分；排分依赖已计算的具体前缀 KV，跨不同问句重用证据 NI。 |
| 9 · 输出及位置 | 仅传保留的原 KV。无粗网格、频率槽或 Basis PE。RoPE 位置如何在 cache eviction 中保持的 host 路径 NI。 |
| 10 · 选频规则 | 基于截止因子 γ 的低通近似，原位排序分数为 K 和 V 逐槽重建 MSE 之和，高频能量比另作预算信号；v2 pp.8/14 的 cut-off 消融口径须分别保留。 |
| 11 · 基与校准 | 归一的正交 DCT、原长度 iDCT 和 Parseval 能量。未发生小网格逆变换幅值调校。 |
| 12 · 底座模态 | LLaVA-OneVision-1.5-8B、Qwen2.5-VL-7B/32B。MileBench/MUIRBench/多图、MMMU、V*/HR-Bench、高要求视频 FAVOR。 |

与 V0 的谱内关系是原长低通重建误差和跨层高频能量分配。交叉机制是原始 K/V 共同打分与 post-prefill KV eviction。一手定位为作者 v2 pp.4–5 Fig.3、Eqs.6–12，pp.6–8 Tables 1–5，p.14 Tables 11–12。v2 p.6 Table 1 的 MileBench 20% 缓存中，Qwen2.5-VL-7B Needle 为 Full Cache 27.35、FlashCache 26.72；p.7 Table 4 的 FAVOR 全项 Full Cache 40.91、10% 留存 36.49。代码 `unchecked`。 [v2 机制](https://arxiv.org/pdf/2511.16786v2#page=4) · [v2 结果](https://arxiv.org/pdf/2511.16786v2#page=6)

### MuKV · CVPR 2026 · 多粒度历史 KV 条目

| 轴 | 原文证据或边界 |
|---|---|
| 1 · 空间粒度 | 在 patch/frame/segment 三粒度各自的 KV 序列形成 FFT 指标。主体为序列操作，形状处理基于分组配置。 |
| 2 · 通道 | 输入 K 的矩阵写作 P×D，谱幅跨 D 平均，V 不入谱打分。Eq.2 缺显式 FFT 轴且 prose “along each token dimension across a sequence” 有歧义；严格实现轴留 NI。 |
| 3 · 交叉 | K 的频率分和 last-layer attention 分 min–max 后融合，再按粒度 TopK。在线先并行检索，再由较粗粒度重排较细的 KV。 |
| 4 · 预算 | 三粒度各用 floor(ρ×长度)。Table 3 里的 DCP(67%) 为丢弃量。主表 #Mem.Tok 按 300 帧 / 10 分钟，#Inf.Tok 是在线用于回答的视觉 KV，分别计。 |
| 5 · 位置与训练 | 离线/在线分离。视觉输入离线 LLM prefill 后建稀疏历史 KV，推理查询时检索；LLaVA-OneVision 0.5B/7B 和补充 Qwen3-VL 接入均训练免除，权重无逐档训练，Qwen 缓存位置适配细节 NI。 |
| 6 · 成本与参数 | 免训，新增可训练参数 0，新增训练数据/epoch/GPU·h NA。部署量单位秒/问及 GB/小时，详正式 Table 4。 |
| 7 · 收益 | 以减少**离线缓存存储、在线检索与解码成本**为主。在线秒/问含检索及回答。纯 FFT/融合开销未从所查主表单拆。 |
| 8 · 复用 | 离线压缩对未来 query 独立，可跨问复用；按当前问题 online retrieval/reranking。 |
| 9 · 输出及位置 | 保留从已编码多粒度组产生的原 KV 条目，频率系数不作为缓存 payload。PE 的运行时重编号和 Qwen3 DeepStack cache 处理 NI。 |
| 10 · 选频 | 对 FFT 输出取幅再平均后与注意力融合，未给固定低通矩形或截断频带；代码核前不把频点索引直接等同原 token 对应关系。 |
| 11 · 基与校准 | FFT 实现 DFT；min–max 是得分融合前归一化，无 iFFT 产出需求。 |
| 12 · 底座模态 | LLaVA-OneVision 0.5B/7B，另评 Qwen3-VL；长流视频 RVSEgo、RVSMovie、StreamingBench。 |

相对 V0，谱内增量是用 K 谱幅度形成压缩排序信号。交叉增量是多粒度分账、与注意力融合、按问题半层级检索，目标是节约历史缓存且同时保留局部、帧级及跨帧线索。正式稿 §§3.2–3.3、Eqs.2–5、Tables 1/3/4。Table 3 同 8.3K 在线 / 59K 离线条件下，attention-only 55.9/45.1，freq-only 56.6/45.3，融合 57.3/45.6（Ego/Movie）。Table 1 的 7B MuKV 59.5/48.5/64.4（Ego/Movie/StreamingBench），ReKV 56.2/48.2/62.3；同时 counting 由 ReKV 46.3 降至 MuKV 39.4。代码 `docs-browsed`。 [正式 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Xiao_MuKV_Multi-Grained_KV_Cache_Compression_for_Long_Streaming_Video_Question-Answering_CVPR_2026_paper.pdf) · [官方仓库](https://github.com/IMBALDY/MuKV)

### AgilePruner · ICLR 2026 · 实际谱阈值

| 轴 | 原文证据或边界 |
|---|---|
| 1 · 空间粒度 | 全图 N×D token embedding 以奇异谱测复杂度，无二维格变换。NeXT 动态/切片路径 NI。 |
| 2 · 通道 | 全通道联合构成 token 轴 Gram，取特征值平方根，等价奇异值。 |
| 3 · 交叉 | 先按视觉注意力顺序贪心选，再以与保留项的特征距离/相似阈值排除冗余；erank 用于逐图改变阈值之严格程度。§4.3 另用相同复杂度原则测试静态/动态显著槽分配。 |
| 4 · 预算 | LLaVA-1.5-7B 576→128/64/32 固定 K，动态的是相似门槛；App. B 的替代为用 attention entropy 引导。 |
| 5 · 位置与训练 | LLaVA-1.5-7B pre-LLM；固定权重，无需逐预算权重，需要从 LLaVA 训练集取得平均 erank 的校准统计。另在 LLaVA-1.5-13B、NeXT-7B 及 Qwen2.5-VL-7B 验证免训剪枝，详见附录 Tables 14–16。 |
| 6 · 成本与参数 | 新增可训练参数 0，无优化步骤。应记录 erank_avg 来源（LLaVA 训练集合）和数据规模 NR，训练 epoch/GPU·h NA。 |
| 7 · 收益 | 较短 LLM prefill，并减少下游视觉 KV。App. A Table 9 是 RTX4090 TextVQA、64 槽的效率对照；Table 10 batch 1 的 erank 3.65 ms，正文另约 3.4 ms/image，与该批量表口径分开。 |
| 8 · 复用 | 给定视觉 embedding/encoder attention 的谱规则为图像条件，未专测跨问；若改用 text-vision attention 熵演示需按信号来源另记。 |
| 9 · 输出及位置 | 选出的原 embedding；无谱系数位或粗网格。原宿主 position id 具体实现 NI。 |
| 10 · 选频 | 用**全体**奇异值的归一分布熵形成有效秩，Eq.6 依 erank_input/erank_avg 标定每个排序位置的阈值，上限再截断。 |
| 11 · 基与校准 | Gram 谱对应 SVD，奇异值按总和归一（不等同平方能量归一），exp(熵)。无逆变换。 |
| 12 · 底座模态 | LLaVA-1.5-7B/13B、NeXT-7B 和 Qwen2.5-VL-7B 单图。会议版附录 pp.16、19–20 Tables 14–16；Qwen 的 1225→512/256 两档相对均值 96.9%/92.1%。 |

相对 V0，谱内部变化是输入相关有效秩成为复杂度代理。跨范式变化是它联动注意力选点的 NMS 式多样性阈值，作者动机是简单图保细节、复杂图保覆盖，且保持同样总 K。会议版 §§3,4.3 Eq.6、§5 Table 7（印 pp.6–8），App. A Tables 9–10（印 p.15）。Table 7 的 32 槽平均 94.02%；TextVQA 54.5 vs dense 58.2，POPE 80.1 vs DivPrune 81.5。代码只阅读项目介绍 `docs-browsed`。 [会议 PDF](https://openreview.net/pdf?id=2NLkhPex1M) · [作者项目](https://cvsp-lab.github.io/AgilePruner/)

### PruneSID · ICLR 2026

| C1–C6 | 原文证据或边界 |
|---|---|
| 1 | 以 pre-LLM token 矩阵构建全图/对应视觉单元的 token 谱，非 2D 空间网格；NeXT 主表最多五个 576-token 视图，Qwen 接法见 App. A.2。 |
| 2 | 中心化的通道×token 特征联合分解，右奇异向量定义 token 轴 principal semantic components（PSCA）。 |
| 3 | 原 token 按主成分分组，按贡献分排序，组内贪心 cosine NMS，再按组大小分配预算。可选动态总预算利用平均 pairwise similarity。 |
| 4 | LLaVA-1.5 为 192/128/64；NeXT 为 22.2/11.1/5.6%（最多 640/320/160）；Qwen 为 33.3/22.2/11.1%。固定预算版与 PruneSID-Dyn 的平均预算条件分列。 |
| 5 | LLaVA 及 Qwen 系列各实行 pre-LLM 免训，Qwen 视觉塔末尾原有 2×2 merge 独立记账；无 LoRA、ViT 解冻或逐 K 权重。Qwen 视觉选择与 Merger 的确切调用次序 NI。 |
| 6 | 不新增可训练参数，训练数据、epoch、GPU·h NA。预分组 principal components 与 NMS 阈值是超参数。 |
| C7–C12 | 原文证据或边界 |
| 7 | 减少从第一个 LLM 层开始的 prefill 计算。App. A Table 8 为 LLaVA-NeXT/POPE 平均每样本推理及 prefill。PSCA/NMS 各自实测耗时 NI。 |
| 8 | 按视觉矩阵的主成分和相似性选择，图像条件，独立跨问实验 NR。 |
| 9 | 直接保留原 token 组内代表；Eq.6 按组拼接，源序和最终 position IDs 的实际重排 NI。 |
| 10 | 按 top principal modes 贡献而非空间低通，分组归属为绝对载荷最大者。 |
| 11 | SVD / token 侧正交奇异向量；无 iDCT 幅值项。 |
| 12 | LLaVA-1.5、LLaVA-NeXT、Qwen2-VL-7B、Qwen2.5-VL-7B 的图像/高分辨率，另有 Mini-Gemini 图像及 Video-LLaVA 视频，v2 p.8 Tables 3–4，Qwen 各版本见 Tables 11–12。 |

相对 V0，谱内增量是数据相关正交成分按绝对载荷分组，支持“重要性在不同语义方向内具有不同含义”。跨范式增量是 NMS 抑制组内冗余、组额按规模分及可选图像信息预算。v2 pp.4–5 §§3.2–3.4 / Eqs.1–7，pp.7–8 Tables 1–2，p.19 Tables 11–12。Qwen2.5-VL-7B 在 11.1% 的总体保留率 91.4% vs VisionZip 89.6%，同时 MMB 73.9 vs 75.8，HRBench-8k 58.9 vs 58.6 vs dense 68.1。阈值 Eq.4–6 写 τ 随全局相似度上升，逐候选的接受条件同时写 max-sim < τ；正文“更强去冗余”说法应由固定实现复核。代码 `unchecked`。 [会议标头作者 v2](https://arxiv.org/pdf/2603.09480v2#page=4)

### SpecFlow · ICML 2026

| C1–C6 | 原文证据或边界 |
|---|---|
| 1 | 先建全体视觉槽的特征 kNN 图，再将标量能量还原 H×W 图作四叉树。矩形 H×W 写入算法，切片/动态宿主代码 NI。 |
| 2 | 特征联合建图，扩散作用于逐节点标量能量（CLS attention 或宿主可用替代）。 |
| 3 | KNN 图热扩散 + 四叉树 + 区域 top-K，可追加低分集合均值与离均值最远的原槽。 |
| 4 | 总量 K 固定，图像改变区间分额，LLaVA-1.5 K=192/128/64；含 sinks 时为 K+2。LLaVA-NeXT 320、Video-LLaVA 455 名义槽。 |
| 5 | LLaVA pre-projector，Qwen2.5-VL-7B 的视觉/grid 接入待源码定位，文中该路线仍免训。各宿主无新增权重、冻结，K 为推理参数。 |
| 6 | 固定图与池化硬规则，新增可训练参数 0，数据/epoch/GPU·h NA。 |
| C7–C12 | 原文证据或边界 |
| 7 | prefill/E2E、GPU 峰值、压缩器耗时均实测。p.17 Table 6，RTX A6000、K64，图 1.1 ms、扩散 0.6 ms、四叉树等 1.2 ms，总开销 2.9 ms。E2E 0.397→0.229 s。生成长度 NI。 |
| 8 | Query-independent 入口谱与空间选择，理论可跨问题复用；原文未给独立跨问延迟验证。 |
| 9 | 原位选中槽按原序，另带可选均值槽与最远原槽。Eqs.15–16 的 residual sink 是特征代表点。两附加位置及 M-RoPE 处理 NI。 |
| 10 | 扩散产生软谱滤波，得分图四叉树按方差细分，叶子按能量配额。 |
| 11 | 图谱热核/稀疏迭代，行随机图及 ℓ1 归一。无小网格幅值修正。 |
| 12 | LLaVA-1.5-7B、LLaVA-NeXT、Video-LLaVA-7B、Qwen2.5-VL-7B。单图通用与 TextVQA，视频 MSVD/MSRVTT。 |

相对 V0，谱内是基于特征 kNN 图低通平滑重要性场，保语义相近区域一致性。跨范式是显著区域细分的可变空间分额与统计/残余双 sink。v2 pp.3–5 §§4.1–4.3 / Eqs.2,15–16，pp.6–8 Tables 1–4，pp.16–18 Tables 5–7。LLaVA-1.5 K64 的平均 95.6%；Qwen2.5-VL-7B K64 的 89.4% 与 TextVQA 69.4（dense 84.8）。预算名义 K 与真正送入 K+2 的对应需要按各臂开关核。公开仓库已补见 `docs-browsed`，旧专题尚未找到公开仓库的状态已更新。 [PMLR](https://proceedings.mlr.press/v306/li26ce.html) · [v2](https://arxiv.org/pdf/2607.10640v2#page=4) · [作者仓库](https://github.com/Lzy-dot/SpecFlow)

### CLSE · ECCV 2026

| C1–C6 | 原文证据或边界 |
|---|---|
| 1 | 单图 2D-FFT；视频默认逐帧 2D，3D 是劣于 2D 的消融。InternVL-2.5-8B 实测 16×16 tile 内或复原全图再 FFT，thumbnail 独立计。 |
| 2 | 全特征通道分开 FFT，再跨通道汇总相邻层归一变化。 |
| 3 | 用高通结果的相邻层变化给原位置打分；另有可选以文本注意力相乘与 DPC merge discarded slots。 |
| 4 | 主要固定 top-K，LLaVA-1.5 192/128/64，Video-LLaVA 194/2048；附录可按 text→vision attention 数值秩决定 r，再按联合分 top-r。 |
| 5 | LLM 层内，默认对比 embedding→第一个 decoder 输出，剪枝发生在后续层。LLaVA/Video-LLaVA 与 Qwen2-VL-7B/72B 均免训（72B 底座 4-bit 权重）；无专档训练。 |
| 6 | 免训、无新增可学习参数；训练数据、epoch、GPU·h NA。推理测试 RTX PRO 6000。 |
| C7–C12 | 原文证据或边界 |
| 7 | Table 5 LLaVA-1.5-7B 192 档 41.9→27.8 ms；口径视觉编码/投影加预计算视觉 embedding 下的首 token、max_new_tokens=1、batch=1、10 warmups/100 次。没测完整多 token E2E，App. B 理论和扫描另外报谱开销。 |
| 8 | 基础 FFT 无显式问句分，LLM 层内 hidden state 依上下文，因此跨问复用 NI。启用文本注意力可选支路则显式 query-conditioned。 |
| 9 | Eq.13 输出原 LLM hidden tokens；可选 DPC 输出空间特征均值代表槽。Qwen2-VL 原有 M-RoPE/缓存 IDs 的兼容实现 NI。 |
| 10 | 频域滤波保高通变化并经原长 iFFT；原位的变化能量/局部归一为排序信号，非小图 DCT 截断。 |
| 11 | FFT/DFT、iFFT、带限空间重构后范数校准/阈值稳定；不涉及小格幅值缩放。 |
| 12 | LLaVA-1.5-7B/13B、LLaVA-NeXT-7B、Qwen2-VL-7B/72B、Video-LLaVA-7B、InternVL-2.5-8B（主表与附录）。图像通用与 OCR、视频 QA。 |

相对 V0，谱内差分为高通、原长 iFFT、两层强度变化和空间校准。交叉是 LLM 早层 top-K、可选问条件和 DPC 失槽回收。v1 pp.4–5 §§3.1–3.2 Eqs.7–13，pp.6–9 Tables 1–5，pp.18–19 App. A.4、B.2 和 Table 6，pp.21–22 Apps.C.3/C.4 Tables 10–11。Table 5 192 档平均保留 99.4%，正文叙述 99.6%，保留差异台账。正式出版身份由 Springer 核，本文数据引作者稿。作者仓库 `docs-browsed`。 [作者稿](https://arxiv.org/pdf/2606.24165v1#page=4) · [仓库](https://github.com/zjubinchen/CLSE)

### QViD · NeurIPS 2026

| C1–C6 | 原文证据或边界 |
|---|---|
| 1 | 对各 attention head 的问句 token × 视觉 token 矩阵做 SVD；轴是两个离散 token 组，不需要 H×W 规则网格。 |
| 2 | 每 attention head 内联合 D_head 次元形成 QK 点积，独立 SVD 后再聚合头。 |
| 3 | 已有投影的 pre-RoPE、pre-softmax 相互作用矩阵 + top-r 右奇异向量 participation + top-K 原 token。App. E 将 QR 降维用于精确/等价求分。 |
| 4 | LLaVA-1.5 576→192/128/64，Qwen2-VL 33.3/22.2/11.1%，LLaVA-OV 视频的 10–30% 按表实列。真实节省是早层见全图、后置 K。 |
| 5 | LLaVA-1.5-7B、LLaVA-OV-7B、Video-LLaVA-7B、Qwen2-VL-7B 各冻结，无适配或逐档权重。常用 LLM 层 3 单次剪枝。 |
| 6 | 冻结投影、固定谱算子，0 可学参数，训练数据/epoch/GPU·h NA。推理单 A100-80GB。 |
| C7–C12 | 原文证据或边界 |
| 7 | p.8 Table 3(b) 与 App. F 的 prefill FLOPs 含 QR-SVD；64 档 LLaVA-1.5 8.86→2.53 TFLOPs。App. F throughput 8.60→10.40 images/s，慢于同槽的 V²Drop。 |
| 8 | 显式 query-conditioned，跨问复用最终 choice 不成立；共享视觉 encoder 结果的独立实验 NR。 |
| 9 | 送下游的是原视觉 hidden token 子集。pre-RoPE 是用于构造分数的特征，压缩后宿主注意力并未删其原有 positional embedding。重排位置及前层 KV 的实现 NI。 |
| 10 | 通常取 16 个 dominant singular vectors，逐 token 累积平方载荷再聚合各头。全谱 σ² 加权排序与原矩阵列范数平方等价，单列消融。 |
| 11 | SVD / QR-SVD，无 IDCT，也无粗网格幅度修正。 |
| 12 | LLaVA-1.5 单图、Qwen2-VL 单图、LLaVA-OV/Video-LLaVA 视频，App. G 另含 ChartQA/OCRBench/AI2D/MMMU/SEED。 |

相对 V0 的谱内是**问题×视觉交互**上的样本依赖 SVD 及排除余模态，跨范式是把低秩分数接入 LLM 内 attention-position-aware 原槽剪枝。v1 pp.3–6 §§3.2–3.4、pp.7–9 Tables 1–4、pp.14–18 Apps. D–G。LLaVA-1.5 64 档 Table 1 平均 90.4%、V²Drop 86.9%，TextVQA dense 58.2、QViD 55.5、V²Drop 51.8；Table 4(a) 的 91.1% 只平均五项，分母不同。Qwen2-VL 11.1% Table 2 平均 81.7%。代码未找到一手正式发布，`unchecked`。 [作者稿](https://arxiv.org/pdf/2610.33215v1#page=3)

### WFS-SB · CVPR 2026 · 输入取得与帧预算

| C1–C6 | 原文证据或边界 |
|---|---|
| 1 | 1D 沿时间处理 BLIP-2 ITM 的 question×frame 标量相关序列，在帧层操作，与图像方形化无直接依赖。 |
| 2 | 变换作用于单标量流，未分解 ViT 通道。 |
| 3 | 小波找语义边界 + 片段重要性过滤 + softmax 分额 + MMR 选相关性/多样兼顾的原始帧。 |
| 4 | 总 K 为整帧数，K=8/16/32/64，片段份额随问句变化，不能填入视觉槽数列。 |
| 5 | 选帧在宿主 ViT 前；LLaVA-OneVision/Video、Qwen2.5-VL 及 InternVL3 不微调。评分用先验冻结的 BLIP-2-ITM-ViT-g，逐 K 权重无需训练。 |
| 6 | 固定规则的可学参数 0，BLIP-2 评分器为附带推理组件，新增训练 NA。实验 NVIDIA A800 80GB。 |
| C7–C12 | 原文证据或边界 |
| 7 | 较少输入帧供下游消费，但同帧 K 的质量比较不证明相对均匀采样提速。正式 pp.8（印 24059）§4.4 Table 7 为 Qwen2.5-VL-7B/VideoMME，900 视频平均，N≈1040、K32、A800 + Xeon。ITM 打分 19.4 s，DWT/分界约 0 s，分段后续处理总约 0.7 s。 |
| 8 | 显式 query-conditioned 的相关序列；独立问题须重新算分和重选帧。 |
| 9 | 输出原始整帧，宿主仍按常规接口编码，时序位置处理未自定义核。 |
| 10 | 仅保最粗尺度的**细节**系数 d_J 后逆变换作为变化信号，按极值定边界；保留帧不以低通重建替代。 |
| 11 | db4 小波，默认层数的漂移因子 l=3，Table 5 对 Haar、db8、Sym4、Bior3.3 等变体。 |
| 12 | LLaVA-OneVision-7B、LLaVA-Video-7B，Qwen2.5-VL-3/7/32/72B，InternVL3-8B。VideoMME/MLVU/LongVideoBench，不用字幕。 |

相对 V0 的谱内增量是一维相关性多尺度变化、保最粗 detail 带作分段，不是视觉特征低通表征。交叉增量是 BLIP 评分、按段配额及 MMR 组内选择。会议版 pp.3–5 §§3.1–3.3/Fig.2/Eqs.1–7，pp.6–8（印 24057–24059）Tables 1–7。Table 1 LLaVA-Video-7B 8 帧 VideoMME/MLVU/LVB 为 61.7/66.9/61.1 对同预算 uniform 56.2/57.4/54.9。Qwen2.5-VL-7B 32 帧为 64.4/70.4/64.4 对 61.2/59.7/58.9。代码入口开发者仓库已见，`docs-browsed`。 [会议 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Wavelet-based_Frame_Selection_by_Detecting_Semantic_Boundary_for_Long_Video_CVPR_2026_paper.pdf#page=4) · [仓库](https://github.com/MAC-AutoML/WFS-SB)

### AttentionPack · CVPR 2026 · 单列缓存表示边界

1. **粒度**　不是 2D patch 网格。每层以 T 视觉 token × (H×D) 的矩阵处理视觉 K 或 V。
2. **通道**　合并 heads 和 head channels，K 与 V 分解与存储分开，视觉与文本按 token 类型分开。
3. **交叉**　存截断低秩因子，解码时用跨步累计 attention 给各 token 分解压秩，可另开 H2O/quantization/融合 kernel。
4. **预算**　压缩秩和解压秩为不同单位，主图像压缩 rank 32/64，视频 64/128。基础路径保留逻辑 cache 位置，内存公式为 T×R + R×HD。可选 eviction 的位置数量单独记。
5. **位置与训练**　full prefill 后与 decode 的周期压缩，解码每步重构。LLaVA-1.5 7B/13B、VideoLLaVA-7B、**原代 QwenVL-Chat-7B** 和 **Qwen3VL-8B-Instruct** GQA 接入分别记录，使用原来权重，不需要逐秩训练。
6. **训练成本**　自适应因子由当前 KV 的 rSVD 求得，学习参数 0，新增训练数据、epoch、GPU·h NA。
7. **收益阶段**　缓存较小带来 batched decode throughput 增益；§3.2 明报单样本 decode 可能慢最多 30%，融合 kernel 降重构带宽开销。Table 2 的 VideoLLaVA 128-rank 缓存 1114.6→137.5 MB，吞吐 +60%，其两个准确率项 69.33→69.21、55.60→55.47。
8. **复用**　§4.2 对同图/视频多问在一起跑且不中断缓存；随解码注意力改变每步解压秩。
9. **输出与 PE**　cache 中是 SVD 因子，注意力计算前近似重建对应原位置 KV；正文基础 arm 无 token eviction，也无新位置或频率槽。
10. **选频**　选择最大奇异值方向用于编码；query 侧注意力追踪控制不同组的重构秩。
11. **基与校准**　随机 SVD 的数据相关正交子空间，重构矩阵乘法，对各位置使用可变截断秩；无空间格 iDCT。
12. **模态底座**　LLaVA-1.5 7B/13B、初代 QwenVL-Chat-7B 的 A-OKVQA/OCR-VQA/MMMU，VideoLLaVA-7B 的 MSVD-QA/MSRVTT-QA；Qwen3VL-8B-Instruct Table 5 的 MMMU GQA 验证。

相对 V0，谱内部分是视觉 KV 的 token×(head-channel) 矩阵低秩编码，以截断秩取代低通粗网格的长度约束；跨范式是 attention-aware 分组解压、融合 kernel、可选 eviction 和量化。会议版 pp.2–4（印 10483–10485）§§3.1–3.3 Figs.1–3，pp.5–8（印 10486–10489）Tables 1–3、5, Fig.6；会议补充 PDF §7.1.1 支持各底座设置。CVPR 正式同身份 arXiv:2603.23914（v1 03-25），Literature `partial`，代码链接见附录，`docs-browsed` 限入口。本地正式 PDF 复核印页，Qwen3VL-8B-Instruct p.7（印 10488）Table 5：rank64，3.17× cache reduction，MMMU 67.9%。 [正式稿](https://openaccess.thecvf.com/content/CVPR2026/papers/Ilhan_Attention-aware_Inference_Optimizations_for_Large_Vision-Language_Models_with_Memory-efficient_Decoding_CVPR_2026_paper.pdf) · [会议附录](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Ilhan_Attention-aware_Inference_Optimizations_CVPR_2026_supplemental.pdf) · [仓库](https://github.com/git-disl/AttentionPack)

### 近窗与窗外对照方法的 12 轴

| 方法 | 1 粒度／2 通道 | 3 交叉／4 预算 | 5 位置／6 训练 |
|---|---|---|---|
| ST-Pruner | 图像为全图或单 view，LLaVA-NeXT 逐 view、Video-LLaVA 逐帧；全通道特征联合为 N×D SVD。 | 归一化谱显著性 × 反向 CLIP 问句相似度；LLaVA-1.5 192/128/64，NeXT 每 view 128/64/32、最多 640/320/160，Video-LLaVA 17×8=136，Qwen 512/256/128。K 固定，秩与 K 解耦。 | LLaVA 三条路默认 pre-projector、Qwen2.5-VL 7B 是固定 1008²/1296 输出的谱单支、不开放语义臂；各自冻结、0 可学参数、无逐 K 训练、数据/epoch/GPU·h NA。 |
| SVD-Prune | 逐视觉 token×特征矩阵全局 SVD，无图像频率网格，通道联合。扩展稿的 encoder/decoder 层矩阵不同，需要分口径重算谱。 | 累积谱能量阈值选秩 m，归一 leverage 取固定 K 的原 token；K 与 m 分开。早稿 LLaVA 192→16 的档位，扩展稿有 encoder、decoder、hybrid 分阶段；QwenVL 从 1024→900/784/484/256。 | 早稿 LLaVA-1.5 7B pre-projector；扩展稿 LLaVA-1.5 7B/13B 与 QwenVL（原代）各自免训，encoder/decoder/hybrid 插点分开，OpenVLA 另测。无逐 K 权重，训练成本 NA、参数 0。 |
| MedSTP | 对视觉矩阵做 token-side PCA，辅两维网格 Sobel；联合特征谱，全通道独立 Sobel 后范数汇总。 | 提取主子空间，组内以对已选子空间的互补贡献选原 token，乘 1+βE 的有界过渡；固定总 budget/keep ratio（主表 10%）。 | 两底座均在 vision-language merger 后、进入 language model 前。Lingshu-7B 与 Qwen3-VL-8B 各免训，无 LoRA 或逐配额权重，新增参数 0、数据/epoch/GPU·h NA。 |
| S²Prune | 对像素灰度全图求离散四邻 Laplacian，再按空间单元求响应方差；ERC 读取所有维度的 LLM 早层 states。 | 像素域高通方差分配固定 B，格内划子单元后 ERC 局部 top1；Qwen 128/64/32，LLaVA-OV 160/80/40。FFT 和 erank 仅为 quota 消融替换。 | Qwen2.5-VL-7B 还原 merger 后 24×24，完整 decoder Layer 0、Layer 1 前裁；LLaVA-OneVision-7B 亦为免训迁移；新增可训练参数 0，训练成本 NA。 |
| PromPrune | 按整图视觉特征矩阵谱熵（NeXT 的 1+4 视图另有处理讨论），联合 embedding 通道。 | 固定 K 内不同比例显著优先与 coverage 选择，LLaVA 128/64/32、NeXT 640/320/160、Qwen 512/256/128。 | LLaVA-1.5/NeXT 走投影后 pre-LLM Qwen2.5-VL-7B 固定 1296 槽桥接；底座各免训，无逐 K 学权重。新增参数 0、训练数据/epoch/GPU·h NA。 |
| E-AdaPrune | 整视觉表示矩阵的奇异值能量，非图像二维 FFT；联合通道。 | 最小累积能量达阈值的秩提供逐图总 K，接多种既有 Pruning 算法；各数据集对齐平均 K。 | 注入 FastV/PDrop/VisPruner/VisionZip 的位置不同，预算规则不规定剪枝点。LLaVA-1.5-7B/13B 与 LLaVA-NeXT-8B，v1 的测试范围至此。v2 新增 Qwen2.5-VL-3B、匹配 FastV 第 2 层剪枝、τ=95%，p.5 Fig.5(a) 的 SQA hard 82.0→83.6。无新增训练、无可学习参数。 |

| 方法 | 7 效益／8 复用 | 9 输出与 PE／10 选频 | 11 基与校准／12 模态底座 |
|---|---|---|---|
| ST-Pruner | LLaVA-NeXT/POPE 单 V100 FP16，2880→320 含 rSVD、CLIP、选槽的 timed generate 727.9→224.0ms；max 16 新 token；prefill 679.2→188.0，decode 48.8→36.0；谱单支可独立于问题缓存，融合后随问题。 | 原位置排序的原槽，无频率 latent；Qwen host 的 M-RoPE/merge 处理详 §6，动态输入验证 NR。R=N/8，按 sqrt(σ) 加权左奇异分量平方。 | rSVD，min–max；LLaVA-1.5/NeXT、Video-LLaVA 与 Qwen2.5-VL 7B，图像含 TextVQA、视频 8 帧 QA。  |
| SVD-Prune | 早稿 pp.4–5 Tables 3–4，LLaVA-1.5-7B/GQA RTX3080 16GB 576→16，930→222.56ms（24.73ms prune）；扩展稿 §§4.2.2/Tables 2–3 同样有 222.56ms encoder arm，并另外比较晚插点与 hybrid。图像 encoder 路按图，decoder 路受该层状态上下文影响，跨问未测。 | 按原序的原槽；M-RoPE 迁移 NR。按阈值取最小累计谱能量所需 m，再以左奇异向量行范数平方排名。 | SVD、按 m 归一 leverage（等排序），不重建粗格；早稿 LLaVA-1.5-7B 图像，扩展含同族 13B、QwenVL 和 OpenVLA/LIBERO。 |
| MedSTP | Lingshu-7B/SLAKE 单 A100、10% 视觉保留 34.58→21.43 ms LLM-prefill，E2E 80.09→74.70 ms。压缩器耗时据现有段落未拆。输入为视觉 embedding，跨问缓存未单测。 | 保留原视觉位置的 token；Qwen3-VL DeepStack 额外注入与 M-RoPE 张量实际核验 NI；频谱分按主成分和未表示方向，局部 Sobel 是有界乘子。 | PCA 主方向、子空间更新与归一化过渡；Lingshu-7B/Qwen3-VL-8B，2D 医学影像 SLAKE/OmniMedVQA/RadImageNet-VQA；不推广至体影像。 |
| S²Prune | Qwen2.5-VL 7B/POPE、RTX 5090、64 槽，prefill 56.97→28.66 ms，KV 31.50→4.50 MB；比 GPrune/VisPruner 的 prefill 慢。原图分额可复用，ERC 来自 LLM 情境，最终 K 选择复用 NR。 | 吐原 hidden patch；早层见全图。像素 Laplacian 高通方差是**调额先验**，ERC 才在本局部格内排名。 | 空间四邻 Laplacian，map variance min–max/最大余数法，不做主路 FFT/逆变换。Qwen2.5-VL 7B/LLaVA-OV 7B，图像。 |
| PromPrune | LLaVA-NeXT 320 POPE，Table 6 的 prefill 高于两名比较者但 F1 更高。独立路由耗时 NR。按图对不同 query 可计算同一分额，验证 NR。 | 原 token 子集；没有频域 payload。投影特征奇异谱熵用来设比例，显著和全局 coverage 是两支选择。 | 谱熵/Gram 特征值，非空间低通；LLaVA-1.5/NeXT、Qwen2.5-VL-7B 图像。代码固定实现见下。 |
| E-AdaPrune | rSVD 档 t=300/q=2 在 LLaVA-1.5/VisionZip MMB 加 8 ms/image，Table 4 的整套 MMB 用时 static 628 s、adaptive 660 s。预算模块依视觉输入，最终复用看底层选点算子。 | 仍输出具体底层剪枝或合并规则的空间 token，位置与 query 条件继承各 arm；累计奇异值平方达到阈值的秩设 K。 | SVD/rSVD，能量分数归一；LLaVA-1.5 7B/13B、LLaVA-NeXT 8B，图像通用与 TextVQA/MMVet。 |

原文段落与相对 V0 的差分

- **ST-Pruner**。v1 pp.4–5 §§3.2–3.4 Eqs.4–10，pp.5–8 Tables 1–7，pp.12–13 §6，p.19 Table S5。谱内是按样本的 rSVD、sqrt(σ) 加权 token participation 而非 DCT 低频。跨范式是冻结 CLIP 文本塔反向相似度 × 谱分，以及 window/frame group 原位选择。Qwen 截止 1008²，只有谱分。LLaVA-1.5 64 的 Table 1 96.3%，Qwen 128/1296 三项平均 95.4%；两表的评测任务不同。代码 `docs-browsed`。[v1](https://arxiv.org/pdf/2610.38303v1#page=4) · [仓库](https://github.com/sejong-rcv/ST-Pruner)
- **SVD-Prune**。早稿 v3 pp.3–5 §§3–4 Tables 1–4，扩展稿作者 v1 PDF 已回读分页文本，pp.2–3 §§3.2–3.4，pp.4–8 §§4.2–4.3，主 Tables 1–5 分列于 pp.5/6/6/7/8，补充 pp.11–14 另有独立表号。同一作者组、方法名和仓库，实质增加插点、QwenVL、VLA；两版本 FLOPs 和运行拆分各引各稿。谱内是累计能量定义子空间及左奇异向量统计 leverage，跨范式是原槽 TopK 与前后插点联合。扩展稿 QwenVL 256/1024 时 TextVQA 37.88（dense 63.44），SQA 57.14（dense 58.37）。代码 `docs-browsed`。 [早稿 v3](https://arxiv.org/pdf/2604.11530v3#page=3) · [扩展 v1](https://arxiv.org/html/2611.02284v1#S4) · [仓库](https://github.com/anoncvlab/svdPrune)
- **MedSTP**。arXiv v1 pp.3–5 §§3.1–3.4 Eqs.5–15，pp.6–7 Tables 1–3，pp.8–9 §5.4、Table 4。谱内是主成分谱支持与逐步增加未覆盖子空间，跨范式是有界 Sobel 网格边界/纹理提示。SLAKE 10% Lingshu w/o transition 75.36 与 full method 76.78，PO 子项 94.81→93.51；Qwen3-VL-8B 同文 SLAKE 78.45。代码 `unchecked`。 [v1](https://arxiv.org/pdf/2610.22751#page=5)
- **S²Prune**。v1 pp.4–6 §4，pp.7–8 Tables 1–3 / Fig.7。等效谱内是空间高通先验，跨范式是区域份额和 ERC 选点；FFT/erank 消融对研究配额有直接参照价值。代码仓库见作者，`docs-browsed`。 [v1](https://arxiv.org/pdf/2609.01224v1#page=4) · [仓库](https://github.com/yuanyuanjia71-spec/S2Prune)
- **PromPrune**。v1 pp.7–8 Fig.3、Eqs.4–6、pp.10–12 Tables 1–4、p.14 Table 6。谱内是逐图熵而非频带，跨范式是显著/覆盖的固定总量分路。动态 vs 静态分额 Table 4 平均 96.1% vs 93.6%，TextVQA 与 SQA 单项略降。Qwen2.5-VL-7B 128 槽 Table 3 87.9%，未报告 TextVQA。既有固定代码 `core-path-verified` 仅公开 LLaVA 入口 `encode_images_promprune`，保留 Eq.4–6 与实现 sigmoid/round 的区别及未核 Qwen 分支。 [v1](https://arxiv.org/pdf/2603.14892v1#page=12) · [固定源码](https://github.com/jayaylee/PromPrune/blob/289ad46b47839bbb2015df723fbff755151e542e/llava/model/llava_arch.py#L152-L275)
- **E-AdaPrune**。v1 §§3–4、pp.11–14 Tables 1–4。谱内是 rSVD 累积能量决定逐图总 K，跨范式是外接不同剪枝策略。Table 4 的 8 ms 是比 VisionZip 静态臂多的逐图开销。文献 `partial`，代码 `unchecked`。 [v1](https://arxiv.org/pdf/2603.05950v1#page=14)

### SparseVLM · ICML 2025 · 谱秩控制删槽量

| C1–C6 | 原文证据或边界 |
|---|---|
| 1 | LLM 后于早层逐层处理二维 **text × vision attention** 子矩阵 P；二维指矩阵轴，非图像 2D 网格。 |
| 2 | attention head 汇总后数值秩，谱通过跨原始 embedding 通道的注意力投影间接产生。 |
| 3 | 先选择视觉相关文本 token 作 raters，以它们给的注意力为 A 值排序，P 的秩确定删多少，低分 token 可经 density peak clustering / 聚合为少量 slots 回填。 |
| 4 | Eq.7 N_prune=λ(L_v−rank(P))，按样本/层更新长度，可跳过 N=0 层。LLaVA-1.5 表示 192/128/64 比较档；真实层轨迹需另记，不能匹配 pre-projector 的相同 K。 |
| 5 | LLM decoder 层内、免训；LLaVA-1.5-7B/Video-LLaVA，Qwen2-VL 动态分辨率等移植均不重训，视觉塔原样，逐预算无 checkpoint。 |
| 6 | 额外可训练参数 0，训练数据、epoch、GPU·h NA。 |
| C7–C12 | 原文证据或边界 |
| 7 | Table 1 的 192 档 LLaVA-7B 57.82→36.50 ms CUDA 时间、4.62→2.14 TFLOPs；§5.3/App.F 解读计时边界。秩与 DPC 各自实测 ms NR。 |
| 8 | 文本相关 raters 和实际 attention 显式绑定问句；不同问题的最终保留集合/回收内容无需假定可复用。 |
| 9 | 原 token 子集加聚合回收 slots，频谱只给配额。新回收槽的 position 保留与 Qwen2-VL M-RoPE 细节 NI。 |
| 10 | 对 P 的奇异值做数值阈值判秩，rank 指标给 N_prune；槽的名次由 attention 评定。 |
| 11 | v4 App.D “Sparsification Level Adaptation” 解释 SVD 计秩，采用阈上奇异值数量；无 DCT/FFT 或逆变换。 |
| 12 | LLaVA-1.5-7B、Mini-Gemini、Qwen2-VL、Video-LLaVA。单图 OCR/通用和视频 QA。 |

SparseVLM: Visual Token Sparsification for Efficient Vision-Language Model Inference，Yuan Zhang 等，ICML 2025 PMLR 267:74840–74857；arXiv:2410.04417v1 首发 2024-10-06，实读 v4 2025-06-03 同工作族。相对 V0 的谱内变化是把 SVD 数值秩当裁减量路由，跨范式变化是问句 rater 打分和跨层原槽剪枝及可选 DPC recycling。v4 pp.3–5 §§3.2–3.3 / Eq.7，p.6 Tables 1–2，p.14 附录近似 FLOPs 的秩计算。Table 1 192 档保留率 99.1%，64 档 89.3%（TextVQA 53.4 vs dense 58.3）；Qwen2-VL 的 p.6 Table 2 把 Dynamic 组 1311–1326 平均视觉槽与固定名义 600/500/400 放对应设置内列。Literature `partial`，代码本轮 `unchecked`，复现线应分别核原 rank 动态算法及文中指向的固定档实现。 [会议 PMLR](https://proceedings.mlr.press/v267/zhang25s.html) · [v4](https://arxiv.org/pdf/2410.04417v4#page=4)

## 分底座适配复查

以下标“免训”即冻结各原底座、无任务新增训练数据、无 LoRA/ViT 解冻与逐预算权重，推理超参和校准数据仍需记录。能量/谱矩阵插点和位置语义仍以各卡定位为准。

| 方法 | LLaVA 路径 | Qwen 路径 | 其他路径 |
|---|---|---|---|
| FlashCache | LLaVA-OneVision-1.5-8B Instruct，主表缓存阶段免训 | Qwen2.5-VL-7B 与 32B Instruct，缓存阶段分别免训 | — |
| MuKV | LLaVA-OneVision 0.5/7B 离线 prefill/缓存免训；表按不同底座 | Qwen3-VL（版本大小与更多实现信息见补充），免训桥接 | — |
| AgilePruner | LLaVA-1.5 7/13B、NeXT-7B，免训；LLaVA-1.5 以训练集合有效秩均值校准 | Qwen2.5-VL-7B，App.B.1 Table 16 在 1225-token dense 的 OCR/ChartQA 中验证；报告为同剪枝策略评估，Qwen 专有校准均值及 M-RoPE NI | — |
| PruneSID | LLaVA-1.5/NeXT、Video-LLaVA，各 pre-LLM 免训 | Qwen2-VL-7B 与 Qwen2.5-VL-7B（App. A.2 Tables 11–12）各免训 | Mini-Gemini 图像，Table 3 免训 |
| SpecFlow | LLaVA-1.5-7B/NeXT/Video-LLaVA 免训 | Qwen2.5-VL-7B，名义 192/128/64，免训；实际物理长度含不含 sink 和 PE NI | — |
| CLSE | LLaVA-1.5 7/13B、NeXT-7B、Video-LLaVA-7B 免训 | **Qwen2-VL** 7B、72B；72B 4-bit；分别记留存率，免训 | InternVL-2.5-8B，tile 内及 global FFT |
| QViD | LLaVA-1.5-7B、OneVision-7B、Video-LLaVA-7B 免训 | Qwen2-VL-7B，**不同于 Qwen2.5**，免训 | — |
| WFS-SB | LLaVA-OneVision-7B、LLaVA-Video-7B，预取整帧，免训 | Qwen2.5-VL-3/7/32/72B，预取整帧，免训 | InternVL3-8B，免训；BLIP-2 评分塔额外推理 |
| SparseVLM | LLaVA-1.5-7B 与 Video-LLaVA 的 decoder 免训 | Qwen2-VL 动态分辨率 decoder 免训 | Mini-Gemini 免训 |
| SWIFT | 出版摘要提及 LLaVA，确切底座和训练 NI | 出版摘要出现 Qwen2.5VL-3B，训练 NI | — |
| AttentionPack（缓存表示） | LLaVA-1.5 7/13B 与 VideoLLaVA-7B 的 cache 免训 | **初代 QwenVL-Chat-7B**（Tables 1）和 **Qwen3VL-8B-Instruct**（Table 5）分别 cache 免训 | — |
| ST-Pruner | LLaVA-1.5/NeXT/Video-LLaVA，原视觉塔及额外原 CLIP 文本塔冻结 | Qwen2.5-VL 7B，无对应 CLIP 文本塔，只跑谱支，1008² 控制输入 | — |
| SVD-Prune | 早稿 LLaVA-1.5-7B，扩展 7/13B，encoder/decoder/hybrid 无训练 | 扩展稿 **QwenVL**（引用初代报告，非 Qwen2/2.5 表），encoder-side 免训 | OpenVLA/LIBERO 免训对照，部署在 v1 作者 HTML §4.3 |
| MedSTP | — | Qwen3-VL-8B，Merger 后 pre LLM 免训 | Lingshu-7B 同位置免训 |
| S²Prune | LLaVA-OneVision-7B，免训 | Qwen2.5-VL-7B，merger 后且 decoder Layer 0 先运行，免训 | — |
| PromPrune | LLaVA-1.5-7B/NeXT-7B，免训 | Qwen2.5-VL-7B 且固定起始视觉 token 1296，免训 | — |
| E-AdaPrune | LLaVA-1.5-7B/13B、NeXT-8B，v1/v2 免训预算模块 | v2 新增 Qwen2.5-VL-3B，免训，τ=95%，p.5 Fig.5(a)、p.10 实现细节 | 按 07-30 的 v2 实质扩展进入预警一次。[v2 原文](https://arxiv.org/pdf/2603.05950v2#page=5) |
| METEOR | 无原版 LLaVA；Stage 1 借 LLaVA 558k 图文对，不代表底座是 LLaVA | 无原生 Qwen | EAGLE 多视觉塔 Vicuna 或 Llama3；pretrain 只训 projector，SFT 全参，decoder 裁减免训；另有 Cambrian 替代 |

补充查证。AgilePruner App.B.5/Table 13 还有改变**总数**的 adaptive-count 变体（约 85.5 平均槽），勿与主文固定 K 变深度图像阈值混写。PruneSID App. A2 的 Qwen2.5-VL 图像，仅由表证实适用；正文 Table 4 的 Video-LLaVA 起始 2048 槽，另做视频测试，不能归入 Qwen 视频。PruneSID 的 Table 8 在 A800-80GB、NeXT 160 档，E2E 254→89 ms、prefill 218→27.8 ms，VisionZip 同档 E2E 84 ms。SVD 两稿会议信息已查官方程序 #4026 与 WACV 2027 名录，ST-Pruner 与 MedSTP 同样查到 WACV 2027 名录，正式论文集仍待。 [Agile 正式版](https://openreview.net/pdf?id=2NLkhPex1M) · [PruneSID v2](https://arxiv.org/pdf/2603.09480v2#page=9) · [ICIP 2026 #4026](https://2026.ieeeicip.org/ieee-icip-2026-daily-program/#:~:text=Beyond%20Attention%20Scores) · [WACV 2027 名录](https://wacv.thecvf.com/Conferences/2027/AcceptedPapers)

### METEOR · ICCV 2025 · 离线跨视觉塔谱秩分配

| C1–C6 | 原文证据或边界 |
|---|---|
| 1 | 每座视觉塔每个候选 block 对整幅图的 token×embedding 特征矩阵做数值秩统计。视觉塔分辨率/规模在模型配置内各异；谱预算对输入图估计期望。 |
| 2 | 联合所有 feature 通道求 SVD。rank 分配在塔之间及 block 条件下做，谱分析不旋转下游通道。 |
| 3 | §3.2 独立塔内按 rank 分额、视觉 attention 选槽；§3.3 塔间融合以互冗余作第二次选择；§3.4 在 LLM 以文字条件分析视觉 attention、按输入自适应裁剪。§3.3 nuclear norm 是分析结果，区别于首段实际用到的排序/配额。 |
| 4 | 每候选层总槽 k_b 固定，塔内份额为 k_b×E[r_b^l]/Σ_l E[r_b^l]。视觉融合阶段按 576 配，最后 LLM 比较名义约 242/126。实际层/样本和阶段预算不可合并。 |
| 5 | 进入和维持 encoder/fusion 压缩之前需配套训练。EAGLE 的 Vicuna-v1.5-7B/Llama3-8B 多塔底座，预训练阶段仅 projector 学习；SFT 阶段全模型更新；文本引导裁减免训且可同权重换解码预算。没有独立原版 LLaVA 或原生 Qwen 系统的落地实验。 |
| 6 | 预训练采用 LLaVA-1.5 558K 图文对，SFT 基本 1M 或 advanced EAGLE 1.8M。epoch、GPU·h、剪枝模块独立新增参数 NR。其 Fig.4(a) 用小批图离线估计秩期望，规模需按附录另核。 |
| C7–C12 | 原文证据或边界 |
| 7 | 提速从 encoder、prefill 至 decode 多阶段累积。Table 2 Ascend 910B 的 242 槽模型 13.42 TFLOPs、吞吐 1.18，正文相较表中重跑 EAGLE +46% throughput / −49% TFLOPs。不给单项 SVD 运行开销，因为秩在离线校准，实际 online 包含后续选槽各阶段。 |
| 8 | 首段预算表可跨图/问题复用，塔内分数和融合特征图像条件；LLM 末段明确 query-conditioned。 |
| 9 | 输出空间选中 token 及跨编码器融合的空间表示；阶段 3 继续从中保留，不引入频率位置槽。原位位置 IDs 的拼接/重排代码 NI。 |
| 10 | 用试样上的特征矩阵秩估计各塔在各 layer 的信息量，再比例分额。谱向量和系数不随最终序列传输。 |
| 11 | SVD/数值矩阵秩；先离线估计均值再做比例归一，无 iDCT。 |
| 12 | EAGLE-X4 四塔 CLIP/ConvNeXt/Pix2Struct/EVA-02，Vicuna-v1.5-7B/Llama3-8B，另有按 Cambrian-1 配方替换的跨多塔验证。图像，含通用 MMB/SEED/GQA，OCR/文档 TextVQA/DocVQA/ChartQA/OCRBench，复杂知识 SQA 等。 |

Yuchen Liu 等正式 ICCV 2025，印 21492–21504，arXiv:2507.20842v1（2025-07-28）。相对 V0，谱内是统计分层矩阵秩为不同视觉塔分预算；cross-paradigm 是塔内剪枝、跨专家融合去冗余、再按问句裁剪。正式版 pp.3–5（印 21494–21496）§§3.2–3.4 / Fig.4(a)，pp.5–7（印 21496–21498）§4.1–4.2 Tables 1–3，p.8（印 21499）Table 4。Table 1 的模型比较含约 242/126 两档；Table 2 是与重跑 EAGLE（不含预对齐阶段）的对比，避免视为同训练与物理 K 的原论文逐臂复现；Table 3 对 Cambrian 替换。`partial`，官方 repo 仅 README “coming soon”，代码 `docs-browsed`。 [正式稿](https://openaccess.thecvf.com/content/ICCV2025/papers/Liu_METEOR_Multi-Encoder_Collaborative_Token_Pruning_for_Efficient_Vision_Language_Models_ICCV_2025_paper.pdf) · [arXiv v1](https://arxiv.org/pdf/2507.20842v1) · [仓库](https://github.com/YuchenLiu98/METEOR)

## 逐届外检与证据状态

检索日 2026-11-30。以主体词 `visual token / vision token / vision-language / multimodal / VLM / MLLM`，加 `frequency / spectral / spectrum / effective rank / singular value / SVD / FFT / DCT / high-pass / wavelet / graph heat / cache reconstruction / leverage` 并与 `pruning / merging / budget / allocation / KV cache / long video / resolution` 交叉。用 proceedings、会场目录、正式 PDF、arXiv 版本历史，按作者/同名异文逐项复核。审阅 QViD v1 §2、CLSE v1 App.A.3、MuKV 正式稿 §§2–3、SpecFlow v2 §§2–4 的明示相关工作。统一引用数快照已由主进程经 OpenAlex Works API 补齐（见文首“引用数快照”表，主干未触及 100 篇上限故未触发引用截断）；近邻初筛阶段曾尝试按题名查 Semantic Scholar 但接口限流，故未另作二次排序。2023 早期拆检只做机制回溯，ToMe（ICLR 2023）按相似合并，不作为谱命中。NeurIPS 2025 Frequency-Aware Token Reduction 所核目标为 ViT 分类，只有直接源头证据成立时再引作祖先。 [ToMe](https://openreview.net/forum?id=JroZRaRw7Eu) · [Frequency-Aware Token Reduction 正式 PDF](https://papers.neurips.cc/paper_files/paper/2025/file/30e15e5941ae0cdab7ef58cc8d59a4ca-Paper-Conference.pdf)

| 会议届 | 外部复查入口 | 命中与边界 |
|---|---|---|
| CVPR 2024 | [官网 Accepted](https://cvpr.thecvf.com/Conferences/2024/AcceptedPapers)，CVF PDF 索引定域词检索 | 当前组合未核实严格近邻；Neglected Tails 的 frequency 是概念流行率。 |
| CVPR 2025 | [官网 Accepted](https://cvpr.thecvf.com/Conferences/2025/AcceptedPapers)，CVF PDF 标题及方法补筛 | 当前组合未核实严格近邻；DivPrune 是距离准则，TR-PEFT 为像素任务上的 ViT 路线。 |
| CVPR 2026 | [CVF 分日目录](https://openaccess.thecvf.com/CVPR2026?day=2026-06-06) 与 [官方主会 program](https://media.eventhosts.cc/Conferences/CVPR2026/CVPR_main_conf_2026_15.pdf)；部分直接 open 被 403，定域搜索缓存、本地只读正式 PDF 补查 | FlashCache/MuKV/WFS-SB。AttentionPack 单列缓存表示；FMVR 属 Findings；GeoCoT/Frame2Freq/Fase3D 凭实际输出和输入模态另判。 |
| ICCV 2025 | [官网 Accepted](https://iccv.thecvf.com/Conferences/2025/AcceptedPapers)、[CVF 逐日目录](https://openaccess.thecvf.com/ICCV2025?day=2025-10-23) | METEOR；VisPruner 正式 PDF 用注意力与相似度，selection frequency 图为频数。Spectral Image Tokenizer、SpectralAR 与 PCA-like tokenizer 按生成/理解及输出位置另判。2024、2026 无 ICCV。 |
| ECCV 2024 | [官网 Accepted](https://eccv.ecva.net/Conferences/2024/AcceptedPapers)，Springer、ECVA | FastV/IVTP 命中为 attention selection 对照；当前未核实严格近邻。 |
| ECCV 2026 | [官网 Accepted](https://eccv.ecva.net/Conferences/2026/AcceptedPapers)、[视频目录](https://eccv.ecva.net/Conferences/2026/Videos)、Springer | CLSE，SWIFT 仅浅录；SpecEyes 为任务门控；Fourier Compressor 主路线处理。2025 无 ECCV。 |
| ICLR 2024 | [官网 Downloads](https://iclr.cc/Downloads/2024)，OpenReview | 当前定域词未核实严格近邻，部分搜索出现文本 tokenizer/其他任务噪声。 |
| ICLR 2025 | [官网 Downloads](https://iclr.cc/Downloads/2025)，OpenReview | 未核实严格近邻；SparseVLM 有 ICLR 2025 under-review 稿而正式身份以 ICML 2025 为准。 |
| ICLR 2026 | [官网 Downloads](https://iclr.cc/Downloads/2026)，OpenReview 与作者稿 | AgilePruner、PruneSID。搜索出现 workshop 生理信号 STFT、机器人动作压缩等，未进入本表。 |
| ICML 2024 | [PMLR v235](https://proceedings.mlr.press/v235/)，域限全文 | 当前未核实严格近邻。 |
| ICML 2025 | [PMLR v267](https://proceedings.mlr.press/v267/)，域限全文 | SparseVLM，早发 arXiv 与同期其他审稿版合并。 |
| ICML 2026 | [PMLR v306](https://proceedings.mlr.press/v306/)，[官网 Downloads](https://icml.cc/Downloads/2026) | SpecFlow；QViD 的其他届匿名审稿稿不重复计。 |
| NeurIPS 2024 | [官网 Downloads](https://neurips.cc/Downloads/2024)，proceedings 目录直接打开时超时，标题/PDF 定域缓存可用 | SlowFocus 的 frequency 是采样率，当前未核实严格近邻。 |
| NeurIPS 2025 | [官方 main volume](https://proceedings.neurips.cc/paper_files/paper/2025/vol38-main-conference)，目录直接下载有超时，正文定域可用 | QSVD 是权重 SVD；VIST 是文本词频；InfiniPot-V 使用时间轴冗余和 value norm，当前未核实严格近邻。 |
| NeurIPS 2026 | [官网 Downloads](https://neurips.cc/Downloads/2026)，OpenReview/作者 v1 | QViD 录用。OneVision-Encoder 编解码像素信号边界；FreshMem、Braco 各计一个主干身份，TACT-KV 计一个缓存表示边界。FiedlerPrune 是跨层 LLM 参数剪枝。 |
| 近期预警 | arXiv 作者稿与 WACV/ICIP 公开名录，补 `eigenvalues / spectral entropy / Sobel / DCT KV / FrameWave`，注意同名 | SVD-Prune 扩展、ST-Pruner、MedSTP，S²Prune 高通配额边界；UniCache 作者材料为按任务/类型分段的注意力分配，没有核实频谱信号进入实际算子；FrameWave exact 搜索未找到独立学术身份，WFS-SB、WaveZip、Frame2Freq 各作不同身份。 |

本轮的近邻录用分母为 **11 个身份、10 个精拆、1 个 screened**，其中 WFS-SB 以整帧计的获取子类；另有 AttentionPack 1 个缓存低秩表示边界，以缓存因子秩/存储字节为预算单位。近窗预警 **4 个严格 + 1 个空间高通边界**，其中 E-AdaPrune 按 v2 的新增验证纳入；PromPrune 为窗外专题对照。2026 四会本地卡库通过机制字段再扫，定位了 WFS-SB、GeoCoT、OneVision 等边界，实际证据回读正式 PDF 或精确 arXiv。每届空项只是这轮渠道和匹配规则下的结果。


## 近邻论文主实验表页索引

| 工作 | 主表与主实验对象 | 额外比较或效率 |
|---|---|---|
| FlashCache | 正式版 pp.6–7 Tables 1–4，MileBench、MUIRBench/MMMU、V*/HR-Bench、FAVOR | 正式 p.8 Table 5 cutoff，作者 v2 p.14 Tables 10–12 cutoff 和速度 |
| MuKV | 正式 p.6 Table 1，RVS-Ego/Movie/StreamingBench。Table 2 多粒度 | 正式 p.7 Tables 3–4，各信号消融及部署 |
| AgilePruner | 会议 §5 Table 7 九个图像基准。Table 8 CHAIR。附录 Tables 14–16 底座外推 | §§4.3/Apps.A–B Tables 5–6、9–13 校准和效率 |
| PruneSID | v2 pp.7–9 Tables 1–4（LLaVA、NeXT、Mini-Gemini、Video-LLaVA），p.19 Tables 11–12 两支 Qwen | pp.9–10 Tables 5–8 阶段消融、动态预算与实测。App.A.3 排名路由消融 |
| SpecFlow | v2 pp.6–8 Tables 1–4（LLaVA-1.5/NeXT、Video-LLaVA、Qwen2.5-VL） | pp.16–18 Tables 5–7 时间，§5.3 组件/四叉树消融 |
| CLSE | v1 pp.6–8 Tables 1–4（LLaVA-1.5 7/13B、NeXT、Video-LLaVA），Qwen/InternVL 附录 Tables 9–11 | p.9 Table 5 效率，p.19 Table 6 比较 2D vs 3D FFT |
| QViD | v1 pp.7–8 Tables 1–3(a)，pp.18–20 Apps.G–I 含 OCR/图表、视频、幻觉/图像字幕 | p.8 Table 3(b) 计算，p.9 Table 4 与 App.B–F 组件、层、FLOPs 与延迟 |
| WFS-SB | 正式 p.6（印 24057）Table 1 四类底座/三视频集，p.7 Table 2 Qwen2.5 规格替换 | 正式 pp.7–8 Tables 3–7 评分器、部件、超参、速度 |
| SparseVLM | v4 p.6 Tables 1–2 LLaVA、Qwen2。§4.1 Fig.4 Mini-Gemini。§4.2 视频 | v4 §5/Apps.D,F，逐层预算、CUDA 和算子复杂度 |
| METEOR | CVF 正式 p.6（印21497）Table 1，p.7（印21498）Tables 2–3。同表作者 v1 pp.6–7 | CVF p.7 Table 4 fusion/decoder stage，p.8 Table 5 实例预算 |
| AttentionPack 边界 | 正式 pp.5–7 Tables 1–2、5，图像、视频及 Qwen3VL-8B-Instruct 的 MMMU 验证（GQA 指 grouped-query attention 架构） | 正式 Tables 3–4 和 Figs.4–6，rank/quantization/eviction/批量吞吐 |
