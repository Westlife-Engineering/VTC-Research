# 长视频共动外观 · 两级静态实验协议

**W4 结论：可先做有条件的物理证伪，多卡主实验暂缓。** 已核宿主公开推理代码与评测入口。研究用短序列训练器、局部补集流、梯度与预演计时尚待实现及实测。以下均为设计；资源 requirements-listed，执行 not-run，最新结果 n/a。所有命令标记 **unverified**，需要已有对应源码、依赖与本机资产。核查日 2026-12-01。

## 实验中的三个输入来源

| 输入 | 版本与方案 | 可作何种比较 |
| --- | --- | --- |
| 高清宿主 | Wan2.2-TI2V-5B：权重与 VAE 固定 921dbaf3f1674a56f47e83fb80a34bac8a8f203e。官方 5B 工作点 1280×704、121 帧、24fps。按源视频的 T/H/W、VAE 时间因果首帧和 1×2×2 patch 记录有效位置，运行后断言 27,280。 | 241 帧仅作单列外推。 [模型卡](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/blob/921dbaf3f1674a56f47e83fb80a34bac8a8f203e/README.md) |
| 可部署的低清预演 | 备选工作点冻结 Wan2.1-T2V-1.3B，权重 37ec512624d61f7aa208f7ea8140a131f93afc9a、源码 9737cba9c1c3c4d04b33fcad41c111989865d315，832×480×81、16fps、50 步、guide 6、shift 8。对同一提示与 seed 生成一次，五秒内按物理时间对齐 121 帧；对齐并计入长宽比裁剪。十秒压力测试需单独确定可用预演，不能简单循环五秒。 | 所有条件臂用同一预演做动作/指令/盲评；批量评测可共用磁盘样本，部署时每个请求仍需付一次预演全部时间。公开模型固定，不保证延迟满足约束。 [源码](https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/generate.py) · [权重](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a) |
| 同源低清与高清 | 自然片源候选 OpenVidHD，OpenVid-1M d8a63bd22989c80b5734ec2bb989f4e1b61a5807，OpenVidHD.csv 对应图文索引。数据卡标注 CC-BY-4.0 与研究/非商用用途，另外要求遵守原数据集许可；CelebV-HQ 来源许可标记未知，从拟用清单剔除。只纳入来源/父视频可追溯且满足使用条件的记录。 | 高清视频确定性下采样至同物理时刻，训练条件生成及测配对重建。官方索引与自定义训练/开发/测试切分分开；尚未生成逐片许可与哈希清单。[固定数据卡](https://huggingface.co/datasets/nkp37/OpenVid-1M/blob/d8a63bd22989c80b5734ec2bb989f4e1b61a5807/README.md) |

封存 manifest 字段为 source/parent_id、来源许可链接、文件哈希、真实帧率/长度、时间裁切和原提示。将同一父视频、近重复片段、人工变化副本划为同组，以 SHA256(parent_group) 的头部确定 80/10/10 自定义拆分，之后在训练组抽最多 4,000 个独立源、开发与测试分别抽独立样本。不得把重叠裁片当成新源。OCR/遮挡压力样本可在留出自然片上叠加有已知文本及框轨迹的招牌，全部衍生样本跟随原片分组。报告自然与合成两种分母。

## Tier-P · 一张 80GB 卡、2–6 GPU·h 上限

1. 先以 4 个独立视频检查 VAE shape、整数块置换、反变换、UᵀU=I、全频重建及空间同核零差。正交方案在每帧使用固定、互不重叠的块，整数平移严格限制在块内循环。逐帧枚举全网格 source/destination 索引，检查每位置恰被访问一次、正/逆置换串接恢复原序，逐块及跨全格验证 UᵀU=I。单列跨边界运动、漏入/重复采样和遮挡；真实光流自然 warp 属非正交对照。轨迹与双向索引若物理存储均纳入字节数，逆映射若现场重算则记时间。资源允许再增加到最多 32 源，各覆盖平移、非刚性、遮挡/切镜及小字。
2. 同一源片构造低清预演，以真实高清对齐的轨迹/支持为 oracle、以低清估计为可见输入，分开打分。给两组同样的运动描述与索引，在相同物理字节、实际打包 N 下比较固定低频、能量选频、空间关键帧插值和由独立训练片拟合的时域子空间。记录 latent MSE、解码视频 PSNR/逐字正确率、字框跟踪 IoU 和运动边缘误差，按源片配对统计。oracle 比较针对**主干投影保留的证据**；填零重建不测生成头是否能补回信息。
3. 同输入划分文本、预演、轨迹、编码、DiT 近二次/线性部件、局部采样、缓存/额外拷贝、VAE 和输出同步；分别记时间和峰值显存。先测原生和备选低清源，再决定是否值得建设短序列原型。共用预演的离线训练耗时与每请求在线时间分别报告。预算不足即记录样本数和缺测值。
4. 两倍目标的整机门槛取[方法式](../literature/02-SCALE-METHODS-AND-VERDICT-V2.md)。若没有可复现的 oracle 利益，停止该保真主张；真实预演消耗掉全部容许额外开销时，更换/压缩预演须重新评估质量，原工作点不进入主实验。若同核对照不能数值重合或实际打包仍回填 N，则先修实现。

**可复制的物理投影检查（unverified）。** 下段按一个已对齐块作同轨迹比较。输入 NPZ 中的 aligned 为等宽 patch 后沿同一整数轨迹对齐的数组 [T,H,W,C]，Q 为仅用训练父视频拟合、行正交且按解释方差降序排列的时间基 [T,T]。K 同时约束两边的实数通道。它计算 oracle 频率的上限，部署路由不可读真实目标。

```python
# 保存为项目外的 projection_probe.py，对每个持出视频的轨迹块调用。
import sys
import numpy as np

with np.load(sys.argv[1], allow_pickle=False) as source:
    aligned = source["aligned"].astype(np.float64)
    learned = source["Q"].astype(np.float64)
t = aligned.shape[0]
x = aligned.reshape(t, -1)
k = int(sys.argv[2])
assert 0 < k <= t and learned.shape == (t, t)
assert np.allclose(learned @ learned.T, np.eye(t), atol=1e-6)
m = np.arange(t)[:, None]
j = np.arange(t)[None, :]
dct = np.cos(np.pi * m * (j + 0.5) / t) * np.sqrt(2.0 / t)
dct[0] /= np.sqrt(2.0)
for name, basis in (("dct", dct), ("train_pca", learned)):
    coeff = basis @ x
    for rule, rows in (("prefix", np.arange(k)),
                       ("oracle", np.argsort(-np.sum(coeff**2, axis=1))[:k])):
        restored = basis[rows].T @ coeff[rows]
        print(name, rule, k, int(k*x.shape[1]), float(np.mean((x-restored)**2)))
```

这里的 PCA 采用关于原点的二阶矩特征向量，避免测试片均值成为额外旁路。若训练基中心化，先统一减去训练均值并向两边提供同一均值。固定前缀无需随样本发送索引，oracle 需补记选集的传输字节；等槽结果与等总字节结果分别报告。示例调用为 `python projection_probe.py heldout_aligned_tile.npz 8`（unverified；输入需在授权探针中构造）。

## Tier-S · 四至八张 80GB 卡

冻结同一 5B 初始化的大部分参数，适配 I/O、位置编码、路由、局部补集流；可训练参数目标 32–96M，各臂逐项计数。以同一高清视频的同源降质版训练 p(高清|预演,文本)，另用真实采样预演做部署盲评。记录因运动强度、异常区域比例和预演质量引起的分布偏移。高清成对教师可作为额外对照；基本协议使用同源高清监督。边际收益的监督采用跨片源交叉拟合的代理损失：同片同噪声下交换两处槽位，记录留给局部头与主干的流误差差值。它可能不符合最终字形或运动质量；另留数据验证预测排序。

| 臂 | 送入全局 DiT 的基 | K 槽由谁获得 | 隔离的因素 |
| --- | --- | --- | --- |
| A | 共动 DCT | 能量排序 | 频率组基线 |
| B | 共动 DCT | 预测的主干边际收益 | 完整候选 |
| C | 同轨迹的可学习正交时间子空间（固定尺度） | 能量排序 | 表示效应 |
| D | 同 C | 同 B 的代理、教师和训练预算 | 与 B 的关键比较 |

C/D 使用同一训练集拟合方法与正交约束，保证各模式固定范数、系数能量可比较，维持与 A/B 相同的白噪声与 σ 约定。一般双正交 lifting 存在分析/合成互逆缩放，只作额外敏感性对照，另计训练费。A/C 在部署时使用只读预演、文本和轨迹的能量预测器，按各自表示估计目标系数能量；可以用训练高清标签监督，但推理时不查真实高清，与 B/D 统一监督曝光、模型容量和打分预算。真实高清能量 Top-K 仅用于 Tier-P 的 oracle。四臂使用同一预演、轨迹、真实 K/字节、补集流、目标、数据次序/曝光、优化更新、可训练量和硬件时限。学习基额外参数从该臂适配器调平。路由监督离线形成一次可共享的样本表，各臂都计入使用成本；代理依赖模型时每一臂分别付费。原生公开模型作工程基线。另设同初始化、同数据和可训练量的**稠密微调**检验训练红利，其训练费与四个主臂另列；严格等效空间核是零差检查，无需重训相同函数。跨方法强系统按各自宿主/资源/步数标记。缓存消融同时设不开缓存、缓存单开、候选单开及兼容组合。训练和部署口径不可交叉借用。

**成败口径（预注册设计）。** 在同提示、同 seed、同预演的持出样本上作配对：报告 VBench 各维、自定义动作方向/数量、提示遵从盲评、OCR 完整词正确率/字符错误率、框 IoU、遮挡重现、正常场景回退。顺序随机、评审盲臂；按父视频/提示族 bootstrap 95% 区间，并披露样本量。要求相对强空间 D 在相同实际成本出现可重复改善，相对原生整机 ≥2× 时普通质量非劣。先冻结非劣界再采集，例如同协议 VBench 总分 −1 分、OCR/盲评通过率 −3 个百分点，均属设计取舍；若区间跨界，报告证据不足。记录每样本净改善与回退，按能量与边际路由排序冲突的样本另列。自定义提示小集不使用官方 VBench 总分名称。

### 代码核查、显存与落地条件

**宿主 core-path-verified，仅限公开推理路径。** Wan 官方源码 ee56ce852423d780065cd601ac299d0052b0f501。配置 30 层、宽 3072、24 头。WanTI2V._configure_model / t2v 冻结权重并关闭梯度，正负条件前向分别计费；WanModel.forward 用 Conv3D patch、按稠密网格计算 RoPE 并 unpatchify。标准推理的 sequence-parallel 先建全长状态，通信包装的 all_to_all / gather 输出无本方案所需的自定义反传。原生 FA varlen 路径还假设统一 query 长度。首个原型使用固定 K 桶，在进入第一层前打包 [B,K,D]，以块/频率/轨迹坐标生成位置编码，在全部层维持真实 K，输出由局部头直接组装；回填到全 N 的位置只能在大 DiT 之外。对 B/C/D 实测梯度、断言所有层实际长度、验证补集与重排未暗用全局运算。多卡优先使用可反传的数据并行/参数分片，待证时不用官方推理 SP 训练。A100 采用可用的 FA2，H100 固定实际使用的 FA2 或 FA3，单独记录 kernel 和 fallback。[模型配置](https://github.com/Wan-Video/Wan2.2/blob/ee56ce852423d780065cd601ac299d0052b0f501/wan/configs/wan_ti2v_5B.py#L14-L35) · [采样器](https://github.com/Wan-Video/Wan2.2/blob/ee56ce852423d780065cd601ac299d0052b0f501/wan/textimage2video.py) · [核心模型](https://github.com/Wan-Video/Wan2.2/blob/ee56ce852423d780065cd601ac299d0052b0f501/wan/modules/model.py) · [注意力](https://github.com/Wan-Video/Wan2.2/blob/ee56ce852423d780065cd601ac299d0052b0f501/wan/modules/attention.py) · [通信](https://github.com/Wan-Video/Wan2.2/blob/ee56ce852423d780065cd601ac299d0052b0f501/wan/distributed/util.py)

**显存分项（estimate）。** 名义 5B 冻结 BF16 权重约 10 GB（十进制）。32–96M 适配参数若按 BF16 权重与梯度、FP32 主副本和两份 Adam 矩每个 16 bytes，约 0.51–1.54 GB。batch 1、N=27,280 的单个 BF16 [N,3072] 为 0.156 GiB，q=.25 时 0.039 GiB，只按每层一份主状态×30便有 1.17 GiB；该项不是完整激活。无分块的 [24,N,N] BF16 score 在五秒/十秒会分别占 33.27/128.81 GiB，仅作禁止意外稠密 fallback 的参照。Q/K/V、FFN、补集、局部头梯度、文本模型、VAE 缓冲、优化暂存、通信和碎片均额外；分片、激活检查点及顺序卸载会改变实际峰值。80 GB 可行性待前后向实测，不能按卡数平分求得。

**多卡采购量（estimate）。** 每臂 1,000 更新，训练时间按卡数 g×步数×实测步时/3600。四卡每步 20–60 s 对应四个主臂总 88.9–266.7 GPU·h，顺序运行时墙钟约 0.93–2.78 天；同训练稠密臂另加 22.2–66.7 只在步时也处于该范围时成立。八卡若步时 10–30 s 则 GPU·h 相同，墙钟减半，这只是吞吐门槛。两臂的 64–194 已含准备/基础评测，和仅计四臂更新的数字不能直接相减。在同源降质训练中无需对 4,000 条逐条调用低清生成器；若另外构造 4,000 条部署预演，单卡每条 30/90/300 s 就额外是 33/100/333 GPU·h。把代理评分的重复前向、边际交换、各稠密/缓存对照和复种费计入总账，分列一次性训练成本与单次部署成本。

VBench 评测器固定 fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490。full_info 有 946 行、944 个唯一英文提示、16 维，标准命名每提示 5 个种子意味着每臂最高需生成约 4,720 个去重文件；以清单核对全部维度和重名项。即使每条原生视频仅需 60 GPU·s，单臂生成就需 78.7 GPU·h，评测器和其他臂另计。20–60 GPU·h 基础评测预留仅能采用小面板。建议预先确定 24 个提示族×2 seed/臂，含自然动作和显隐细字，先看配对逐样本变化，置信区间不足以给非劣结论则保留不确定性。生成计时 batch=1 固定 H100 或 A100 型号、精度、GPU 数、采样器、NFE、预热次数、输出长度和实际内核；报告中位数/p90、配对区间与同配置质量，另列缓存命中率。证据目录按 run_id/config、精确命令、环境、输入哈希、逐提示预测、原始计时与峰值显存归档。当前无运行日志。[评测源码](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench/__init__.py) · [提示清单](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench/VBench_full_info.json)

### 官方入口与未实现部分

以下为 **unverified** 的 Bash 命令。分别在固定的 Wan2.2、Wan2.1、VBench 源码根运行。WAN5、PREVIEW_CKPT、OUT、PROMPT、VB_SRC、VB_CACHE 是本机已存在的路径/输入。示例使用同提示、base_seed=4242；输出目录须预先存在。

```bash
# Wan2.2 原生参照
python generate.py --task ti2v-5B --size '1280*704' --frame_num 121 --sample_steps 50 --base_seed 4242 --ckpt_dir "$WAN5" --save_file "$OUT/native.mp4" --prompt "$PROMPT"

# Wan2.1 可部署预演；时延中保留 offload
python generate.py --task t2v-1.3B --size '832*480' --frame_num 81 --sample_steps 50 --sample_shift 8 --sample_guide_scale 6 --base_seed 4242 --ckpt_dir "$PREVIEW_CKPT" --offload_model True --t5_cpu --save_file "$OUT/preview.mp4" --prompt "$PROMPT"

# VBench 自定义持出面板；先核对本地评测权重齐全
VBENCH_CACHE_DIR="$VB_CACHE" python -m vbench.launch.evaluate --mode custom_input --videos_path "$OUT/arm" --prompt_file "$OUT/arm-prompts.json" --full_json_dir "$VB_SRC/vbench/VBench_full_info.json" --output_path "$OUT/metrics/arm" --dimension subject_consistency motion_smoothness dynamic_degree imaging_quality overall_consistency
```

prompt_file 按文件名映射到提示，各臂须逐项核对 ID 与重复项。标准全套另用 vbench_standard 与标准命名，主动检查缺片；custom_input 对 object_class、多物体、颜色、空间关系等维度另有限制，细字与回指须独立评分。评测器权重与环境未核为 ready。Tier-S 候选训练、预演运动估计、路由代理、对照组打包和本地快速计时器均须开发。公开命令覆盖原生参照、预演、评测；它们没有验证研究训练链。候选训练 CLI 尚未发布。[Wan2.2 推理入口](https://github.com/Wan-Video/Wan2.2/blob/ee56ce852423d780065cd601ac299d0052b0f501/generate.py) · [Wan2.1 推理入口](https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/generate.py) · [VBench 入口](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench/launch/evaluate.py)


**按宿主实现修正内存估计。** 若 block 残差按 FP32 并每层 checkpoint，q=.25、原生五秒、原生十秒的 30 份残差分别约 2.34/9.37/18.43 GiB；原生 time embedding/projection 随序列可另需约 .55/2.19/4.30 GiB。合并 5B BF16 与 32–96M 的训练状态，上述列项小计约 12.7–13.6 / 21.4–22.3 / 32.5–33.5 GiB，每卡峰值仍须加入工作区、当前层梯度、通信、局部头。设显存预留 10%，校验 peak reserved≤设备实际可见容量 90%。四卡先按 4 DP×每卡 1 个样本保证全局 batch 4；八卡采用经过梯度一致性验证的 4 DP×2 可微序列并行，或另列不同并行策略。若坚持以两臂草案的 194 GPU·h 作参考封顶、其他开支预留 20–60，四臂每更新最多约 39.2–30.2 s（4 卡），8 卡为 19.6–15.1 s。稠密适配对照与额外复种若要纳入同一上限，门槛还需收紧。此例不是项目强制的总卡时上限。

宿主流参数化按 σ 从 1 到 0，速度标签 ε−y；用任意已知 y,ε 对两分支分别检查 xσ−σv=y，再对照固定 FlowUniPC 调度器的 convert_model_output。GRACE §5.3 每提示一条视频；论文分数只在其协议内解释。[Wan 调度器](https://github.com/Wan-Video/Wan2.2/blob/ee56ce852423d780065cd601ac299d0052b0f501/wan/utils/fm_solvers_unipc.py) · [GRACE](https://arxiv.org/html/2610.10524v1#S5.SS3)
