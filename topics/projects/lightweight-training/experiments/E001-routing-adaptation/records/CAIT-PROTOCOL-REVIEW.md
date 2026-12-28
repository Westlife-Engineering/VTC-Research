# CAIT 风格迁移的协议核查

2026-12-28，E001，Tier 2。**建议在同一训练流先比 Q/V LoRA 的纯前向 KL 和 Task，再在同一 MLP-512 上比 Task 和 Task＋KD。** [最终对照](../EVALUATION.md#按问题组织最终对照)中的工业系统与通用适配差异还包含适配位置、视图分布与目标。只在已开放开发区检验，未执行训练。

## 论文、实现与证据边界

**primary-paper，partial**。Niu 等，[Reading More from the Kept Tokens: Receiver-Side Adaptation for Visual Token Compression](https://arxiv.org/abs/2612.38367v1)，2026-12-23 arXiv v1 预印本。核过 PDF 第 4–5、8、12、14–15 页；PDF SHA256 `ea9f98cf571e9bf5c0158e596f5c7f31934eb6c585e112fe783883056941202f`。下列页码均同 PDF 印刷页。

- [第 4 页 §4.1 式 1–3](https://arxiv.org/pdf/2612.38367v1#page=4)、[第 5 页图 2、§4.3](https://arxiv.org/pdf/2612.38367v1#page=5)。师生共用一次冻结视觉编码。教师是同一网络关闭 LoRA、eval、无梯度的 Full 输入。学生删掉未选视觉token，保留原位置。优化所有轮次回答位的前向 KL，教师分布在前，真值回答只提供前缀和位置。语言头只算回答位。未见额外温度、候选裁剪、硬标签 CE 或按教师对错筛选。按式 2 落地为全词表、T=1。原文没有明确 EOS 边界或张量级归约代码。
- [第 4 页 §4.2 式 4](https://arxiv.org/pdf/2612.38367v1#page=4)、[第 12 页附录 A，Simulator](https://arxiv.org/pdf/2612.38367v1#page=12)。网格、无放回随机、最远点、恒等概率依次 .50/.20/.15/.15。抽 log b 均匀于 [log bmin,0]，bmin 线性 .5→.1，k=max(1,⌊bN⌋)，恒等始终 Full。网格 n=⌈√k⌉，单元为 ⌊h/n⌋×⌊w/n⌋，从左上按光栅序取前 k 个单元并在各单元内均匀抽一格，故可能遗漏底部及右侧。最远点从随机位置起，用视觉塔 2×2 合并后特征的欧氏距离。正文按样本描述，附录明确每个二样本微批共享生成器与预算，随机和最远点在两张图合池抽，网格按各图视觉token 数比例拆 k。论文没有验证正常参考与待检图的角色约束。
- [第 5 页 §§4.3–5.1](https://arxiv.org/pdf/2612.38367v1#page=5)、[第 12 页附录 A](https://arxiv.org/pdf/2612.38367v1#page=12)。Qwen2.5-VL-7B-Instruct，语言全部层 Q/V，秩 16、缩放参数 32、dropout .05，BF16 宿主和 FP32 LoRA。ChartQA、COCO 指令的 10% 子集和 OCR-VQA 共约 144K 条，训练每图至多 64 个视觉token。1 轮 2,258 步，AdamW 2e−5，余弦、3% 预热、零权衰减，累积到 64 样本。评测每图 256–2,048 个视觉token，保留率 5%、10%、20%。部署合入权重。
- [第 8 页表 2、表 4 上半](https://arxiv.org/pdf/2612.38367v1#page=8)、[第 15 页附录消融](https://arxiv.org/pdf/2612.38367v1#page=15)。删减输入时，标签 CE 的压缩平均保留率仅落后 CAIT 0.58 点，Full 最大回退却为 5.5% 对 1.1%。反向 KL 和硬伪标签在表 4 下半的补零设置，不能移给上半当同条件结果。应同时检验压缩收益和 Full 退化。
- [第 14 页附录 D](https://arxiv.org/pdf/2612.38367v1#page=14)、[第 15 页表 7](https://arxiv.org/pdf/2612.38367v1#page=15)。原作计入在线教师成本，语言前向两次对 CE 一次。单 RTX 4090 的 11.0 对 9.1 小时，前六步 nvidia-smi 峰值 21.5 对 18.7 GiB。没有将教师 logits 离线复用的证据。

**CAIT 官方代码 unchecked**。截至 2026-12-28，核过论文链接、[第一作者主页 Research](https://acmachine.github.io/homepage/)、[公开仓库清单](https://api.github.com/users/acmachine/repos?per_page=100)、[通讯作者主页](https://xuke225.github.io/)，并按[论文标题](https://github.com/search?q=%22Reading+More+from+the+Kept+Tokens%22&type=repositories)及 Compression-Aware Invariance Tuning 查 GitHub 仓库和 README。第一作者公开的三个仓库中，视觉压缩项目 [register-guided-context-scoring](https://github.com/ACmachine/register-guided-context-scoring) 对应另一论文。Hugging Face 模型 API 直查超时，网页检索未定位可确认的 CAIT 源码或权重，不能给该项目提交号或声称逐项复现。

## 本机接口与近等参方案

**本机静态核验**。核对 [7B 配置](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/config.json)、本机五片 safetensors 头以及 [Transformers v4.49.0，a22a4378d97d06b7a1d9abad6e0086d30fdea199](https://github.com/huggingface/transformers/blob/a22a4378d97d06b7a1d9abad6e0086d30fdea199/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L701-L736) 的 Qwen2_5_VLAttention 和 [Qwen2_5_VLSdpaAttention.forward](https://github.com/huggingface/transformers/blob/a22a4378d97d06b7a1d9abad6e0086d30fdea199/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L952-L974)。本机与该提交建模文件 SHA256 同为 `076a9b98955abe003ad90f9240372996bbc72d9f24e303346f23b77735106cd7`。只挂 [Host.lm](../lt/host.py) 的 `layers[0..27].self_attn.{q_proj,v_proj}`，作用于整个序列。Q 权重 28 个 [3584,3584]，V 权重 28 个 [512,3584]，均 BF16；4 个 KV 头，头宽 128。原 bias 保持冻结，增量不带 bias。

**estimate**。MLP-512 含偏置为 3,674,112。LoRA 可训量为 28×(7168 rQ + 4096 rV)。按 [LoRA v2 第 4 页 §4.1](https://arxiv.org/pdf/2106.09685v2#page=4) 采用随机 A、零 B 和 α/r；将 CAIT 的 32 理解为 α 属实现约定。

| Q/V 秩 | αQ/αV | 参数量 | 相对 MLP |
|---|---|---:|---:|
| 16/16，原论文规模 | 32/32 | 5,046,272 | +37.35% |
| 12/12，共用秩 | 24/24 | 3,784,704 | +3.01% |
| 12/11，建议主比 | 24/22 | 3,670,016 | −0.11% |

保留全层一致的 12/11。若必须精确等参，仅一层 V 多 1 秩即可补 4,096，但引入层位选择。参数接近不能匹配每层每个文本和视觉位置的计算成本。

## 开发区最小迁移与验收

**workspace-inference，unverified**。以下是迁移建议。GPU、适配实现及正式记录均未启动。沿用 [E001 运行约定](../PLAN.md) 的 Real-IAD 修订 `6713deac4c5fb286c2139b2d674258a25af5ddde`、隔离 train 正常支持和 design bank。不得从开发预测制教师或选训练样本。

1. **配平视图。** 先锁 warm 768 件原序，每件 vis、type、loc 三问，8 件一步共 96 步。固定首张正常参考池化 16 个视觉token。教师和学生用同一缓存视觉特征、同题同序，教师只对待检图取 Full 256。学生在待检 16×16 网格按原概率与日程每件抽一次，三问共享，k 下限随步数 128→25。最远点用原 merger 特征 FP32 欧氏距离，起点均匀，平分按格索引，恢复原光栅序及 M-RoPE。导出每件种子、生成器、b、实际 k 和选点，与模型 RNG 分离。改变了数据、分辨率、样本合池、参考角色及一图多问；16/256 低于训练预算范围，需单列外推。
2. **监督分开。** LoRA 主臂按 [Host.logits](../lt/host.py) 取每题最后有效提示位置预测一个字母，不含 EOS。全词表 152,064 维 FP32 做 `sum(exp(logp_F) * (logp_F - logp_S))`，教师停梯度，所有题等权，件内三问平均、每件贡献 1/8。配同初始化、同增广的 LoRA Task，沿用 [task_ce](../lt/worker.py) 的候选 CE；这同时改了监督来源与归一化范围。要单拆软标签再加全词表 CE。LoRA 两臂先沿用 2e−5、3 步预热后余弦、无权衰减、dropout .05。MLP 两臂同视图、同初值和 E001 优化器，按 [TRAINING §C.5](../TRAINING.md) 做 Task 与 Task＋候选 KD，先只在 Full 首符号正确的训练题上、T=1，按有效工件归一，空集合计零，另可去掉正确性筛选。该项与 CAIT 纯 KL 分账。
3. **教师缓存。** 先用未挂 LoRA 的独立只读 Full 教师，冻结宿主 eval/no_grad，按题 B1 预存首位全词表 FP32 logits。768×3 题约 1.305 GiB，3,072×3 题约 5.221 GiB，均为净载荷估计。按题 ID、原题与字母排列、两图哈希、参考池化、布局与位置、预处理、宿主与分词器修订、模板和数值后端锁键。重复键拒收，重放训练首尾及各题型，核对原始首 ID 及完整分数。失配停用缓存。显式报告 2,304 题教师调用、生成时长、磁盘、复用次数、首次成本与增量成本；不存教师隐藏态、KV 或带增量的输出。
4. **冻结与续跑。** [Host.pack](../lt/host.py) 传空 Adapter，语言侧单独管理 56 处 FP32 增量，按原输出 dtype 相加。原模型始终 eval，独立切换 LoRA dropout。保存增量及优化器和随机状态，避免把 7B 放进检查点。白名单比对优化器参数 ID，只容许 112 个 A/B 张量有梯度。首步非恒等输入检查 B 梯度和更新，A 因零 B 可首步为零。核验原宿主参数摘要前后不变，关闭增量和启用零增量均重现 Full 与压缩对照。续跑恢复全局步、视图、dropout RNG、调度及优化器，核对下一步参数差 <1e−6。先不合并；若部署合并，在独立副本核验 BF16 舍入与实际答案，再重测时延。
5. **30 分钟分片。** 先单 RTX 3090 上用训练样本做满长和最短输入各一次、含优化器首次建态与存取的短跑。优先每问即时反向累积，避免保留多题计算图或同时装两份宿主。若 OOM，保留证据，另设非重入梯度检查点，保持 dropout RNG 且反向重算期间增量开关不变。表 7 的峰值不能外推。用短跑最慢完整更新、启动与保存实测留余量，先按至多 8 步切段，必要时缩段。只在完整更新后保存，日程按全程推进。每进程在 1,580 秒前收尾，1,740 秒终止，含退出 ≤30 分钟。
6. **反证。** 同一检查点在 dev1/2 同输入、同选点、同首序 B4 跑 wide64、wide16 与 Full，另保留未适配宿主。逐题核查全词表首选，按件配对、产品聚类；分可见、微小、正常和不可见，报三问、去空唯一、定位、报警和救丢。检查教师答错时原本正确的压缩回答变错多少。若只提升拒答倾向或伤及 Full，收窄到预算特定权衡。未测其他算法族时不宣称跨压缩器泛化。
