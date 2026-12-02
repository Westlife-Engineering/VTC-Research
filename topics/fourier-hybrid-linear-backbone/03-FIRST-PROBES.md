# 首日探针：恢复粗格读出，会不会改变视觉答案？

**静态结论：Qwen3.5-2B 上有一条单卡可行路径。** 在同一幅图、同一紧凑序列上，分别取图前、粗段末、细段末的原生 GDN 状态。只在细段末改动矩阵，然后让同一句问题从各自缓存继续。这比直接改写融合 prefill 内核更容易验证“有没有任务信号”。本轮完成了资产与源码核查。探针 runner、首次 GPU 数值对齐、设备峰值和实际耗时都待验证。**分钟级仅指环境、模型与 runner 均就绪后的少量热运行。** 当前路线「暂缓」。

## 资产与入口

| 项 | 固定对象、状态、用途 |
|---|---|
| 权重及处理器 | [Qwen3.5-2B @15852e8](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)。完整 revision `15852e8c16360a2fea060d615a32b45270f8a8fc`。官方 1 个分片、索引、配置及 processor 等文件。分片 4,548,221,488 字节，已核 HEAD 重定向。相同 revision 加载 processor / model，关闭采样，batch=1。 |
| 推理实现 | [Transformers v5.3.0](https://github.com/huggingface/transformers/blob/aad13b87ed59f2afcfaebc985f403301887a35fc/src/transformers/models/qwen3_5/modeling_qwen3_5.py)，SHA `aad13b87ed59f2afcfaebc985f403301887a35fc`。核心符号 `Qwen3_5Model.get_image_features/get_rope_index`、`Qwen3_5TextModel.forward`、`Qwen3_5GatedDeltaNet.forward`、`Qwen3_5DynamicCache` 和 `Qwen3_5ForConditionalGeneration._prepare_position_ids_for_generation`。默认可退到纯 Torch，须记录实际融合库、CUDA、PyTorch 版本及选中的 callable，不能混合两种后端时延。 |
| 参照与扩展 | [Qwen3.5-4B @851bf6e](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)，两片 9.32 GB；[YOTO PDF p.15 Table S2](https://arxiv.org/pdf/2611.28100#page=15) 有单张 RTX 4090 的 4B/vLLM 图题推理。该证据不覆盖本 2B 截段、编辑缓存与 Transformers 后端。CAR 用 [v1 App. C.14](https://arxiv.org/pdf/2611.29489v1#page=37) 实现对齐；本次未验证作者公开的 replay 执行入口。 |
| 输入、运行与评分 | 首轮使用固定种子生成的可复建图卡与确定答案，不需下载基准。权重目录、环境、目标卡、候选 runner、图像 manifest 均未在目标机验证。Literature `partial`，宿主 Code `core-path-verified`，Resources `requirements-listed`，Execution `not-run`，Latest run `n/a`。 |

## 为什么可以用原生缓存做对照

仅限**单图且图前没有别的干预**。先取原 ViT/merger 的网格特征一次并复用，按 02 的 DC 均值与残差选点形成 64 粗 + 64 细的短序列，后续各臂共享同一文本前缀、整幅图及 token 顺序（排序臂单列）。用相同的位置 ID，分别从空缓存运行到图前、粗段末和细段末，得到 $S_p,S_c,S_d$。由于是因果宿主，对应边界之前的输入完全一致。边界处以前的视觉输出也保留原样；修正首先作用于图后分隔符。在此条件下，三次前缀前向是分段实现的**参考路径**。有限精度/分块差异先用零修正控制检查。

**实施伪代码，unverified。** `fresh_prefix`、`fork_cache`、`native_one_token` 等是待实现适配函数。本次交付的是可行性规划，没有已验证的探针 CLI。

~~~python
pre    = fresh_prefix(prefix, positions=pos_pre)
coarse = fresh_prefix(prefix_plus_coarse, positions=pos_coarse, capture_keys=True)
both   = fresh_prefix(prefix_plus_coarse_detail, positions=pos_both, capture_keys=True)
donor  = fresh_prefix(prefix_plus_anchor_patches, positions=pos_coarse, capture_keys=True)

for arm in arms:
    cache = fork_cache(both.cache)     # 每臂独立；原始 KV、conv、recurrent 快照不被污染
    for layer in gdn_layers:
        sd = both.recurrent[layer]     # [batch, value_head, key_dim, value_dim]
        sc = coarse.recurrent[layer]
        sp = pre.recurrent[layer]
        u, target = choose_basis_and_target(arm, layer, sc, sp, coarse, donor)
        if u is not None:
            up = u.transpose(-1, -2)
            edited = sd.float() + u @ (up @ (target.float() - sd.float()))
            cache.recurrent_states[layer] = edited.to(sd.dtype)
    for tok, physical, semantic in fixed_suffix:
        logits, cache = native_one_token(tok, cache, physical, semantic)
    score_fixed_answer_options(logits, expected_id)
~~~

$\text{fixed_suffix}$ 从 `vision_end` 开始，随后是问题、回答提示符。每步只给 1 个新 token、非空旧缓存、正确 cache_position、全长 mask 与原语义位置；用最后位置的 logits 给**下一个**答案打分。初始化、分词检查、打分时使用同一个 chat template。把选项做成等长、上下文中各占一个 token 的标签，事先用 tokenizer 核对，否则改为 teacher-forced 全候选序列对数似然并报告长度。读取实际 GDN callable 输入，复制 post-conv 键/查询，按内核约定 L2 归一化及缩放；4B 把一个键头映射到对应值头。Full 层 K/V 和 GDN 短卷积尾部与无修正臂逐层比较。测试从图后连续生成两个文本 token 的物理位置、语义坐标和 mask。制作的推理记录须输出每臂的 image_id、问题、答案、选项 margin、有效槽数、缓存字节、kernel。

## 首日数据、分母与通过条件

**先做一个可逐眼核对的反事实。** 同一套布局各做 A/B 两图，只交换左右区域或移动一个标记，保持文字、纹理密度和颜色集合。每图问一题全局相对位置、一题局部符号或数字。再做位置固定仅换符号的镜像对照。答案标签均衡，禁止从文件名推断。位置、字符、图形、背景与干扰强度随固定 seed 生成；按底图家族拆 dev 与未见图，成对图及其所有问句留在同一组。记录原图像素、processor 的 `image_grid_thw`、merger 后真实网格和压紧后的坐标。有效格为 32×32 时才宣称 1,024→128；真实图对照保留边缘，不跨图分块。

| 顺序 | 观察和对照 | 判定与去向 |
|---|---|---|
| 入口与数值（1 对图） | 全量宿主先答对基础题；三次新前缀 + 无修正 vs 一次性前向；候选矩阵式 vs 同一 $U$ 的逐秩合成写；拷贝缓存先后对调臂顺序。键秩退化、位置错配、Full KV/conv 差异逐层记录。 | 实现等价时应一致。先记录同后端同种子的数值底噪，用 FP32 数学参考及 BF16 最终 logits/缓存误差分列；超过预先锁定的数值容忍度或基础输入失败则调试，此轮不做学术判断。 |
| 热探针（另取 2 对未用图，8 道题） | 五臂热窗口先筛同 128 槽无写回、粗键写回和普通键同秩写回，再补随机同秩和图前目标，共用同一批图题。普通键由下述独立同位置前缀提供；所有评分臂的实际输入、边界状态与 Full KV 相同。另用全量同题的首个文本 query 看外部读出误差。 | 记录正确选项相对最强错误选项的 logit margin；若方向只在公式强制的 $U$ 上改善、独立 query 和真实答案均无动静，暂缓。8 题只识别大信号或实现错误。 |
| 首日鉴别（有信号再扩大） | 在热窗口五臂的结果上加整态图前恢复、置换粗图、粗段末置，以及全量、纯 DC、同槽直接取原 patch。排序臂用自己的真实卷积和门。相同代表的 CAR 式 GDN replay 与完整 CAR（原选择 + AR）分栏；改变 Full 细节访问时另作成对干预。与 V-CoLA/步长筛选对照时标明移植层与重现状态。 | 每臂按底图报告布局与细节分项、错转对和对转错，保留所有样本；输出双方都对/都错。单纯换次序、普通方向或前缀恢复同样好，失去频率特异性。定位增益被 OCR 回退抵消，则主文门槛仍未过。 |
| 跨任务与系统确认 | 扩大到按图隔离的真实定位与 OCR 题，固定提示、评测器、位置、每层预算和输出长度。比较候选与强对手的真实 TTFT、峰值与质量，对同图负载记录中位数、尾延迟和样本数。 | 至少一个实际成本匹配工作点的任务收益，或同质量的实测成本收益，且常规细节控制未实质回退，才提交「推进」复议。小样本不确定时维持暂缓。 |

**独立读出。** 在稠密对照的同层、同头、同一图后文本位置取 $q_\mathrm{dense}$，保留为所有压缩臂的公共查询，比较 $\|(S_{\rm arm}-S_{\rm dense})^\top q_\mathrm{dense}\|$。矩阵取同一语义边界；若测问题中段，两个模型都先运行到该处。分别统计早期布局与后置细节的答案 margin、错误转移及样本分母。另测随机/普通方向与粗基的子空间重叠，防止两个控制实际同向。$U^\top S_\ast=C$ 仅作实现检查。

**费用和测量。** 三次参考 prefill、克隆与 coarsening 只用于暴露机制，本路径的时间不能作生产 TTFT。正式计时应使用单次压紧前向、层内分段传播初态的实现。固定 BF16、batch 1、温机、同步和相同解码 token 数，分开量取预处理、ViT、变换、GDN、Full、MLP/其余项及总墙钟；避免重复累计 MLP。记录分配器 allocated/reserved 峰值，以及缓存每个持久张量的 numel×element_size。显存若受 ViT 峰值支配，允许记录“KV 降、峰值持平”。[源码分支](https://github.com/huggingface/transformers/blob/aad13b87ed59f2afcfaebc985f403301887a35fc/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L525) · [4B 实例的内存分解，PDF p.24](https://arxiv.org/pdf/2611.20006v1#page=24)

## 运行前的实际命令

以下命令均为 `unverified`，仅供有 Tier 3 授权的目标机核查。环境与本地快照已准备好时使用。本报告未安装或下载任何资产。

~~~bash
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
python -c "import torch,transformers; print(torch.__version__,torch.version.cuda,transformers.__version__); print(torch.cuda.get_device_name(0),torch.cuda.mem_get_info())"
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3.5-2B', revision='15852e8c16360a2fea060d615a32b45270f8a8fc', local_files_only=True))"
~~~

正式执行前登记设备、驱动和可用磁盘，核对 `config.json`、实际分片、`model.safetensors.index.json`、processor、tokenizer 和 chat template，以 `local_files_only=True` 加载固定快照。求和实际加载参数与 buffers，占用可能与包含 MTP 的磁盘载荷不同。主机、runner、记录路径、固定输入与评测器 revision 由后续获授权运行登记。每次运行保存未汇总的逐题结果、配置及原始日志，再作对照。

**接口约束。** 聊天模板中先图后问，禁止在取方向时读取题干。密集输入先经过原生 `get_rope_index` 和 `mm_token_type_ids`；再在真实图像占位区内提取坐标、缓存一次合并特征。在无缩放的 1024 像素方图示例中，预期原 ViT 网格 [1,64,64]，merge 2 后得到 32×32，一切断言以 processor 实际输出为准。运行时只保留最后一个位置的词表输出（`logits_to_keep=1`），避免在数千个位置展开整个词表。以单步显式语义位置完成少量固定答案计算；真正调用 generate 时须再查 `model.rope_deltas`。对比“原生全量图像前向”和“同全量特征重新嵌入”以排除图像槽替换错误。

## 24 GB 与扩展档的可行性

以下均为 `estimate`，算例与设备实测分开记录。

- **24 GB，2B，单图。** 磁盘权重张量载荷约 4.24 GiB；对应磁盘并不等于加载峰值。视觉 1,024→128 槽使 6 个 Full 层的 KV 从 12 MiB 降到 1.5 MiB，节省 10.5 MiB；加相同的 64 个非视觉位置，则为 12.75→2.25 MiB。GDN 的 18.84375 MiB 保持不变。缓存 1,024×2,048 个 BF16 merger 特征约 4 MiB；多保存一份全层 FP32 边界矩阵约 18 MiB。按臂顺序释放快照、清理钩子。4,096 个未合并 patch 的视觉注意力、后端工作区和分配器影响实际峰值，无法从权重尺寸得出精确剩余空间。初始以 batch 1、相同 SDPA、同 dtype、无梯度测试。
- **热运行的五分钟条件。** 核心 5 臂（无恢复、粗键、普通键、随机键、图前目标）×4 幅图×2 道题，若每问后缀 ≤32 token，最多 1,280 次单步。先实测热单步与视觉、各前缀、复制等合计耗时。若分别 ≤0.12 秒/步和 ≤90 秒，则粗估 ≤244 秒。两数是满足时限的预算条件。300 秒内做不完，记录完成臂、样本和耗时，只作 smoke，保留完整对照再评估。完整 CAR、真实基准、反转控制等另计，不塞入五分钟窗口。
- **冷启动。** 约 4.55 GB 权重以 20 或 5 MB/s 有效吞吐传输，单文件传输时间约 4 或 15 分钟；另需环境、处理器、适配器和数值排错。可先划 20 GB 可用磁盘、0.5–2 小时做装载和最小接线的首轮排查时间盒；若 runner 或依赖需额外开发，单独记工。均非交付时已测的资源需求。
- **40–80 GB / Tier M。** 用固定 4B（权重约 8.68 GiB，KV 32 KiB/位置，递归矩阵加卷积 49.5 MiB），真实定位/OCR 与常规问答交叉验证。按实际 merger 输出逐步测试 1k/4k/8k 单图与多图，先验证此前图像的修正能传递。三前缀独立重算只对首幅独立图成立，多图改用一次连续的分段实现。记录普通键、CAR、所有强对照、GPU 计时和任务翻转。
- **多卡 / Tier L。** 优先按图分配独立副本增加样本量。确需单请求分片才核实逐层状态归属、反复传输、互联、各卡最高峰和全链路延迟；固定单卡同任务参照。多卡收益按测量记录。

**W4 决定。** 已核公开资产与单卡视觉先例，静态源码允许首日反事实。没有出现推翻硬件/宿主前提的新证据，维持「暂缓」；如果实际授权执行时轻量输入仍无法完成正确的无修正/位置对齐，或热机无法提供可比较的样本，须先复议探针及可行性。若普通键等效、后置粗段等效、只恢复旧提示或细节回退抵消整体收益，复议方法本身。

**保护实验的解释。** 核对编辑瞬间所有 Full KV 与卷积尾部逐元素一致，后续文本经过已改状态，各层内容允许分化；仍须确认各臂的槽数、缓存形状、位置轨迹和实际输出长度匹配。另加固定同样 128 槽、按图块粗细交错、完全无恢复的原空间顺序对照，排除候选只在修复自身引入的排序损失。本实例的局部 DC 即块均值，不能以两种叫法互作基线。

**普通视觉方向如何取得。** 额外从空缓存跑一次仅供取键的前缀。保持候选前缀文本、粗段槽数、语义坐标和顺序，把每个块均值换成该粗槽锚点的原始 merger patch 特征；锚点按 02 的确定性规则，不看题目。各层均在同一粗段时刻、经过真实短卷积后取键，同样按四象限聚合与正交化。两套基共享秩容忍度，若有效秩不同，在共同秩上重做成对对照并报告退化率。单独供键的这次前缀只改变方向来源；用于写回和打分的五臂仍取自原始压缩路径的 $S_c,S_d$、同一套 KV 与卷积边界。保存供键位置；五分钟式的非单步开销包含这次额外前向。
