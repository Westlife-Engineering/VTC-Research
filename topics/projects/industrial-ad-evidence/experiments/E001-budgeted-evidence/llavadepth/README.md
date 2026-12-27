# PH · 在 LLaVA 的哪些语言层留图？

[决策](../results/llavadepth/TREE.md) · [结论](../results/llavadepth/REPORT.md) · [运行与命令](../results/llavadepth/RUNS.md) · [同题配对](../results/identical/REPORT.md) · [模型及锁](../otherfamily/README.md)

## 复现条件

- [replay.py](replay.py) 沿用 [NI01](../crossdensity/README.md) 的 LLaVA-1.5-7B、CLIP ViT-L/14-336、llava_v1、字母指令、双卡 2080 Ti 分片、SDPA、FP16、seed 42。启动时由 [ME](../otherfamily/assets.py) 核源码、环境和权重。原生 transformers 4.40.2、torch 2.5.1+cu118 与 accelerate 0.30.1，实际 pip 清单在各 GPU Run 的 pip-freeze-effective.txt。工作区的通用启动清单另存。按登记里的 command 在 gpu39 的 E001 根目录用 ./run 发起。
- [MU](../identical/freeze.py) 固定 129 对 MMAD 开发图，相同来源、产品目录、任务与题文，原四选项统一顺序后两图正确项不同。两张图均用相同的两份题文，第二序只对调两正确选项。每次独立输入一图，两序沿批次维度放置。每类前四对为先导，共 24 对。余 105 对中没有额外的影响分析题。无新增图和参考。原 392² RGB 再经 CLIP 正方形输入 336²，取倒数第二层 patch，去 CLS 并投影为 576 行。
- [core.py](core.py) 的 full 把图前文字和图像行一次预填到全部 32 层，后文从换行、指令到待答位置从层 1 开始算。每层在完成旋转位置变换后，把该层留存的 K、V 与后文拼接，直接传入 LlamaSdpaAttention，未开放的视觉行实际不在该次后文注意力的 K、V 张量内。保留所有图前文本、后文、原位置 ID 和后文因果关系。右填充仅在末尾，取各自最后有效词。各组都算完整视觉前缀并留存母本，未测节约的显存或时间。
- band0、band1、band2、band3 分别仅在第 1–8、9–16、17–24、25–32 层给出图像键值。drop0 到 drop3 分别只禁用对应段。center 开放 9–24，edges 开放 1–8 和 25–32，none 全部关闭。余组加 front 开放前 16 层，back 开放后 16 层。row_layers 为此次后文可访问的各层视觉行数之和。native 是未拆分的全图整句前向，mean 是每 2×2 行以 FP32 均值回 FP16、取左上角编号的 144 行整句前向。mean 与单段后文可见行数之和相同，进入语言模型的视觉行数和预填支出不同。
- 每对两图 none 的候选分数、首词、四候选总概率必须完全相等。92 对异常题的 native 和 mean 均逐项重现 NI01 的首词、分数及总概率，核对模板、图像、像素、投影摘要。先导每类首对第一张图和余组前两对第一张图对照单问原生图像输入与手工拼接，整词表逐值相同。另测单问与并批、整句与拆分、物理裁剪与全长遮蔽的最大误差和首词一致性。原始逐图信息在 depth.jsonl。

## 表格读法

[score.py](score.py) 重建冻结清单并逐一核对顺序、标签对应、UID 唯一及图片摘要。按 [NI](../crossdensity/compare.py) 对 X、Y 上分别正确的字母 a、b，每个顺序的 d 为 X 上 a 减 b 的 logit 差减去 Y 上相同差，再除二。以实际候选身份对齐两序。

- [depth.csv](../results/llavadepth/depth.csv) 的 evidence、abs_d 为 d 的平均和绝对值平均。first_order、swap_order 分序保留符号。bias 取两图同一字母差均值的绝对值，再对序和图对平均。mae 是 d 相对 full 的平均绝对误差，projection 是 d 对 full 的无截距回归斜率。sepboth 要求两序各自严格为正，retains_both 另要求 full 两序都为正。strong_both、retains_strong 把门槛改为 .0625，仅作数值敏感性检查。ties 统计 d 为 0 的单序次数。opposite 数换图改变首词的单序次数。
- hits 是全词表首词正确数，valid 是首词为合法四选项字母数，four 是两图两序都答对的对数。same、same_native 各数首词对 full 和 native 的一致次数。saved、lost 均相对 full。different 为 full 与 none 不同答的问数，follow、follow_none 为该子集上分别与两端同答数，induced 为两端相同时仍改答的问数。重复题序不作独立样本。
- [paired.csv](../results/llavadepth/paired.csv) 为左减右，same、hits 为比例差。按整对重抽 4,096 次，seed 20261227，给出 2.5% 和 97.5% 分位。未按来源分层，未校正多重比较，仅看开发样本敏感性。[checks.csv](../results/llavadepth/checks.csv) 保留核对值，choice 为候选最大误差，single 包括额外词 E。逐对指标仅存仓外 pair_values.csv。
- [共同项分解](shared.py) 在每个选项顺序下对四候选分数相对 full 的变化按图去均值。两图平均作为共同项，余量为等大相反的对比项。两者正交，[shared.csv](../results/llavadepth/shared.csv) 的 common_share 为共同项平方和占比。限制为四项最高分，同分按词表 ID 小者优先。changed 为改选数，restored_common 和 restored_contrast 分别数去除该项后回到 full 的次数，induced 计此前相同但移除后改变。该诊断用到配对图和 full，不能直接用于新请求。

## PH03 · 验证实际停算

[stop.py](stop.py) 在同一先导 24 对上把两序并批。全留对照按原顺序逐层前向，核对每张图的首词、候选分和概率都与 PH01 的整句原生相同。停算在第 16 层输出之后删除中间 576 行，保留图前文字、图后文字与原位置编号。第 17–32 层重新按实际序列长度构造因果掩码。生成时按每层实际 KV 长度读取，位置编号仍延用完整输入的位置。逐步记录两批次每层缓存长度并核对。另在所有图上独立从完整前缀读 front，检查首词与候选误差。

最多 8 个词，贪心到 EOS。seq 检查含 EOS 的逐词序列相同。raw 去特殊词和首尾空白，要求仅一个大写正确字母，未套用其他任务的宽松解析。same 是原文相同次数。停算验证未测延迟。
