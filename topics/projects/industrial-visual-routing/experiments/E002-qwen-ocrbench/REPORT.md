# OCRBench 的同工作点移植复核

**结论**　共同宿主的 eager dense 比论文少 108 分。追加的 SDPA 对照将这项差距缩小到 23 分，保留了同一宿主中 V 领先 Q 的排序。下述主结果均按原定 eager 口径解释。以各自 dense 为基线，DivPrune 在 512／256 行的损失为 50／160 分，论文对应损失 63／171 分。CDPruner 移植的损失为 150／276 分，论文仅 36／114 分。后者仍有超出 dense 差距的偏差。不能据此否定原算法，也不能把论文的竞争次序搬到工业场景。

## 完整主结果

[CDPruner，NeurIPS 2025，arXiv:2506.10967v2，PDF 第 8 页表 4](https://arxiv.org/pdf/2506.10967v2#page=8) 为 primary-paper，含其对 DivPrune 的比较。其余均为 local-measurement。共同宿主为 Qwen2.5-VL-7B-Instruct，原图用均值色居中补方，缩至 1008²，merger 后为 36×36。B1、BF16 eager，贪心到 EOS 或 128 个生成 ID。按[锁定评分器](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/a863517758764b2da7be0b5649d68fa744ab73e6/lmms_eval/tasks/ocrbench/utils.py#L35)逐题计算包含匹配，HME100k 单独处理。1,000 题对应 930 图组。下表区间按图在类别层内配对抽样 2,000 次、seed 42，以每千题得分表示。

|入口臂|本机 / 1000|论文|差|相对本机 dense，95% 区间|原对转错 / 755|原错转对 / 245|数字串 / 50|
|---|---:|---:|---:|---|---:|---:|---:|
|D 1296|755|863|−108|参照|0|0|34|
|V 512|705|800|−95|−50 [−70.1, −29.4]|81|31|35|
|Q 512|605|827|−222|−150 [−174.8, −126.1]|174|24|30|
|V 256|595|692|−97|−160 [−184.3, −133.5]|190|30|30|
|Q 256|479|749|−270|−276 [−305.5, −247.2]|297|21|18|

[总分与异常](results/ocr_scores.csv) · [全部分项](results/ocr_category.csv) · [差值](results/ocr_paired.csv) · [转移](results/ocr_transitions.csv)。数字串题也用包含匹配，不能替代 TRODO 的逐字符读出。相同 K 下 Q−V 为 −100 [−127.0, −74.6] 和 −116 [−145.3, −87.9] 分。Q 的补边面积占比约 38%，V 约 39%，仅从这些占比找不到足以解释排序的证据。原四套全量运行未见负残差或退化步。主组 Q256 的第 805 号样本首词即 EOS，额外原生对照复现该空输出，保留在分母。

## 分差排查

[作者给出的版本与几何](https://github.com/Theia-4869/CDPruner/issues/13#issuecomment-3093402242)没有逐题输出或精确框架提交。[隔离环境](peer_env.sh)更换到 torch 2.7.0 和 transformers 4.51.3 后，分别增量加入 [VLMEvalKit 0.1.0 的 VQA 提示路径](https://github.com/open-compass/VLMEvalKit/blob/cb1b907680808ffb3c314b8a34e0c90a7a3db1de/vlmeval/vlm/qwen2_vl/prompt.py#L143)以及 [qwen-vl-utils 入口](https://github.com/open-compass/VLMEvalKit/blob/cb1b907680808ffb3c314b8a34e0c90a7a3db1de/vlmeval/vlm/qwen2_vl/model.py)。此处固定 2025-05-29 的可核提交作为近似。只使用指定路径和数据，未宣称还原作者的整套框架、TSV 图像字节或生成参数。主结论保留原配置。

|逐步改变的条件|D|V512|Q512|V256|Q256|
|---|---:|---:|---:|---:|---:|
|[原环境，原题](results/ocr_scores.csv)|755|705|605|595|479|
|[隔离栈，原题](results/ocrstack_scores.csv)|764|706|615|599|483|
|[再加简短回答提示](results/ocrvqa_scores.csv)|732|687|577|574|473|
|[再加补方前预缩放](results/ocrkit_scores.csv)|727|698|590|583|468|

[逐题身份核对](results/paired_changes.csv)揭示了三处影响。第一步输入张量、提示和位置在 1,000 题上逐位相同，视觉特征哈希全部改变，V256 选点平均 Jaccard 为 0.468，Q256 为 0.869。第二步只换 LLM 提示，选择器仍读原题，全部 5,000 对选点与视觉特征相同，dense 丢 72 题、救回 40 题。第三步使用 qwen-vl-utils 0.0.11 的 78,400 最小像素参数再补方，999 题输入张量改变，dense 再少 5 题。在原组冻结回答上改用 [VLMEvalKit 的 OCRBench 判分规则](https://github.com/open-compass/VLMEvalKit/blob/cb1b907680808ffb3c314b8a34e0c90a7a3db1de/vlmeval/dataset/image_vqa.py#L181)，五臂分别增加 7、7、6、8、4 分。这三项改动仍未解释主要偏差。后续注意力对照见文末。

## 归因边界

[DivPrune 源码](https://github.com/vbdi/divprune/blob/799e2d950aa01ba7860907f5a6d86061f885dca6/LLaVA/llava/model/llava_arch.py#L152)与 [CDPruner 源码](https://github.com/Theia-4869/CDPruner/blob/9541616c40fcd5625de1cdb8ea6c33c129eb7864/llava/model/llava_arch.py#L141)是 LLaVA 路径。此处 [独立选择器](../../shared/routing.py)在 Qwen merger 后取 FP32 特征，V 首点最大化最近邻距离，随后最远点采样。Q 取问题输入词向量均值，与视觉行求正向余弦并逐图 min-max，按相关性缩放 Gram 核，贪心 Cholesky 选点，阈值 1e−10。保持原顺序与三轴位置。依据[作者关于符号](https://github.com/Theia-4869/CDPruner/issues/9#issuecomment-3067742257)和[位置](https://github.com/Theia-4869/CDPruner/issues/10#issuecomment-3067757043)的说明锁定，未据测试分数改版。

只在 TextVQA 的 64 张开发图、108 题上单改符号或压实位置。Q512／Q256 负向减正向分别为 +2.47／−7.41 pp，紧凑位置减原位置为 0.00／−1.23 pp。四个[区间](results/pilot_paired.csv)均含零，[开发分数](results/pilot_scores.csv)不足以证明等效。工业主表中 Q 的含义限定为上述移植，Q−N 才能隔离问题权重与无条件多样性的差别。

## 追加复验　同题改变注意力实现

根据工业任务观察补做[同工作点对照](SDPA.md)，原始验收口径不变。SDPA 实验复用共同宿主的权重、原题、图像、原始位置与位置保留规则、评分器和冻结生成逻辑。40 个原生显式掩码对照通过，5,000 对中题目及几何零错配。独立进程按同一锁定评分函数重算 10,000 条回答，另用独立实现核对包含匹配，逐条一致。以下按原图组配对重抽。变化指 SDPA 减 eager，每个区间对应单项，未校正多重比较。

|工作点|SDPA 得分|与论文差|新增正确 / 丢失正确|变化和 95% 区间|扣除 D 变化后|
|---|---:|---:|---:|---|---|
|D 1296|840|−23|90 / 5|+85 [67.3, 103.5]|参照|
|V 512|762|−38|106 / 49|+57 [32.9, 80.8]|−28 [−52.3, −4.0]|
|Q 512|657|−170|81 / 29|+52 [32.9, 72.1]|−33 [−55.2, −10.9]|
|V 256|653|−39|113 / 55|+58 [32.2, 81.8]|−27 [−53.3, −1.0]|
|Q 256|526|−223|80 / 33|+47 [27.0, 67.2]|−38 [−63.3, −13.0]|

D 的绝对分差由 108 缩至 23。手写公式净增 23，关键信息抽取净增 17，文档问答净增 15，数字串仅净增 2。所有压缩臂都提高，但相对本后端 D 的损失扩大。SDPA 下 Q 与 V 的差仍为 −105 和 −127 分。不能据此反推论文使用的后端、把剩余分差全归于选择器，或按 OCRBench 总分推断工业读数效果。

**评分器会影响剩余分差。** 保留同一批 SDPA 原文，按 [VLMEvalKit 的判分逻辑](https://github.com/open-compass/VLMEvalKit/blob/cb1b907680808ffb3c314b8a34e0c90a7a3db1de/vlmeval/dataset/image_vqa.py#L181-L199)做内存复算，按表中顺序得 858、781、671、670、542 分。五臂有 90 次判分翻转，全部来自手写公式。D 增 19、失 1，距论文 5 分，但 Q 仍差 156、207 分。[锁定的 lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/a863517758764b2da7be0b5649d68fa744ab73e6/lmms_eval/tasks/ocrbench/utils.py#L35-L53)对公式只把预测转小写，VLMEvalKit 对公式保留双方大小写。这是同一输出上的规则敏感性检查，未通过整套 VLMEvalKit 文件读写，本文仍用 840。详见[kit 列](results/ocrsdpa_scores.csv)和[复算实现](rescore_ocr.py)。

同一输入下，1,000 道题对应的视觉特征哈希均发生变化，4,000 对压缩路径的入选集合和删格后位置也逐题变化。V512、V256 平均 Jaccard 为 0.579、0.419，Q512、Q256 为 0.884、0.822。选点更稳定的 Q 仍有更大的分差。此对照同时改变视觉与语言注意力，不能单独识别哪一侧改变了 OCRBench 的回答。

[SDPA 计分](results/ocrsdpa_scores.csv) · [同后端配对](results/ocrsdpa_paired.csv) · [跨后端逐臂统计](results/attention_shift.csv) · [逐类别转移](results/category_shift.csv) · [输入与分数核验](results/attention.json)
