# 第一张 24 GB 卡用来判断什么

目标是在相同 64 个视觉位置和相同读出容量下，检验真实空间频带是否比重新拟合的随机频带或普通空间打包更有利于读字。首日测的是特征里的文字是否还能被读出。要回答 LLM 能否利用这些字段，需在下一档给各臂同样的 projector 适配机会。

以下切片、阈值、配方为 `workspace-inference`；时间、显存和存储均为 `estimate`。资源总体为 `requirements-listed`，Execution=`not-run`，latest run=`n/a`。所有命令均为 `unverified`。

## 可固定的资产

| 用途 | 固定来源与静态核查范围 |
|---|---|
| 单卡视觉塔 | [CLIP ViT-L/14-336，ce19dc912ca5cd21c8a653c79e251e808ccabcd1](https://huggingface.co/openai/clip-vit-large-patch14-336/tree/ce19dc912ca5cd21c8a653c79e251e808ccabcd1)。跟随同一 LLaVA 配置取倒数第二层、去 CLS，锁定 processor 裁剪/插值。源 token 网格 24×24×1,024，须对实际 hook 做断言。 |
| 官方同槽 Fourier 与 dense | [Fourier 7B-64，9110ae03965eac5ac8c21ecce53919059486beb5](https://huggingface.co/whyisverysmart/Fourier-LLaVA-v1.5-7B-64/tree/9110ae03965eac5ac8c21ecce53919059486beb5) 配 `reserve=8`；[dense 7B，4481d270cc22fd5c4d1bb5df129622006ccd9234](https://huggingface.co/liuhaotian/llava-v1.5-7b/tree/4481d270cc22fd5c4d1bb5df129622006ccd9234)。两者适配历史不同，系统对照单列；测候选与简单臂的效应要从同一初始化开始。 |
| 复用源码 | [Fourier 3e30ffa8dd24fde54f1326cacf217529344f6a16，compress.py::compress 与 examples/infer_llava.py](https://github.com/whyisverysmart/Fourier-Compressor/tree/3e30ffa8dd24fde54f1326cacf217529344f6a16)；[Braco 05ef563f7720ca29bd5f58e081e141489d955bea，src/braco/compressor.py::BracoCompressor](https://github.com/zrrraa/Braco/tree/05ef563f7720ca29bd5f58e081e141489d955bea)；[LLaVA 上游 c121f0432da27facab705978f83c4ada465e46fd](https://github.com/haotian-liu/LLaVA/tree/c121f0432da27facab705978f83c4ada465e46fd)。两压缩器的 `core-path-verified` 仅及 [01 的所列路径](../literature/01-LANDSCAPE-AND-PRIMITIVES.md)。Braco 公开预算权重尚未确认，资源 `blocked`（直接复跑已训系统），同训练实现对照另列。 |
| 数据与计分 | [TextVQA，9c0699cd19768ac5ab97568f6b3cbac4c0062884](https://huggingface.co/datasets/lmms-lab-encoder/textvqa/tree/9c0699cd19768ac5ab97568f6b3cbac4c0062884)；[DocVQA，539088ef8a8ada01ac8e2e6d4e372586748a265e](https://huggingface.co/datasets/lmms-lab-encoder/DocVQA/tree/539088ef8a8ada01ac8e2e6d4e372586748a265e)；[GQA，a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8](https://huggingface.co/datasets/lmms-lab-encoder/GQA/tree/a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8)；[lmms-eval 05842777298da5a9b2e1aea3a50518e79a420786，lmms_eval/tasks](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/05842777298da5a9b2e1aea3a50518e79a420786/lmms_eval/tasks)。TextVQA 固定无 OCR 文字提示，原评测为软共识分，DocVQA val 用 ANLS，GQA 用 exact match。 |
| 第二宿主 | [Fourier Qwen2.5-VL-3B，efa34af7f4a8a63503d700e5e8595235960f8a67](https://huggingface.co/whyisverysmart/Fourier-Qwen2.5-VL-3B-0.67/tree/efa34af7f4a8a63503d700e5e8595235960f8a67) 为每轴约 2/3 的单独适配权重，按图取整；该发布档与本方法 3×3 档 K 不同。Qwen3 位置与分路核至 [Transformers 固定提交 47b0e478f324b54f177ea7998a0791870fdd0324](https://github.com/huggingface/transformers/tree/47b0e478f324b54f177ea7998a0791870fdd0324/src/transformers/models/qwen3_vl)。 |

资产身份来自发布索引及[相邻课题固定清单与运行入口](../../../projects/fourier-backbone-landscape/designs/reproduction-playbook.md)。模型权重的 Hub revision、源码 commit、任务数据 revision 分别固定。目标卡、数据文件、环境、读取权限和新打包器实现须在获准执行时实际核验。

### 官方控制臂的单图命令（unverified）

在对应固定仓库目录、不同进程中调用。环境变量指向已准备的本地快照和同一张单图。加载时记录实际 checkpoint 和视觉塔，显式指定 `reserve=8`，核查第一层语言输入，Fourier 应为 64 个视觉行、dense 为 576 行，另记文本及特殊符。原生 LLaVA 加载器根据 checkpoint 路径末段识别模型，两个变量均指向末级名含 llava（如 llava-v1.5-7b）的固定本地快照目录，须复核分片对应上述 revision。[原生 run_llava.py](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/eval/run_llava.py#L51) · [builder.py 的模型分支](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/builder.py#L43)下列命令只检查宿主控制臂；候选的校准、打包及读出按下一节实施。

```bash
# unverified · Fourier 作者示例
python examples/infer_llava.py --model "$FOURIER_64" --reserve 8 \
  --image "$DEMO_IMAGE" --query "Read the visible word." --max-new-tokens 16
# unverified · dense 对照，在官方 LLaVA 工作目录独立运行
python -m llava.eval.run_llava --model-path "$DENSE_7B" --image-file "$DEMO_IMAGE" \
  --query "Read the visible word." --conv-mode llava_v1 \
  --temperature 0 --num_beams 1 --max_new_tokens 16
```


## 首日最小区分性探针

**端点是读对一个真实词。** 先在完整图片上提取冻结 CLIP 特征。各臂接收同一个标注词框的位置，给定框后读出 2–6 位字母数字串。这样可以单独问“信息还在不在这格里”，词检测、问句理解和语言生成留给后续端到端验证。标签来自 [TextOCR 官方 v0.1 数据与 JSON 字段](https://textvqa.org/textocr/dataset/)（访问 2026-12-01）。公开版本有训练和验证转录，可按 OpenImages 原图 ID 与 TextVQA 查重；执行时固定下载文件 SHA-256。

| 环节 | 冻结的实施规格（均未运行） |
|---|---|
| 划分 | 对原图 ID 按 `SHA256("vtc3-v1:" + image_id)` 排序，先按 EXIF 方向、尺寸、可用词框做无标签质量检查。官方 train 分互斥 128 图校准、512 图训练读出、128 图开发；官方 val 取 256 图为锁定留出集。校准用整图；读出训练每图最多 8 词、开发最多 4 词，最终每原图 1 词。用 annotation ID 哈希次序选词，排除相同图像内容跨组，保存 ID、哈希、缺失与余量。 |
| 文本与几何 | 只纳入原串匹配 `[A-Za-z0-9]{2,6}` 的近水平四边形（长边相对水平线 ≤15°），统一转为大写。取 `anns.points`，按真正的 square-pad 整数偏移和 336² resize 映射，检查水平/旋转方向与处理后像素。主留出层的框高为 8–20 px，训练与开发另保留 >20 px 的易读词作阳性对照。图像只编码一次；各臂使用相同像素、词框、词表。此切片的结论限于短、近水平的英数字符串。 |
| 校准与压缩 | 在 128 图 × 64 块上估每个空间带的未中心化二阶矩；谱分解只在校准图上做，固定配置、基向量次序及符号，按组记录特征谱、秩和选包分布。缓存完整 24×24 特征后离线生成 8×8 行。打乱带与基时维持基的个数、拟合数据、存储量；三组固定随机种子的 8×8 正交矩阵只混 AC 空间轴，保留 DC，每组独立重拟八个通道基。 |
| 最少要比较的臂 | 主臂为真 DCT + 分带 PCA + 动态四包。对照有固定四包、错配带/基、共用 PCA、旋转后重校准的动态四包，保留相同字段宽度和地址开销。另加普通空间打包：每块展平 9,216→160→1,024 的学习型 GELU MLP，64 格约 104.9M MAC/图，对比主臂的 100.7M。普通 MLP 仅在 fit 图上与读出器联合更新，额外可学参数约 1.64M。各 PCA 臂仅用无标签校准图拟合基并冻结，在 fit 图上只训读出；如实登记学习机会。再给全宽 Fourier 8×8、均值及 dense 24×24 作为参考。归因实验用相同预算和非线性读出，部署测速允许各臂优化。 |
| 等容量读出 | 沿标注词框中心线采 16 个等距时步，取最近空间槽；对每个时步拼上槽内 (x,y) 与归一化序号 t，再用共享 1,027→128 GELU、时间卷积 128→128（核 3）、线性层得 37 类。用 CTC 训练（空白 + 26 字母 + 10 数字），贪心解码，不给词长和词典。每臂单独学同构非线性读出，以便解释样本相关的地址。各臂同数据顺序、初始种子、batch 64、AdamW 学习率 0.001，最多 300 次更新，用 dev 每 50 步的 EM 选检查点，再在 dev 锁定最强对照。此为事前起始配方，若所有臂学习失败只在开发集修正。 |
| 阳性/阴性控制 | 从开发集留 32 图做易读词 sanity，另看小字层的 dense 读出；与只给坐标或打乱图像对应关系比较。建议 dense 的小字 EM 超出匹配阴性臂 ≥10 个百分点且按图配对区间下限 >0，再解释小字负结果。只读得出大字、输出总为空、训练曲线尚未收敛，均记证据不足。留出分母在运行前冻结，不用 dense 答对与否筛题。 |
| 计分与拨卡 | 主指标逐词 exact match，副指标字符编辑错误率 CER、对→错/错→对数、各频带被选比例和压缩器耗时。在开发集预先锁定两项必过对照：所有 64 槽控制（固定、错配、公共基、三组旋转、空间 MLP、Fourier、均值）中的最高 EM 臂，以及三组随机旋转中的最高 EM 臂；并列按预先记录的列表顺序取第一项。dense 仅诊断。测试一次，若两者同一仅比较一次。记录全部臂与配对 bootstrap 95% 区间。对每个必过对照均须点差 ≥+2 个百分点且区间下限 >0，才在阳性控制通过后申请适配。阳性控制成立且任一必过差的上限 <+2，停止此配置；其余结果不确定。若随机对照的上限排除了有意义的 DCT 增量，则放弃当前频带特异性主张；仅凭未显著差异不判等效。 |

**样本分辨率。** 256 个独立原图在两臂约 15% 的图上给出不同正确性时，配对差的 95% 半宽约 4.7 个百分点（近似为 1.96√(0.15/256)）。约 1,441 图才达到 2 个百分点半宽的量级；样本数和真实不一致率以实际清单为准。这个探针筛大信号。若需扩样，事前指定新的独立留出集并冻结模型，不反复用同一 256 图调参。单独报告 dense 可读词的诊断分母、各臂共同全样本的主分母。

### 时间、显存与记录

`estimate`，假设已有本地 v0.1 数据与 CLIP 权重，单张 24 GiB 卡、混合精度、视觉 batch 4–8。全矩阵推算单图 CLIP-L/14 约 0.38 TFLOP，1,024 图约 390 TFLOP；若该卡实现有效 10–40 TFLOP/s，仅算术约 10–39 秒。JPEG、预处理、PCA、读出优化与传输主导实际时间。暖缓存下首轮特征及小读出初筛估 3–12 分钟，多臂/多种子全套预留约 10–40 分钟，以实测替换。CLIP-only 估 4–10 GiB 峰值（权重、激活、工作区，分批读盘），完整特征缓存 1,024×576×1,024×2 B = 1.125 GiB。官方训练/验证图压缩包约 6.6 GB，另有 272/39 MB 注释。下载、解压、实现适配器与搭环境的时间另计。此档不加载 7B LLM。

获准后记录运行目录下的版本、原图/词/拆分 manifest 与哈希、PCA 基与随机矩阵、每臂命令和 seed、实际入模形状、逐词预测、原始计分和计时日志。计时拆开视觉塔、候选投影、top-k、地址组装和读出，固定 warm-up、batch、精度。资产表中的原仓库没有本文的新打包器，需实现其校准、编码和小读出再进入 shape smoke。若只剩 100–200 张已缓存图，可做能量/频谱与形状体检，不套用上面的质量判据。

## 通过单卡判别以后

| 档位 | 决定投入的证据与对应实验 |
|---|---|
| Tier-M，单卡 40–80 GB | 首日读出通过才申请。冻视觉与 LLM，在相同初始 checkpoint、图文数据、步数和预算下给所有学习臂同样的 projector/adapter 适配，必要时开放同秩 LoRA。先跑 K=64，记录含压缩时间的单图 prefill、TTFT、生成长度和端到端时延，再看 TextVQA 软分、DocVQA ANLS 与 GQA。7B 半精度仅权重约 14 GB，梯度、激活、优化器、加载副本决定可用批量；40–80 GB 为微批和激活检查点留余地，具体耗时/峰值待测。 |
| Tier-L，多卡完整主表 | 在 K=36/64/144 分表，对照 Fourier、Braco、TokenPacker、QueCC、VisionZip、Bifocal、ApET，另有全图缩放、固定空间打包、旋转后拟合；Qwen2.5 首先对齐动态原图格、入口 K 和文本位置，Qwen3 再验证全部 DeepStack。补 OCRBench、RefCOCO、POPE，报告相同训练量的 matched 对照及各发布系统原有配方。整图缩放另报其真实 ViT 开销。按实际延迟画多 K 前沿，预先以 GQA 0–100 原分检查非劣，两臂逐图配对差的 95% 区间下限须 >−1。RefCOCO 定位另立同样 −1 个准确率百分点的非劣界并分 split 报告；各门槛均相对于该 K 预先锁定的强对照，防止用缩短回答长度换取时间。 |

完整端点的验收条件是，同一来源图与处理分辨率上的读字改善经适配仍存在，在强对手的质量–成本前沿上保留至少一个工作点，且常规任务和定位通过事前护栏。单卡词框读出只决定是否值得买到这一步的证据。

**Tier-M 的量级。** 冻语言权重仍要反传到输入。按 7B、每臂 10k 例×200 个非填充 token、约 4PN FLOP 粗算，得到 56 PFLOP/臂。假定有效 20–60 TFLOP/s，纯矩阵算约 16–47 分钟；重算、数据和检查点另计，`estimate` 为半小时至数小时/臂。此处只给容量规划，未测卡型吞吐。原生 LLaVA 在视觉槽拼接后重建连续 position IDs；同 K 主比较直接共享这一规则，若人为锁定 dense 与短前缀的后续逻辑起点，须在拼接后修改并验证生成续接。[固定 CLIP 特征 hook](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/multimodal_encoder/clip_encoder.py#L22-L51) · [宿主拼接位置逻辑](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py#L258-L296)
