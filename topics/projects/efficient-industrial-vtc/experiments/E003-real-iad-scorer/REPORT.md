# E003 · S0 能保留多少缺陷格，训练何时足够

2026-12-21 · gpu41 · Tier 3 · `local-measurement` · [计划 §4](PLAN.md#4小规模-s0-训练与停止条件) · [运行证据](results/s0-registry/README.md) · [分析复算](ANALYSIS.md)

**在同品类的 256 张可见缺陷设计图上，每图保留 72/576 行时，逐格头的缺陷格宏召回为 88.04%，局部残差头达到 91.83%。** 扩大感受范围到全图均值只达到 88.26%。早期低谷在第 3–5 轮附近，继续优化到第 140 轮未改善验证 BCE。按研究者修订的规则，三头均取第 4 轮，预指定逐格头交给 [E002](../E002-defect-context/README.md)。本实验没有依据问答结果换头。

## 训练多久

[交互查看 140 轮，下载 HTML 后离线打开](results/curves/view.html) · [曲线口径与复算](CURVES.md) · [同尺度总览](results/trajectory/loss_curves.png) · [实测明细](results/curves/measured.csv)

![三头逐轮训练损失、总验证损失、正常图和可见缺陷图的验证损失。](results/curves/loss.png)

设计集包含 24 类的 512 件实物，每件一个视角，正常和可见缺陷各 256 件。验证 BCE 按图内 576 格平均，再对 512 图取平均，正类权重固定为 20。图中每个小图左段放大前 20 轮，右段从第 21 轮继续。前 20 轮每轮验证，随后每十轮验证一次，右段第一个验证点为第 30 轮。竖虚线标出第 4 轮。各面板按本指标范围设置纵轴，比较幅度时请看刻度。[数据核验](results/DATA.md) · [配对重抽](VAL-SENSITIVITY.md)

| 头 | 训练 BCE，第 20 → 140 轮 | 验证 BCE，第 4 → 20 → 140 轮 | 后 12 次验证中升高 | 72 行宏召回变化，140 减 20，百分点 [95% 区间] |
|---|---:|---:|---:|---:|
| 逐格 | 0.03189 → 0.01571 | 0.14544 → 0.18823 → 0.25981 | 12/12 | −1.05 [−1.88, −0.30] |
| 局部残差 | 0.01806 → 0.00722 | 0.12795 → 0.20298 → 0.30791 | 12/12 | −1.34 [−2.47, −0.43] |
| 全图残差 | 0.02880 → 0.01444 | 0.14443 → 0.20567 → 0.28716 | 12/12 | −1.16 [−2.23, −0.17] |

从第 20 轮起，三头共 36 次相邻实测比较，验证 BCE 全部升高。格级 AP 和召回分数期间有小幅来回。不能推断未验证的中间轮次。后五个验证点相对第 16–20 轮，可见缺陷图的平均 BCE 上升 0.1241、0.1822、0.1454，正常图下降 0.0053、0.0037、0.0051。正常图的窗口均值下降，逐点比较时每头仍有两次回升。可见缺陷图的全部 36 次比较均升高。可见图也含背景格，单靠此分解不能给每个高损失格归因。[实测变化](results/trajectory/changes.csv) · [训练](results/s0/training.csv) · [验证](results/s0/validation.csv) · [分组差值](results/validation-sensitivity/paired_differences.csv)

早期反弹有另一种表现。第 5 轮三头均回升，第 10 轮又均低于第 9 轮。分层按实物重抽 2,000 次，第 3 减第 4 轮的 BCE 差区间均跨零。**选第 4 轮便于复现，无法据此精确定位过拟合起点。** 原调度按训练损失决定是否继续。研究者在已看过曲线后改为[验证损失窗口](VALGATE.md)，最近两个互不重叠的五次验证窗口均无实质改善且连续十次未创新低，才允许该头停止。三头首次共同判断在第 20 轮。

另在 GPU 6 上重新初始化，修订后的控制器只读当时已得到的验证点，三头都在第 20 轮达到持续升高条件，共同停训。第 16–20 轮相对第 11–15 轮，三头平均训练 BCE 仍分别下降 27.57%、32.18%、28.21%。重跑在同一训练缓存和种子下逐步吻合，[15,360 次更新、60 个验证点及三次权重重放](ADAPTIVE.md#独立重训结果)支持实现的确定性。原方案已实际运行 140 轮。两次运行的证据分开保存。

## 验证损失升高，为什么准确率还能提高

![格级 ACC、平衡准确率、正格召回率和负格特异度随训练轮次的变化。](results/curves/accuracy.png)

逐格头从第 20 到 140 轮，固定以 logit 大于零判为缺陷时，误报从 1,367 格降至 915 格，同时正确检出的正格从 1,025 格降至 956 格。普通准确率从 99.28% 升至 99.41%，正格召回率从 57.65% 降至 53.77%，平衡准确率从 78.59% 降至 76.73%。**全判为负也有 99.40% 的准确率。** 第 140 轮逐格头只比全负规则多判对 41 格。固定阈值是诊断用的，压缩取每图分数最高的 K 行，不用这个阈值。

[拆开损失](CURVES.md#哪些格子的损失变大)可以看到，逐格头的正格项从 0.17046 增至 0.24915，负格项从 0.01778 降至 0.01066。两项都除以全部格数。负格数量占优，正格错误受 20 倍权重惩罚。准确率只计判对多少，BCE 还随分数置信程度变化。

![三头格级与按图最大格分数计算的 AUROC、AP。](results/curves/ranking.png)

同一期间，逐格头的格级 AUROC 从 0.9606 降至 0.9560，按图最大格分数计算的图级 AUROC 从 0.9240 变为 0.9246。后者只考察给整张图排序，漏掉同图其他缺陷格也可能保持高分。这些均为同品类设计集上的 MLP 诊断值。训练日志只保留逐轮损失和运行统计，未记录训练集 ACC、AUROC 或 AP。7B 的答题准确率另由 [E002 设计组对照](../E002-defect-context/EPOCHS.md)测量。

## 省下的视觉行来自哪里

固定 Qwen2.5-VL-7B-Instruct，按 672² 输入，逆置换还原 24×24 网格。小头用 [4,096 个训练视角](S0-LOCK.md)的 BF16 merger 缓存做 FP32 优化，监督为原掩码与格子有任一像素重叠，训练统计得到的正类权重按计划封顶 20。只更新打分头。此阶段 GPU 不再常驻宿主，后续真实生成重新加载宿主。训练集包括 1,367 个正常、1,365 个可见缺陷及 1,364 个当前缺陷不可见的视角。

[逐格头](s0/recipe4096.py)读取 LayerNorm 后的每行向量，经 128 维隐藏层独立打分。另两头把该行与参照均值之差拼到原向量后，使用 64 维隐藏层。局部参照是 [3×3 范围内不含中心的有效邻格](s0/head.py)，全图参照是含自身的全部 576 行。视觉塔在压缩前已跨格混合，逐格决策仍可使用上下文信息。

下表为在当前视角可见的 256 张异常设计图上，先类内逐图平均、再按 24 类等权的百分数。命中只要求保住至少一个缺陷格。召回使用本图命中的缺陷格数除以全部缺陷格数。微小切片的原始掩码严格小于图面积 0.25%，共 163 件、23 类。格级 AP 使用完整 512 图的全部格子，包括 1,778 个正格。Uniform 没有连续格级分数。

| 打分或规则 | 72 行命中 | 72 行召回 | 192 行命中 | 192 行召回 | 微小 72 行召回 | 格级 AP |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 32.39 | 11.97 | 78.22 | 32.75 | 11.13 | — |
| Token Norm | 72.92 | 25.74 | 95.72 | 61.43 | 28.38 | 0.0096 |
| 逐格，第 4 轮 | 99.62 | 88.04 | 100 | 97.29 | 88.80 | 0.4987 |
| 局部残差，第 4 轮 | 99.58 | 91.83 | 100 | 99.09 | 90.79 | 0.5261 |
| 全图残差，第 4 轮 | 99.24 | 88.26 | 100 | 97.49 | 88.09 | 0.5138 |

在 72 行下，局部头相对逐格头的格召回高 3.79 个百分点，95% 配对区间 [2.23, 5.34]，62 图多保留、16 图少保留、178 图相同。只计至少命中一个格时，两头各有 1 图独占命中。全图头相对逐格头的格召回差为 +0.22 个百分点，区间 [−0.76, 1.24]。这支持继续研究局部信息对覆盖范围的价值。局部与逐格的输入宽度、隐藏宽度也不同，仅比较两套近似等参的打分系统。按类别重抽实物 2,000 次，保持样本、轮次和预算配对，区间没有校正选模与多重比较。[选模表](results/s0/selections.csv) · [配对效应](results/s0/paired_macro_visible.csv) · [分品类表](results/s0/retention_category.csv)

**选模指标会改变结论。** 若还按原两档召回平均值，最佳轮次为 7、7、9，72 行召回分别 89.42%、93.20%、89.23%，较第 4 轮更高。逐格头格级 AP 从第 4 轮 0.499 升至第 20 轮 0.555，此时验证 BCE 已经恶化。排序、限定名额内的覆盖和分数损失各自衡量不同属性。正常图最高格 logit 的第 95 百分位在三头上分别为 2.66、2.64、3.02，不能直接作为报警判据。[分数分布](results/s0/image_maxima.csv) · [格级曲线](results/s0/design_curves.pdf)

![按轮次比较固定预算下缺陷格宏召回、至少命中一格的比例和微小缺陷宏召回。](results/curves/retention.png)

## 交接与限制

原主训练、提取、冒烟、重放等 51 个作业总计 2.295 GPU·h，包含两次未完成的提取和一次计划暂停的冒烟。异卡复训及重放 6 个作业另计 0.281 GPU·h。[原作业表](results/s0-registry/jobs.csv) · [异卡证据](results/replication/evidence.json) · [各头资源](results/s0/total_resources.csv) · [作业索引](results/runs.jsonl)

原扩样和学习率调整未达到[预设触发条件](S0-LOCK.md#停训与补充对照)。S0 只支持对掩码格的排序与保留结论。保留相关视觉行能否改善 MLLM 答题、正常误报及实际时延，须分别用生成结果和在线计时检验。整类留出依方案保持封存。S1–S3、中层特征、下游训练验收均不在本轮 S0 内。

下方归档补齐数据前的工程边界。

## 首次运行记录（已被后续训练取代）

2026-12-20（UTC+8）· gpu41 · Tier 3 工程核对。Real-IAD 原图、像素掩码及实物身份未取得可核实副本。资源为 `blocked`，S0 真实数据执行里程碑为 `not-run`，最近真实数据运行结果为 `n/a`。48 个 CPU 单元测试通过（`local-measurement`）。训练、未见品类迁移、问答、检测与延迟均待实测。S1–S3 的证据条件尚未满足。 [数据访问核查](../../assets/REAL-IAD.md) · [S0–S3 计划](PLAN.md) · [运行记录](results/runs/)

单列[真实 7B 宿主接口冒烟](../E001-lightweight-routing/CHECKS.md#e002-与-e003-的共同接口)。一张无标签噪声图，三种未训练头、两条提示、三档保留行数。窗口逆置换通过逐元素检查，72 行均为 192 行的子集。18 对原位压缩和生成记录均与 E002 回读一致。未测学习效果。

## 可复用实现

| 部件 | 接口与核对 |
|---|---|
| 样本与划分 | [`manifest.py`](s0/manifest.py) 中的 `Manifest` 校验 Real-IAD 固定发布修订及训练、建库、校准、设计、封存复核和整类留出各角色。相同实物 ID、相同源图哈希、相同解码 RGB 指纹和显式配对或派生关系形成传递组。跨角色、跨品类、未解析关联及同图冲突标注使清单校验失败。视角的异常可见性须已有证据。 |
| 掩码与视觉网格 | [`geometry.py`](s0/geometry.py) 的 `Grid.from_processor` 校验单图、14 像素 patch、2×2 合并和实际处理尺寸。`project_mask` 将源像素几何覆盖面积投影到各格，用精确整数面积分子判断是否相交。原图用 E001 同口径双三次缩放，面积投影沿完整画幅缩放，无裁切、填充或旋转。该选择保留几何上占格的单像素缺陷，并支持面积比例软标签。低对比度像素差可能在双三次缩放中消失，需在真实图上另查变换后的可见性。 |
| 冻结特征 | [`capture.py`](s0/capture.py) 中的 `capture_view` 校验源图和掩码文件哈希、单帧方向、二值掩码、单图网格以及固定宿主修订。输入是已核验且冻结的 BF16 视觉塔与处理器。merger 临时钩子核对窗口输出逆排列后逐元素等于视觉塔公开返回值。每条缓存携带图 ID、图及掩码哈希、模型及数据修订与网格。`CachedView.validate` 拒绝异常可见性与掩码矛盾的记录。 |
| 三种头与选格 | [`head.py`](s0/head.py) 中的 `S0Head` 只接收一图的完整 merger 行或独立图批。逐行 MLP 为 3584 → 128 → 1。两种残差头拼接原行与残差，均为 7168 → 64 → 1。局部取围绕中心的有效邻格，单格图采用零局部残差。全图均值含当前格。用稳定降序得到每图一次排名。`budget_count` 和 `select_rows` 复用等比例预算，输出供宿主按原位置信息收紧序列的索引。 |
| 损失与训练对照 | `mask_loss` 用 logits BCE，先按图平均。硬标签为任意相交，独立敏感性版本用面积比例。[训练接口](s0/train.py) 的 `smoke_plan` 默认 128 图、最多 100 步。`learning_plans` 默认 512 与 1,024 图嵌套，先为每个可用的品类与可见性组合各匹配一件独立实物，再按各层实际已取数量补样，优先耗尽独立实物，同像素重编码只取一份。每档覆盖冻结的训练品类及可用可见性组合，视角须同时具备可见异常与经核实的负例，并核对实际训练批序、各层独立实物和正负格数。缺少经核实的不可见异常视角时如实登记该层缺项。覆盖或正负分布不足时停下并记录诊断。每头用固定种子和同一图序从头初始化，AdamW、批量 8、5 轮；等步数对照截取大组批序的前缀。为控制样本量比较，各学习性臂共享仅由 512 图小档计算的正类权重，负格数除以正格数，上限 20。128 图冒烟及 512 图单档回退各自计算。 |
| 检测与读出 | [读出实现](s0/readouts.py)在独立正常校准视角上分别冻结最大格 logit 和最高 1% 均值的阈值。按视角统计阈上报警、AP 和 AUROC。只用训练侧有标注视角的均值特征拟合固定词表线性探针。设计视角在与宿主相同的选集上核对象限和探针预测。缺词表覆盖时记缺测。见[接口、数值口径和登记要求](READOUTS.md)。 |

宿主为 Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5`，Real-IAD 修订为 `6713deac4c5fb286c2139b2d674258a25af5ddde`。本地静态核查 Transformers 4.49.0 的 `models/qwen2_vl/image_processing_qwen2_vl.py::Qwen2VLImageProcessor._preprocess` 中的 patch 扁平化顺序，以及 `models/qwen2_5_vl/modeling_qwen2_5_vl.py::Qwen2_5_VisionTransformerPretrainedModel.get_window_index` 和 `forward` 中的窗口索引与恢复。程序核对传入的修订字符串和特征约束，运行方须核验所加载的 checkpoint 文件和 Real-IAD 原件。[宿主锁](../E001-lightweight-routing/FALLBACK.md#单图工程回看) · [Real-IAD 访问核查](../../assets/REAL-IAD.md)

## 冻结清单、缓存与运行入口

[`records.py`](s0/records.py) 消费经过审核的 JSON 清单及预先登记的文件 SHA-256。路径从原件根目录解析，校验文件哈希并拒绝逃逸路径。清单须带固定发布证据，包含 24 个训练侧品类、6 个整类留出品类及原图、掩码、解码 RGB 指纹和实物分工。清单审核负责核实固定发布版、实物身份、同件、重编码近重复关系和可见性。入口以全分区已登记指纹及关联校验交叉分组，仅打开当前执行角色的原件。匹配后仅为训练角色写 BF16 行和 FP32 覆盖率的 Safetensors。每个缓存文件由完成清单按 SHA-256 锁定。训练启动和恢复重新核对所读原件。没有最终缓存清单的目录属于中断尝试。

宿主指纹核对 E001 的固定模型修订和 Python 实际解析到的 E007 `masked_forward`、`import_qwen`、`tensor_hash` 实现。摘要覆盖 E001 的 model、route、spec，E007 的 vision、features、common，E001 已核验的资产账，以及实际 Python、Torch、Transformers 和 CUDA 构建版本。源文件级哈希另随本轮 CPU 证据存档。

[`checkpoint.py`](s0/checkpoint.py) 原子写入按内容哈希定位的模型、AdamW 状态和已完成步数，独占更新最近检查点指针。每档训练前将实际样本、独立实物组、各品类可见性和正负格数写入运行身份。恢复比对原件、缓存、代码、宿主、批次和环境指纹，覆盖 Python、Torch 版本及提交、系统、已安装包摘要、CUDA/cuDNN、设备能力、线程数和数值后端选项。CLI 默认每 25 步及最后一步落盘。分段运行可用 `--stop-at` 指定本次停在既定计划中的哪一步。

[`e001.py`](s0/e001.py) 走 E001 的 `Host.prepare → Host.answer → Host.result`。同一张图的每个问题独立重跑完整视觉塔，检查跨问题的完整特征哈希和排序一致。每题输出 Full、1/3、1/8 三臂，后两臂将原顺序索引传给 E001 原位置收紧，只投影首答案位所需的最后位置。多选题最多 8 个新 ID，二元题最多 32 个新 ID。多选读出仅接受去空白后的单个合法字母。预测生成入口只读取设计组的原图和无答案题单，且只接收已完成并固定哈希的学习性检查点。封存复核和整类留出继续封存。非单 ID 选项的完整序列似然待接，实际生成仍留原串和 ID。同题三臂共享未压的视觉输出，每臂独立收紧、prefill 与解码，此入口用于配对质量。在线延迟须逐臂从原图重跑，涵盖选行开销。

### 清单字段

- 源清单顶层包括 `schema=e003-sources-v1`、`kind=real-iad-1024`、`dataset_revision`、`model_revision`、`release_evidence`、`training_categories`、`held_out`、`views`。每条视角包括 `view_id`、全局 `object_id`、`category`、`role`、`source_sha256`、`rgb_sha256`、`visibility`、`visibility_evidence`、`mask_sha256`、`image`、`mask`，可增加 `related_ids`。image 和 mask 使用相对原件根目录的路径。经核实可以无掩码时，mask 和 mask_sha256 同为 null。各角色合格视角必填 rgb_sha256，用 ASCII 的原生宽度、x、高度、换行后接 RGB 原始字节计算。保留源文件原有 SHA-256。解码像素发生变化的重编码或裁剪归组由源清单审核登记 related_ids。role 取 train、bank、calibration、design、confirmation、held-out。visibility 取 visible、normal、invisible、excluded。
- 设计题单顶层包括 `schema=e003-questions-v1`、`source_sha256`（源清单的 SHA-256）、`role=design`、`questions`。每题只含 `question_id`、`view_id`、`text`、`options`。同图题目相邻，顺序在冻结前确定。二元题用共用协议的原生提示和空选项数组。答案键在独立计分步骤使用。

### 登记后的执行命令

以下真实数据命令均为 `unverified`。需具备经审核的原件及清单、已核实的 E001 宿主环境和另行确认的运行范围。在 E003 目录初始化环境。用冻结登记表中的摘要设置 REAL_MANIFEST_SHA、DESIGN_QUESTIONS_SHA，用实际启用的单卡设置 RESERVED_GPU。所有衍生产物放在外部 S0_RUN_ROOT。

```bash
source ../E001-lightweight-routing/env.sh
cd ../E003-real-iad-scorer
export CUDA_VISIBLE_DEVICES="$RESERVED_GPU"
s0=("$PY" -m s0.cli --manifest "$REAL_MANIFEST" --manifest-sha256 "$REAL_MANIFEST_SHA" --data-root "$REAL_IAD_ROOT")
"${s0[@]}" cache --purpose learning --cache "$S0_RUN_ROOT/learning-cache"
"${s0[@]}" train --cache "$S0_RUN_ROOT/learning-cache" --cache-sha256 "$CACHE_SHA" --mode large --head pointwise --run "$S0_RUN_ROOT/large-pointwise"
"${s0[@]}" answer --questions "$DESIGN_QUESTIONS" --questions-sha256 "$DESIGN_QUESTIONS_SHA" --run "$S0_RUN_ROOT/large-pointwise" --run-sha256 "$RUN_SHA" --checkpoint-sha256 "$CHECKPOINT_SHA" --output "$S0_RUN_ROOT/design-pointwise.jsonl"
```

CACHE_SHA 取第一条命令的 `cache_sha256`。RUN_SHA 和 CHECKPOINT_SHA 取完成训练后返回的 `run_sha256` 和 `checkpoint_sha256`。学习性缓存保存大档完整样本。共同权重由小档另算。同一条训练命令加 `--resume` 可恢复中断，也可在第一次运行时使用 `--stop-at 25` 做分段。完整计划的批序应覆盖所有登记样本，少于一轮的短检查用 `--stop-at` 控制。128 图冒烟用 `--purpose smoke` 与 `--mode smoke`，另选缓存目录。配对学习性控制可取 `small`、`large`、`large-equal-steps`，为每个头与控制臂设置独立运行目录。若按计划在看分数前登记 512 图单档回退，缓存目的与训练模式均用 `small-only`。该档独立计算正类权重。

## CPU 核对证据

从 E003 目录运行以下已验证命令。Python 3.10.18、Torch 2.4.1+cu121、Transformers 4.49.0，CUDA 隐藏，数值库线程上限为 2。

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 ~/vtc-envs/block-local-official/s2prune/bin/python -m unittest discover -s tests -v
```

- [网格与对齐](tests/test_geometry.py)核对了实际处理器的 2×2 patch 次序和已安装 Qwen 的窗口索引函数。覆盖分数用独立的有理数积分互验，涵盖矩形、跨格、像素恰贴边和错误掩码。缓存入口通过临时文件校验、模拟视觉塔排列和故障钩子清理测试。
- [模型与读出](tests/test_head.py)核对三头参数数目、残差边界、硬软 BCE、有限差分梯度、冻结输入、并列次序、两档保留和简单视觉读出。
- [拆分与训练](tests/test_train.py)核对跨界实物和派生链拒绝、相同源图去重、嵌套、等步数、仅用训练格加权、脏缓存拒绝及一次优化器更新的重复性。测试构造的张量和临时光栅只用于断言。

首轮 21 项检查的 gpu41 原始日志目录为 `/home/zengzx/vtc-runs/efficient-industrial-vtc/E003/20261219T201107Z-gpu41-6acae1f8-7208-4c93-bb5e-a0d598d142b2`。本次核对开始时工作树 HEAD 为 `24ad5d7e65a52ee235d3001682ae0c3bb0e5ffff`，本次工作树源码以 `source-sha256.txt` 中逐文件哈希定位。

| 证据 | SHA-256 |
|---|---|
| `unittest.log` | `1146015ec389d0ae2791bc6ff3d49cca43ace6a2524fd849506e6c1416777c89` |
| `source-sha256.txt` | `26bd2ce66c32cdf85d99b96e685aab43824ebe3125a3d153c19f6fc7794e2c20` |
| `command.txt` | `c86a94059b2747f65a93868bdac4b46b6324dad88cd49f806a6ae23ccda79320` |
| `environment.txt` | `f8b93018e1d783dadf2ffa49c6d16679cd46a325ecb80bbf46ae9568de92e65e` |

接续实现后的 28 项检查通过。`test_runtime.py` 的 7 项附加测试核对缓存写读、防篡改和未完成清单，生产入口拒绝 CPU 夹具，设计题单拒绝真值和训练视角。CPU 中断恢复的每步损失与连续运行逐项相等，全部头参数逐元素相等。E001 联通测试调用原有 `Host.compact` 和 `Host.result`，以固定输出夹具核对 Full、192/72、跨题选集、位置哈希和严格答案解析。宿主准备与生成由测试夹具提供，7B 未加载。首次联通检查因夹具遗漏宿主 EOS 属性报错，补齐后复验通过。首次失败日志位于 `20261219T230405Z-gpu41-c69ab9c5-bbf2-40a2-aec1-3079e77d1b65/unittest.log`，SHA-256 为 `7790691982493e96a4695039c0920f0f300a0f10ba5cd9aa50faf2d1368f4413`。

接续实现的 28 项核对目录为 `/home/zengzx/vtc-runs/efficient-industrial-vtc/E003/20261219T230610Z-gpu41-110331a1-7431-443d-90e7-8e57c54b4dba`。工作树 HEAD 为 `c03a27506381ead6c009a40263dd960b86bf4806`，实际文件由 `source-sha256.txt` 定位。

| 证据 | SHA-256 |
|---|---|
| `unittest.log` | `dd98a443faa4a07ca9630b56d7b3e302b87f493617a5b5809065dd427d0ace57` |
| `source-sha256.txt` | `32124347449670b7992bc6d600bfa8008e3fe0d781328e035959c018a94ca1ec` |
| `command.txt` | `c86a94059b2747f65a93868bdac4b46b6324dad88cd49f806a6ae23ccda79320` |
| `environment.txt` | `21e95664b33612a2ac494b5ce2b7d7d2d2fcd8dfde14d6b087da35833bc649b8` |

## 采样公平性更正与复验

独立核查复现了旧策略的漏项。旧采样先按视角候选顺序选每件的第一张，24 类的对抗夹具能让 512 图档全部选到不可见视角，而 1,024 图档仍有可见异常。旧权重检查取大档掩码统计，小档可能通过正格检查后用全负标签完成训练。该链路只涉及测试夹具与静态逻辑，未产生 Real-IAD 结果。

修订先按各可用的品类与可见性层匹配不同实物，再从实际选中最少的层补足每档。各档的实际批序及完整样本满足品类、已有可见性和独立实物覆盖，并在优化前用自己的缓存检查正负格数。小档只读小档监督。学习性对照的共同权重冻结在小档，其他档各自记录分布。有可见性或独立实物缺额时在优化前返回具体出错分组。[公平性反例和断言](tests/test_train.py)

独立核查同样确认了仅改 PNG 元数据即可改变源文件哈希。修订把解码 RGB 指纹并入分组及同像素去重，并以原件解码和跨角色冲突反例复验。双三次缩放测试还覆盖了几何标签仍存在而低对比度像素差消失的情形。宿主指纹测试拒绝模型修订和 E007 实现被替换的情形。[网格反例](tests/test_geometry.py) · [宿主指纹核对](tests/test_runtime.py)

35 项回归 CPU 检查全部通过。gpu41 证据目录为 `/home/zengzx/vtc-runs/efficient-industrial-vtc/E003/20261219T231934Z-gpu41-1d61cef7-6324-4d11-a164-28cabcf7d8ab`，记录的 HEAD 为 `0b7fd06b87b8e0012f50263e1d24391fe01c3880`。

| 证据 | SHA-256 |
|---|---|
| `unittest.log` | `794bec49f7c8886ad3da3604fc8b0729b1180751b3e6670edf5bd9b20ed87c00` |
| `source-sha256.txt` | `ca633395187d863294bc556f5f4706b39e7cf974e593f46ecdeccbc4404fd460` |
| `host-source-sha256.txt` | `fdda9a7661ee9c7c653b88cb1fd1a7949aa81996602bc949ecaa7190f4637c0b` |
| `command.txt` | `c86a94059b2747f65a93868bdac4b46b6324dad88cd49f806a6ae23ccda79320` |
| `environment.txt` | `21e95664b33612a2ac494b5ce2b7d7d2d2fcd8dfde14d6b087da35833bc649b8` |

### 缓存入口复审

第一轮修订将正类权重参考改为小档，缓存入口仍按该参考取图，使学习性缓存缺少大档独有样本。直接经 CLI 参数解析进入缓存阶段的 CPU 反例复现了缺口。修订后入口用完整大档训练样本校验原件、提取并写索引。测试以真子集权重参考调用同一路径，通过落盘记录验证大档和等步数大档所需 ID 全部存在。[缓存入口反例](tests/test_runtime.py)

冻结训练组若只有经核实的正常与可见异常视角，可以进行 S0。训练清单继续覆盖可用组合，要求视角有正负两类、掩码缓存有正负格。各档运行身份的 `census.visibility_absent` 记录缺失的可见性层，未核实视角按剔除处理。回归测试核实两层配置可登记，并拒绝只有可见异常视角的配置。[可见性条件反例](tests/test_train.py)

复审起始失败日志位于 `20261219T232347Z-gpu41-8d3afdd0-6668-45e0-8e7f-657508444a07/unittest.log`，SHA-256 为 `2ec0edd1938e840d9bfa81660d8698e1840f90835ff4649ee87fe8a527d1150d`。修订后 37 项 CPU 测试通过，证据目录为 `/home/zengzx/vtc-runs/efficient-industrial-vtc/E003/20261219T232459Z-gpu41-0f10555c-cdd6-4329-b876-f29ab4f82243`，记录的 HEAD 为 `0b7fd06b87b8e0012f50263e1d24391fe01c3880`。

| 证据 | SHA-256 |
|---|---|
| `unittest.log` | `dab4c214f98f399ae3afd63f2a475b3e8a7eb98dcc5b7386dc20cfbe3f46c054` |
| `source-sha256.txt` | `6b6abd355faa385912220803f6c7d6d7fc4a636fbdd517e50a16c2a68c84df03` |
| `host-source-sha256.txt` | `fdda9a7661ee9c7c653b88cb1fd1a7949aa81996602bc949ecaa7190f4637c0b` |
| `command.txt` | `c86a94059b2747f65a93868bdac4b46b6324dad88cd49f806a6ae23ccda79320` |
| `environment.txt` | `21e95664b33612a2ac494b5ce2b7d7d2d2fcd8dfde14d6b087da35833bc649b8` |

恢复入口补查发现，AdamW 首次初始化可能向同进程导入路径追加 setuptools 内带的包目录，从而改变基于整条导入路径扫描的包清单。安装包指纹改按 Python 的系统 site-packages 与已启用的用户 site-packages 枚举。临时追加 vendored dist-info 后，CPU 回归确认恢复指纹一致。[环境指纹反例](tests/test_runtime.py)

恢复入口修订后 38 项 CPU 测试通过。证据目录为 `/home/zengzx/vtc-runs/efficient-industrial-vtc/E003/20261219T232630Z-gpu41-81291098-1b08-467a-b23c-be67b5ffb09c`，记录的 HEAD 为 `ce9d4601a2ab16498e34b6c2fda6bb14ddce92f6`。本次逐项复核上一轮宿主源码哈希，继续使用同一 CPU 环境。

| 证据 | SHA-256 |
|---|---|
| `unittest.log` | `1c0641cfd14417a4abcf2b67122a5cd54faffe193353f30374d3a1938bde2375` |
| `source-sha256.txt` | `74d399ded25ddfa12749b88a02697dbc2954ccf920fc7a112c9f118d5dcfbad8` |
| `host-source-recheck.txt` | `c3538c594f0fee925a88a7077cf63ee6a7536ea07745b181d4ee14931e6e153b` |
| `command.txt` | `c86a94059b2747f65a93868bdac4b46b6324dad88cd49f806a6ae23ccda79320` |

## 接续条件

Real-IAD 原件仍搁置。未来取得并核实相同发布版后，先按上述接口编制原件清单和题单，审计跨组实物与重编码关系，抽查原图、掩码和视觉行叠加。CPU 测试已覆盖缓存往返、恢复后参数一致与 E001 收紧。真实 128 图缓存冒烟、GPU 学习性、宿主生成、阈值、探针、问答迁移和在线计时均待验证。S1–S3 沿用 [E003 证据条件](PLAN.md) 和 [共用评测](../MLLM-EVALUATION.md)。

## 独立复审

2026-12-20，`verified` 限 CPU 实现和资料。复跑 38 项通过，14 个源码与测试文件、6 个实际宿主源文件及末轮证据摘要已逐件核查。独立对抗样例验证小档不再漏掉全部可见异常。4 张合成图、3 张权重统计图的缓存检查确认大档可读齐，在新进程及同一进程从一步恢复到两步均通过。这里只核对训练数据流和断点。原图在缩放后可能已经丢失信号，几何正格只能说明与原标注相交。

### 直接检测与线性探针复审

在[前一轮 38 项记录](results/runs/20261219T232918Z-gpu41-cac11f3efdb24533b8ac0879747d7f5d.json)上增加 [10 项回归](tests/test_readouts.py)。新增接口限训练、正常校准及设计视角。独立核查用合成视觉行和两条问题调用实际 `Host.compact`、`Host.result`，按 192 和 72 行分别对账，同一视角两题的选集和特征摘要一致。合成排序逐组与具有同分处理的独立 AP 和 AUROC 参照核对。这里的 7B 接口记录早于读出扩展，新增读出只在 CPU 上测试。

| 首版问题与影响 | 更正与验证范围 |
|---|---|
| 仅复算阈值不能察觉整套校准组被替换，设计集分数也可与登记值不同。 | 校准和设计清单分开登记。重新核对顺序、源、角色、可见性、宿主和检查点及两套产物的摘要。替换和篡改反例均被拒绝。摘要须来自独立可信记录。 |
| 不同精度的特征可能具有完全相同的字节。空选集、跨预算、缺宿主象限或改写探针也可能混入。 | 锁定 BF16、完整尺寸、原位选集与预算。设计读出和预测均核对最高格象限。标签证据、训练键和拟合系数逐项绑定。对抗夹具通过。 |
| 最高 1% 均值按输入精度舍入时可能抹平分差，宿主与独立读出也可能给出不同分数。 | 两条入口共用 `head.image_scores`。先取最高的格分，再以 FP64 累加。576 格里一格比 1 多一个 BF16 精度间隔、其他格均为 1 时，原均值为 1，修订为 1 + 1/768。另核对 FP32、小网格和恰等阈值。 |
| 直接解线性方程易在大幅度特征上丢失正则项。 | 正则系数固定为 1，截距免罚。改由薄 SVD 计算，±1e8 合成特征上拟合通过。 |

复验状态为 `verified`，限 CPU 实现。独立复跑 48 项通过。正负两种基线、BF16 与 FP32 两种精度在两问三档上均与独立算术参照和直接读出逐值吻合。探针使用训练侧额外标注，比较时需单列标注成本。几何标签、头部直接检测与 7B 的生成质量仍须用对应的真实证据分别判断。

### 直接读出的 7B 接续检查

2026-12-20 22:58（UTC+8），补做[合成图 7B 接口复验](../E001-lightweight-routing/CHECKS.md#接续检查直接读出)。三种头仍仅初始化。前 1% 格分的双精度均值、最大值和峰值象限均通过独立算术核验。18 组新旧记录中仅前 1% 均值有舍入差，选格与生成均未改变。线性探针仍只有 CPU 合成测试。此项不增加 S0 的实物样本或训练步数。
