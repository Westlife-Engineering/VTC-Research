# 工业视觉 Routing 的证据边界

实测为 local-measurement，研究建议为 workspace-inference。适用范围为 gpu41 上的两个冻结 Qwen2.5-VL-Instruct 检查点、指定提示、四库图像级任务和本机移植。第 11 节另含两项外部检测器及三项热图选点系统。分数差均在相同图像上配对。主比较见[工业结果](experiments/E003-industrial-quality/REPORT.md)与 [E006 对照](experiments/E006-diversity-anomaly-suppression/results/MATRIX.md)，本页不以单次最高点作选型依据。

## 1　ERC 的方向需要按宿主和任务复核

首语言块输出减输入的范数可以选中字符，也可能避开字符。在 1,662 张可核里程表图上，同样从 576 格取全局最高 192 格，7B 覆盖 84.33%，3B 仅 10.30%。相对同类型图独立配对的位置参照，两者分别高 37.95 pp 和低 25.76 pp。换成 MVTec，两者都高于参照。3B 的里程表整串从 D 的 201 个降到 54 个，损失 156 个、救回 9 个。7B 则从 135 到 145。跨宿主差包含模型和表示变化，不能仅归因于参数量。见[同位置复核](experiments/E003-industrial-quality/results/diagnostics/erc_alignment.csv)与[同图比较](experiments/E003-industrial-quality/PAIRED.md)。

**启示**　在新宿主上先用开发样本判断高分是否指向任务证据，还要验证正常件会不会占用过多名额。固定阈值、直接反转 ERC、仅凭分数分布变化切路由，均缺少泛化证据。

## 2　区域配额、区内分散和代表质量是三个问题

7B 的 C 相比 B，在四库把目标面积覆盖提高 14.36–32.41 pp。TRODO 多答对 26 张，KSDD2 却少检出 6 张、少误报 14 张。相对同配额的 L，强制子格分散在四库的主指标点估计均为负，区间均含零。保持相同子格后用 ERC 代替随机代表，TRODO、MVTec、VisA 的主指标分别高 0.84、1.27、1.74 pp。固定文本权重 Q−N 在 TRODO 提高覆盖 6.42 pp，整串却救回 18、丢 45。见[三个随机种子和预算对照](experiments/E003-industrial-quality/EXTENSIONS.md)、[两向转移](experiments/E003-industrial-quality/results/diagnostics/evidence_moves.csv)和[同图多问](experiments/E001-qwen-public-replay/REPORT.md)。

**启示**　先控制空间分配，再检验区内连续性和代表选择。保留无条件视觉对照。工业固定问法只支持对这条指令的结论。公开 OCRBench 的 Q 移植仍有[论文分差](experiments/E002-qwen-ocrbench/REPORT.md)，无法据此否定作者实现。

## 3　里程表要先验证输出契约

7B D 在无点的 1,470 张图中只给出 103 个有效整数串，3B D 给出 156 个。7B 的 329 张输出只比金标多一个末尾点，主评仍计错。7B C 有 1,286 张图的每个字符框都至少与一个被选格相交，其中只有 117 张整串正确。开发集即使按真值换入最多八格，C 也只答对 3/47，随机换点为 4/47。前导零和表型、小数点和表型高度相关，无法从这些分组推断单个符号的独立难度。见[输出层次](experiments/E003-industrial-quality/results/diagnostics/form_compatibility.csv)、[干预](experiments/E003-industrial-quality/DEVELOPMENT.md)及[失败例](experiments/E003-industrial-quality/CASES.md)。

**启示**　先在新开发集对比是否明确要求“仅当表上有点才输出点”，保持逐字符严格判分。原试验没有更改提示，也不能从事后格式分解估计更换提示的收益。

## 4　缺陷的排序收益可能被报警阈值抵消

7B KSDD2 的 C−B AUROC 为 +2.72 pp [0.49, 4.89]，库内五对同时区间为 [−0.28, 5.71]。C 和 B 的校准误报是 41/1,668 与 82/1,668。两者阈值处的同分样本量不同。固定阈值重采时，测试误报差 −1.57 pp [−2.67, −0.45]，同时重采校准图后区间扩大到 [−2.50, 2.34]。7B VisA 微小缺陷的 722 张中，D 与全部八个主选点方法共同漏掉 334 张。其中 108 张至少有一种压缩方法单独保留了所有目标格。即使把两个宿主的 18 种决定都算上，仍有 249 张共同漏检。见[切换上限](experiments/E003-industrial-quality/REPORT.md#switching)、[校准边界](experiments/E003-industrial-quality/results/diagnostics/calibration_ties.csv)、[测试报警](experiments/E003-industrial-quality/results/7B/KSDD2/paired.csv)及[共同错误](experiments/E003-industrial-quality/results/diagnostics/common_errors.csv)。

**启示**　把得分精度、同分和阈值校准纳入系统设计。显示排序、实际误报、异常召回与重新校准的不确定性。对所有路由共同漏掉的微小缺陷，还需验证几何和更早的局部读出。

## 5　重点块优先级高于默认更换余块编码

7B KSDD2 从哈希选块改成 Laplacian 选块，Pooling 和 DCT 各提高 AUROC 6.57 和 6.11 pp，检出次数却分别净少 1 和 2。固定 Laplacian 选区后换 DCT，四库主指标差的区间均含零。VisA 同一条件下，DCT 新增 61 次漏检，挽回 26 次。只换 9×9 配额信号时，指定高频占比在四库均低于原 Laplacian。见[固定选区、差中差和压力档](experiments/E003-industrial-quality/EXTENSIONS.md)。

**启示**　保留均值汇聚与灰度方差作为廉价基线。上述实验只涉及四格低频逆变换和预设频带，不能外推到全部频域方法。

## 6　可用来支付路由的时间因模型而异

以单卡 B1 BF16 eager 的自然读数为例。7B 的 Q 路由平均多用 55.13 ms，预填充与投影平均省 91.60 ms。换成 3B，前者仍是 55.46 ms，后者缩至 40.71 ms。同卡无钩子的首词中位数比从 0.921 升至 1.036。7B C 的提示 KV 从 33.74 减到 12.74 MiB，全程显存分配峰值仍为 16.36 GiB。3B C 的全程均值少用 26.45 ms，同图同轮对称分解的长度项为 −17.02 ms。见[同卡实测与边界](experiments/E004-deployment-cost/REPORT.md)、[分段差](experiments/E004-deployment-cost/results/decomposition.csv)和[生成长度拆解](experiments/E004-deployment-cost/results/length_effects.csv)。

7B 的 616² 输入保留 484 行。按各自同卡 D 归一化，其首词中位数与 192 行的 C 相差不到 1%。C 相对它的 AUROC 在 MVTec 高 2.25 pp [0.28, 4.41]，VisA 低 2.67 pp [−4.85, −0.44]。TRODO 的整串差 +0.42 pp [−0.70, 1.53]，数值率却低 7.70 pp [−9.89, −5.68]。Q 的相邻分辨率均未进入 ±5% 的首词容差。见[按库等时对照](experiments/E004-deployment-cost/results/equal_time.csv)。

**启示**　保留缩图、全局排序和完整输入，按目标宿主、后端和任务决定是否值得付出路由成本。报警任务优先看候选分数可用时间、误报和漏检。读数还要看同长度全程与逐字符质量。KV 和通用任务分数都不能单独决定部署。

## 7　注意力后端会影响方法归因和报警决策

OCRBench 上，同一套 7B 共同宿主只换注意力实现，完整输入从 755 到 840，挽回 90 题、新丢 5 题。与论文的差距由 108 分缩至 23 分。两个预算的 CDPruner 移植仍低于论文 170、223 分。四种压缩配置相对本后端完整输入的损失均扩大了，绝对分数提高和方法效果改善需要分开判断。见[后端配对](experiments/E002-qwen-ocrbench/results/attention_shift.csv)与[公开工作点](experiments/E002-qwen-ocrbench/REPORT.md)。

[工业后端补测](experiments/E004-deployment-cost/BACKEND.md)在原测试集上比较两套推理实现。7B 完整输入的 TRODO 整串正确率从 8.12% 降到 3.37%，数值命中率却从 24.69% 升到 44.27%。丢失的 83 个正确整串中有 71 个数值仍对。这会影响对配额的判断。C−B 的整串增益由 +1.56 变成 +0.18 pp，差中差 −1.38 pp [−2.16, −0.61]。两种后端的 Q−N 整串差都为负。见 [7B 质量](experiments/E004-deployment-cost/results/sdpa/7B/quality.csv)和[受控差与差中差](experiments/E004-deployment-cost/results/sdpa/robustness/contrasts.csv)。这些是配对探索，重复使用的图像不能当作另一批验证样本。

[拆开视觉与语言注意力](experiments/E004-deployment-cost/results/sdpa/diagnostics/contrasts.csv)后，7B 完整输入只改语言侧时，TRODO 数值提高 19.63 pp [17.78, 21.45]，整串退步 4.75 pp [3.73, 5.86]。只改视觉侧，数值差为 −0.57 pp [−2.55, 1.26]，仍有 110 张改对、121 张改错。KSDD2 只改语言侧的 AUROC 提高 5.83 pp [3.96, 7.90]，只改视觉侧变化 −0.43 pp [−1.77, 0.87]。均以双侧 eager 为参照。语言侧在此包含预填充及解码。KSDD2 的候选分数已在首词位置得到，TRODO 的生成变化还涉及逐词输出，不能归因于同一层。关于显式与隐式掩码，见[原生对照](experiments/E004-deployment-cost/results/sdpa/diagnostics/native.csv)。

KSDD2 的 7B D 由 eager 切至 SDPA，AUROC 增加 5.83 pp。若沿用旧阈值，检出从 36/110 降为 13/110，重新校准后则为 55/110。相应误报依次为 33/894、1/894、45/894。仅舍入最后一个阈值也会使同分的 12 张测试图转为报警。联合重抽正常校准组和测试组后，重校准相对原 eager 的召回差区间为 [8.16, 27.43] pp，误报率差区间为 [−0.69, 3.25] pp。后者方向仍不确定。见[敏感性检查](experiments/E004-deployment-cost/results/sdpa/calibration/calibration_intervals.csv)。[无损阈值及其复验](REPRODUCE.md#完整精度复用报警阈值)覆盖两个后端共 1,628 个阈值，原始逐图决定均可重建。

在 VisA 的 722 张微小缺陷图中，原 18 种决定全漏的 249 张，仍有 221 张在 13 个追加配置中全部未检出。只比较双方都测的 13 项，任一路检出率变化 −0.83 pp [−3.20, 1.47]。换后端没有消除共同漏检现象。

**启示**　先固定部署后端、输出要求、阈值精度与同分规则，再调路由。上线前用同一后端的新正常件校准，分开验收严格读数和数值。后端迁移时，按同图复核双向错误，确认误报约束后再谈缺陷收益。

## 8　微小缺陷中，保留目标格和读出缺陷需要分别验证

VisA 的 249 张共同漏检图中，每图都有一种 192 行的选择能覆盖至少一半掩码面积，91 张至少有一个选择能保留全部相交格。最后一项在 pcb1 是 5/46，在 pcb3 是 18/24。即使再看 13 个 SDPA 决定，仍有 82 张同时满足原路由完整保留目标格、31 个决定全部漏检。将 18 路报警取并，正常件中误报达到 267/962，7B D 单路为 50/962。此处只描述各自校准的单臂判决，未测联合推理。见[分产品统计](experiments/E004-deployment-cost/results/sdpa/micro/by_product.csv)和[覆盖拆解](experiments/E004-deployment-cost/results/sdpa/micro/arms.csv)。

同一产品内，一个至少有一路检出的微小缺陷与一个全漏的微小缺陷配对。同分记半次，前者面积更大的比例为 51.96% [46.85%, 57.43%]。换成局部灰度对比度后是 58.46% [53.16%, 63.73%]，将全部 117,777 对合在一起（含同类）则为 48.01% [43.66%, 52.78%]。这项事后分析包含 9,532 个同类图像对，每对等权。区间按图像组重抽。真值几何和对比度都不能直接用于上线。见[比较规程](experiments/E004-deployment-cost/target_coverage.py)和[各项区间](experiments/E004-deployment-cost/results/sdpa/micro/separation.csv)。

**启示**　把“同一批图上目标格不全”和“保留格已全仍答错”分开追踪。前者值得试局部连续选区，后者更需要检查输入缩放、邻域、表征和判分。下一轮把产品类型、对比度和正常件纹理列为预先定义的切片，用相同资源下的随机裁剪排除仅仅多算一次带来的收益。

## 9　用目标后端验收短请求与长输出

在 3B 上，GPU 低利用率主要出现在长输出的逐词阶段。两种任务合计、包括完整输入和同卡候选，固定 64 个 ID 的请求内平均活动比例为 eager 41.3%、SDPA 42.2%。只比较相同任务、相同物理卡的 D，8 个匹配组的全程中位数再取中位数为 2,692 和 2,436 ms。8 组均变快，只有缺陷 4 组的输出 ID 全部相同。独立的[内核检查](experiments/E004-deployment-cost/results/sdpa/profile/stages.csv)显示 3B 仍要逐词调度 36 个语言块，切到 SDPA 后三个后续 ID 的语言注意力派发了 108 次 Flash 调用，视觉塔则采用数学路径。

除去本项目其他 GPU 作业后，卡 4 在同一 3B 缺陷请求上固定输出 64 个 ID，连续采样的活动比例仍只有 41.0% 和 41.6%。但 SDPA 的 C/D 自然判分时间比从 0.9803 变成 0.9913，固定 64 的 C/D 全程比从 0.9966 变成 1.0006。时段和热历史仍有差异。见[主机调度边界](experiments/E004-deployment-cost/BACKEND.md#host)、[逐项时间](experiments/E004-deployment-cost/results/sdpa/concurrency/effects.csv)和[匹配设备](experiments/E004-deployment-cost/results/sdpa/same_card.csv)。

**启示**　部署评估优先用目标环境的 SDPA 重新跑同图质量与时间。3B 读数的 C 在 SDPA 下仅净省约 4 ms 的分段成本，Q 耗时超过所省时间，先检查选点搬运和同步。7B 的 C 在 SDPA 下读数首词省 13.1%，固定 64 的全程只省 2.7%。短报警与长转录应分开做成本约束。按[实测前沿](experiments/E004-deployment-cost/results/sdpa/compare.html)筛查候选后，还应在实际框架与并发下复核小幅优势。

## 10　正常参照有助定位，邻近异常格不能普遍视为冗余

[E005](experiments/E005-divprune-anomaly-routing/REPORT.md) 固定 7B SDPA、直接缩放 672² 和 192 个视觉 token。在 VisA 的 722 张微小缺陷图中，动态抑制与同权静态加权各有 709 张至少选到一格目标，共同命中 698 张。选全相交格的图数从静态的 284 降至动态的 87。实际报警救回 26 张、丢失 51 张，召回差 −3.46 个百分点，重校准的 95% 区间为 [−5.96, −0.14]。正常图少误报 5/962。两臂同时全选的 83 张中，仍有 32 张共同漏报。[配对区间](experiments/E005-divprune-anomaly-routing/results/intervals.csv) · [交叉计数](experiments/E005-divprune-anomaly-routing/results/retention_pairs.csv)

**启示**　在固定预算下优先验证是否应保留同一小区域内的相邻格。简单的异常优先选择在本批比 DivPrune 净多检出 30 张，用测试正常分数插值到相同 5% 误报率时，召回差的区间仍跨零。先用独立批次确认正常先验，再判断是否值得改变局部配额或读出。覆盖和决定共变，现有数据不足以给出因果解释。[补充对照](experiments/E005-divprune-anomaly-routing/results/paired_checks.csv)

## 11　残差方向值得复验，提升定位不能保证报警

[E006](experiments/E006-diversity-anomaly-suppression/REPORT.md) 的 46 个参数配置中，只有 D1 残差方向有相邻两档通过 VisA 主筛查。5 和 10 个正常近邻分别检出 286、288 张微小缺陷，误报 57、52 张。10 近邻对 ST 救回 33 张、丢失 20 张，净增 13 张的逐项 95% 区间为 [−13, 26.025]。去掉 candle 后与 AN 检出数相同。MVTec AD 上，10 近邻比 ST 多检出 11 张 [−3, 17]，5 近邻只多 3 张 [−5, 11]。测试参与过选题，未经独立批次复验。[全参数对照](experiments/E006-diversity-anomaly-suppression/results/MATRIX.md) · [配对区间](experiments/E006-diversity-anomaly-suppression/results/paired_intervals.csv)

在同一批 722 张 VisA 微小图上，AN16 比 ST 多 198 张选全相交格，只多报警 2 张。AP192 在 AN16 的信号上加参考相似性权重，选全图少 29 张，实际多检出 22 张，按 5% 测试误报率插值时顺序反转。外部系统中，AnomalyDINO672 直接检测为 359 张，DINO192 用同源热图选原 Qwen 行则为 285 张，后者有 311 张选全仍漏报。外部骨干和读出属于系统对照。[覆盖与报警](experiments/E006-diversity-anomaly-suppression/results/mechanisms/localization_to_alarm.csv) · [工作点](experiments/E006-diversity-anomaly-suppression/results/statistics/interpolation.csv)

**启示**　复验时同时固定产品、批次、正常库、入口预算、比较对象和阈值规则。保留纯异常选点、参考加权和专家直接检测，逐图区分信号排序、选中范围和实际报警。当前证据不足以主张同宿主或工业检测领先。

## 12　按图选路从 1/2 到 1/12 读数不掉，对论文基线的优势随压缩比拉开

[E008](experiments/E008-native-compression-ratios/results/REPORT.md) 在原始分辨率下把每图保留的行数从 round(N/3) 扩成 round(N/2) 到 round(N/12)，同一批图、同一阈值规则，未调参。VisA 上首选路由 P61_160510 的微小检出在 1/2–1/12 各档为 350–369 张，没有随压缩比下降，每一档都高于全量输入 D（309）和全部论文基线，区间不含 0；宏 AUROC 从 84.63 升到 87.16。论文基线随压缩比加大掉得快：Random 从 258 张掉到 137 张，Token norm 从 286 掉到 215，SETS 从 314 掉到 283。对读数最高的自家固定动作（1/2 是 AN，1/3 起是 AP192）的优势在 1/2–1/4 为 +27–+36（区间不含 0），1/5 起为 +8–+15（区间含 0）；AP192 自己的微小检出同期从 308 张涨到 361 张。MVTec AD 上首选路由的微小检出 72–82 张，与 D（73）相当（差 −1 到 +9，只有 1/8 一档区间不含 0）；对读数最高的论文基线，1/2–1/5 分不出高下，1/8、1/12 高 +14、+13（区间不含 0）；1/4 一档误报比 D 多 14 张（区间不含 0）。两个库上其余 6 条路由对首选路由的微小检出差，各档区间都含 0。[各档读数](experiments/E008-native-compression-ratios/results/curve.csv) · [配对区间](experiments/E008-native-compression-ratios/results/intervals.csv)

**启示**　两个库上按图选路的微小检出都不随压缩比变差，压缩越狠，相对论文基线的优势越大；优势的大小因库而异，在 MVTec AD 上要到 1/8 才显出来，并且带着误报略多的代价。压缩省下的只有语言读出：VisA 上单次读出从 1/2 的 0.250 秒降到 1/12 的 0.068 秒，全量输入是 0.501 秒，而视觉塔每张图 1.30 秒、不随压缩比变；计时不是端到端时延。672² 上，[E006 的效率补测](experiments/E006-diversity-anomaly-suppression/efficiency/REPORT.md)量到同一策略的路由耗时 128.6 ms、超过语言侧省下的 68.0 ms，判分中位数多 49.9 ms；原始分辨率下路由本身的代价没有量。要回答“压缩比取多少”，还需在未参与挑选的图上核对，并把误报和时间的代价一起算。论文基线都是本机移植，Random、Uniform、Token norm、DivPrune、FastV 不用产品正常库，它们与路由的差别里混着这一因素。读数恰好在阈值那一点上的图报不报警由末位的浮点噪声决定，首选路由微小检出里这一项折合标准差为 1.4–2.3 张（VisA）、0.0–1.0 张（MVTec AD），配对区间不含这一项。全表 17,090 个配对区间没有做多重比较的校正，单个带星号的格子不足为凭。
