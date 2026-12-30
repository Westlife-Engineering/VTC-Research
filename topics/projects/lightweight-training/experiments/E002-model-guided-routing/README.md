---
experiment_id: E002
topic_id: lightweight-training
title: 从 AD-Copilot 反推工业视觉 Routing
stage: Tier 3 · 深入试验与自主补查完成
finding: 180 对发现池完成，AD 选区迁移未稳定优于 Global，真实参考优势在区内置换后仍在
next_step: 本地结合发现池结果决定 Routing 方向和复查组启用条件
---

# E002 · 从 AD-Copilot 反推工业视觉 Routing

[首轮计时](REPORT.md) · [计划与下一步](PLAN.md) · [运行手册](RUNBOOK.md) · [配置](pilot.json) · [论文与旧实验](../../literature/industrial-feature-relations.md) · [E001 原设想](../E001-routing-adaptation/ROUTING.md#从工业模型学习选区) · [状态](../../STATUS.md)

## 2026-12-30 · 从机制到 Routing

**从[跨实验综合与设计建议](ROUTING.md)开始读。** 研究对象是 AD-Copilot 在什么情况下读哪些特征、哪些特征必须一起出现，以及只给原生 Qwen 一张正常图时能保留哪些关系。页首实验登记的 180 对属于父实验。增量另取了 2,160 对不同工件，限原 18 个训练发现品类。最后一组在其中的 X 上做配对干预，不增抽。正式复查组仍封存。

| 想核查什么 | 结果与实物例 | 判据、程序和复核 |
|---|---|---|
| 第一次跨窗、正常图内的交流、两图间隔和首层对应 | [最后一组报告](REPORT-RESUME.md) · [切换 AD、Qwen 和两套支持](results/continuation/readout.html) · [证据目录](results/continuation/README.md) | [续接与最后讨论](RESUME.md) · [复核手册](RUNBOOK-RESUME.md) |
| 外围的因果作用、正常选择、原生 88 和 28 行方案 | [增量报告](REPORT-INCREMENT.md) · [逐件看外围和选格](results/increment/windows.html) · [对照报警和早退](results/increment/compare.html) · [证据目录](results/increment/README.md) | [判据与更正](INCREMENT.md) · [增量复核手册](RUNBOOK-INCREMENT.md) · [代码索引](INDEX-INCREMENT.md) |

**设计取舍。** 先保留本件的疑点真格，让它们读取已经包含前面正常格信息的同机位参照。需要隔离正常端的作用时，固定同一批 12 格，只改正常侧 16 与 64 池。需要比较 88 行方案时，64 池加 H24 的 24 格在分批重标检出和类型上占优，16 池加 Global 72 在异常方位上更好。尚未确定跨产品部署规则。

原始预测和模型留在 gpu41。首轮与深入实验保留各自口径。最后一波已释放 0–7 自有占位，见[资源账](RUNBOOK-RESUME.md#最终资源账)。E001 独立进行。

[深入试验报告](REPORT-DEEP.md) · [集中讨论与补实验](BRAINSTORM.md) · [首轮计时](REPORT.md)

## 资源清单

| 资产 | 固定版本 | 核查范围 |
|---|---|---|
| [jiang-cc/AD-Copilot 普通版](https://huggingface.co/jiang-cc/AD-Copilot/tree/0081f9363ad871e84475a250cf371cf4b1e53c42) | `0081f9363ad871e84475a250cf371cf4b1e53c42` | 完整模型快照含处理器、配置、分词器和自定义源码。核对比较行的位置编码 |
| [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5) | `cc594898137f460bfe9f0759e9844b3ce807cfb5` | 优先核对 [GPU41 旧目录](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/RUNBOOK.md#L10)，复用完整快照 |
| [Real-IAD 与划分依据](../../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/DATA.md) | `6713deac4c5fb286c2139b2d674258a25af5ddde` | 只查现有图片、掩码、工件目录和角色清单，核对 [历史训练池](../../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/results/DATA.md) |

这份表起于首轮静态准备。实跑沿用上表版本。文献 partial，模型执行路径 core-path-verified，gpu41 资源 ready，执行 small-scale-eval-done，最近运行 passed。仅限训练发现池。运行状态、命令和失败尝试见[各次登记](results/runs/)、[增量复核手册](RUNBOOK-INCREMENT.md)和[最后一组复核](RUNBOOK-RESUME.md)。

## 比较支路核对

[AD-Copilot v2 §IV-B、表 I](https://arxiv.org/html/2603.13779v2#S4.SS2)与[官方实现](https://huggingface.co/jiang-cc/AD-Copilot/blob/0081f9363ad871e84475a250cf371cf4b1e53c42/modeling_ad_copilot.py)（上表修订，2026-12-28 核读）。按 `ADCopilotCompareVisualEncoder.forward` 核对顺序。每次仅一对等尺寸图，首图自比，第二图对首图。取 `_encoder_forward` 的第二图有效输出作空间诊断，按 `ADCopilotVisionTransformerPretrainedModel.forward` 逆排分组。原始 merger 已还原顺序。汇聚后的可学习查询没有逐格坐标。

自比臂保留参考和待检原图，另算待检自比的比较输出，在 `ADCopilotVLModel.get_image_features` 拼接处仅替换第二组比较行。核对槽位、掩码、M-RoPE、图像指纹与实际输入行数。原值回放和开启注意力采集前后分别核对首选项和数值偏差。若后端变化引发改答，统一后端重跑对应对照。错位参考另列敏感性检查。

## 怎样生成首轮样本

**只做真实图重组、制题和抽查。** 现有标注足够支撑有无、类型和象限题。首轮无需另找数据、造图、手填真值或训练。以下数目为上限和设计选择，实数以冻结清单为准。

1. **查目录。** 在 `~/vtc-runs/efficient-industrial-vtc/E003/real-s0/data/` 核对 [E003 已登记摘要](../../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/results/DATA.md#原始证据)。验 `lock.json`、`catalog.jsonl`、关联文件与版本。只取目录内 `role=train`，与锁内 24 个训练品类交叉核验。历史共 18,499 件，含部分不可用视角。[`splits.json.train`](../../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/realiad/freeze.py#L320) 仅索引旧 S0 的 4,096 个视角，只标曝光。开发、校准、bank、封存、原六个整类留出、隔离件、MMAD 及四母库一律不用。
2. **分品类。** 用 [hash_order](../../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/s0/manifest.py#L160) 排序，种子 42，域 `e002-product`，文本为原品类名。按[旧表的 24 个品类](../../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/results/s0/paired_category_visible.csv)重算，前 18 类见 [pilot.json](pilot.json)。后 6 类 plastic_nut、toy_brick、sim_card_set、switch、plastic_plug、pcb 仅预留，不抽图。它们用于以后检验 E002 规则跨品迁移。AD-Copilot 训练涉及 Real-IAD，历史曝光未知。
3. **分实物。** 按 `object_id` 核 C1–C5，按 `group_id` 整组隔离重复件和全部视角。排除混合正常与异常的组，核源字节与 RGB 指纹无交叉。每个发现品类先从五视角全部核准正常的组中，按 `e002-support` 对 group_id 排序，先后锁两组 R1、R2，各取组内字典序首件。两组完全退出查询池。每次只用同机位一张支持，每机位 1-shot。缺 R1 则该品缺测，缺 R2 只跳过换支持。其余组分正常件和异常件，各按 `e002-reserve` 对 group_id 排序，前 ⌊组数/5⌋ 封作同品复查。只读取划分所需元数据，复查组不提图、不算特征。
4. **配对。** 从其余组取一件 `normal` 和一件 `visible`，同品同机位，不同组。每组只出一张查询。异常件的不可见视角、被剔除视角均跳过。参考[配对容量](../../../efficient-industrial-vtc/experiments/E002-defect-context/diagnostics/cohort.py#L80)先保证每品可取对数，最多 2 对。每组每机位每面积档按 `e002-view` 对视角 ID 排序取首张。逐对选择时，保证剩余容量足够，按已选异常面积档次数、已选机位次数、pair_id 升序取下一对。微小指原图前景占比小于 0.25%，其余归一档。pair_id 取 `e002-pair` 域对 `[异常视角ID, 正常视角ID]` 的哈希十六进制串。小批按品类顺序取前 4 个有配对品类各首对。样本不够则报告缺额，任何角色排除都先硬过滤。
5. **提图与质检。** 用 [locked_rows、originals](../../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/realiad/materialize.py) 验选中视角，按需提取 JPEG 与 PNG，复核源文件、解码 RGB 和掩码。仅有解压目录时沿用相同校验，另记路径映射。按原分辨率灰度大于零解码掩码，异常标签空掩码剔除。执行端查看小批的正常、异常、支持与前景叠图，核同机位、近重复、翻转、偏移和 24×24 网格。可疑重复先隔离，按原顺序补位，记录原因。首个模型输出前写定清单和哈希。
6. **制题。** 借 [labels、quadrant、固定英文题面和菜单](../../../efficient-industrial-vtc/experiments/E002-defect-context/diagnostics/questions.py)。按 `role=train` 重写[旧冲突检查](../../../efficient-industrial-vtc/experiments/E002-defect-context/diagnostics/cohort.py#L366)，扫描入选工件组的全部视角。任一行带 `filename_code` 冲突记录，或目录与各视角有效缺陷码合计超过一种，就跳过该组类型题。正常件三题分别为 No、无缺陷、无缺陷。异常件有无题为 Yes，八类码冲突跳过类型题，最大象限唯一且占前景至少 60% 才出位置题。未出题只影响本字段。按品类、机位、缺陷码、面积档、真值、正确项字母统计覆盖，注明缺项。

## 题面与评分

- 单轮输入为正常支持、待检图、配置中的英文前缀、换行、对应题面。每问独立。类型和象限含无缺陷项，分别 9 和 5 个选项。按 `e002-menu` 域对 `[pair_id, 题型, 语义选项ID]` 排序后顺排 A 起的字母。同对共享菜单，按各图真值映射字母。选项顺序与真值独立。旧 `make_questions` 的逐图排法和旧单图请求都要改。模型仅接触图像与题面。严禁将路径、掩码、答案、类别码或对侧作答用于选点。
- 按模型自带模板加入生成提示，固定模板版本，记录分词与图槽差异，各臂语义和文字一致。贪心生成一次。沿用[严格解析](../../../efficient-industrial-vtc/experiments/E002-defect-context/diagnostics/analysis.py#L176)，截去两端空白，二元题只认大小写无关的 Yes 或 No，选择题只认菜单内单个大写字母。上限分别 32、8 个新 token。仅复用解析规则，跳过旧评分器强制要求校准阈值的分支。无效生成计错，工程失败单列缺测。候选分数须核对答案在首答位置的分词，非单 token 用完整候选条件对数概率，分开记录。
- 首先报正常件答 Yes、可见异常件答 No 各占本侧全部有无题的比例。另报各侧无效率及含无效的失败率。类型、象限按有效题分别统计，两项均有真值的视角才进两问均对率。保留[无缺陷、具体正确、具体错误与无效的转移](../../../efficient-industrial-vtc/experiments/E002-defect-context/CHOICES.md#L23)。另对全部对应可判的可见件，从候选分数排除无缺陷项后看真值排名。分差取正确项减最强其他项，只用于事后分析。
- 逐图逐题记录救回、丢失、都对、都错。正常纹理误报、微小漏检或错类、缺件或错位允许重叠。QS 可据标注归缺件，纹理成因与错位须核图，未知单列。对照件与失败件一起保存。小批同题仅换 R2 或仅把菜单语义循环左移一位并重映射真值，按配置逐臂重算，保留 R1 原题主结果。
- **种子。** 一次主抽样，固定 42。哈希以 UTF-8 编码 `seed/domain/text`，域内复合 ID 用紧凑 JSON 字符串数组编码，UTF-8 不转义。随机对照按 `e002-control`、样本、干预名和行号排序，从目标外无放回抽等量。主表无训练与随机解码。若同配置原值复跑改答，先查后端、并列分数、位置和缓存，保留复跑记录。换支持、换序和重试均不增加独立件数。

## 模型与干预验收

1. **实际输入。** RGB 双三次缩放至 672²，各自核对处理器、像素摘要、网格 `[1,48,48]`、冻结权重、BF16、B1、eval、位置和因果掩码。首选 SDPA。优先同后端提取指定注意力行，需换后端时给干预组补同后端基线。禁用训练与量化。[AD-Copilot](https://huggingface.co/jiang-cc/AD-Copilot/blob/0081f9363ad871e84475a250cf371cf4b1e53c42/config.json) 和 [Qwen 的配置](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/config.json)运行前核对 32 个视觉块、全注意力零基索引 7、15、23、31 和 28 层语言模型。计划层号从 1 起。
2. **位置。** 参照 [E001 的接口](../E001-routing-adaptation/ROUTING.md#b0--让选区真正进入模型)，用显式行号探针验证每图 576 格与 2×2 子块的双向映射。待检和参考分槽核位置、序列、分隔符与实际行数。16 行参考为均分 4×4 区，每区 6×6 原生行均值，取该区首格位置。待检保留原值，按原坐标顺序送入，文字位置不动。原生双全图恒等回放必须成立。固定索引改值时验证输入确实变化。
3. **选格。** ViT 用[E001 局部偏离](../E001-routing-adaptation/ROUTING.md#共用偏离图与诊断)，各子块在 R1 对应格及相邻八格的全部子块中找最大余弦，相似度转为距离后取四子块最大。记录最偏离子块的前五邻居。merger 和拼接向量在同一 3×3 邻域按格匹配。比较信号取同一待检图配对与自比汇聚前输出的逐子块余弦距离，四取最大。排名统一 FP32，降序同分用原行号。DIV 沿用原法。检查 72 个行号唯一、范围正确、无参考越界。复测 R2 时替换全部依赖 R1 的量。
4. **语言读出。** 首答预测位置是生成前最后一个有效提示位置。按两图的原始行、比较行分别记录注意力总量与每行均值，按头、层和指定文本跨度平均。选区只排待检原始行。屏蔽在 softmax 前按目标边执行，保持其余因果约束，格子固定取未干预时首答预测位 8–21 层的排名，每臂清空缓存后重新 prefill，仅在 prefill 阶段改动。先验同后端零屏蔽回放。保存文字跨度和实际被挡的边。梯度单独开启，冻结参数，按首选候选的对数概率对 LLM 入口待检原始行求导，逐行取梯度与输入向量内积，保留符号并按绝对值排序。
5. **验收。** 在小批比原始前向、恒等回放和开启采集的首答、候选分数及最大数值差。用未改动同后端重复作参照。核对原值、零替换、全替换、逆排、窗口外区域及随机格数量。映射失败暂停对应空间解释，保留可验的整机读数。缺测不能填成零。按 `view_id × question_id × arm × variant` 校验分片、重复和缺失。

## 运行与留档

执行前先经 GitHub 确认 E002 已登记到共享基线，核对工作树、分支、HEAD、差异与执行授权。GPU41 复用已下载的普通版，目录为 `~/vtc-assets/models-by-rev/jiang-cc/AD-Copilot/0081f9363ad871e84475a250cf371cf4b1e53c42/`。独立工作树与独立输出，保留 E001 的任务、环境和文件。新代码可在本实验目录实现一套按 [pilot.json](pilot.json) 驱动的准备、验收、主表、小批、汇总入口。至少测试角色泄漏、同对菜单、坐标回放、支路端点、判分与断点去重。

按[登记说明](../../../../../tools/README.md)在首个作业前生成 Run ID（GPU41 示例 `python tools/register_run.py --new-id --host gpu41`，unverified），在仓外 `~/vtc-runs/lightweight-training/E002-model-guided-routing/<run_id>/` 保存配置、原命令、源码指纹、环境、输入清单、逐题回答、位置、特征摘要、回放记录、资源日志和验收。原始预测和大型张量留执行端。交回轻量代码和测试、解析配置、实际复跑命令、报告、按品类与题型的得失表、选区差集图例、可重画的数据及原件定位与摘要。运行失败和中断也登记。提交与推送按另行授权，仅经 GitHub 同步。

实测分阶段成本用于排期。参照[评测](../../../../../protocols/benchmark-evaluation.md)、[复现](../../../../../protocols/reproducibility.md)和[时延](../../../../../protocols/latency-measurement.md)协议，首轮不作部署提速结论。作业时限、可用卡和磁盘依本次执行授权。

## 复查判据

以下仅用于后续本地冻结规则时讨论，不作为小试停止条件。同品新件与跨品复查维持封存。以原生 1-shot、一个指定主对照和一个确定规则，同一独立工件只取预选视角与主菜单。优先少误报，或预先改选类型及象限均对率为主目标。分别报告各组配对率差、方向和不确定性。既有的保守方案要求主指标改善，其他指标含无效回答不退让。对由错转对及由对转错的比例各取 97.5% 双侧精确二项区间，再以前者下界减后者上界、前者上界减后者下界构成差值的保守 95% 区间。零分歧仍有不确定性。最终判据和所需样本量在开封前另定。
