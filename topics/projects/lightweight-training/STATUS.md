---
topic_id: lightweight-training
title: Lightweight Training · 工业视觉路由与轻量适配
category: project
status: active
execution_milestone: small-scale-eval-done
started: '2026-12-28'
updated: '2026-12-28'
next_step: 本轮执行已暂停。保留等量与各自选步对照，复开时优先核验两类误报、数据扩充与路由专项的交互。
---

# 当前决定

2026-12-28 · **本轮 Tier 3 执行按用户指令暂停。** 北京时间 21:18:31 最后一个实验退出，21:18:40 GPU41 的 8 张 RTX 3090 全部恢复原占位。本次窗口截止 21:38:17，未安排后续自动运行。[交接与实际 GPU 时间](experiments/E001-routing-adaptation/records/EXECUTION-WINDOW.md) · [实测报告](experiments/E001-routing-adaptation/REPORT.md) · [探索树](experiments/E001-routing-adaptation/TREE.md)。研究仍在开发阶段，恢复执行以用户后续指示为准。停机后用户授权将代码、配置和轻量结果提交并推送到 `gpu41/lightweight-training-e001` 分支。

**优先保留训练充分性和数据覆盖两条判断线。** [六组 40 条训练路径](experiments/E001-routing-adaptation/records/SCALE-ENDPOINTS.md)中，独立选步有 14 条退回父模型、9 条选择中间步、17 条选择末步。单条最长实测为 1,152 步，最多覆盖 6,336 个不同工件、9,216 张待检图和 27,648 个图题组合。固定步与各自选步都保留。训练域复查只解释已经锁定的读数。

**保留 wide 与 DIV。** [22 套权重](experiments/E001-routing-adaptation/records/BUDGET-CARRY.md)在 64 降至 16 个待检视觉token 时，wide 都较少丢失原先答对的可见三问。部分配置同时多报。专项由 96 延长至 192 步，[八项原生召回都下降](experiments/E001-routing-adaptation/records/SPECIALIST-RESULTS.md)，同正常误报率下[召回点估计六升两降](experiments/E001-routing-adaptation/records/SPECIALIST-DURATION.md)。优先复查同产品两类负例的误报、具体属性与训练时长的关系，避免把报警偏好当作路由优劣。

**边界。** 按 [E001 计划](experiments/E001-routing-adaptation/PLAN.md)记录的授权硬件为 GPU41，单个原子实验含退出上限 30 分钟，/home 保留至少 30 GB。7B 宿主冻结。未引入工业教师或外部数据。当前已使用的开发面板不再具备封存验证性质。

文献 partial。宿主权重及 Real-IAD 角色摘要已复核，CPU 测试通过，资源 ready（本次 448² 开发协议），执行 small-scale-eval-done，最近验收 passed（[研发实测与双序复查](experiments/E001-routing-adaptation/REPORT.md)）。A6 的两个训练域留出组均已使用，封存区、dev3b 及外部评测仍未使用。旧开发分析接触的工件只用于开发。

## 本轮决策依据与历程

以下保留各阶段的观察与当时的分支决定。执行状态以本页开头为准。

**同时保留等步和各自选步。** [三次初始化的拟合轨迹](experiments/E001-routing-adaptation/records/SEED-RESULTS.md)显示，在 768 件上由 192 重复到 384 步，MLP-1536 的独立复查 CE 均升高，平均 +.167。比较 3,072 件原序与 768 件重复，固定 384 步时 MLP-512 从新工件获得的 CE 改善比 Transformer-320 多 .062，两边各自选步后只差 .005。按当前证据不能把后者的短程落后解释为容量限制。

**按部署路由分别复核专训。** 在[同权重交换部署](experiments/E001-routing-adaptation/records/SPECIALIST-RESULTS.md)中，两网用 wide 专训再部署 wide 都少检出 18/192 件，同时三问全对各多 13、3 件。正常误报固定到 20% 后，DIV 的排序召回反而显示出提升。保留两路并将误报控制与判别能力分开。

**重放时同时追踪两种阴性。** [按产品配平](experiments/E001-routing-adaptation/records/BALANCE-RESULTS.md)后，两个网络在 672 步各减少 10 和 13 个正常误报，新增 13 和 18 个缺陷不可见误报。[逐产品拆开后](experiments/E001-routing-adaptation/records/NEGATIVE-MIX.md)，正常误报的净减少只来自 7 种缺少不可见负例的产品。在另 17 种产品中，两类误报均增加。交换正负例的产品来源时分差缩小，同产品内的排序没有普遍改善。后续优先让产品、机位、阴性类别和重复曝光能够分开比较。

**把工件覆盖和监督配比拆开判断。** 同一批图和训练次序下，最后 96 步[调整损失权重](experiments/E001-routing-adaptation/records/TILT-RESULTS.md)，两个网络都多检出 15/288，正常误报各少 1/144，但不可见误报分别多 7 和 5 件。先在同产品正负例内检验排序，再判断是否增加了辨别能力。不要单看跨产品的总分。

**换机位和原图重放的学习速度不同。** [最长 9,216 件次的对照](experiments/E001-routing-adaptation/records/LARGE-RESULTS.md)中，两个网络换机位均在 960 步取得最低选步 CE，原图重放均为 1,152 步。旧题的训练损失还受到[何时重访](experiments/E001-routing-adaptation/records/LARGE-ANCHOR.md)影响。在共同 960 步与 1,056 步两个时点，换机位相对原图重放的 CE 和召回差均反号。六条轨迹的末三次权重平均后，复查 CE 均低于各自末步，但三问全对只在两条轨迹增加。

**把训练扩量和实际部署分开。** 在[两种预算的逐件配对](experiments/E001-routing-adaptation/records/BUDGET-CARRY.md)中，同一套权重的 wide 与 DIV 都曾答对的可见工件，是 16 个视觉token 时两路差距的重要来源。查看[换机位](experiments/E001-routing-adaptation/records/CAMERA-MEMORY.md)和[选项换序](experiments/E001-routing-adaptation/records/OPTION-MEMORY.md)后的旧题，尚无稳定证据表明新答案覆盖了原来的答案。继续用相同原题、固定训练量和各自选择权重复查。

**同一向量能修复答题格式，逐视觉token 的差异仍有用。** [异常分数投影的拆分](experiments/E001-routing-adaptation/records/DECAY-EXCHANGE-AUDIT.md)中，将训练集估出的方向加回每个待检视觉token，108/384 件发生过的越界全部消失。保留逐视觉token 差异时可见三问 32/192 件全对，全部固定为均值时为 23 件。结论限于两个开发组、一个训练种子和 v_peak。

**恒定与预热余弦各自调峰值。** [两网络的 36 个已测检查点](experiments/E001-routing-adaptation/results/peak_grid.svg)中，四组最低选步损失都在 0.0002、384 步上界。逐组独立选择后，复查 CE 的日程差区间均含零。完整余弦的可见召回仍少 25/288、29/288，正常误报少 17/144、15/144。只在第 96 步保留一个峰值的[同评测量成本估算](experiments/E001-routing-adaptation/records/PEAK-RESULTS.md)节约约 45%，按产品重抽后与全训选择的一致率最低为 .737。暂不据此淘汰早期较慢的学习率和结构。

**不按短训损失淘汰结构。** [A7 九点搜索](experiments/E001-routing-adaptation/records/RATE-RESULTS.md)中，MLP-128 提高学习率使独立复查损失下降 .034，MLP-512 和 Transformer-320 各自选率后的差仍不确定。[追加工件与机位](experiments/E001-routing-adaptation/records/SCALE-RESULTS.md)在前 192 步严格匹配产品和可见性后，新件复查 CE 仍比重放高 .099、.063。后续 96 步的[同产品辨别和跨产品排序](experiments/E001-routing-adaptation/records/SCALE-RANKING.md)出现分歧，继续做按产品配平的重放对照。[v_peak 末段实验](experiments/E001-routing-adaptation/records/PROJECTION-DECAY.md#开发集重放)单独衰减内容投影使可见三问全对从 21 增到 37/192，保持相同调用数。继续分辨两个投影的贡献。

**分开判断报警、任务与路由。** [日程复查](experiments/E001-routing-adaptation/records/SCHEDULE-RESULTS.md)中，末段衰减降低两网络的正常误报，同时减少召回。保持正常误报的召回区间仍含零。[开发问答](experiments/E001-routing-adaptation/records/RECIPE-RESULTS.md)的 24 组配方、架构和预算配对，wide 的可见三问全对都多于 DIV。末段衰减下差异集中在 16 个视觉token，尚无可靠证据表明是日程改变了预算效应。单独用 480 个正常件校准后，wide 在 16 个视觉token 的混合三问读数仍提高，不可见报警也增加。[DIV 位置答空的多数错题](experiments/E001-routing-adaptation/records/RECIPE-ATTR.md)在排除空项后仍无法唯一选对方位。继续用多种子和同预算的专项训练检查。

**训练充分性、监督覆盖与路由比较并行推进。** [执行口径](experiments/E001-routing-adaptation/records/TRAINING-DIRECTION.md)保留固定监督、同等调参机会和实际成本。[A7 训练验收](experiments/E001-routing-adaptation/records/RATE-TRAINING.md)与 [A8 日程复查](experiments/E001-routing-adaptation/records/SCHEDULE-TRAIN.md)通过，末段单独衰减和完整余弦的参数变化差异明显。继续按[等机会比较](experiments/E001-routing-adaptation/records/PEAK-EVAL.md)检验峰值，并在 [A13](experiments/E001-routing-adaptation/records/SPECIALIST-EVAL.md) 让 wide 与 DIV 各自在 16 档适配。[覆盖清单](experiments/E001-routing-adaptation/records/TRAINING-COVERAGE.md)中 768 件时 360 个产品机位压缩组合有 129 个不含可见缺陷，3,072 件时剩 4 个。继续比较追加独立工件、同件视角、同图压缩、正常参考与[同图换问题](experiments/E001-routing-adaptation/records/AXIS-EVAL.md)。[B7](experiments/E001-routing-adaptation/records/WIDE-DIV-RESULTS.md) 以选点聚集程度在两路间切换未改善可见三问，停止该规则。

**训练步数会改变网络结论。** [A6 曲线和独立复查](experiments/E001-routing-adaptation/records/FIT-CURVES.md)中，重复 768 件到 384 步，Transformer-320 相对 MLP-512 的复查 CE 低 .109。各自选步后只差 .005。MLP-1536 在重复组 192 步后出现持续分离，改用 3,072 件的 384 步后复查 CE 达 .897。继续[多初始化复核](experiments/E001-routing-adaptation/records/SEED-REPLAY.md)。两种近等参数网络的[分组损失](experiments/E001-routing-adaptation/records/FIT-EXPOSURE.md)和[条件属性损失](experiments/E001-routing-adaptation/records/FIT-NULL.md)显示，报警与具体属性会抵消。按所选步数回放开发工件，wide 与 DIV 的[可见三问排名](experiments/E001-routing-adaptation/records/FIT-DEPLOYMENT.md)没有稳健翻转。专项训练中，v_peak 末段退化可由[异常分数投影](experiments/E001-routing-adaptation/records/TUNE-EXCHANGE.md)重现，[日程分叉后的投影互换](experiments/E001-routing-adaptation/records/DECAY-EXCHANGE-AUDIT.md)又发现，单独衰减内容投影的学习率也改变了异常分数投影。v_peak 恒定训练到 192 步，384 件中有 103 次可见性回答越界，原生未报警不能直接按正确拒绝解释。v_delta 上内容投影对三问恢复的作用更明显。

**训练与部署的路由交叉仍保留。** 2026-12-28 · local-measurement。已用开发件的 [775 对同题异图](experiments/E001-routing-adaptation/records/SWAP-REVIEW.md)中，推理固定 wide 16 时，训练也用 16 相对训练用 64，MLP 和 map 的两件两序全对各增加 9.5、9.0 个百分点，排序只变 +1.1、−.6。[独占首符号测量](experiments/E001-routing-adaptation/records/TIMING-PANEL.md)的 Full 256、wide 64、wide 16 中位数为 361.20、312.62、312.68 ms，答对 117、108、103 /192。64 到 16 的时延差区间跨零。暂以 64 为主，保留 16 研究读取和迁移，不按名义压缩比推断实耗。

- [适配差中差](experiments/E001-routing-adaptation/records/ADAPTATION-FACTOR.md)显示，用 wide 64 部署时，Full 与 wide 专训的实际三问同为 47/192，wide 在正常和不可见件上少报 17、14 件。先按产品重抽校准，再比较 [等曝光混训](experiments/E001-routing-adaptation/records/MATCHED-SPECIALIZATION.md)。[四网络同卡首符号](experiments/E001-routing-adaptation/records/TIMING-PANEL.md)中位数跨度 1.16 ms，保留四种预热网络和 [R69、外部选择头](experiments/E001-routing-adaptation/records/SELECTOR-AUDIT.md) 的质量对照。
- [双序可见性](experiments/E001-routing-adaptation/records/TUNING-RANK.md)中，wide 相对 DIV 的低预算优势主要来自 DIV 的排序下降。[同批图只改变正负配对](experiments/E001-routing-adaptation/records/SHARE-STRATA.md)，对正常件的集中读取收益可改变约 3.84、3.49 个百分点。把同题同机位与总体排序并列，另做报警校准。
- [图内读取](experiments/E001-routing-adaptation/records/KEY-DEPTH-AUDIT.md)中，早半段相对晚半段开放额外内容，在 wide 上实际定位净多 8、15 件，DIV 少 3、1 件。用[进入语言模型前的聚合](experiments/E001-routing-adaptation/records/CORE-CONTEXT.md)和[上下文监督](experiments/E001-routing-adaptation/records/HIDDEN-DELTA.md)测试能否只输入 16 个待检视觉token。
- [跨产品位置校正](experiments/E001-routing-adaptation/records/CONTEXT-FIELD.md#z7-实际答题与负对照)使分块定位从 5、6 提高到 24、23 /192，等角去均值各 29 件。整图同位仍有 43、47 件。另查分块不能直接恢复的内容和视觉塔位置块。[分开图级报警和方位](experiments/E001-routing-adaptation/records/SIGNAL-SPLIT-AUDIT.md)的方向项使去空严格定位增加 6.77 点，类型少 2.08 点。须看实际三问。
- [增加训练件](experiments/E001-routing-adaptation/records/TUNE-AUDIT.md)与重复同一批工件等步对照，v_peak 可见性排序改善，实际三问从 51 降到 39 /192。复查样本次序与独立正常校准。[四象限提示](experiments/E001-routing-adaptation/records/COORDINATE-CUE-AUDIT.md)能否利用由原位空间编辑、写入开关和训练权重交叉复核。
- [同题异图与分差](experiments/E001-routing-adaptation/records/RANK-TRANSITIONS.md)中，训练 384 步的 wide 64 权重在推理改为 16 后四答全对由 122 增至 156 /296，48 对救回中有 44 对先前已按可见性排对。map 短调却减少 22 对。先分解样本依赖的改变与整体报警倾向。
- [四种预热网络](experiments/E001-routing-adaptation/records/NETWORK-RANK.md)下 wide 相对 DIV 的三问全对均增加。16 档 MLP-512 和 Transformer 的实际定位差相差 17 件，去空唯一定位差相差 1 件。用 [VS4](experiments/E001-routing-adaptation/records/NETWORK-TUNE.md) 等步短调复核。另以 [A4](experiments/E001-routing-adaptation/records/ROUTE-CONDITIONING.md) 检验轮换训练时显式标记选点方式能否改善报警与属性判断。
- [Global 训练配 wide 推理](experiments/E001-routing-adaptation/records/GLOBAL-TRANSFER.md)的三问全对相对 wide 专训在两档多 7、3 件，正常误报也多 4、6 件。用双序和独立正常集分开报警倾向与属性辨认。
- [打乱 48 个额外视觉token 的写入内容](experiments/E001-routing-adaptation/records/CORE-CONTEXT-AUDIT.md#正式复查)改动全部 384 件输入，三问全对和定位无一翻转。跨分支结合 [K8](experiments/E001-routing-adaptation/records/HIDDEN-DELTA.md) 的同长度上下文目标，检查额外内容是否真正被利用。
- [配对分差增长](experiments/E001-routing-adaptation/records/MARGIN-SCALE.md)主要来自原先方向正确的图对。交换监督不稳定，改用[同一产品机位的真实可见缺陷对](experiments/E001-routing-adaptation/records/ATTRIBUTE-CHANGE.md)分开变化与不变属性。

以上均为开发证据。dev3a 已参与分析，dev3b、独立复核工件和六个新产品继续隔离。

## 先前决定的依据

[两批开发实测](experiments/E001-routing-adaptation/REPORT.md)（local-measurement）显示，Global 下共享 MLP-512 使各 96 件可见异常的三问全对分别净增 12 和 7 件，正常图各 48 件上的可见性误报也增加 9 和 6 件。分区选点后误报与召回一同降低，专项训练后可见召回排序两组均反向。权重互换与校准表明报警尺度在变化。原位写入相对正常参考的偏离后，定位题更多从无缺陷改到正确象限，错位没有让模型随错峰转到错误象限。保留空间引导解释的反证，继续检查真实辨认与报警。见[数据边界](experiments/E001-routing-adaptation/records/DATA.md)和[后续机制](literature/one-reference-signal.md)。

[低预算与多视角](experiments/E001-routing-adaptation/REPORT.md)（local-measurement）。将 wide 的待检视觉token 从 64 降到 16，冻结 map 的两组召回分别净增 13、24 件，正常误报净增 19、12 件。先核低预算下匹配短调和分组信息。两视角训练中，单纯提高可见图的交叉熵权重便使变化件两图两序全对从 21 升至 33/72，双正常四答全对从 70 降至 63/72。保留风险权衡，继续校验多视角约束的独立价值。

[同预算训练与注意力](experiments/E001-routing-adaptation/REPORT.md)（local-measurement）。同为 wide，待检 16 个视觉token 训练和部署的 MLP 比 64 个视觉token 对照，在两组的可见性 AUROC 改变 +.0106、+.0584，定位少答对 1、2 件。换用 map 后第二组定位少答对 10 件。后续文字更多读取待检图时定位正确率上升，但屏蔽无缺陷后真象限首选下降。保留低预算排序线索，优先复查同题、同产品机位配对和真实位置证据。

[参考格式与读出](experiments/E001-routing-adaptation/REPORT.md)（local-measurement）。A1 + wide 的同一张正常参考拆成两个槽，各 8 个视觉token，待检 64 个视觉token 位置和内容不变。定位正确数由 28、20 降至 15、12，和使用两张独立参考时的 16、12 接近，仍混合了池化与位置。优先拆分格式与内容。对 K64 加原位读取偏置后，A1 和 map 共新增 35 次定位命中，其中 34 次由无缺陷转为正确象限，两个模型复用工件，不能算作 35 件独立样本。O3 的独立正常件校准也削弱了双视角类别加权的收益。保留三问、具体属性排序、独立校准和双序复查。

[R3、R4 位置分解](experiments/E001-routing-adaptation/records/BRIDGE-AUDIT.md) 与 [V1 内容复查](experiments/E001-routing-adaptation/records/QUADRANTS.md)（local-measurement）。同一张正常图的 16 个视觉token 保持数值与次序，只把位置编码换成分两槽时的坐标，合计 192 个可见件上共享 MLP 和 map 的实际定位分别净少 17 和 14 件。两份权重真象限相对其他象限平均分差均下降约 0.0534。四区写入中层特征对类型小幅有利，但第二开发组对并列分数的处理敏感。[首选与去空计数](experiments/E001-routing-adaptation/REPORT.md)继续并列，增加真值分差及同题换图，以确认回答跟随图像实际改变。A2、V2 各设等步重复对照。实际物理支持数、槽位与位置依[研究依据](literature/image-position.md)分别核对。

[顺序与坐标](experiments/E001-routing-adaptation/records/AXIS-AUDIT.md)（local-measurement）。在 wide 的 64 个待检视觉token 与 E1-map 下，反转上下读取次序、保留坐标和投影，去空定位 117/192 降到 80/192，仅翻纵坐标为 110/192。先辨别顺序、坐标与像素各自的作用。A2 [训练记录](experiments/E001-routing-adaptation/results/pretraining.csv)已覆盖重复、新件、单路和 Full 384 步。训练与开发未发现工件或查询 RGB 交叉，第二组的[文字菜单先验](experiments/E001-routing-adaptation/records/EXPOSURE-OVERLAP.md)对新增工件敏感，补看固定真值字母的干扰项对照。

[A2 曲线](experiments/E001-routing-adaptation/results/exposure_curve.csv)、[U1 正常参考](experiments/E001-routing-adaptation/records/PAIRED-REFERENCE-AUDIT.md)和[先验复核](experiments/E001-routing-adaptation/records/PRODUCT-PRIOR.md)（local-measurement）。沿原序从 96 步增加到 192 步，wide 64 两组的三问全对分别从 16、9 增到 24、17 件，可见召回分别少 10、6 件。继续训至 384 步没有稳定增加三问全对。训练步数与新增工件数共同变化，保留两个起点并用等步重复对照区分。在 16 个待检视觉token 的 map 上，将正常参考改为按相似性选择原向量，192 个可见件净少检出 2 件，正常与不可见各 96 件分别少报 13、11 件。另做正常图独立校准和参考位置交叉，复查是否只是报警尺度变化。模型复序后对同产品异类型工件有[相对偏好](experiments/E001-routing-adaptation/records/ATTRIBUTE-RESPONSE.md)，但题面顺序仍可不同。优先跟进固定菜单、受控换图、位置与视觉内容对应。

## 计划复核

2026-12-28 · [最终对照](experiments/E001-routing-adaptation/PLAN.md#各阶段和谁比)（静态复核）。[旧角色划分](../efficient-industrial-vtc/experiments/E003-real-iad-scorer/realiad/freeze.py#L156)中整类留出没有正常库，[支持规则](experiments/E001-routing-adaptation/DATA.md#正常参考怎样锁定)已区分同类复核与新品支持。单字段干扰项可能从选项频率暴露答案，改用完整组合题。两项均待实际清单检查。

2026-12-28 · verified（静态）。[Routing](experiments/E001-routing-adaptation/ROUTING.md) 已将报警变化与具体属性辨认拆开，用按题型固定策略检验逐图分派，并纠正旧双图入口保留整张参考的问题。[数据方案](experiments/E001-routing-adaptation/DATA.md) 改从完整开发目录另建同件对，旧设计子集缺不可见视角。[训练计划](experiments/E001-routing-adaptation/PLAN.md) 按整个更新批次归一，空配对不进梯度统计。实际可配件数、两槽行数、整批与分次梯度一致性仍待运行核验。
