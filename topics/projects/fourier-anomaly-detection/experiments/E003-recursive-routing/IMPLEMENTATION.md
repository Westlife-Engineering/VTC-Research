# E003 代码与证据导读

**执行已关闭。** 这里按模块追踪实际行为和历史版本。先在[运行速查表](results/registry.csv)找父关系、配置和唯一记录，再查该次运行归档。历史实验与后来的停机逻辑分版本。清理了本次的 R01 提示缓存，现存的是可验证的输入清单、原始文件头、分数、选择结果与构建证据。范围见[终态](records/DEADLINE.md)。单纯复查表格不依赖 GPU。

[研究报告](REPORT.md) · [表格导航](results/README.md) · [实验登记](records/PROGRESS.md) · [原始协议](PLAN.md) · [时限与停止规则](records/DEADLINE.md)

## 从一个可执行的模型请求开始

核心问题是怎样用压缩的视觉表示给出图级异常判断。要复查主线，优先看下面五处。它们覆盖标准基线、精简方法与最重要的评分约束。

| 顺序 | 读什么 | 应当能核实什么 |
|---|---|---|
| 1 | [样本](SPLIT.md)、[冻结环境](records/B01.md)、[环境变量](env.sh) | 每个产品的支持图、报警校准、开发、保留组、选尺度和预热身份。支持库留一以整张图为单位。原图、掩码与处理后网格都有锁 |
| 2 | [frontend.prepare、Fields、score](frontend.py)、[基线 pick 与 canonical](route_arms.py) | 672² 图经 2,304 个 patch 与 merger 形成 576 行。优先顺序用于选格，进入 LM 前按原序恢复，与文本共用原三轴位置。全序列投影后只读末位 Yes 和 No |
| 3 | [典型行库](medoid_router.py)、[单阈分派](simple_medoid.py)、[实现口径](SIMPLE_MEDOID.md) | 减少每张支持图每格的中层行数。保留完整 merger 支持与所有查询。`classify` 返回动作，`pick` 执行一条轨迹。截断取自先前的 G66 支持留一，不能读取评价标签或该图的读出 |
| 4 | [真实在线请求](online.py)、[单图内流调度](overlap_path.py)、[计时](timing.py) | 在线计时每臂从 RGB 重新开始，覆盖全部传输和同步，公式相同的方法也可能有不同实际成本。[R94 验真](overlap_check.py)检查输入、场、选择与原判分 |
| 5 | [评分器](paired.py)、[统计口径](STATS.md)、[时延事件](timing_sensitivity.py)、[系统资格](qualification.py) | 每产品每臂独立正常定阈，实物组成对重抽，报告得失和区间。同卡定序配对，先看全部正式请求。点差、配对区间和条件复核是三种不同结论 |

### R69 的最短阅读路径

`r66_typical_uen_mad` 是开发读出标识，`r69_mad` 是按同一规则实际执行的路径。R94 的四种调度是对同一算法的干预。把这些名字算成多份独立证据会重复计数。下列伪代码省去张量校验，只说明执行次序。可执行实现以各次冻结文件为准。

```text
P = prepare(RGB, taps=(8, 16, 24), edge=672)
D0 = merger_nearest_distances(P, all_merger_rows)
D8, D16, D24 = middle_fields(P, one_typical_reference_per_cell)
T = fp64(D0) + D8 + D16 + D24
L = sum_of_two_largest_cells(T) < product_gate
G = cosine_gram(P.query)
if L
    D = gram_of_normalized_residuals_to_ten_nearest(P)
    priority = LF(D0, G, D, 192)
else
    priority = UB(D0, G, 192)
score = Qwen_first_step_difference(P, sort_by_original_position(priority))
alarm = score > product_calibration_cut
```

- 门和报警线不同。门看参考距离场，来自建库图；报警线看分派后的模型分差，来自独立正常校准。两者都按产品固定。相等时走 H，报警线相等时不报。为复核 G66，日志中的 pool 和 cut 分别是这里两峰和与门限的八倍。
- 对应 [上游选择内核](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/native.py)与[动作计算](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/router.py)。LF 为 `X_RO_2_FO`，UB 为 `X_OO_8_FO`。实际格内降维、参考归一化、稳定顺序和残差近零行为见实现。参考版本锁在 [B01](records/B01.md) 的两个完整提交。
- [最早的简单候选](minimal.py) `ag` 将图级风险用于逐轮秩混合。`A192` 只按 merger 距离排序。两者都使用参考。`uniform` 使用固定位置。与更简单的动作比较须说明是否包括检索和正常校准成本。
- 一次性构库见 [support.build](support.py)。[实际分片](runio.py)、[全量核对](verify_run.py)和[物理复核](online_equivalence.py)分别管理输入、验收和跨实现的同图见证。复用张量只用于输入严格相同的质量路径。完整请求速度必须另测。

## 直接挑战机制的实现

| 问题 | 生成或分析入口 | 可识别的差别 |
|---|---|---|
| 简单对照如何选择 | [有限池复选](baseline_stress.py) · [同图差图表](baseline_plot.py) | 先按两库等权微小确定共同对手。改用每次重抽选一次与留一产品选一次，精确比较整数分子 |
| 正常库是否冗余 | [按格缩库](row_subset.py) · [去图复核](drop_reference.py) · [结果](results/bank/README.md) | 删整图、删行、不再重估支持统计会得到不同答案 |
| 理想分派还有多少空间 | [逐图动作矩阵](action_matrix.py) · [登记](records/R95.md) · [组合上限](records/R99.md) | 事后自由选择已有报警位受限于共同失败，无法模拟换原分后重新定阈的策略 |
| 全塔前后能压缩什么 | [不均匀采样](records/R97-gpu.md) · [等像素几何](records/R108.md) · [合并](records/R104.md) · [语言层](records/R105.md) | 像素、几何、上下文及模型读出的作用须分开 |
| 难图是否值得多算 | [预算](stage_budget.py) · [实际预算分母](budget_score.py) · [分支内错配](peak_budget.py) | 固定动作，仅改变前缀长度，并约束组内预算。行数只反映部分算量 |
| 排名增量从哪来 | [全产品图对](budget_rank.py) · [正常均移四角](budget_scale.py) · [同图对照图](rank_plot.py) | 逐商品保留同分，全异常与微小分列。校准和 A 各重抽，合成角仅供解释 |
| 能预判长前缀回报吗 | [信号](prefix_features.py) · [分派](prefix_difficulty.py) · [图对](prefix_predict.py) · [四角可达性](quota_oracle.py) | 信号不看分数，图对按实物组重抽。[正常切点约束](QUOTA_CUTS.md)与[查询短名额](PREFIX_BOUND.md)分开 |
| 固定行后只改分 | [事后重标](scale_oracle.py) · [正常赔率](prior_effects.py) · [独立次序与错配](prior_protocol.py) | 上界依赖标签，主臂偏移只从正常校准估计。原分及偏移按精确二进制有理数比较 |
| 和原门匹配的新尺度 | [参考来源](resolution_assets.py) · [网格](RESOLUTION_PATH.md) · [核分和门交换](resolution_score.py) · [点线](resolution_screen.py) | 网格同时改变位置和图像取样，换门臂不能作为可执行系统 |
| 真实长短预算和请求 | [独立前向](budget_rgb_worker.py) · [轨迹](timing_path_budget.py) · [选尺度](stage_budget_timing.py) · [完整计时名单](stage_ta07.py) · [资格](budget_qualification.py) | 每臂从 RGB 重新走塔与检索，核位置和输入，执行长度由当时信号产生 |
| 共享视觉掩码能省多少 | [实例作用域](mask_reuse.py) · [审计](mask_audit_verify.py) · [配对分析](mask_effects.py) | 只在同图内复用，不缓存下次请求。真实对照须同样优化 |
| 模型依赖什么证据 | [两项供体干预](stage_carrier.py) · [塔内传播](stage_propagation.py) · [方向干预](stage_angular.py) | 分开位置、内容、局部命中与其他行携带的上下文。依赖掩码的归因不具备部署条件 |
| 能否不用晚判器 | [两端](tail_review.py) · [单分支](one_branch.py) · [分位替代](quantile_review.py) · [顺序退出](cascade_review.py) · [联合边界预案](records/D121.md) | 始终用实际可见分数重建报警，不把跳过的模型分差当作可用输入 |
| 正常来源是否一致 | [额外清单](RESERVE_NORMAL.md) · [原分与误报](source_gap.py) · [校准外的误报](exit_transfer.py) | 来源未随机化。控制共同产品和组，在原线下核对同图误报 |

### 早判空间与事前可选性

[capacity_study.py](capacity_study.py) 在已知 A 正常标签时先核对固定产品误报分配，再用全部标签做独立联合前沿计算，对照 [tail_capacity.py](tail_capacity.py)。[product_study.py](product_study.py) 与 [product_ceiling.py](product_ceiling.py) 在原校准线上以整产品为单位穷举跳过语言模型的组合，按同图读出复核最优方案。[normal_product.py](normal_product.py) 将分派输入限制在正常校准图的尾部交并与产品顺序，[normal_product_study.py](normal_product_study.py) 重建原计数、独立遍历同名额子集、核排序与均匀选择期望。运行来源与界限见[综合表](results/CAPACITY.md)。

### 如何核对固定位置下的反事实

[位置与干预导读](results/CONTENT.md)按因果问题分组。四项共用 [D110i](carrier_source.py) 锁定的原图布局。读取原始分数后，对照各自原正常校准池重新核一次所有基准计数。以下相同位置均要求原顺序和三轴坐标不变。

1. [carrier_worker.py](carrier_worker.py) 的 `Reader.read` 同时检查 `p.query` 和 `p.hidden` 中实际进入模型的行。R110 取供体同位置内容，或用预制供体布局取原图内容。[交互](carrier_contrast.py) 先看原图 R−M，再减换成同一供体后的 R−M。R111 只换部分行，按 [swap_matched.py](swap_matched.py) 独立匹配，[swap_effects.py](swap_effects.py) 区分全部原独报图、可命中和能匹配的图。
2. [propagation_worker.py](propagation_worker.py) 的 `capture` 钩住实际视觉塔入口和每层形状。在进入第一层前置换整格的四个 patch，按 [split_merger](propagation_input.py) 组合新旧输出。两侧 common 在处理位置与匹配位置都保留原行。`attest_drop` 独立从同侧 common 提示中抽出剩余行，核对 D133。它与 [CPU 验真](propagation_verify.py) 的原图回放和局部内容哈希互补。
3. [D114j](propagation_effects.py) 用 [传播统计](propagation_stats.py) 分离各部位及交互。[D133](deletion_study.py) 用 [删行统计](deletion_stats.py) 按相同样本组、校准组和随机流重建 common，核对分母、总和、报警转移与区间。两边复用同一套成组重抽原语。

### 从正常选尺度到同场计时

- [TA06](records/TA06.md) 的生成器负责独立正常样本和缺失的 532 全图质量路径。正式计时用 `"$PY" -B stage_ta07.py` 绑定全部 18 个方法。原生成器里的 `TA07` 参数保留在历史摘要中，只能追到[冻结前拦截](records/CLOSE-REVIEW.md)，无法生成最终任务。
- [预算时间核验](budget_timing_score.py)检查当次真实预算、两个遍次的输出与已完成质量任务的对应关系。预先冻结的 [152 项对照](configs/STA07_design.json)同时约束[事件敏感性](stage_timing_sensitivity.py)。选尺度的正常请求和正式请求不相混，不在看到正式结果后重新选对照。
- 当一个输入被从 192 行缩短时，视觉塔的 2,304 个 patch 并未减少。需要从 `timing_path_budget.py` 查选择循环究竟执行了几步，从路由记录查进入语言模型的实际行数，再从混合计时读 P50 和 P95。三者分别对应执行路径、接口规模和请求成本。

### 先区分通用视觉塔实现和选格

[三种实现](mask_reuse.py)在同一单图请求内使用视觉塔实际算出的局部和全图边界。局部组每层 36 个，每组 64 个 patch。bounds 在每类边界第一次使用时转主机整数，逐层重新建掩码。reuse 每种只建一次。[R126 预检](mask_audit_worker.py)截取实际 SDPA 布尔矩阵、选中行与多层特征摘要，再核不带插桩的前向和退出时复位。[独立验收](mask_checks.py)从块大小构造应有的字节摘要。[TA10](mask_clock.py)使用 [18 种固定实现和 34 对同图比较](mask_plan.py)，按 [D126j](mask_effects.py) 核回告警过滤与整组重抽。只给原场内证据，不把通用修改的测时填入原配置。

### 把视觉行分配给不同语言层

[R105](directed_model.py) 让前四层获得全部 576 个视觉行，抽取部分行后重建后段输入。检查 [inputs](directed_model.py) 保留的原三轴位置和 37 个非视觉行，再用 [probe](directed_evidence.py) 与[验收](directed_verify.py)核对第四层末位置 QKV、单键删除、FP64 重算和重排序。分段臂仅改变后 24 层仍可看到的视觉行。回卷另算前四层，静态 pre 不算。因标准评分的选择字段只容纳完整输入和两个固定长度，中途选择的真实索引放在 retained，掩码接触放在 geometry，汇总见[读出干预](results/READOUT.md)。

## 如何从数字追到执行证据

以 R94 为例。[登记表](results/runs/20261226T204343Z-gpu41-905aebd8007441adbb9913debf955cbc.json)有配置摘要、父运行 ID、环境、未提交工作树摘要、真实命令、卡号和证据位置。[阶段配置](configs/R94.json)给模型、样本、预算和源文件范围。执行端以 `artifact_uri` 为根，`snapshot_uri` 指向相应的冻结版本。GPU 查看 `frozen.json`、`state.json`、`review.json` 及 `attempt-001/shard-*/`，CPU 看 `study.json`、`receipt.json` 和 `out/`。模型原始预测及完整日志均保留在 gpu41。相同父版本下的不同运行各有唯一 ID。原始证据不并入工作树。

查询历史命令可直接读轻量登记，无需触及推理环境。下例只读取一个已完成任务的元数据，工作目录为 E003。

```bash
grep -E '"(command|git_commit|snapshot_uri|artifact_uri|config_hash|status)"' \
  results/runs/20261226T204343Z-gpu41-905aebd8007441adbb9913debf955cbc.json
```

配置生成与真实运行相互独立。出现 `stage_*.py`、`configs/*.json`、早期计划或静态合成测试，均不能证明某候选执行过。以 [进度表](records/PROGRESS.md) 和 [运行索引](results/runs.jsonl) 为准。测试里的模拟耗时不作为实测。CPU 任务由 [study](study.py) 锁父签名，GPU 任务由 [launch](launch.py) 冻结、检查和派发。研究停止后，历史运行命令只用于追溯，不再提交队列。截止和停止保护见 [research_limit](research_limit.py) 与 [交接](ROUND.md)。

### 正常参考方向的反事实

[R115](records/R115.md) 的 [angular_rows.py](angular_rows.py) 在 576 格上求向量，再取原 A 或 U 的固定坐标。每个位置的四个干预共用退化回退条件。[执行](angular_worker.py) 与[验收](angular_verify.py)保留邻居索引、行摘要、同位置原分和高精度复算。[angular_stats.py](angular_stats.py) 分开报告有共同支持的产品等权分差与全库按图告警，[angular_effects.py](angular_effects.py) 核回 [S115](results/S115/pairs.csv)。判据和反例见[读出](results/READOUT.md)。

### 整产品参考分配

[D141](records/D141.md) 的 [allocation_study.py](allocation_study.py) 重用 D120 同图分数流与独立重抽，按相同校准抽样序列在两个参考种子上重新比较图对。先对产品内的两套秩求差，再按[无序图对权重](allocation_value.py)确定部署。整数枚举与 [D135 内核](product_ceiling.py) 交叉核验每一项通过状态。查询次数的理论下限用异常微小子集与全异常的重叠消重，并输出可行计数。跨表金额核 TA07 和 TA10 的实际库元数据，时延只在各轮内部重新索引。[汇总](results/CAPACITY.md) · [图表脚本](allocation_plot.py)。

### 等像素的几何干预

[分窗与位置](GEOMETRY_TOWER.md)由 [geometry_worker.py](geometry_worker.py) 一图四次视觉塔、八个真实读出组成。[验收](geometry_verify.py)对齐原生和稀疏对角线的画布、位置、活跃字节与原分。[三因素分解](geometry_effects.py)遍历六种顺序，同一批实物组逐次算各自阈、共用阈和排序，核 S108 全部 28 对。按[预登记](records/D108j.md)导出后，`"$PY" -B geometry_plot.py D108j` 重建[八格和两条过半余量](results/figures/D108j.svg)。

### 同一布局下的外围行与命中行

[交叉干预](records/R137.md)沿用 R114 的两次局部像素替换。先用 [make_view](anchor_mix_worker.py) 在 R69 选出的同一批位置，交叉改变命中、普通两组内容与其余各行。对原塔、处理塔、对照塔的全部组合，按实际位序与张量筛查退化及重复，核对 [R114 历史证据](anchor_mix_verify.py)。[联合统计](anchor_mix_stats.py)把同一批图片的不同供体分开。解读见[固定长度后的替代效应](results/CONTENT.md)。

### 压缩发生在语言模型的哪一段

[R139](records/R139.md) 的 [depth_source.py](depth_source.py) 从已验收的实际选择记录提取优先序。宽度对照按优先序取前缀再排回原顺序。[depth_model.py](depth_model.py) 共用计算的只是同一布局、同一长度的相同语言层。交接保留全部 37 个非视觉状态及原位置。[逐层复验](depth_verify.py)比对单独跑的路径、入口内容、层数、缓存和原始父分数。[统计说明](DEPTH_EFFECTS.md)区分对各自父、同累计视觉行数的不同分配和跨布局差中差。形状成本和首分在不同列，按读出数无法反推耗时。

### 等幅的方向干预

[R142](records/R142.md) 中 [anchor_dose.py](anchor_dose.py) 用另一供体对应行定义方向，用每个已选匹配对的最小半径定义幅度。核验器将向量化构造和逐对复算对照，保留逐对最大平方误差。[D142j](anchor_dose_study.py) 从已验收 R142a 与历史 R137、R114 联接，核原锚、外围、分支及供体，[分组统计](anchor_dose_stats.py)按图和产品保留两种方向的对照。初次 R142 的分片退出码丢失，[只作运行记录](records/CLOSE-REVIEW.md)。

### 标量相加能否解释两路证据

[D143](records/D143.md) 将允许的逐格误差转成严格次序。对每个供体，[ordinal_grid.py](ordinal_grid.py) 枚举有限列间隔，以整数求行差可行性，构造证据并用另一个独立线性可行性实现核对。[ordinal_study.py](ordinal_study.py) 重接已验收的 15 格原分，按与 D142j 一致的实物组和权重复核方向差均值及区间，按相容性拆分贡献。该项不读额外的 B 样本。

### 相同平均标注面积下的空间布局

[phase_plan.py](phase_plan.py) 列三相位和全部方向。[执行](phase_worker.py)按原 24×24 的坐标取行并读出。[核验](phase_verify.py)独立核对布局、每图三相位的总接触量、缓存摘要、原 H1 与首分。6 图和 72 图两批重算 H1，全量用原 R01 的 H1 读出，只跑另外 11 个布局。[phase_effects.py](phase_effects.py)用与 S140 相同的分组重抽重算各臂报警线，先在相位上取平均，后算方向差。按接触和报警次数另拆分。基本单元仍为实物组，同图多个相位不增加独立样本量。

### 打包局部注意力与有条件的同图换格

[局部窗口](PACKED_WINDOW.md)只修改当前查询视觉塔实例。36 个窗口、16 个头和 64 个局部位置的打包与恢复见 [packed_window.py](packed_window.py)。[R138 的入口](packed_worker.py)逐臂从 RGB 计算。[验真](packed_verify.py)先查稠密、打包和两端 FP64，再核选格、分数、位置和跨批重合。三种算法各自走本身的原参数、参考库与新查询。S138 依照 [STATS](STATS.md) 重定阈。[分开改分和改线](packed_drift.py)只在原阈固定时讨论数值途径，分组分析本身不隔离因果。

[条件干预](records/R144.md)另由 [D144i](packed_swap.py) 对开发组内同图的两个布局做差集。达到预定触发条件才由[执行端](packed_swap_worker.py)交换视觉特征和位置，用与 R140 相同的首层钩子与投影核验。[独立次序重建](packed_swap_verify.py)以 576 格的随机排列求反向名次，核对交集、同数随机删除、盲填位置和实际行字节。[效应统计](packed_swap_effects.py)按实物组成对重抽，固定原报警线。统计项写入仓库与实际执行分开判定，以运行登记为准。

### 最后两项机制计时的比较边界

- [窗口打包](records/TA11.md)使用 [packed_clock.py](packed_clock.py)，在同场对 Full、ag16、11 分别比较边界及掩码复用与局部窗口打包。[核验](packed_checks.py)按实现分别接原父或打包后的真实分数。[配对时序](packed_times.py)检查真实请求边界和第一顺位。20 ms 仅为绝对节时判据，任务质量须另查 S138。
- [语言层移交](records/TA12.md)使用 [depth_clock.py](depth_clock.py)。先由 [depth_timing.py](depth_timing.py) 读取 S139 点差，按预定次序选择深度。短布局仍先做满 192 步选择，截取前缀后恢复光栅顺序。移交则在分段后删掉所有视觉行。两个父臂及 Full 走原完整路径。计时器封装和验真见 [stage_depth_clock.py](stage_depth_clock.py) 和 [timing_verify.py](timing_verify.py)。在主机收到分数且计时结束后才对所有路径执行额外的首层视觉位置检查。
