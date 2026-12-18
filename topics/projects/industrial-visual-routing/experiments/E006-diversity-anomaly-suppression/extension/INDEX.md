# 100 项追加研究的对照与索引

[成果与路线图](README.md) · [研究报告](REPORT.md) · [30 个对照](results/overview/BASELINES.md) · [固定配置全集](STATIC.md) · [机器可读总表](results/overview/rounds.csv) · [逐轮复核](REVIEW.md)

表按复核登记顺序排列。每项的编号可直接打开结果，设计与数据分开链接。数据目录内列出随仓表格和保留在 gpu41 的明细。标有「gpu41」的链接定位到原件的路径与校验值，详见[归档范围](ARCHIVE.md)。P8 几何与质量分列，F155 是交叉网格。所有数字均为本次本机测量或由其汇总。单次指每图选一种 192 行压缩动作并读一次回答，固定指全程使用相同配置。直读、正常库拟合、改分、标签诊断、重排、匹配、几何与开发分区分别标注。

V、M、K 依次为 VisA、MVTec AD、KSDD2。斜线分隔的两项计数为微小检出与正常误报。AP 以全部异常计算，差为百分点。后段的主峰与公共峰分别按 24 项、24+6 项对照，取每库 2,000 抽中同抽全胜比例的三库最小值，再在该轮合格候选中取最高。严格过半须每库至少 1,001 抽。绝对值、相对改进和重抽频率不可互换。

图中分支按研究问题连接。[路线图各边的证据和问题](results/overview/edges.csv)与[各轮设计时已知信息](REVIEW.md)可以交叉查阅。并行执行的[进程回执时间表](results/overview/chronology.csv)按各目录首份退出码文件的落盘时间排序，北京时间。首末记录可含测试、准备、故障、复验和打包，不代表精确启动、运行耗时或每项结论的先后。文件名相对 `.tmp/e006/extension/`。GPU 的实际起止使用[进程签收账](results/overview/resources/gpu_processes.csv)。

快速定位　[P23](gate_limits/RESULTS.md) · [P17](site_intervention/RESULTS.md) · [P29](three_actions/RESULTS.md) · [P19](spatial_coverage/RESULTS.md) · [P31](risk_crossing/RESULTS.md) · [P46](fixed_static/RESULTS.md) · [P55](joint_switch/RESULTS.md) · [P57](peak_balance/RESULTS.md) · [P61](peak_prefix/RESULTS.md) · [P25](residual_scale/RESULTS.md)

## 01　异常度、正常回答与空间保留

| 序 | 结果与类型 | 检验的问题 | 观察 | 边界与取舍 | 定位 |
|---:|---|---|---|---|---|
| 1 | [P1](adaptive/RESULTS.md) · 单次 | 何时切换端点 | 537 条中 68 条在 V 胜 AP192，最高微小检出 339 | 仅加回答均值差也到 339，须另查空间保留 | [设计](adaptive/POLICY.md) · [表](adaptive/results/) |
| 2 | [P2](context/RESULTS.md) · 单次 | 中心与邻域共同保留 | V 最高 355/51，仅偏移诊断 363/53 | 先分开回答偏移与选格质量 | [设计](context/PLAN.md) · [表](context/results/) |
| 3 | [P3](severity/RESULTS.md) · 单次 | 融合多层异常图 | V 367/51，M 83/23，K AP 60.05% | V 过线，M 误报是代价，保留作早期见证 | [设计](severity/PLAN.md) · [表](severity/results/) |
| 4 | [P6](local_reference/RESULTS.md) · 单次 | 按近邻正常图选公式 | V 有 1084/1228 胜 AP192，0 条胜 P3 见证 | 是否需要相似参考仍取决于端点菜单 | [设计](local_reference/PLAN.md) · [表](local_reference/results/) |
| 5 | [P7](response_model/RESULTS.md) · 拟合 | 仅用正常库拟合回答 | V 1302 条过线，去偏移后仅余 2 条 | 两条都选 A 的表征层，检出差区间跨零 | [设计](response_model/PLAN.md) · [表](response_model/results/) |
| 6 | [P9](map_shape/RESULTS.md) · 直读 | 异常度本身能到哪里 | MS0924 在 V 为 472/48，K 搜索峰 AP 83.26% | 保留作风险信号，不能计入语言回答 | [设计](map_shape/PLAN.md) · [表](map_shape/results/) |
| 7 | [P9b](elastic/RESULTS.md) · 单次 | 调节异常信号尺度 | 4301 条中 V 微小峰 373，较 P3 增报 1，AUROC 低 0.33 点 | 追踪同端点与异端点的排序贡献 | [设计](elastic/PLAN.md) · [表](elastic/results/) |
| 8 | [P9c](background/RESULTS.md) · 直读 | 全实数背景权重 | 前 1 格无三库近峰交集，3、6、12 格由负移向正 | 按聚合宽度保留多段，检查并列瞬间 | [设计](background/PLAN.md) · [表](background/results/) |
| 9 | [P11](matched/RESULTS.md) · 匹配 | 匹配回答均值 | V 多留前六格比少留多检 53.3，较 AP192 少 2 | 707/722 沿用 AP192，需两侧都换 | [设计](matched/PLAN.md) · [表](matched/results/) |
| 10 | [P12](moments/RESULTS.md) · 匹配 | 同步限制二阶矩 | 最严条件下 V 仍多留约 20 点微小面积，报警差不明 | 扣偏移后有反例，保留空间解释 | [设计](moments/PLAN.md) · [表](moments/results/) |

## 02　换图、换格与按类别拆解

| 序 | 结果与类型 | 检验的问题 | 观察 | 边界与取舍 | 定位 |
|---:|---|---|---|---|---|
| 11 | [P13](transmission/RESULTS.md) · 单次 | 两档扩为四档 | V 网格 1124/1848 胜 AP192，无一胜 P3 | 全实数扫门后仅一段宽约 0.0128 胜 P3 | [设计](transmission/PLAN.md) · [表](transmission/results/) |
| 12 | [P14](reassignment/RESULTS.md) · 重排 | 相同使用频次换图 | V 17/26 排序优于产品内重排，保留 16 档后同时区间支持 0 条 | 粗风险有用，逐格解释待证 | [设计](reassignment/PLAN.md) · [表](reassignment/results/) |
| 13 | [P14b](paired_binary/RESULTS.md) · 重排 | 异图胜率替代均值 | V 中心窗少检 5.83，重排后差距减少 3.54 | 28 产品中 19 个实际同路 | [设计](paired_binary/PLAN.md) · [表](paired_binary/results/) |
| 14 | [P14c](label_diagnostic/RESULTS.md) · 标签 | 保持类别触发频次 | M 总检出差 11.01 中有 9.18 来自校准分配 | 警惕正常尾部改变固定工作点 | [设计](label_diagnostic/PLAN.md) · [表](label_diagnostic/results/) |
| 15 | [P14d](pair_exchange/RESULTS.md) · 重排 | 交换 DivPrune 与 SETS | K 有对照的 14 个比较中，实际回答 AP 和 AUROC 都未排除零 | 极端交换缺少等量对照 | [设计](pair_exchange/PLAN.md) · [表](pair_exchange/results/) |
| 16 | [P14e](restore_sides/RESULTS.md) · 标签 | 恢复哪一类图的选路 | cable 异常侧 113/120 点为正，正常侧 119 点为负 | 相反作用会掩盖产品差别 | [设计](restore_sides/PLAN.md) · [表](restore_sides/results/) |
| 17 | [P14f](high_group/RESULTS.md) · 标签 | 高风险组逐图恢复 | K 组内多胜 20 对，对全库 AUROC 仅贡献 0.020 点 | 35 正 4 负，组内与跨组须分开 | [设计](high_group/PLAN.md) · [表](high_group/results/) |
| 18 | [P15](equal_support/RESULTS.md) · 匹配 | 同换格数、异保留量 | V 最严约束下期望 268.68 对 265.49，均低于 299 | 有方向差仍不足以换掉 AP192 | [设计](equal_support/PLAN.md) · [表](equal_support/results/) |
| 19 | [P15b](risk_pairs/RESULTS.md) · 标签 | 高低风险分别多留 | M 高档 13/15 产品正向，V 高档仅 6/12 | 不能用同一档位概括三库 | [设计](risk_pairs/PLAN.md) · [表](risk_pairs/results/) |
| 20 | [P15c](fixed_composition/RESULTS.md) · 标签 | 固定正常和两类异常构成 | K 原 AP 差 3.383 点，重排均值 1.657 点 | 去偏后残差缩至 0.307 点 | [设计](fixed_composition/PLAN.md) · [表](fixed_composition/results/) |

## 03　尺度、排序、端点和静态交叉

| 序 | 结果与类型 | 检验的问题 | 观察 | 边界与取舍 | 定位 |
|---:|---|---|---|---|---|
| 21 | [P8geo](scales/GEOMETRY.md) · 几何 | 极端参数是否定型 | λ=64 距纯异常平均 1.43 格，762/876 张集合仍不同 | 同集后可再分开，不能用有限大表示极限 | [设计](scales/PLAN.md) · [表](scales/results/) |
| 22 | [P15d](ap_expectation/RESULTS.md) · 匹配 | 积分复算随机路由 AP | K 正反向期望差 2.337 点，小于五种子的 3.383 | 正向 43.798% 仍低于 AP192 | [设计](ap_expectation/PLAN.md) · [表](ap_expectation/results/) |
| 23 | [P18](risk_proxy/RESULTS.md) · 单次 | 按正常尾部胜率选端点 | V、M 共同 188/2584 过 AP192，V 无一严格胜 P3 | 保留不同端点目标和分位 | [设计](risk_proxy/PLAN.md) · [表](risk_proxy/results/) |
| 24 | [P15e](rank_match/RESULTS.md) · 标签 | 再匹配原答排序位置 | K 去偏残差从 0.582 点降到 0.030 点 | 原有排序构成可解释一部分差异 | [设计](rank_match/PLAN.md) · [表](rank_match/results/) |
| 25 | [P18b](high_endpoint/RESULTS.md) · 单次 | 高风险改用 B1 | K 对 ST 在四个信号下 AP 均多约 1 点，同构成随机分档也能得到 | 更换对照会改变解释 | [设计](high_endpoint/PLAN.md) · [表](high_endpoint/results/) |
| 26 | [P18c](matched_offset/RESULTS.md) · 改分 | 只写入高低分差 | V 固定 SETS 时 282/61 可到 393/52 | 此为机制对照，移出单次压缩候选 | [设计](matched_offset/PLAN.md) · [表](matched_offset/results/) |
| 27 | [P18d](consensus/RESULTS.md) · 单次 | 投票与连续融合 | V 有两个相邻点胜 P3，但两点三项差的同时区间均跨零 | 均值与单信号均保留 | [设计](consensus/PLAN.md) · [表](consensus/results/) |
| 28 | [P18e](compression/RESULTS.md) · 汇总 | 统一 12 项对照 | 17860 条历史记录中 6 条三库过线，均出自 P9b | 均有阈值扰动失守，K 微小均 0/8 | [设计](compression/PLAN.md) · [表](compression/results/) |
| 29 | [P20](split_width/RESULTS.md) · 单次 | 高低档宽度分开 | 2352 项有 16 项过 12 对照，14 种选择中新增 8 种 | 独立扰动两侧阈值后有失守 | [设计](split_width/PLAN.md) · [表](split_width/results/) |
| 30 | [F155](FACTOR_RESULTS.md) · 固定 | 交叉五项参数 | V、M、K 分别有 0、86、116 项胜 AP192，K 最高 53.8532% | D 和 A 收益随 λ 变化，保留固定强对手 | [设计](PLAN.md) · [表](results/factor/) |

## 04　实际切换、竞争对照与开发集

| 序 | 结果与类型 | 检验的问题 | 观察 | 边界与取舍 | 定位 |
|---:|---|---|---|---|---|
| 31 | [P20b](top_tier/RESULTS.md) · 单次 | 收紧最高档 | Min4 只改最高档的 AP 差 V −0.47、K +2.06 点 | 效果取决于端点表和库 | [设计](top_tier/PLAN.md) · [表](top_tier/results/) |
| 32 | [P4](conditional/RESULTS.md) · 单次 | 高低风险切换同一对参数 | 703 条同过两主库 AP192，加 K 的 AP 后余 688 | V 一例救回 54 又丢 33，救回中 29 张面积反降 | [设计](conditional/PLAN.md) · [表](conditional/results/) |
| 33 | [P8](scales/RESULTS.md) · 单次 | 让一项参数按图改变 | 对 AP192 两主库同过，风险门 24 条，离散度门 1 条 | SC0857 从 D1 的 512 邻居切至 9，未锁定区间 | [设计](scales/PLAN.md) · [表](scales/results/) |
| 34 | [P20d](lower_trace/RESULTS.md) · 标签 | 低档下调如何影响高档 | K 未换路的最高档正图贡献 +3.614 点，低档正图 −0.646 点 | AP 包含其他图移位的影响 | [设计](lower_trace/PLAN.md) · [表](lower_trace/results/) |
| 35 | [P20c](width_swap/RESULTS.md) · 改分 | 回答均值与剩余分数互换 | V 两条路径同为 369/50，宏 AP 相差 0.52 点 | 总数相同仍有双向换图 | [设计](width_swap/PLAN.md) · [表](width_swap/results/) |
| 36 | [P5](challengers/RESULTS.md) · 固定 | 补入 12 个强对照 | V、M 各 0 项严格胜 AP192，K 6 项 AP 更高 | 低误报和高检出来自不同配置，纳入联合比较 | [设计](challengers/PLAN.md) · [表](challengers/results/) |
| 37 | [P10](wide/RESULTS.md) · 开发 | 邻居数扩大至 4096 | K 开发 AP 在该处 D1 77.86%、A1 70.75% | 相似度与异常度的 k 不能通用，勿当测试成绩 | [设计](wide/PLAN.md) · [表](wide/results/) |
| 38 | [P20e](level_steps/RESULTS.md) · 单次 | 只下调指定风险档 | 1056 项分别有 268、2、613 过 12 项，无三库共同胜者 | 保留低门限，区分报警和排序 | [设计](level_steps/PLAN.md) · [表](level_steps/results/) |
| 39 | [P22](pressure/RESULTS.md) · 汇总 | 从 12 扩到 24 项 | 26 个标签过原 12 项，尚无一个同过 24 项 | 逐一胜过对手不能拼成一个胜者 | [设计](pressure/PLAN.md) · [表](pressure/results/) |
| 40 | [P16](expanded_normal/RESULTS.md) · 正常 | 225 个端点做正常留一 | M 测试正常均值与尾部分位的秩相关为 0.887 和 0.536 | 预测误报比预测平均分更难 | [设计](expanded_normal/PLAN.md) · [表](expanded_normal/results/) |

## 05　过 24 项、破同分和条件交互

| 序 | 结果与类型 | 检验的问题 | 观察 | 边界与取舍 | 定位 |
|---:|---|---|---|---|---|
| 41 | [P23](gate_limits/RESULTS.md) · 单次 | 打通 24 项需改多少项 | MS0165 取 (2.6844,4.5967] 附近，只把 λ 从 2 提到 8 即可过线 | 首个简洁见证，端点精确值见原表 | [设计](gate_limits/PLAN.md) · [表](gate_limits/results/) |
| 42 | [P21](centering/RESULTS.md) · 改分 | 端点均值的解释力 | 11186 条有 712 条真实同胜 AP192，可算诊断中仅偏移 273、去偏移 90 | 检查分数并列与产品差别 | [设计](centering/PLAN.md) · [表](centering/results/) |
| 43 | [P21b](tie_resolution/RESULTS.md) · 改分 | 排除破同分的假增量 | K 去均值后 4003/4005 对正向，归并近同分后余 1908 对 | 撤回单纯按去偏结果归因 | [设计](tie_resolution/PLAN.md) · [表](tie_resolution/results/) |
| 44 | [P23b](gate_precision/RESULTS.md) · 敏感性 | 更换报警和并列读法 | 81279 个过线状态中 13984 个通过 12 读法，仅改变压线报警已损失 64933 | 重点查正常阈值 | [设计](gate_precision/PLAN.md) · [表](gate_precision/results/) |
| 45 | [P21c](high_side/RESULTS.md) · 标签 | 全局与档内排序 | K 有 687 条全库 AP 提高，其中 306 条高档内下降 | 检验跨档收益与档内损失 | [设计](high_side/PLAN.md) · [表](high_side/results/) |
| 46 | [P24](switch_effects/RESULTS.md) · 重排 | 分开测试选路与重校准 | 358 个中点各重排 255 次，打乱测试分配后 0 次保住 24 项优势 | 触发对象重要，仍有位置偏移解释 | [设计](switch_effects/PLAN.md) · [表](switch_effects/results/) |
| 47 | [P21d](two_sides/RESULTS.md) · 标签 | 两侧是否各有偏好 | 41 条两侧互补且过 AP192，5 种匹配后仅 CT8797 仍胜置换均值 | 它只过 2/24，互补不等于整体强 | [设计](two_sides/PLAN.md) · [表](two_sides/results/) |
| 48 | [P24b](coupled_axes/RESULTS.md) · 单次 | 检出和门限宽度如何交互 | 固定低侧 2 FO，单提权重 V 327/40，再换秩覆盖 323/37 | 前者推高检出，后者扩大可用门限 | [设计](coupled_axes/PLAN.md) · [表](coupled_axes/results/) |
| 49 | [P26](host_frontier/RESULTS.md) · 单次 | 225 个端点的边界 | 首见同过 24 项且 27 次删产品均过的连续段，仅过 8 种读法 | 必须在同一位置合取不同检验 | [设计](host_frontier/PLAN.md) · [表](host_frontier/results/) |
| 50 | [P21e](stratum_swap/RESULTS.md) · 标签 | 固定真值分层重排 | K 的 150 个扩 λ 方向有 21 个互补且全库胜两端，重排异常后均值 4.72 | 再控原排序会削弱差别 | [设计](stratum_swap/PLAN.md) · [表](stratum_swap/results/) |

## 06　重校准、直接干预和集中度

| 序 | 结果与类型 | 检验的问题 | 观察 | 边界与取舍 | 定位 |
|---:|---|---|---|---|---|
| 51 | [P26b](operating_curve/RESULTS.md) · 敏感性 | 固定误报率后还赢吗 | 两库 5% 处有 397/453 胜 24 项，1%–10% 全段胜者 0 | 保留工作点曲线 | [设计](operating_curve/PLAN.md) · [表](operating_curve/results/) |
| 52 | [P26c](paired_replay/RESULTS.md) · 重抽 | 原分胜者重新校准 | 1506 个中点均过原分，M 最多 678/2000 抽仍过 24 项 | 转向逐库最低胜次 | [设计](paired_replay/PLAN.md) · [表](paired_replay/results/) |
| 53 | [P26d](calibration_split/RESULTS.md) · 重抽 | 只换校准样本 | HP00474 在 M 比均值平移多检 3 张，重校准有 455 抽反少 | 检查正常尾部与其他异常排序 | [设计](calibration_split/PLAN.md) · [表](calibration_split/results/) |
| 54 | [P17](site_intervention/RESULTS.md) · 固定 | 直接移除和补入热点 | V 换最高一格 299→247，56 项均少检，M 有 6 项胜 AP192 | 保护峰格，保留尾部替换选项 | [设计](site_intervention/PLAN.md) · [表](site_intervention/results/) |
| 55 | [P27](risk_panorama/RESULTS.md) · 单次 | 1414 个风险信号全门限 | 550 方向余 12 个完整段、554 个位置 | 存在严格交集，单张换路即可跨出边界 | [设计](risk_panorama/PLAN.md) · [表](risk_panorama/results/) |
| 56 | [P27b](reference_floor/RESULTS.md) · 重抽 | 误报最少者是否固定 | 原最低者在 V 496、M 697 抽仍为最低之一 | 每抽须重选各指标最强对照 | [设计](reference_floor/PLAN.md) · [表](reference_floor/results/) |
| 57 | [P28](concentration/RESULTS.md) · 单次 | 加入集中与分散 | 完整交集 220342 处，再胜原风险门余 638 处 | 只切 λ 可完整通过，同时改善旧门要看组合 | [设计](concentration/PLAN.md) · [表](concentration/results/) |
| 58 | [P28b](concentration_stability/RESULTS.md) · 重抽 | 只改校准或只改回答 | 两项都改有 58 个中点改善两库报警，再看排序余 8 | 这 8 个单独改一侧均不满足两库报警条件 | [设计](concentration_stability/PLAN.md) · [表](concentration_stability/results/) |
| 59 | [P28c](tail_reassignment/RESULTS.md) · 标签 | 高端换路落在哪类图 | 638 处若固定原阈值只改回答，V 多检微小者 0 | 分散分支需要单独的端点 | [设计](tail_reassignment/PLAN.md) · [表](tail_reassignment/results/) |
| 60 | [P28d](tail_exchange/RESULTS.md) · 重排 | 固定换图数后比较风险距离 | 13 个代表位置，近风险通常较好，换完可配图后联合改善均消失 | 保留风险大小与集中度两个信号 | [设计](tail_exchange/PLAN.md) · [表](tail_exchange/results/) |

## 07　三动作、强度与全量重抽

| 序 | 结果与类型 | 检验的问题 | 观察 | 边界与取舍 | 定位 |
|---:|---|---|---|---|---|
| 61 | [P28e](class_exchange/RESULTS.md) · 标签 | 保持同类别再交换 | K 的近减远 AP 差由 3.125 点到严格同类的 −0.193 点 | 微小同类可换对为零 | [设计](class_exchange/PLAN.md) · [表](class_exchange/results/) |
| 62 | [P21f](exact_exchange/RESULTS.md) · 标签 | 真值与旧分差完全相同 | K 正常图换一对，原 21 个方向余 19–23，其他异常换一对为 2–28 | 低档异常影响大 | [设计](exact_exchange/PLAN.md) · [表](exact_exchange/results/) |
| 63 | [P29b](lambda_levels/RESULTS.md) · 单次 | 三个分支只换 λ | 4 个中点各 27 种分配，只有 2/4/8 完整过线，最低库峰 24.40% | 相对 2/8/8 的 929 处 M 全升、V 全降 | [设计](lambda_levels/PLAN.md) · [表](lambda_levels/results/) |
| 64 | [P21g](exchange_precision/RESULTS.md) · 标签 | 同分交换的失败位置 | 546 次比较中 135 次退出，125 次至少一种读法失去低档 AP 优势 | 仅 26 对其他异常支持 | [设计](exchange_precision/PLAN.md) · [表](exchange_precision/results/) |
| 65 | [P29c](tri_frontier/RESULTS.md) · 重抽 | 三动作前沿保留哪些点 | 28029 个标签最高 50.00%，分数相同仍保留原标签 | 继续核对前沿之外的全部位置 | [设计](tri_frontier/PLAN.md) · [表](tri_frontier/results/) |
| 66 | [P29d](lambda_background/RESULTS.md) · 单次 | 三档权重换抑制背景 | 500 背景下 2/4/8 对 2/2/8 有 383 次满足预设增益，对 2/8/8 为 0 | 增益取决于简化对照 | [设计](lambda_background/PLAN.md) · [表](lambda_background/results/) |
| 67 | [P29](three_actions/RESULTS.md) · 单次 | 分散图独用第三动作 | 1315 处完整且赢同位四种简化，再加删产品余量为 0 | 结构增量与重抽最稳位置不同 | [设计](three_actions/PLAN.md) · [表](three_actions/results/) |
| 68 | [P19](spatial_coverage/RESULTS.md) · 固定 | 空间覆盖需求重新加权 | 60 项里 V 有 1、M 有 18 胜 AP192，无交集 | 强抑制导致的 V 平均检出损失从 25.38 缩到 1.50 | [设计](spatial_coverage/PLAN.md) · [表](spatial_coverage/results/) |
| 69 | [P33](tri_everywhere/RESULTS.md) · 重抽 | 回查所有 P29 完整状态 | 12848475 处重抽，20 处过半，最低库峰 50.15% | 前沿漏掉 19 组不同分数，仅比半数多 3 抽 | [设计](tri_everywhere/PLAN.md) · [表](tri_everywhere/results/) |
| 70 | [P31](risk_crossing/RESULTS.md) · 单次 | 同时调整两道门 | 878 处过半，峰 53.35%，同轴 150 个相邻状态均过半 | 保留前三分支配合与双门范围 | [设计](risk_crossing/PLAN.md) · [表](risk_crossing/results/) |

## 08　双门区域、组合回查和简化

| 序 | 结果与类型 | 检验的问题 | 观察 | 边界与取舍 | 定位 |
|---:|---|---|---|---|---|
| 71 | [P37](signal_range/RESULTS.md) · 单次 | 扩大整图权重 | 4760 个过半位置全用前两格，前一、前三峰 40.55%、47.20% | 尾部宽度与全局项需联动 | [设计](signal_range/PLAN.md) · [表](signal_range/results/) |
| 72 | [P34](threshold_surface/RESULTS.md) · 单次 | 双门连续区域 | 250202 个过半位置全用 3×3，MS0298 有单点峰，MS0297 支持宽区域 | 区分可用邻域和最高点 | [设计](threshold_surface/PLAN.md) · [表](threshold_surface/results/) |
| 73 | [P35](structure_pressure/RESULTS.md) · 重抽 | 再赢自己的三个静态动作 | 59693 种动作分配仅 24 条仍过半，均为 RGD093 | 各自的对手不相同，须固定公共参照 | [设计](structure_pressure/PLAN.md) · [表](structure_pressure/results/) |
| 74 | [P39](tail_mixture/RESULTS.md) · 单次 | 前两格与前三格混合 | 45% 与 55% 的均值混合，主峰提高到 56.50% | 继续查两门宽度和动作配合 | [设计](tail_mixture/PLAN.md) · [表](tail_mixture/results/) |
| 75 | [P40](full_cube/RESULTS.md) · 单次 | 放开三支动作 | 144 个门各试 341³ 组合，补回 2 处过半，峰仍 53.10% | 局部优选会漏掉可用分支 | [设计](full_cube/PLAN.md) · [表](full_cube/results/) |
| 76 | [P43](mixture_pressure/RESULTS.md) · 重抽 | 混合风险再加自身对照 | 主峰 56.50%，再赢自己的动作有 2122 个过半位置 | RGD093 占 1940 处，对照身份有影响 | [设计](mixture_pressure/PLAN.md) · [表](mixture_pressure/results/) |
| 77 | [P32](adaptive_coverage/RESULTS.md) · 单次 | 分散侧只改抑制与覆盖 | 过半 320 处，最低库峰 52.30%，换 3×3 方案峰 53.35% | 两组各有合适的集中度门 | [设计](adaptive_coverage/PLAN.md) · [表](adaptive_coverage/results/) |
| 78 | [P45](upper_action/RESULTS.md) · 单次 | 集中端权重与抑制 | 固定 0.1 配秩覆盖和 λ8 峰 56.50%，关闭抑制 λ12、16 亦过半 | 大 λ 未配全套开抑制对照 | [设计](upper_action/PLAN.md) · [表](upper_action/results/) |
| 79 | [P42](mixture_cube/RESULTS.md) · 单次 | 混合风险重开三支 | 320 个门有 25 个过半，过半的动作组合从 2 到 8 | 新增替代方案，峰仍 56.50% | [设计](mixture_cube/PLAN.md) · [表](mixture_cube/results/) |
| 80 | [P47](dual_scale/RESULTS.md) · 单次 | 小范围二次判断 | 主峰 56.50%，公共峰 50.65%，分别来自 TM0177、TM0711 | 公共过半最长 26 状态段相交仅 995 抽 | [设计](dual_scale/PLAN.md) · [表](dual_scale/results/) |

## 09　公共对照、前缀与两侧分工

| 序 | 结果与类型 | 检验的问题 | 观察 | 边界与取舍 | 定位 |
|---:|---|---|---|---|---|
| 81 | [P46](fixed_static/RESULTS.md) · 重抽 | 统一六个固定动作 | P35、P43 入选集合再过 24+6 的分别 0、36 处，峰 49.00%、50.65% | 相同对手下两种背景优先级翻转 | [设计](fixed_static/PLAN.md) · [表](fixed_static/results/) |
| 82 | [P51](coverage_transfer/RESULTS.md) · 重抽 | 集中支由秩覆盖换原覆盖 | P42 可比 83 对中 V 68 对升，M 与 K 各 83 对均降 | 用视觉选序差异决定何时换 | [设计](coverage_transfer/PLAN.md) · [表](coverage_transfer/results/) |
| 83 | [P49](low_crossing/RESULTS.md) · 单次 | 替换 40 种低侧动作 | 统一应用时主峰 56.50%、公共峰 50.65% 未提高 | 只改校准的结果另列，不部署 | [设计](low_crossing/PLAN.md) · [表](low_crossing/results/) |
| 84 | [P48](suppression_mixture/RESULTS.md) · 单次 | 改变分散侧抑制 | 主峰 54.00%，公共峰 48.80% | 保留原覆盖低档与无抑制残差搭配 | [设计](suppression_mixture/PLAN.md) · [表](suppression_mixture/results/) |
| 85 | [P50](tail_width/RESULTS.md) · 单次 | 增减宽尾与整图分量 | 58 个并列主峰为 56.50%，公共峰 49.25% | 低侧改变后，5×5 也能胜出 | [设计](tail_width/PLAN.md) · [表](tail_width/results/) |
| 86 | [P52](coverage_choice/RESULTS.md) · 单次 | 比较两套选序前 96 步 | 单向换位数至少 3 用 FO，主峰 58.85%、公共峰 51.95% | 需计算两条视觉选序，仍只答一次 | [设计](coverage_choice/PLAN.md) · [表](coverage_choice/results/) |
| 87 | [P53](normal_switch/RESULTS.md) · 单次 | 低侧也按集中度分流 | 72463 同时给出主峰 58.35%、公共峰 55.60% | 低风险仍有条件选择收益 | [设计](normal_switch/PLAN.md) · [表](normal_switch/results/) |
| 88 | [P54](prefix_boundary/RESULTS.md) · 单次 | 扫前缀长度和换位数 | 主峰 60.45% 用 180 步至少 4，公共峰 54.15% 用 41 步无换位 | 两种方向都保留 | [设计](prefix_boundary/PLAN.md) · [表](prefix_boundary/results/) |
| 89 | [P44](mixture_surface/RESULTS.md) · 敏感性 | 风险与集中度同时移门 | TM0177 整片同胜 55.25%，风险窗扩为 1.295–1.305 后 47.75% | 逐点过半不推出整窗过半 | [设计](mixture_surface/PLAN.md) · [表](mixture_surface/results/) |
| 90 | [P55](joint_switch/RESULTS.md) · 单次 | 两侧选择做交叉 | 同一例公共从固定 46.45% 到单改 48.05%、47.85%，双改 51.90% | 有 4547 组仅双改过半，也有 2362 组反向 | [设计](joint_switch/PLAN.md) · [表](joint_switch/results/) |

## 10　风险加权、组合、反例与残差轴

| 序 | 结果与类型 | 检验的问题 | 观察 | 边界与取舍 | 定位 |
|---:|---|---|---|---|---|
| 91 | [P30](risk_blend/RESULTS.md) · 单次 | 风险加集中度做两分支 | 纯风险峰 29.45%，混合后 35.25%，37417 个完整点单对 AP192 均过半 | 较单一参照有用，保留简化结构 | [设计](risk_blend/PLAN.md) · [表](risk_blend/results/) |
| 92 | [P56](policy_range/RESULTS.md) · 单次 | 沿风险门连续比较 | TM0148 公共峰 59.10% 有 36 个相邻状态，主峰 62.10% 仅 1 个 | 区分峰值与移动范围 | [设计](policy_range/PLAN.md) · [表](policy_range/results/) |
| 93 | [P57](peak_balance/RESULTS.md) · 单次 | 把更多权重给第二格 | 主峰 63.45%、公共峰 60.45%，三门宽窗下限 57.60% | 保留弱整图项和零整图项两支 | [设计](peak_balance/PLAN.md) · [表](peak_balance/results/) |
| 94 | [P58](linked_concentration/RESULTS.md) · 单次 | 共用集中度门 | 只移动低侧门公共峰 59.55%，两侧共门 59.20% | 前者仍比较两套选序，固定 FR 的组内峰为 55.75% | [设计](linked_concentration/PLAN.md) · [表](linked_concentration/results/) |
| 95 | [P59](conditional_prefix/RESULTS.md) · 单次 | 前缀能否跨低侧条件 | 178 步公共峰 59.40%，12 个背景取交后 170 步达 57.30% | 另有第 37 步反方向的可行点 | [设计](conditional_prefix/PLAN.md) · [表](conditional_prefix/results/) |
| 96 | [P60](matched_exchange/RESULTS.md) · 重排 | 同频分层调换 | 112 组中 76 组胜过重排中位数，36 组下降 | 前 96 步恰换 3 格在 8 组全升，恰 2 格全降 | [设计](matched_exchange/PLAN.md) · [表](matched_exchange/results/) |
| 97 | [P61](peak_prefix/RESULTS.md) · 单次 | 合并次高格与前缀选择 | 主峰 64.55%、公共峰 62.25%，两个 18 点窗各 59.50% | 优先复查 160510，保留 36231 和两窗 | [设计](peak_prefix/PLAN.md) · [表](peak_prefix/results/) |
| 98 | [P63](separate_gates/RESULTS.md) · 敏感性 | 高低两门错开 | 整窗最低 55.60%，领先 3.05 点，恢复一张 leather 后反落后 0.60 点 | 未作完整压力筛选，不入候选排名 | [设计](separate_gates/PLAN.md) · [表](separate_gates/results/) |
| 99 | [P62](third_peak/RESULTS.md) · 单次 | 给第三格独立权重 | 主峰 63.50% 仅多 1 抽，公共峰 60.45% 仍取零权重 | 部分宽度受益，单图跨门影响大 | [设计](third_peak/PLAN.md) · [表](third_peak/results/) |
| 100 | [P25](residual_scale/RESULTS.md) · 固定与单次 | 残差下把 λ 扩至 16384 | 新增固定 71 项无三库胜者，535 条切换线过 24 项，534 条低侧取 2 | 高端未收敛，11 个代表点中最低库最多 592 抽 | [设计](residual_scale/PLAN.md) · [表](residual_scale/results/) |

## 未启动的四项

2026-12-18 21:27 起停止启动新实验。以下均无正式评估，不计为失败配置，也不计入 100 项。已取消的 36 个等待会话及队列状态见[释放记录](results/overview/resources/release.json)。

| 方案 | 原问题 | 取消的等待会话 | 状态 |
|---|---|---:|---|
| P36（仅 gpu41） | 残差下按条件改变 λ | 8 | 已有准备文件，未启动正式扫描或推理 |
| P38（仅 gpu41） | 改变分散分支的异常权重、D 与抑制 | 14 | 已有准备文件，未启动正式扫描或推理 |
| P41（仅 gpu41） | 窗口尺度混合和两种背景 | 14 | 已有准备文件，未启动正式扫描或推理 |
| P64（仅 gpu41） | 在同一条选择轨迹内混合或切换覆盖方式 | 0 | 仅 CPU 选择器检查，无正式校准、测试和排队 |

## 补充表、边界与工程材料

gpu41 全量目录中的以下 32 张补表没有单独列入各轮封存清单。它们也进入了收尾的全目录逐字节核对。具体文件、审阅包对应关系及未匹配原因见[源文件表](results/overview/inventory/files.csv)、[目录表](results/overview/inventory/directories.csv)和[差集](results/overview/inventory/unmatched.csv)。

| 内容 | 表 |
|---|---|
| 初始 64 项的三库重排 | [initial_landscape](results/initial_landscape.csv) · [initial_families](results/initial_families.csv) · [initial_pairs · gpu41](results/README.md#f4211) |
| 准备与近邻来源 | [preparation](results/preparation.csv) · [preparation_sessions](results/preparation_sessions.csv) · [neighbor_sources](results/neighbor_sources.csv) |
| 跨轮同图等价和汇总区间 | [equivalence · gpu41](results/README.md#f4175) · [unique_rules](results/unique_rules.csv) · [VisA families](results/pooled_families_VisA.csv) · [MVTec families](results/pooled_families_MVTec.csv) · [KSDD2 families](results/pooled_families_KSDD2.csv) · [VisA intervals · gpu41](results/README.md#f4218) · [MVTec intervals · gpu41](results/README.md#f4217) · [KSDD2 intervals · gpu41](results/README.md#f4216) |
| 原端点与交叉网格的标签上界 | [original allocations · gpu41](limits/results/README.md#f2299) · [original binary_products · gpu41](limits/results/README.md#f2300) · [original binary_summary](limits/results/original_binary_summary.csv) · [original bounds · gpu41](limits/results/README.md#f2302) · [original products · gpu41](limits/results/README.md#f2303) · [factor allocations · gpu41](limits/results/README.md#f2289) · [factor binary_products · gpu41](limits/results/README.md#f2290) · [factor bounds · gpu41](limits/results/README.md#f2292) · [factor products · gpu41](limits/results/README.md#f2293) |
| P14f、P16、P10 的补算 | [influence · gpu41](high_group/results/README.md#f1701) · [side_only](high_group/results/side_only.csv) · [paired_tail](expanded_normal/results/transfer/paired_tail.csv) · [matched_changes · gpu41](wide/results/README.md#f5967) |
| P20 系列的逐图与产品复核 | [alarm_recheck · gpu41](width_swap/results/README.md#f6015) · [product_recheck · gpu41](level_steps/results/README.md#f2278) |
| P22 的限制条件 | [bottleneck](pressure/results/grid/bottleneck.csv) · [product_conflicts · gpu41](pressure/results/README.md#f3932) · [subsets · gpu41](pressure/results/README.md#f3937) |

另查[全菜单上界](limits/results/full_bounds.csv)、[二元限制](limits/results/full_binary_summary.csv)和[固定交叉的二元上界](limits/results/factor_binary_summary.csv)。这些计算使用测试标签，不可用于选路。直接视觉到语言的[排名拆分](rank_trace/METHOD.md)与 P18e 联读。P46 的附加映射只校验位置与分流，未作为新轮次。

工程入口包含[全局设计](PLAN.md)、[初始 64 项重读](OVERVIEW.md)、[固定结果导出](gpu_reports/export_assess.py)、[重抽存储约定](operations/COMPACT_DRAWS.md)、[逐项复验](RUNBOOK.md)和[计算资源](RESOURCES.md)。本地空目录 `normal_anchor/` 未承载任何实验。
