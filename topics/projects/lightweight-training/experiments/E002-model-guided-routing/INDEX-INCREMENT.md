# E002 增量研究导航

[取舍与边界](REPORT-INCREMENT.md) · [完整判据与更正链](INCREMENT.md) · [复核方法](RUNBOOK-INCREMENT.md) · [数据与评分协议](README.md) · [紧凑表](results/increment/README.md)

## 最后一组

[跨实验综合](ROUTING.md) · [V1、V7、O5–O7 的结果](REPORT-RESUME.md) · [续接判据](RESUME.md) · [验收与命令](RUNBOOK-RESUME.md) · [续接表](results/continuation/README.md)

| 问题 | 实现与核查 |
|---|---|
| V1 第一次全局读取，换发来的键或值 | [运行](e002/inc_sender.py) · [端点](e002/inc_sender_check.py) · [判读](e002/inc_sender_stats.py) |
| V7 正常图与待检图在窗外竞争 | [算子](e002/inc_compete_op.py) · [运行](e002/inc_compete.py) · [验收](e002/inc_compete_check.py) · [判读](e002/inc_compete_stats.py) |
| O5 正常图前缀能否不互读 | [正常库](e002/inc_history_op.py) · [运行](e002/inc_history.py) · [验收](e002/inc_history_check.py) · [同题与整品重抽](e002/inc_history_stats.py) |
| O6 只换跨图边上的旋转间隔 | [条件与质量](e002/inc_spacing_op.py) · [运行](e002/inc_spacing.py) · [验收](e002/inc_spacing_check.py) · [判读](e002/inc_spacing_stats.py) |
| O7 原生与 AD 入口是否偏好对应池 | [重建注意力](e002/inc_affinity.py) · [逐头验收和判读](e002/inc_affinity_stats.py) |
| 独立子运行和交付 | [父子数据核对](e002/inc_continue_init.py) · [队列](e002/inc_continue_queue.py) · [最后释放](e002/inc_final_gpu.py) · [导出](e002/inc_continue_release.py) · [离线页](e002/inc_continuation_page.py) · [登记](e002/inc_continue_close.py) · [标准库复算](e002/inc_continuation_review.py) |

## 从问题找代码

下表索引包括已实现但尚未实跑的程序。以[增量报告末节](REPORT-INCREMENT.md#本轮边界与接续顺序)和[续接裁决](RESUME.md#第46次讨论跨实验综合)为准。V1 和 V7 后来完成，C3、C4、V4、V5、M9、M10 及 W 上的 S8 仍未得到正式结果。

主文引的是科学判断，本页按实施路径分组。行内数字为方向内部编号，沿用父实验的 R1–2、B1–2 和 D6 第1次。P 是父工件池的代号，P1–10 在方向编号中另指定位问题。R1、R2 在结果表中通常指两份独立支持。以下交叉编号在两个方向里都占次数，同一份原始答案只保留一份来源。

| 问题 | 从哪里看 | 区分了什么 |
|---|---|---|
| 父实验和进入增抽的条件 | [父表](e002/inc_parent.py) · [差例](e002/inc_examples.py) · [张量审计](e002/inc_inventory.py) · [增抽](e002/inc_expand.py) · [验收](e002/inc_freeze.py) | 34件与5件反例、权重相同部分、发现池工件组和支持排除 |
| L1–8 比较行怎么起作用 | [轨迹](e002/inc_relay.py) · [区域](e002/inc_paths.py) · [语义](e002/inc_sem.py) · [双尾](e002/inc_twin.py) · [原生](e002/inc_tail.py) · [删行](e002/inc_ablate.py) · [位置](e002/inc_slot.py) · [内容](e002/inc_slot_content.py) | 比较行入口、读图后传递的内容、实际删行代价、位置与回答偏移 |
| S 局部与外围 | [整格移植](e002/inc_graft.py) · [像素](e002/inc_pixel.py) · [接缝](e002/inc_seam.py) · [外窗来源](e002/inc_field.py) · [塔内裁窗](e002/inc_crop.py) · [实现](e002/inc_window_tail.py) · [定长补窗](e002/inc_pad.py) | 拼接物、疑点对外传递、疑点读入外围和真实计算量 |
| M1–6 格内最小单位 | [匹配](e002/inc_match.py) · [子块](e002/inc_subcell.py) · [控幅度](e002/inc_equalpatch.py) · [稀疏情形](e002/inc_transport.py) · [局部增强](e002/inc_amplify.py) | 同格兄弟、角度与剂量、插入与移除不对称、无标注可采用性 |
| R3–10 正常参考 | [真格与均值](e002/inc_routes.py) · [赔率](e002/inc_weight.py) · [精度重试](e002/inc_weight_retry.py) · [前缀](e002/inc_prefix.py) · [缓存](e002/inc_kv.py) | 增加实际参考内容、改变质量、缓存与按层读入 |
| D6 第2–10次 谁读参考 | [等量切边](e002/inc_cut.py) · [分读者](e002/inc_readers.py) · [复验](e002/inc_readers_x.py) · [质量和条件值](e002/inc_mass.py) · [查库](e002/inc_few_readers.py) · [分配](e002/inc_bank_allocation.py) · [邻居](e002/inc_guided_read.py) · [文字键值](e002/inc_text_kv.py) · [供体](e002/inc_bank_source.py) | 读入正常图的主体、跨品报警预算和同品排序、生成语义代价 |
| B3–7 表达偏离 | [增大](e002/inc_options.py) · [缩小](e002/inc_shrink.py) · [参考端](e002/inc_reflect.py) · [格内](e002/inc_amplify.py) | 配对方向、范数、角度和异件剂量，B7兼M6 |
| G1–10 留哪些格子 | [选格](e002/inc_routes.py) · [排序](e002/inc_rank.py) · [配套](e002/inc_context.py) · [按题](e002/inc_attend.py) · [全域](e002/inc_search.py) · [反向](e002/inc_reverse.py) · [先搜再选](e002/inc_global.py) · [覆盖差例](e002/inc_coverage.py) · [分组](e002/inc_partition.py) | 位置覆盖、诊断是否改善、全域和局部何者先做，G10兼K3 |
| A1–10 两图怎么分配 | [主生成](e002/inc_native.py) · [背景](e002/inc_backdrop.py) · [四角](e002/inc_corner_identity.py) · [分层](e002/inc_corner_strata.py) · [坐标与内容](e002/inc_surround.py) · [对内与对外](e002/inc_carrier.py) | A2兼R5，A4兼G4/R6，A5兼G5。完整支持能改变待检长短的结论 |
| J1–10 支持与待检的对应 | [选择和读取](e002/inc_cross.py) · [盲坐标](e002/inc_blind.py) · [窗口](e002/inc_window.py) · [同位填充](e002/inc_counterpart.py) · [换机位](e002/inc_source_swap.py) · [分阶段](e002/inc_camera.py) · [菜单](e002/inc_label_grid.py) · [双来源](e002/inc_bank_source.py) · [四因素](e002/inc_switch.py) | 参考身份、机位、对应集合、几何和计分校准，J9兼D6第10次 |
| O1–2、Z1 与 H1–3 | [序列](e002/inc_order.py) · [平衡读序](e002/inc_prefix_order.py) · [放大窗口](e002/inc_zoom.py) · [预测位](e002/inc_focus.py) · [象限](e002/inc_type_focus.py) · [词尾](e002/inc_word_attention.py) | 次序、局部分辨率、强制改变读图偏好，O2兼K6 |
| K 类型信号 | [轨迹](e002/inc_semtrace.py) · [几何](e002/inc_semantic_geometry.py) · [显著性](e002/inc_strength.py) · [分组](e002/inc_group.py) · [次序](e002/inc_ordinal.py) · [中间读出](e002/inc_lens.py) · [文字来源](e002/inc_text_source.py) · [票区](e002/inc_region.py) · [类名](e002/inc_wordswap.py) | 是否分开具体类别、是否对应题面、能否落到实答 |
| P1–10 位置 | [坐标](e002/inc_place.py) · [先验](e002/inc_prior.py) · [镜像](e002/inc_mirror.py) · [投票](e002/inc_vote.py) · [复验](e002/inc_views.py) · [对角](e002/inc_diagonal.py) · [单视角](e002/inc_cheapgeo.py) · [加权](e002/inc_reweight_geo.py) · [三问联结](e002/inc_diagnosis.py) | 模型何时愿意指方位、外部几何直接输出的不同成本 |
| F 二元门与具体项 | [直接分数](e002/inc_direct.py) · [门控](e002/inc_ground.py) · [融合](e002/inc_fuse.py) · [格内外](e002/inc_inout.py) · [原生与几何](e002/inc_geom_fuse.py) · [缺件](e002/inc_qs.py) · [具体类先验](e002/inc_type_prior.py) · [自填](e002/inc_type_remove.py) · [偏置](e002/inc_bias.py) | F2a、F2b 分列。报警7次，具体类4次。F10兼T7，均结束 |
| T1–10 计算和风险 | [二次调用](e002/inc_triage.py) · [等量单次](e002/inc_mid.py) · [回放](e002/inc_exit.py) · [实跑](e002/inc_cascade.py) · [保护带](e002/inc_guard_band.py) · [单问](e002/inc_one_call.py) · [热支持](e002/inc_hot.py) · [早退76](e002/inc_exit76.py) · [按题分配](e002/inc_release.py) | T4/T5 早退，T6/T7 风险，T8 时测，T9/T10 离线联结 |
| O3 兼 K10 | [逐格互读](e002/inc_intercell.py) · [注意力实现](e002/inc_intercell_attention.py) · [核对](e002/inc_intercell_check.py) · [统计](e002/inc_intercell_stats.py) | 待检各格先独立读参考和先互相读入的差异 |
| Z2 与 O4 | [塔内聚合](e002/inc_regrid_vision.py) · [物理重排](e002/inc_regrid.py) · [读序](e002/inc_cycle.py) · [干预](e002/inc_cycle_hook.py) | 同样均值的两种网格，单向、折返与独立读取 |
| N 成像与采集 | [成像偏离](e002/inc_photometry.py) · [原图对照](e002/inc_natural.py) · [时间](e002/inc_days.py) · [逆序](e002/inc_straddle.py) · [互校](e002/inc_tone.py) · [数值精度](e002/inc_tone_float.py) · [固定四角](e002/inc_outside.py) · [固定剂量](e002/inc_gain_input.py) · [相对偏差](e002/inc_gain.py) · [异件角](e002/inc_corner.py) | 排查同机位内的混杂，区分真实输入中的联系与受控响应。N8 兼 S6 |
| S7–8 | [逐格核验](e002/inc_pad_check.py) · [复验判据](e002/inc_pad_stats.py) · [视觉计时](e002/inc_visual_cost.py) · [时间和端点核对](e002/inc_visual_cost_check.py) | 先消除裁窗引起的数值漂移，再分开考察删窗和以支持代替 |
| L9、Z3、M7 | [两图角色](e002/inc_ownership.py) · [角色响应](e002/inc_ownership_stats.py) · [格内更新](e002/inc_bypass_vision.py) · [同位复原](e002/inc_bypass.py) · [分支干预](e002/inc_mlp_hook.py) · [格内诊断](e002/inc_mlp_check.py) | 哪张图触发报警，何时要保留四子块差异，哪一条投影需要不同输入 |
| N9、B8 | [整像素配准](e002/inc_shift_input.py) · [同时平移](e002/inc_shift.py) · [预检](e002/inc_subspace_design.py) · [投影](e002/inc_subspace_op.py) · [恢复范数](e002/inc_subspace_verify.py) · [联合判读](e002/inc_binary_contrasts.py) | 采集位移与子块相位、正常部件变化与疑点的关系。两项分别在单支持、单件工件上独立构造 |
| L10 | [分配及输入](e002/inc_charge_design.py) · [两路独立换入](e002/inc_charge.py) · [对照](e002/inc_charge_check.py) · [主判与分层](e002/inc_charge_stats.py) | 异常第一图影响第二图时，普通视觉行与比较入口各能传递多少 |
| N10 兼 S9 | [匹配](e002/inc_isolate_input.py) · [分段](e002/inc_isolate_vision.py) · [读出](e002/inc_isolate.py) · [核对](e002/inc_isolate_check.py) · [统计](e002/inc_isolate_stats.py) | 触标区域完全隔离后，剩余区域的读出是否仍能区分同品机的工件 |
| B9 | [压包和解码](e002/inc_gram_op.py) · [关系重算](e002/inc_gram_audit.py) · [输入关](e002/inc_gram_input.py) · [判读](e002/inc_gram_stats.py) | 保留均值、范数和行间关系后，冻结模型能否只靠这些量回答 |
| B10 | [首层权重与可行性](e002/inc_axes.py) · [补全对角](e002/inc_gram_completion.py) · [解包](e002/inc_gram.py) · [验收](e002/inc_gram_check.py) | 放弃不可配平的通道移植。只传残差长度时加入半正定与最小范数约束 |
| M8 | [投影实现](e002/inc_compact_vision.py) · [三问](e002/inc_compact.py) · [验收](e002/inc_compact_check.py) · [对照](e002/inc_compact_stats.py) | 保留子块残差与注意力，比较共享 MLP 增量和直接跳过 |
| U1 | [配对](e002/inc_shared_input.py) · [受体与供体](e002/inc_shared_tangent.py) · [同剂量实答](e002/inc_shared.py) · [复核](e002/inc_shared_check.py) · [互损判据](e002/inc_shared_stats.py) | 共用同一份视觉行时，一问的局部修正能否迁移给另一问 |
| Z4 | [分组](e002/inc_pairgrid_groups.py) · [四个注意力位置](e002/inc_pairgrid_vision.py) · [两图重算](e002/inc_pairgrid.py) · [复核](e002/inc_pairgrid_check.py) · [判据](e002/inc_pairgrid_stats.py) | 相位不变时看两组共享能否挽回质量，区分保留少数差异和最小误差 |
| M9 | [末块](e002/inc_terminal_vision.py) · [配平](e002/inc_terminal_angle.py) · [实答](e002/inc_terminal.py) · [验收](e002/inc_terminal_check.py) · [统计](e002/inc_terminal_stats.py) | 分开扣除注意力和 MLP 的格内差异，比较正确位置和错槽，再看末层排序变化能否解释实答 |
| S10 | [互换设计](e002/inc_restore_input.py) · [分区复放](e002/inc_restore_vision.py) · [读出](e002/inc_restore.py) · [验收](e002/inc_restore_check.py) · [统计](e002/inc_restore_stats.py) | 直接行已经在场时外围还有多少作用，换成同品机另一件的标注窗作对照 |
| C1 | [方向和剂量](e002/inc_recipient_op.py) · [同一图内替换](e002/inc_recipient.py) · [端点](e002/inc_recipient_check.py) · [方向专一性](e002/inc_recipient_stats.py) | 同一外围接收行的变化是否需要本格方向、邻格、远窗或共有方向 |
| C2 | [正常图的两条路径](e002/inc_decode_path.py) · [混接与复用核验](e002/inc_decode_path_check.py) · [固定另一端](e002/inc_decode_path_stats.py) | 同件换机位，分别查 U 在语言层携带的上下文与图后文字直接可读的支持 |
| V1 | [第三件分配](e002/inc_sender_input.py) · [发送边](e002/inc_sender_vision.py) · [受体实答](e002/inc_sender.py) · [核对](e002/inc_sender_check.py) · [转移检验](e002/inc_sender_stats.py) | 第一次跨窗的键或值能否把异常与正常之差传到另一件正常工件 |
| M10 | [按门实跑](e002/inc_offer.py) · [时序和题号](e002/inc_offer_check.py) · [质量与耗时](e002/inc_offer_stats.py) | 继续路径上的 MLP 替换是否值得用于已冻结的早退候选 |
| V2 | [幅度与分离](e002/inc_response.py) | 同一张图读入 T 和 P 引起的外围变化，在哪一步能把异常件与配对正常件排开 |
| V3 | [两套系统的交叉相关](e002/inc_response_cross.py) | 原生同一信号在自己和 AD 的判别中是否有不同的对应关系 |
| V4 | [同量控制](e002/inc_magnitude_op.py) · [配对与固定收缩](e002/inc_magnitude.py) · [剂量核对](e002/inc_magnitude_check.py) · [实际变化](e002/inc_magnitude_stats.py) | 同时拉平两张图的相对变化，是否能消去 AD 的分离优势 |
| V5 | [写入捕获与重放](e002/inc_write_vision.py) · [16种组合](e002/inc_write.py) · [父记录](e002/inc_write_check.py) · [分段强度](e002/inc_write_profile.py) · [交叉与边际](e002/inc_write_stats.py) | 全局块写给外围的哪些已有信息足以恢复判断 |
| V6 | [原生窗口采集](e002/inc_influence_vision.py) · [注意力与保边际对照](e002/inc_influence_op.py) · [单窗提名](e002/inc_influence.py) · [核验与离线分组](e002/inc_influence_check.py) · [对照](e002/inc_influence_stats.py) | 用一张正常图估计各窗发往其他窗的影响，检验是否超过局部偏离 |
| S10 附表 | [起点与位移](e002/inc_restore_ceiling.py) | 胜负翻转余地与分差变化是否都受直接证据影响 |
| C3 | [供体与重放](e002/inc_normalaxis.py) · [正反转角](e002/inc_normal_axis_op.py) · [原路核对](e002/inc_normal_axis_check.py) · [方向与读数](e002/inc_normal_axis_stats.py) | 正常图同一区域发给外围的方向，是否比错机位、错位置和错通道更能让模型认出正常件 |
| V7 | [两图窗外联合读取](e002/inc_compete_op.py) · [实际末块](e002/inc_compete_vision.py) · [原生三问](e002/inc_compete.py) · [物理核验](e002/inc_compete_check.py) · [二元与三问](e002/inc_compete_stats.py) | 维持本窗读取和外窗总量，可否把正常内容写进入选格，降低误报并保留真实检出 |
| C4 | [共同菜单与生成](e002/inc_periphery.py) · [外围输入逐行对齐](e002/inc_periphery_check.py) · [整件置乱](e002/inc_periphery_shuffle.py) · [双端统计](e002/inc_periphery_stats.py) · [汇总](e002/inc_periphery_summary.py) | 两个工件共用可见坐标，外围能否传达类型或象限 |
| V8 | [相似部件与位移](e002/inc_codrift_op.py) · [实际层验收和窗口检验](e002/inc_codrift.py) | 扣掉正常图中相似部件的共同变化，原生能否更好地命中标注或解释 AD 的分离 |
| C5 | [留品阈值、AUC 与复算](e002/inc_recipient_calibration.py) | 平均方向带来的 AD 优势有多少与原报警门有关 |
| C6 | [切换供体](e002/inc_cast.py) · [C1 逐项回放](e002/inc_cast_check.py) · [群组推断](e002/inc_cast_stats.py) | 固定第三件正常工件的每行、位置与剂量，能从写入方向区分供体异常吗 |
| C7 | [原生写入](e002/inc_steer.py) · [共同正交补与正反转](e002/inc_steer_op.py) · [逐行回放](e002/inc_steer_check.py) · [方向交互](e002/inc_steer_stats.py) | 不用标注、不改变原生16+12坐标，能否用外围平均变化方向提升判别 |
| C8 | [输入](e002/inc_marginal.py) · [保持行列和的干预](e002/inc_marginal_op.py) · [端点与剂量核验](e002/inc_marginal_check.py) · [配对差](e002/inc_marginal_stats.py) | 外围每一行需要选择不同的正常图位置吗 |
| C9 | [共同隐藏区的单件判别与几何对照](e002/inc_hidden_window.py) | 保持可见区域完全不变，能否猜出隐藏的两块中哪块含异常 |
| C10 | [两种几何不一致时改用外围判别](e002/inc_two_gate.py) | 不知道几何选错了哪件，还能找到互补信息吗 |
| V9 | [原生子行互异分配](e002/inc_distinct_op.py) · [逐件取数](e002/inc_distinct.py) · [位置与正常偏好](e002/inc_distinct_stats.py) | 同一格的四条子行能否共用一个正常近邻 |
| 实际候选和便携验证 | [标准库回放与单图接口](e002/inc_candidate.py) · [用法](RUNBOOK-INCREMENT.md#不带标签的28行候选) · [逐题核实接口](e002/inc_candidate_check.py) | 标定与推理分离，单个候选不读取对侧工件或真值 |

## 从表查到执行

- [队列与占位校验](e002/inc_dispatch.py)针对每次派发保存源码与分片。命令、GPU、失败尝试、释放后的 PID 和对应日志分别由[资源账本](e002/inc_account.py)复核。历史队列的绝对路径是来源记录。
- 生成程序多数有同名 `_check.py` 复核端和 `_stats.py` 估计端。通用生成另由 [inc_score](e002/inc_score.py) 评分，[inc_link](e002/inc_link.py) 合并，[inc_stats](e002/inc_stats.py) 分批留品及配对重抽，[inc_product_audit](e002/inc_product_audit.py) 复算逐品偏移。各波的接受口径与重试见[手册](RUNBOOK-INCREMENT.md)。
- [证据导出](e002/inc_release.py)从验收后的记录重建仓内表，[运行登记](e002/inc_close.py)校验来源、快照、原始文件与本实验索引。轻量表可以离线审阅，完整验证需要 gpu41 的原始文件。单测目录见 [tests](tests/)。
