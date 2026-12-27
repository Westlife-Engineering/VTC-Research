# 分辨率、频域定位与微小缺陷报警

[当前状态](STATUS.md) · [E003 开发 A 的检出与代价](#e003-开发-a-的检出与代价) · [E002 跨产品复核](experiments/E002-signal-localization/TRANSFER.md) · [E002 全局审查](experiments/E002-signal-localization/VALUE.md)

2026-12-26 · [当前状态](STATUS.md) · [E001 报告](experiments/E001-resolution-sensitivity/REPORT.md) · [交互查看](experiments/E001-resolution-sensitivity/results/explorer.html) · [复核表](experiments/E001-resolution-sensitivity/results/README.md)

## 在这套评分器上保留中档

E001 冻结 Qwen2.5-VL-7B 的第 16 块，逐格匹配一张中档正常参考图，用最高 1% 有效格的平均距离报警。开发七类先按误报和像素 AP 筛选，再按微小召回与速度选定 M。确认前锁定 M 与对照，不用确认数据改选。

以下为 gpu41 本机实测（local-measurement），微小指原图缺陷并集占比在 (0, 0.25%) 内。确认先在库内按类等权，再按库等权。区间是固定参考和校准集、按场景或工件配对重抽 2,000 次的 95% 分位区间。

| 问题 | 确认集观察 | 对研究的限制 |
|---|---|---|
| 从 M 升至 H 能多发现微小缺陷吗？ | 召回由 26.29% 降至 16.34%，差 −9.95 点 [−14.67, −4.47]。视觉 P50 从 231 增至 594 毫秒 | A2 新类别上升 9.47 点，Real-IAD 同类新工件下降 29.37 点。不能统一升档 |
| 同样大的网格，直接取高清源有用吗？ | H 相对先缩后放的 U，像素 AP 提升 1.17 点 [0.39, 1.86]，微小召回差 −1.26 点 [−4.15, 1.46] | 定位改善不能代替图像报警。U 还多一次插值，两者之差不能独立归因于某个频带 |
| 降到 L 值得吗？ | P50 降到 118 毫秒，像素 AP 比 M 低 3.23 点 [−5.26, −1.46] | L 在开发未入选，未正式检验低档不劣，不能承诺保留精度 |
| 双图问答也支持升档吗？ | 首位分差校准后的 H−M 微小召回差为 +0.22 点 [−5.02, 6.30]，贪心短答改对 28 张、改错 54 张 | 连续分数、解析出的 Yes/No 和像素定位是不同终点 |

**优先解释失败样本。** 固定阈值下，M 在 Can、Fruit Jelly、Walnuts 的 138 张微小图上均未报警，A2 的 17 张微小检出全部来自 Wall Plugs 的非标准光。M 的正常误报率为 8.02%，超过 5% 校准目标。换参考尺度、读层或聚合方式后趋势会改变。[类别、参考与风险核验](experiments/E001-resolution-sensitivity/DIAGNOSTICS.md)

**可复用边界。** 两库分别检验跨类和同类留出，不合并解释为单一迁移效应。Real-IAD 仅有 1024 版俯视图，确认正例 192 张均曾用于 E010。A2 历史暴露未知，公开数据经镜像取得并完成逐图审计，未获得厂商压缩包摘要。[数据核验](experiments/E001-resolution-sensitivity/P0.md)

**研究解释（workspace-inference）。** 对于后续细节恢复主张，应同时给出同网格对照、微小漏检的双向变化和误报成本。E001 没有检验 Fourier 或其他频域算子，不据此宣称频域增强有效或无效。

## E002 首次确认的范围

E001 按图判断能否报警。E002 读取当前档位整张图，用原图上两个不重叠的窗评价定位，名义总面积 10%。微小区域有至少一半像素入窗才算覆盖，整张图的缺陷前景均未入窗才算完全漏窗。先在图内、场景或工件组内汇总，再按类和库等权。按需开窗在未触发时把覆盖记为零。[定位协议](experiments/E002-signal-localization/PLAN.md#window) · [统计规则](experiments/E002-signal-localization/STATISTICS.md)

**gpu41 冻结复核（local-measurement）。** 固定双窗八项比较只有 M 档幅谱白化 Q11 对梯度 Q01 通过。覆盖从 18.70% 提到 25.78%，差 +7.08 个百分点，95% 同时区间为 [+0.08, +14.51]。Q11 仍有 67.99% 的等权完全漏窗率，在 Real-IAD 上比 Q01 高 1.13 个百分点。按需开窗 0/8 通过。保留 Q11 作为固定预算下的定位候选，不能把它的覆盖增益换算成图像报警收益。[逐类证据](experiments/E002-signal-localization/results/P3/DETAILS.md) · [八项判定](experiments/E002-signal-localization/results/P3/comparisons.csv)

## gpu39 的开发研究解释了哪些失败

[2080 Ti 核验](experiments/E002-signal-localization/GPU39.md)保留原尺寸、精度与参考数。以下为 P2b 开发组的本机实测（local-measurement）。926 张查询中，388 张微小图来自 212 组，共 784 个区域。四档均独立取自原图。开发区间为 2,000 次整组配对重抽的 95% 百分位区间，多次使用同一批样本，未做多重比较校正。以下点差单位为百分点。

| 问题 | 开发结果与边界 |
|---|---|
| 新频域读出能胜过强对照吗？ | [局部低频和条件正常谱](experiments/E002-signal-localization/REDISTRIBUTION.md)与[倍频和正常变化](experiments/E002-signal-localization/HARMONICS.md)各有三个主方法。各自四档的 12 项均未同时通过指定和同权限最强对照，固定与按需合计各 0/24。 |
| 平均背景排序能代表定位吗？ | M 档条件谱交叉 K16xCross 对同路径的 K16xRaw，同图背景胜率高 1.66，背景前 1% 召回低 2.37，双窗覆盖差 −2.39 [−4.77, −0.10]，找回 16 区、丢失 39 区。[配对排序](experiments/E002-signal-localization/results/redistribution/tables/ranking_paired.csv.gz) · [进退计数](experiments/E002-signal-localization/results/redistribution/transitions.csv) |
| 改选窗或打破同分能否改变结果？ | Q11 的[局部择峰和行列扣除](experiments/E002-signal-localization/AGGREGATION.md)共 0/8 通过。按[均匀同分次序](experiments/E002-signal-localization/TIES.md)取期望，六个主方法仍为 0/24。对原先最强对照，即使分别按图取最有利和最不利的选择，仍有 19 项的覆盖差上界低于零。 |
| 更多开窗是否意味着更准？ | [MVTec AD 2 同场景光照](experiments/E002-signal-localization/ILLUMINATION.md)中，40 个方法和档位组合里有 34 个在非标准光下同时增加正常误开和微小图开窗，其中 30 个的固定覆盖也下降。四类共 27 个正常组和 35 个微小组，Vial 只有一个微小组。 |

**研究解释（workspace-inference）。** 在当前开发图上，双窗几何允许同时覆盖的区域数上限为 743/784。以 M 档 Q11 的联合选窗为例，实际覆盖 146 个区域。其余数量缺口中，几何限制占 41，保持当前热点总分最优占 587，最优解内同分选择占 10。上限用到了标注，仅用于诊断。最大的缺口同时受响应图和选窗目标影响，尚不能拆分各自贡献。[几何定义](experiments/E002-signal-localization/ties/GEOMETRY.md) · [数值分解](experiments/E002-signal-localization/TIES.md)

这五项研究未重新打开 P3 做方法比较。它们支持停止在这批开发图上反复筛选相近变体，不排除其他频域方法在独立场景中有效，也没有验证下游模型或路由收益。[开发比较表](experiments/E002-signal-localization/results/gpu39.html) · [原始证据入口](experiments/E002-signal-localization/results/README.md)

## 换产品后，有一项新确认

[跨产品复核](experiments/E002-signal-localization/TRANSFER.md)在 2080 Ti 上保留原计算精度。Real-IAD 另 27 个产品按 12、6、9 类分成开发、筛查、复核。VisA 12 类随末组一次评估，两库各占一半，库内产品等权。主比较共 1,094 张微小图、1,093 组。MVTec AD 和 KSDD2 另作压力检查。部分目标图有项目内历史暴露，不能作外部盲测。以下为本机实测（local-measurement）。

- **正式比较。** 开发改动 RingPhase 未晋级，保留两个空位。[M 档固定双窗两项](experiments/E002-signal-localization/results/transfer/primary.csv)仍按预留四项给出 95% 同时区间。倍频 Harmonic 相对空间残差 Q19 高 6.22 点 [+1.09, +11.49]，完全漏窗率少 5.54 点，通过。白化 Q11 相对梯度 Q01 高 4.04 点 [−0.03, +8.51]，Real-IAD 高 15.94 点、VisA 低 7.85 点，未通过。旧 P3 的确认仍限于原产品和比较。
- **能否改变方法选择。** 倍频对 Q19 在 21 个产品上 13 升、7 降、1 平，改为按产品重抽时，描述性范围为 [−2.71, +14.47]。对简单曲率 Q02 和错位相位的差分别为 +1.72 [−0.98, +4.53] 与 +0.82 [−2.83, +4.28]，均为未校正区间。[同卡 P50](experiments/E002-signal-localization/results/transfer/timing.csv)在两库分别比曲率多 8.44 与 9.56 ms。未证实优于低成本替代，也无法单独归因给正确相位对应。

## 全局审查改变了哪些优先级

[全局报告](experiments/E002-signal-localization/VALUE.md)复用历史发布表，额外逐图诊断只用 A0 中档开发组，不另行开封 C 的逐图结果。下列为描述性复算（local-measurement），决策为研究判断（workspace-inference）。

| 问题 | 证据与适用边界 |
|---|---|
| 最近的失败值得单修吗 | A0 上把白化 36 个高响应漏域无损找回，宏覆盖从 23.56% 到 29.66%，仍低于色度的 31.00%。五种信号共同遗漏 190/544 个域，其中 141 个在五法上都没有达到高响应标准。极小前景与长条域的情况不同，不能只优化已有热点。[分层](experiments/E002-signal-localization/VALUE.md#shared) |
| 能否在推理时判断可靠性 | 12 个开发产品上，正常图方向集中度和梯度相对空间残差的产品覆盖差呈正相关。在同产品内，查询自身方向集中度的秩一致率只有 0.541。用两法入窗热点占比比较色度和空间残差，具备足够胜负样本的 9 类为 0.652，代价是先跑两法。未验证路由收益。[无标签诊断](experiments/E002-signal-localization/VALUE.md#reliability) |
| 独有命中能兑现吗 | 旧开发的 32 项双窗融合相对较强单法，有 20 项原始域数净增、7 项宏覆盖净增、27 项 P50 更慢。唯一普通区间下界为正的一项，固定覆盖和耗时点估计仍不及简单曲率，但正常误开较低。[实算得失](experiments/E002-signal-localization/VALUE.md#fusion) |
| 模型是否还需要这些信号 | 旧 P3 M 的 551 个域上，白化与模型双窗分别独有 49、192 个。相对模型和另四法，白化仍独有的界为 4–49，能保证的 4 个集中在 Walnuts 同一场景。现有数据不能证明在原有两窗内替换一窗能减少下游错误。[逐域与报警对账](experiments/E002-signal-localization/VALUE.md#model) |

**研究取舍。** 保留简单信号与几何对照，低分辨率倍频、四参考分带和可靠性线索只作有条件的后续问题。停止在现有数据上按局部失败继续调参。若确有下游任务，先检验相同预算下能否净减少模型错误。每次拟开展新机制探索前，按[审查清单](experiments/E002-signal-localization/value/README.md)对比沿用、简化、换信号、换问题和停止。

## E003 开发 A 的检出与代价

2026-12-27 · gpu41 · [任务和全局判断](experiments/E003-recursive-routing/REPORT.md) · [同场时延](experiments/E003-recursive-routing/results/LATENCY.md) · [各项对照](experiments/E003-recursive-routing/results/README.md)

**适用范围。** 以下图级异常判断结果为 local-measurement。[Qwen2.5-VL-7B-Instruct](experiments/E003-recursive-routing/PLAN.md) 按首步 Yes 与 No 的对数概率差排序。给每个产品和每套方法用同一批独立正常图确定各自报警线。A 含 VisA、MVTec AD 共 27 个产品、2,381 张评价图，其中微小分别 506、60 张。跨库差先在库内算率，再等权汇总。逐项 95% 区间按实物组和独立正常校准组配对重抽 2,000 次。历史暴露及反复选择会影响解释。不能从 A 证明新产品上的收益、定位或文本解释能力。

| 判据 | 观察 | 边界 |
|---|---|---|
| 相对最强简单对手 | 在 [D120 的 16 个不分支简单策略](experiments/E003-recursive-routing/results/D120/sensitivity.csv)中，按两库等权微小召回选出 ag16，每产品随机取至多 16 张正常图，toothbrush 取全部 12 张。R69 的全异常召回高 3.92 [1.94, 5.97] 点，微小高 3.56 [−2.49, 8.91] 点，误报率低 2.02 点，差的区间 [−2.79, 0.75] | 微小净增全部来自 VisA 的救回 49、损失 13。MVTec AD 救回 3、损失 3。每次重选对手，等权微小差区间变成 [−3.21, 6.30] |
| 单门、两动作与精简参考 | [R69](experiments/E003-recursive-routing/results/bank/README.md) 保留原正常图与完整 merger 库。每张图在三个中层的每个 2×2 格只取一条典型行。通常 32 张产品的特征从 698.35 MB 降至 273.68 MB，独立手调实数由 11 个减至 4 个 | 对 P61 的六项质量点差守线，区间仍有超线风险。按格缩减不能推出整张正常图可按同比例删去 |
| 从解码好的 RGB 到分差返回 | [TA07](experiments/E003-recursive-routing/results/STA07/ratios.csv) 中 R69 提前搬库与检索后同一判决的混合中位时间为 378.27 ms。相对 Full、P61 各省 11.22%、20.74%，相对 ag16 慢 7.01% | 单卡 RTX 3090，批量 1，200 张图交错正反各一遍，保留所有告警请求。R69 的调度优化和进一步降至 180 行均未达到各自预定的 5% 父版本节时线 |
| 从风险到压缩难度 | [相同长短名额](experiments/E003-recursive-routing/results/DIFFICULTY.md)的 MVTec AD 对照固定每产品、每分支的长短名额。按覆盖半径分配校准图时，即使知道答案再分配查询，微小最多检 41，低于 43。保留全体 A 的视觉输入及原分，仅用 A 答案挑选正常校准图的长短分配，便可达 43 | 先知结果用于限定已有路径的收益。分流同时改变正常分布，仅看召回不能归因于多选到了缺陷 |
| 表示是否被模型利用 | [控制几何](experiments/E003-recursive-routing/results/MOSAIC.md)时，完全相同的 336² 像素和 144 行，单独恢复视觉旋转坐标，两库全异常召回回升 6.41、9.38 点。[固定直接命中和匹配普通格的行](experiments/E003-recursive-routing/results/CONTENT.md)后，改变塔前内容仍会通过其余位置影响模型读出 | 接触标注、保存局部特征和改变判决是三个需分别验证的环节。合成干预不能直接给出部署性能 |
| 同一算法的公共加速 | [TA10](experiments/E003-recursive-routing/results/LATENCY.md) 减少主机边界读回并复用掩码，11 调度的 P50 省 55.10 ms。TA11 的窗口打包对同场复用版，三种路径各省 80.24–80.99 ms | 不同场次不相加。复用的原分一致性限预检和计时图。打包后[独立重算与校准](experiments/E003-recursive-routing/results/PACKING.md)，11 的两库误报分别多 9、4 张，均超线 |
| 相同预算下选择哪部分让位 | [交叉交换位置和向量](experiments/E003-recursive-routing/results/D144j/effects.csv)时，R69 提前调度、ag16 在两库均表现为换布局的平均绝对原分变化大于固定布局换特征。固定相同并集外随机补入时，实际放弃的格子比随机删同数格更容易替换 | 结果局限于这次查询实现扰动。原分稳定不代表纠错，也未测只删不补 |
| 再省语言层内的计算 | [第 21 层后撤出](experiments/E003-recursive-routing/results/READOUT.md)在两条路径都守住各自父方法的质量点差。累计视觉行减 25%，[TA12](experiments/E003-recursive-routing/results/DTA12e/pairs.csv) 中 11 与 ag16 只省 3.57%、3.94% 的完整 P50 | 同累计行全程 144 行没有守住各自父方法的点差。两种分配的时间均未达到预定 5% 节时线。预处理、视觉塔和 192 步选格仍在 |

**研究解释（workspace-inference）。** 比较弹性路径时先区分可互补空间、实际可预报的方向和误报代价。把选择后的校准和单独动作的校准交叉核对，另用每个实现都能享受的相同公共优化复测真实时延。有关产品和数据集的选择仍需新组复核。
