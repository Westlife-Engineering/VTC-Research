# 分辨率、视觉压缩与微小缺陷报警

[当前状态](STATUS.md) · [E003 开发 A 的检出与代价](#e003-开发-a-的检出与代价) · [E002 在 gpu39 的后续证据](experiments/E003-recursive-routing/records/E002-transfer.md)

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
