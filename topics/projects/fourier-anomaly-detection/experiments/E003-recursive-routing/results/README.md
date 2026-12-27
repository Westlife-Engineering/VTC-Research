# E003 的数据表怎么读

[研究结论](../REPORT.md) · [离线筛选与逐臂比较](explorer.html) · [当前决策](../../../STATUS.md) · [代码导读](../IMPLEMENTATION.md) · [进度和失败记录](../records/PROGRESS.md)

先确定任务与分母，再比较成本。主比较使用已验收的本机结果，拒收与未完成记录单列，历史环境与样本见 [B01](../records/B01.md)。采样和阈值详见 [STATS](../STATS.md)。报告中的计数为 local-measurement，表里的形状、传输下界与运算次数只按各自声明解释。

| 需要核对的结论 | 先看 | 再看 |
|---|---|---|
| 质量与实际速度是否同时达标 | [全局取舍](GLOBAL.md) · [分次同场计时](LATENCY.md) | [第一轮](TA01_screen/joint.csv) · [第二轮](TA03_screen/joint.csv) · [第二轮直属父](QTA03/decision.json) · [第三轮](TA05_screen/joint.csv) · [第三轮直属父](QTA05/decision.json) · [第四轮](TA07_screen/joint.csv) · [第四轮直属父](QTA07/decision.json) |
| 全部运行、失败、未完成和终检 | [按运行查登记](registry.csv) · [终检收据](closure.json) | [最终候选、计算和存储](GL16/candidates.csv) · [同场前沿](GL16/measured.csv) · [质量前沿](GL16/inventory.csv) |
| 同一组可见注意力边，改实现会影响报警吗 | [打包与换格](PACKING.md) · [逐方法质量](S138/quality.csv) · [独立校准配对](S138/pairs.csv) | [分数与报警线互换](D138j/alarms.csv) · [选格与分支](D138j/drift.csv) · [换格分布](D144i/distribution.csv) |
| 换掉什么和补入什么，哪一个更要紧 | [同图交叉对照](figures/D144j.svg) · [两种子与区间](D144j/effects.csv) | [固定原阈正常与异常](D144j/alarms.csv) · [删产品](D144j/leave_one.csv) |
| 同改注意力后还省多少时间 | [TA11](figures/TA11.svg) · [三路判断](D138t/decision.csv) · [首位分层](D138t/precedence.csv) | [九对](D138t/pairs.csv) · [敏感性](D138t/sensitivity.csv) · [边界](DTA11e/boundaries.csv) |
| 提前撤出和全程缩窄，时间是否一致 | [TA12](figures/TA12.svg) · [逐遍时间](TA12/passes.csv) · [质量](S139/quality.csv) | [十对及敏感性](DTA12e/pairs.csv) · [时钟和工况](DTA12e/arms.csv) · [时间戳](DTA12e/boundaries.csv) |
| 固定 192 格，保留哪些位置 | [四方向图](figures/D140j.svg) · [独立布局](S140/quality.csv) · [解读](READOUT.md) | [平移均值](D140j/contrasts.csv) · [接触与报警](D140j/net.csv) · [删产品](D140j/omit.csv) |
| 复用视觉塔掩码能省多少时间 | [同场实现对照图](figures/TA10.svg) · [预定判据](D126j/decision.csv) | [差值和比值](D126j/pairs.csv) · [同改后优势](D126j/relative.csv) · [事件](DTA10e/boundaries.csv) · [敏感性](D126j/sensitivity.csv) |
| 只提前查找，效果来自哪里 | [单请求交互](DTA05f/effects.csv) · [成对差](DTA05f/pairs.csv) | [单个请求事件](DTA05e/boundaries.csv) · [排除整对](DTA05e/pairs.csv) |
| 哪些产品值得部署较大参考库 | [分配对照图](figures/D141.svg) · [整产品存储](D141/plans.csv) · [逐图调用下限](D141/floor.csv) | [同名额](D141/signal.csv) · [误差与区间](D141/pairs.csv) · [重排仅为估算](D141/replay.csv) · [解释](CAPACITY.md) |
| 能否超过最强简单法 | [16 个同预算对照](figures/D120.svg) · [同图反转](D120/pairs.csv) | [每次重选](D120/sensitivity.csv) · [留一类](D120/omitted.csv) · [共同范围](D120/envelope.csv) |
| 保持原阈或校准决定能否早停 | [同侧排序](D116/admission.csv) · [三阶段](D117a/admission.csv) · [联合两层](D121/admission.csv) | [保持原分的路径](D116/reflow.csv) · [留组](D117a/cuts.csv) · [未决名额](D121/increment.csv) |
| 正常库是否需要 32 张图 | [按图、按行、按层及留一](bank/README.md) · [固定方法与小库](S13/quality.csv) | [单阈与参考的交互](S66/pairs.csv) · [实际分派和上传](R69/routes.csv) |
| 哪些收益经得起删除与加回 | [早期探索及反例](DEVELOPMENT.md) | [原始控制](S01/quality.csv) · [动作替换](S06/pairs.csv) · [三动作](S34/quality.csv) |
| 放大偏离最近正常的方向 | [含错位与反向的八臂](S115/quality.csv) · [原分](D115j/raw.csv) | [逐组删一](D115j/leave_one.csv) · [新旧报警线](D115j/alarms.csv) · [结论](READOUT.md) |
| 前四层全图、正向单键与空间盲区 | [分层读出与跨布局比较](READOUT.md) · [13 项质量](S105/quality.csv) | [前段效果](S105/effects.csv) · [分数、命中、增损与共同阈值](D105j/pairs.csv) |
| 门、位置和原内容谁更重要 | [供体及局部干预](CONTENT.md) | [布局交互](D110j/contrasts.csv) · [同图复现](D110j/transitions.csv) · [全体命中](D111j/intervals.csv) · [独有格](D111j/exclusive.csv) |
| 到第几层可以移除视觉行 | [读出与深度](READOUT.md) · [同预算图](figures/D139j.svg) · [布局交互](D139j/effects.csv) | [重定线与原线](D139j/pairs.csv) · [原分排序](D139j/ordering.csv) · [分组删除](S139/pairs.csv) |
| 只相加再映射能否解释读出 | [构造反例与诊断](CONTENT.md) · [相容性图](figures/D143.svg) · [逐供体和交集](D143/rates.csv) | [交互拆分](D143/partition.csv) · [删产品](D143/products.csv) |
| 等幅与换方向后交互还在吗 | [反向对照图](figures/D142j.svg) · [分差和报警](D142j/effects.csv) · [幅度](D142j/energy.csv) | [分层与反例](D142j/groups.csv) · [删产品](D142j/leave_one.csv) |
| 命中行和外围行如何交互 | [固定位置九格](CONTENT.md) · [分差](D137j/effects.csv) | [能量分层](D137j/groups.csv) · [删产品](D137j/leave_one.csv) |
| 不看直接命中的行还会改变分数吗 | [塔前干预图](figures/D114j.svg) · [干预解释](CONTENT.md) | [两组位置均固定](D114j/effects.csv) · [删除后交互](D133/effects.csv) · [分组与得失](D133/groups.csv) |
| 能否只用正常图挑出免晚判的产品 | [实际校准与上界](CAPACITY.md) · [全部选择](D135/witness.csv) | [交并排序](D136/products.csv) · [随机对照](D136/random.csv) · [结论](D136/decisions.csv) |
| 固定误报下早分能否替代语言读出 | [两步放宽](CAPACITY.md) · [逐产品图](figures/D134.svg) | [阈值见证](D134/products.csv) · [逐图得失](D134/pairs.csv) · [前沿](D134/frontier.csv) |
| 自适应首先被什么限制 | [事后选择、错误分配、调用和提前报警](ADAPTIVE.md) | [可行空间](D95/opportunity.csv) · [分歧预测](D98/ranks.csv) · [原报警线](D112/admission.csv) · [重新定阈](D113a/reflow.csv) |
| 像素不变时哪一层几何重要 | [八格与窗口假说](figures/D108j.svg) · [判读](MOSAIC.md) · [实测](S108/quality.csv) | [分摊和交互](D108j/effects.csv) · [原阈与新阈](D108j/transitions.csv) · [删产品](D108j/leave_product.csv) |
| 送到语言模型前改变表示能否奏效 | [塔前采样](MOSAIC.md) · [合并与重建](PARTITION.md) | [混合分辨率](S97/pairs.csv) · [同位置聚合](S104/pairs.csv) |
| 多算一步是否会纠错 | [压缩难度与同额分配](DIFFICULTY.md) | [预测性](D129/predict.csv) · [理想分配](D129/oracle.csv) · [两端各放开时的上界](D130/compact.csv) |
| 门直接改分能否解释增益 | [事后上界与正常频率](PRIOR.md) | [切点见证](D127/witnesses.csv) · [同图配对](D128/pairs.csv) · [两端各自错配](D128/shuffle.csv) |
| 少给视觉行能带来什么 | [动态前缀及错配](BUDGET.md) · [校准和排序图](figures/D125.svg) | [固定与变长](S109_screen/points.csv) · [实算行与同图差](STA07/cost.csv) · [跨支贡献](D124/compact.csv) · [平移和报警](D125/task.csv) |
| 降低塔和参考的分辨率能否迁移 | [反事实](RESOLUTION.md) · [必要项](S122_screen/points.csv) | [换门同图](S122/gate_flow.csv) · [增量与删产品](S122/transfer.csv) |
| 改变正常来源时误报率如何变化 | [同产品来源](D106/compact.csv) · [独立与逐级](D119/compact.csv) | [分层限制](../RESERVE_NORMAL.md) · [第一次退出](D119/paths.csv) |
| 历史计时为什么不采用 | [原拒收证据](../REJECT_AUDIT.md) · [16 次记录](timing_rejections/attempts.csv) | [后续正式口径](../records/TA00.md) · [逐对敏感性示例](DTA03e/pairs.csv) |

## 对照表的三个层级

- **按图读出的质量。** 例如 [S66/quality.csv](S66/quality.csv)。每行是一个数据集的一种方法。计数列 `*_hits` 与分母 `*_n` 给实际图数，`*_point` 按百分数。三个检测端点的顺序是微小召回、全部异常召回、正常误报率。微小包含在全部异常内，不相加。VisA 分母为 506、842、674，MVTec AD 为 60、629、236。
- **差值和事件。** [S66/pairs.csv](S66/pairs.csv)的 `candidate` 减 `reference` 以百分点计，`equal` 为两库等权差。微小与全部召回越大越好，误报率越小越好。`rescued` 和 `lost` 均按纠正和新增错误计，所以正常组方向与误报差相反。`fixed_*` 保持各次重抽对应的对照阈值，未加前缀的差用每臂自己的阈值。删产品敏感性见 [drop_product](S66/drop_product.csv)。原始判决未变也可能因重定阈新增报警。
- **同一批内的真实时间。** [STA03/time.csv](STA03/time.csv)与[比值](STA03/ratios.csv)配套使用。混合池每库各取 100 张，正反两遍每臂共 400 个观测。分位数比是候选分位数除以对照分位数。不能把两次不同测量按臂拼成一轮，也不能将乘加数、省下的调用百分比、已解码前的磁盘 I/O 加入该时间。

## 表格、原始证据与独立性

1. [离线页](explorer.html)内嵌数据，使用本地浏览器打开。只把同一场计时的点放在一个速度面板。纯语言模型、二元重放和依赖数据集边际分布的预算对照另有范围标识。未测不等于零。输入一致的实现别名可以有不同时间。
2. 每次全局复盘的 `inventory.csv` 按不同质量 ID 保存六项计数及支配关系。`candidates.csv` 按执行方式补上代表性候选的成本，`binary.csv` 只列图级决策，`measured.csv` 才记录同场端到端观测。兼有正确与错误的探索都进入证据账，纯离线反事实不作部署候选。六项非支配只表示其他条目没有同时在六项上更优，不能推论统计显著性。
3. 每个导出目录的 `source.json` 绑定表格摘要与原始来源。例见 [S66](S66/source.json) 和 [D113a](D113a/source.json)。[运行总索引](runs.jsonl)和[验收索引](acceptance.json)由各独立的 `runs/<Run ID>.json` 再生。仓库通用 `metrics.csv` 不承载本实验的多维对照，质量与速度以对应阶段的专用表格为准。逐图输出和完整日志留在执行端的登记路径。阶段名、日期与相对路径可以查到原登记，无需启动模型。

## 从一个阶段追到原始证据

1. 在[阶段速查表](registry.csv)按 `phase` 找一次登记，例如 `D139j`。`parents` 给出所有直接父阶段，`outcome` 包括失败和未完成。相对路径从本目录解析。`decision` 指向设计依据，`config` 是登记的配置，`record` 给出唯一运行号、完整命令、资产版本和执行端位置。`record_sha256` 绑定该条记录的原始字节。`same_name_tables` 只找同名表，空白时还可能有合并导出或下游评分，沿父子关系和[运行账](../records/PROGRESS.md)查。
2. 例如 [D139j](D139j/source.json) 由 [R139](../configs/R139.json) 实际产生的首分和 [S139](../configs/S139.json) 的配对评分支持。追到相应运行号下的 `sources.tar.gz` 可恢复当时的代码，`study.json` 或 `frozen.json` 记录当时输入。CPU 任务的配置哈希还绑定样本、代码和父收据，GPU 任务按配置对象算。R00cpu 单独按其认证配置登记。当前源码有后续变更，历史运行以快照为准。
3. [速查表核验](../run_index.py)仅需 Python 3.9 及以上标准库。在 gpu41 的 E003 实验目录执行 `source env.sh` 后运行 `"$PY" -B run_index.py check`，可核对速查表、登记字节和所有指向的文件。系统默认 Python 3.8 不支持所用的路径检查。命令不访问执行端、不读样本。执行端[归档审计](closure.json)另核原始收据与哈希。多项核验可能覆盖同一文件，不能将其字节数之和当作物理占盘。

## 页面版本和前沿

[GL16 的当前离线页](explorer.html)由[模板](../evidence_view.html.in)和[生成器](../evidence_browser.py)从已有表汇集。[页面来源](explorer.json)为修订后的哈希。[首次停机核验](closure.json)对应修订前页面。[勘误](presentation.json)保留修订前后摘要和逐项替换，44 个来源以及内嵌数据字节完全相同。比较范围决定前沿的含义。选择某一次同场计时时算六项质量和 P50、P95。模型读出只在有模型分数的 520 项算质量前沿。二元判断和分库固定预算筛选全表 636 项中的前沿成员。改变筛选或搜索文本不改变前沿。
