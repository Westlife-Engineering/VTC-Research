# 哪些近邻查询可以提前结束？

2026-12-27（北京时间访问） · Q3 · Tier 1 · [E001 研究树](../experiments/E001-budgeted-evidence/TREE.md) · [Q2](budgeted-context.md)

**判断（workspace-inference）。** 从部分真向量算最近邻距离上界、优先精查上界最高者、用第 N 大已知分数淘汰其余查询，这一组合已有非常接近的 [GPU-SolvingSet 先例](https://siloe.dimes.unical.it/angiulli/papers/angiulli_tpds2016.pdf#page=4)。工业异常检测中，[RAD](https://arxiv.org/html/2601.22763v1#S3.SS3) 已将空间约束和余弦最近邻结合。可检验的问题是，在**原本要求全图匹配**时，能否把空间约束只用作便宜的筛选，仍然取回全图检索的两处最高分，并在同卡上比非空间子库及直接全查更快。单列近邻上界、早停、空间窗口或两阶段搜索都不足以主张首创。

下表按所链版本核查正文局部（`partial`），原文栏为 `primary-paper`，比较栏为 `workspace-inference`。PDF 页从 1 起算，印刷页不同时另列。arXiv 按预印本标记，不据版式推定录用。外部代码、资源 `unchecked`，执行 `not-run`，最近结果 `n/a`。

## 先决定跳过的是哪个循环

| 原文与定位 | 原文怎么做 | 哪一部分可以对标 |
| --- | --- | --- |
| Bay & Schwabacher，[Mining Distance-Based Outliers in Near Linear Time with Randomization and a Simple Pruning Rule](https://stephenbay.net/papers/outliers.kdd03.pdf#page=3)，SIGKDD 2003 作者存档版，PDF 2–3，§2、Table 1 第 1–13 行 | ORCA 分块维护仍在考虑的对象，逐步查近邻。第 k 近距离或前 k 近平均距离降到当前前 n 名末位之下，就移除该对象。其余块完成后可提高门槛。 | 当 k=1，n=2，若某查询已见足够近的正常件，就可停查该查询。门槛必须来自已知下界，不能直接拿部分库的第 2 大上界。 |
| Angiulli 等，[GPU Strategies for Distance-based Outlier Detection](https://siloe.dimes.unical.it/angiulli/papers/angiulli_tpds2016.pdf#page=4)，IEEE TPDS 2016，27(11)，作者版 PDF 4、6–7，内页 3、5–6，§3.2.2 图 1、[§3.5.1 图 2、6、8](https://siloe.dimes.unical.it/angiulli/papers/angiulli_tpds2016.pdf#page=7) | SolvingSet 先随机选对象，用与已选集合的距离给出权重上界，按最大上界追加活跃对象。已被全查的候选给出第 n 大下界。GPU 版 DToC1 与 DToC2 分别更新近邻、淘汰和产生候选，CandNN 可让整个线程块退出。 | **最直接的先例。** 原问题同一批对象两两比较，选中对象同时扩展其他点的邻域。本项目查询与正常库分离，精查一个查询不会自动收紧其他查询的上界。 |
| Taha，[Addressing metric challenges: Bias and Selection - Efficient Computation - Hubness Explanation and Estimation](https://repositum.tuwien.at/bitstream/20.500.12708/3597/2/Taha%20Abdel%20Aziz%20-%202015%20-%20Addressing%20metric%20challenges%20bias%20and%20selection%20-...pdf#page=85)，TU Wien 博士论文 2015，PDF 85–86，内页 59–60，§3.3.1、算法 3.2 第 9–11 行 | 有向 Hausdorff 距离取逐点最近邻距离的最大值。对某源点只要已找到比当前最大值小的距离，就可提前退出内循环。随机化访问顺序改变提前退出机会。 | 对应单峰情形。取两格时需要两个不同格的下界，最大值不能替代第二大。这里核的是作者学位论文版本。 |
| Nutanong 等，[An Incremental Hausdorff Distance Calculation Algorithm](https://www.cs.umd.edu/users/hjs/pubs/hausdorff-vldb2011.pdf#page=5)，PVLDB 2011，4(8)，PDF 5–6，内页 510–511，算法 4–6 | 主队列按源集节点上界从高到低，次队列按目标集节点下界从低到高。两个队首都落到实际点且成为对应最近邻时可结束。 | 上界排序已有明确先例。这里用定长批次换取规则计算，额外查询量和同步开销都要测。 |
| Cayton，[Accelerating Nearest Neighbor Search on Manycore Systems](https://arxiv.org/pdf/1103.2635v2#page=4)，arXiv:1103.2635v2，2011，PDF 3–4，§5.2 式 (1)–(2) | Exact search 在数据库代表点中先求最近邻，得到距离上界，结合代表点覆盖半径及三角不等式剔除整组库向量。 | 保留全部查询、减少每个查询看的**参考**。代表点是真向量即可给上界。若沿用三角不等式，应在归一化向量的欧氏距离中做界，直接用 1−cos 缺少该保证。 |
| Geng 等，[X-HD: Fast Hausdorff Distance Computation with Ray Tracing](https://rubaolee.github.io/paper_pdfs/2026-xhd.pdf#page=6)，ICS 2026 作者会议版，PDF 2–3、6–7，§2.2 算法 1、§4 算法 2–4 | GPU 计算二维或三维点集有向距离。对非空包围盒，最远界不高于当前外层最大值可放弃该查询，最近界不低于当前内层最小值可跳过该盒。 | 外层和内层剪枝方向不同。图像上的近位置并不保证嵌入的几何距离近，不能直接用像素包围盒排除库向量。 |

## 工业异常检测里，空间约束改变了什么？

| 原文与定位 | 原文怎么做 | 与局部估界后全查的关系 |
| --- | --- | --- |
| Roth 等，[Towards Total Recall in Industrial Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf#page=4)，CVPR 2022 会议版，PDF 3–5，印页 14320–14322，§3.1–3.3，式 (1)–(2)、算法 1、式 (6)–(7) | PatchCore 聚合局部特征，贪心抽取代表子集，取最近邻距离最高的测试特征再按邻近关系重加权。 | 局部聚合发生在特征构造。缩库后的距离可给未加权全库 1NN 上界，重加权后的最终图分未获同一保证。 |
| [Target before Shooting: Accurate Anomaly Detection and Localization under One Millisecond via Cascade Patch Retrieval](https://arxiv.org/pdf/2308.06748v1#page=5)，arXiv:2308.06748v1，2023，PDF 4–7，§III-C、E、F，式 (8)–(10)、算法 2 第 14–20 行 | CPR 先取相近参考图，再按坐标限制逐格余弦匹配。融合多尺度与可选前景图后，取前 T 个高分位置聚合。 | 已有局部搜索加高分聚合。算法 2 的所有格都执行局部查询，高分选取在查询之后。 |
| [AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2](https://arxiv.org/html/2405.14529v1#S3.SS1)，arXiv:2405.14529v1，2024，§3.1 式 (1)–(3) 及其后聚合定义 | 测试 patch 与参考库求余弦最近邻距离，取最高 1% 的 patch 距离均值。 | 可作全局检索参照。项目把四个原 patch 合为一格再取两格，两个峰落在同格时会得到不同结果，不能混报。 |
| [Tailored Transformation Invariance for Industrial Anomaly Detection](https://arxiv.org/html/2509.17670v1#S3.SS2)，arXiv:2509.17670v1，2025，§3.2 式 (1)–(2)、§3.3 式 (4)、[§4.3 图 5](https://arxiv.org/html/2509.17670v1#S4.SS3) | LWinNN 以局部窗限定可匹配的训练位置，比较窗宽对分割、检测和推理耗时的影响。 | 窗宽是模型假设，直接影响分数。在等价加速里，则只允许窗宽影响初筛和耗时。 |
| [Is Training Necessary for Anomaly Detection?](https://arxiv.org/html/2601.22763v1#S3.SS3)，arXiv:2601.22763v1，2026，§3.3 式 (8)–(10)、[附录 A](https://arxiv.org/html/2601.22763v1#A1) | RAD 先取相近图，再用同坐标附近的余弦 1NN，跨层加权。MVTec-AD 的最大坐标差取 1，即内部位置的 3×3。 | 3×3 同位检索有直接先例。该支持定义了最终候选库。原文 §4 的上界讨论重建残差，与逐查询的子库上界需分开。 |
| [Efficient Visual Anomaly Detection at the Edge: Enabling Real-Time Industrial Inspection on Resource-Constrained Devices](https://arxiv.org/pdf/2603.20288v1#page=4)，arXiv:2603.20288v1，2026，PDF 4，§III-C.3 式 (9)–(12) | PatchCore-Lite 在量化空间选参考，解码小集合并重算距离。式 (11)–(12) 用重建向量。 | 精查的是少数库向量。重建向量可能比原向量更近，不能视为原库真子集，也不能由此断言保留全库最近邻。 |

## 本地两种实现的证据边界

以下推导为 `workspace-inference`。对原始查询 patch `q`，设目的库 `R_q` 为所承诺的全部合法参考，初筛集合满足 `∅ ≠ S_q ⊆ R_q`。取相同距离函数，则 `U(q) = min_{r∈S_q} d(q,r) ≥ D(q) = min_{r∈R_q} d(q,r)`。精查一部分查询后，按格取已精查距离的最大值，空格记负无穷。如果两个不同格有值，第二大值严格高于所有未精查 patch 的上界，未查者既无法进入前两格，也无法抬高这两格的分数。相等时可以保留两个数值，位置须另定稳定的并列规则。只保证所取两峰和图分，不保证低分热图。

- [DINO5a 的 Bank.bound / refine](../experiments/E001-budgeted-evidence/smalltower/search.py) 以全库为目标，初筛用每件正常图同一不重叠块。4×4 **合并格**包含 64 个原 patch，八件共 512 个真实键。精查前 64，再查前 256，仍无把握就全查。两批重复工作计入成本。代码用 [0.0002 裕量](../experiments/E001-budgeted-evidence/smalltower/bounds.py)，属于工程防护，不能当作浮点误差定理。
- [P23 的 Short.bounds](../experiments/E001-budgeted-evidence/retrieval/online.py) 以固定 3×3 支持为目标，先查部分参考件，在各 7×7 计算块挑高上界格。补齐参考后逐子格先取两组最小值，再在格内取最大，两步不可交换。若第二大值低于任一块遗漏的最大上界，即全回退。[P24 的 Tile](../experiments/E001-budgeted-evidence/retrieval/tiles.py) 只换计算布局，仍完整保留 3×3。两者都没有恢复任意位置匹配。

**本地计时（local-measurement）。** 下列各自同板 RTX 2080 Ti，完整模型修订、命令、GPU UUID、原始文件目录和摘要见所链 Run。均为开发数据。两行计时边界不同，不能跨行作速度比。

| 记录与口径 | 判断所用数据 |
| --- | --- |
| [DINO5b 执行](../experiments/E001-budgeted-evidence/results/runs/20261226T230225Z-gpu39-3ab379a4d56d42f0a0fbefcd0ca060c2.json) · [汇总](../experiments/E001-budgeted-evidence/results/runs/20261226T231112Z-gpu39-82d3d7ab4e5d40bf9fafb70bfb0b8367.json) · [分臂](../experiments/E001-budgeted-evidence/results/overview/DINO5b-rgb.csv) | DINOv2-S/14，896²，录制视觉塔，RGB 到主机返回，506 件正反两次。全查与 4×4 估界精查均值 44.69 与 34.25 ms，P95 48.36 与 37.83 ms。 |
| [P24 执行](../experiments/E001-budgeted-evidence/results/runs/20261226T222117Z-gpu39-2b61dc78692a42739a845c2e869a51d6.json) · [分臂](../experiments/E001-budgeted-evidence/results/overview/P24-tiles.csv) | Qwen 7B，392²，第 8、12、20 块已就绪特征到主机，正反共 3,036 次。普通执行时，7×7 全查 1.110 ms，两参考起步每块挑八格 0.764 ms，2×7 全查 0.683 ms。最后一种更快。 |

## 最有区分力的两项对照（workspace-inference）

1. **相同初查键数。** DINO5 的同位置块对同一批全图散点、全库最远点遍历。每查询均看 512 个真实键，固定 64、256、全回退及裕量。报告仅初筛的质量与最终分数误差，另列建库、驻留、均时、P95 及加查次数。全局键可共享，同位块需要多份索引，不能把键数相同解释为显存或带宽相同。
2. **相同门槛，不同调度。** 采用 ORCA 式逐组扫描。先精查一批高上界查询取得第二格下界，再按正常件组追加，移除已不可能入围者。保留常规全查和固定批次对照，记录压紧存活列表、重复加载和主机同步，避免用省掉的点积数代替墙钟结论。

## 检索范围与缺口

先核 [复用索引](../../../../knowledge/research-reuse.md)、[项目文献](visual-evidence.md) 及本地检索分支，后用 Web 和 arXiv 全文索引查 `directed Hausdorff distance early break cmax`、`incremental Hausdorff distance upper bound`、`GPU top-n distance based outlier pruning`、`nearest neighbor spatial local window industrial anomaly detection`、`PatchCore early termination upper bound exact nearest neighbor refinement` 等，回到原论文阅读限定章节。时间覆盖 2026 年前与当年。未逐一查全部语种、专利、商业部署或论文更新。所核工业论文段落中，未见把位置子库仅用于上界、向全库精查少数查询并保留不同格两峰的完整相同配置。这是检索范围的限制，不能据此推断优先权。
