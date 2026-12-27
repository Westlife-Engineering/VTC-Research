# R71 低侧残差的八图选择

## 干预范围

`direction_router.ARMS` 固定为四个实际臂。每个产品均用 8 张原始支持图，包括支持总数 12 的 toothbrush。每图用满 576 个 merger 行。选择顺序只决定图号集合，实际检索按原图号再按格号升序排列。

| 臂 | D71 方法 | 额外核对 |
| --- | --- | --- |
| `r71_random` | random | 复算 D01 随机排列，逐图核 R27 的 `r27_small10` |
| `r71_cover` | cover | 排列与 D01 相同 |
| `r71_identity` | identity | D71 优先保留完整前十邻居的槽位 |
| `r71_direction` | direction | D71 反向删除以匹配残差方向 |

支持选择依据与预算见 D71 的记录。R71 验证 D01 和 D71 的 `out/orders.json` 指纹、产品顺序摘要、支持库回执、完整 merger 摘要及选中图号、ID 摘要、原始行号和八图 BF16 内容摘要。选择器只接收当前查询、正常库及产品级支持计划，验收进程才读父预测、掩码和标签。

## 物理路径

`needs(arm)`、`pick(f, arm, k=192)`、`audit(root, frozen)` 接入 E003 质量流程。每张图由 `low_prototype.original` 重算一次完整 [R19](records/R19.md) 的 `c18_p_j` 分派和父优先序。四层门、完整 A、原始 Gram、预算和高侧 J 固定。每臂高侧返回本次原轨迹，跳过小库处理。低侧在原 LF 的权重、覆盖与选择核下单独替换残差 Gram。

低侧每种方法在当前产品首次使用时从 BF16 merger 提取 4,608 原行，后续同产品复用主机张量。查询时按 [R27](records/R27.md) 的 `unit_rows`、`_similarities`、`_nearest` 和 `_residual_gram` 前向。分块 2,048 行，FP32 内积夹紧后算距离，按距离稳定排序。每格取十个邻居，按名次逐个 FP32 累加，除以十，查询减均值后归一化，长度小于原 EPS 时回退查询向量。每张低侧图还显式重建完整和四种子库的残差方向，重算 Gram 并逐元素匹配原核。每臂真实执行 LF，即便两种方法选到相同支持。

八图小库只干预低侧残差。完整库仍用于四图、门和低侧父轨迹，阶段内还需计算诊断。此实现未测量部署时延或实际带宽。

## 验收

- 三阶段同样四臂。6、72 图从原图运行，禁用读出复用，核完整稳定排序和首邻。全量允许使用 R01 验签的原始查询、距离图与完整邻居。使用 `configure.indexed()` 时公共流程重验图号、签名、位置、选集及首分，只有完全相同的 LM 输入可以复用。其他选集执行新的读出。
- `direction_verify.metadata(products)` 对每种产品校验支持绑定。验收要求 D01、D71 CPU 父和两份冻结的 orders 文件，GPU 父 R01、R19、R27，后两批另有前一批作为重复核对。全量另需 D01x。上游公共代码和 `build/joint_v1.so` 沿用 R27。小批与完整组重复行除实际读出来源外全部一致。
- 每图核 R19 的四图、merger、Gram、门、分支、动作和重算父序摘要。H 对 R19、R27 的优先序、选集、掩码、位置和读出逐项一致。L 的随机臂须和 R27 对齐八图图号、完整与局部邻居摘要、残差 Gram 摘要及全部选择和读出证据。相同残差 Gram 要求同一优先序，相同选集要求同一位置和分数。
- `verify_run.check_quality` 承担通用输入和掩码校验。特定验收使用 `online_equivalence.witnesses` 对齐不同分片。全量按 R19 的低侧 9,299 图核对。

## 诊断口径

每张低侧图的 `diagnostic` 保留原始计数。将子库局部行号映射回完整库原行号。每格的完整十邻居与实际八图库十邻居分别形成集合。分母由低侧样本量决定。

| 指标 | 分子或含义 | 分母 |
| --- | --- | --- |
| `available` | 完整十邻居里图号仍在八图库的行数 `slots_present` | `slots = low × 576 × 10` |
| `retained` | 实际十邻居中与完整十邻居原号相同的行数 `slots_same`，忽略排名 | slots |
| `rank_match` | 同排名同原号 `slots_rank` | slots |
| `first_match` | 第一邻居同原号 `first_same` | `cells = low × 576` |
| `direction_error` | `loss_sum`，实际两条 FP32 残差方向转 FP64 后求 1 减夹紧余弦并求和 | `valid`，剔除任一方向为零的格数后剩余的格数 |
| `selection_retained` | 与父选集交集大小之和 `shared` | `selected = low × 192` |
| `set_change_rate` | 与父选集不同的图数 `set_changed` | low |

实际方向误差与 D71 支持训练的代理数值分开。并列或分块导致的邻居身份差异由可用槽位与实际重合两列区分。每格重合 0 至 10 个的直方图见 `hist_0` 至 `hist_10`。父子共选、移出和加入的格子分别按 `kept`、`removed`、`added` 汇总相同邻居、第一命中和方向误差。另有相对随机八图的 `random_shared`、`random_set_changed`。异常图记录命中数变多或变少、从零到有与反向、从未全选到全选与反向，分母为低侧异常图 `defects`。

`arm_checks.json` 的 `summary` 按库、角色、样本类别、臂汇总，`products` 按库、产品、角色、臂，`strata` 再细分样本类别。每条记录含 images、low、high 和真实独立首分次数 primary。缺少低侧样本时相关比率为 null。邻居和选集诊断只涉及 L，报警阈值与质量对照交由配对评分。四臂使用同一批样本。

合成 CPU 测试命令 `"$PY" -B -m unittest test_direction_router` 需要既有选择器和 J 原核。本次 Tier 2 静态准备中为 `unverified`。
