# R93 单轨生存权重

口径见 [R93 预登记](records/R93.md)。本文记录接口和核验条件。Tier 2 静态实现，命令均为 `unverified`，实跑状态以对应 Run 为准。

## 权重与盲对照

| 臂 | 本图统计量 M | 所需中层 |
|---|---|---|
| r93_b1 | B 的最大值 | 8、24 |
| r93_b2 | B 最大与次大两格之和 | 8、24 |
| r93_a1 | A 最大值 | 无 |
| r93_half | 固定 p=1/2 | 无 |
| r93_b1_perm、r93_b2_perm、r93_a1_perm | 只在离线对照中取 D93 同组供体的对应权重 | 供体权重已预计算 |

`survivor.metrics(maps)` 接受 FP32 的 `[...,4,576]`，四场依次为 A、8、16、24。B 按 FP64 的 (A+d8)+d24 计算，双峰允许两处等高，输出末维按 b1、b2、a1 排列。真实臂各自按需读场，16 层不参与。支持场来自产品正常库整图留一的 `normal.npy`。以本产品 n 张图为总体，p=(1+∑[M_support≥M_query])/(n+1)。支持与查询相等时全数计入。每个输入版本只需 n 个支持标量，实际接口复用了已有的完整支持场。p 是离散的留一尾部排名，保留连续系数形式，没有拟合异常概率或校准检验的保证。

负对照仅以产品全名和当前视觉 BF16 字节的 SHA256 查 `D93/out/assignment.json`，每项是上述次序的三个整数分子，共用 n+1 分母。查表缺失或数字越界即拒绝。只在验收时从 `out/links.jsonl` 独立核对受体和供体。按产品全名与角色排序，各组按 sid 排序，同一 PCG64(42) 依次产生组内置换。三种输入共用供体，保留固定点。产品内视觉摘要冲突须停止重审。真实路由不查该表，不使用角色、样本编号、标签、其他路由结果或最终读出。共享进程内前两臂需要 8、24 层。不能由其中 A 单峰臂的质量结果外推单独部署的内存和速度。

## 原生轨迹

`select(gram, a, residual, p, k=192, *, verify=False)` 输入连续 FP32 两个相似度矩阵及 A 距离，返回决策次序 int64。A 为到完整 merger 库最近行的距离。所有臂用原十近邻单位行均值生成方向残差。G、E 分别表示原查询与单位化残差的 Gram。首步取各列去掉对角后的 FP32 1−G 和 1−E 最小值。此后对未选格，从已选行到该列逐步更新最小值，直接采用原生有向距离，保留轻微浮点越界。首格也要执行重映射与加权。

在当前未选集合中，按残差距离升序接收同秩的普通距离值 D̃，距离同分按原格号小者在前。残差距离全相同时保留普通距离原位。关闭覆盖和扣分，映射后才将 D̃ 乘 FP32(2p)，加 FP32 的 2A。总分最高者获选，同分按最小原格号。编译关闭乘加收缩。沿用上游 `trajectory.cpp` 的 Track 构造与更新、`cross_routes.cpp` 的 ScaleMap，每步仅一条决策轨迹，最终由 worker 排序并保留原位置输入 LM。半权臂另跑一次旧轨迹用于核对，不参与选择。

## 复核与输出

- `needs / pick / audit` 接入 worker，所有阶段同七臂。新塔 6 与 72 图在每次选择后用独立 NumPy 公式从完整前缀重算全部 192 步。每图半权臂另与 `tracks.select(LOW_FIXED, ..., schedule="off")` 全序核对。原低侧对 R46 的 r46_no_cover 再核原序、集合、位置和读出。原高侧 R46 走 J，只用作分组及父见证。
- 全量以 R01 已签输入和 D01x 匹配相同 LM 输入。逐图从 Q09 还原四场，核 R01 merger-only、P61，R19 c18_p_j 与 R46 的原场、分支及 Gram。Q09 只见证第一邻，十邻签名逐臂和跨阶段核对，低侧残差另核 R46。分数轴、支持并列数和分子均独立重算。权重相同必须全序与证据一致。集合相同必须读出一致。阶段重复图只允许读出来源变化。
- 逐图记录 `p_num, p_den, p, scale, value, support_ties, support_sha, maps_sha, merger_sha, nearest_sha, nn_sha, gram_sha, residual_sha` 等。半权与错配臂没有本图 M，后三个统计量 value、support_ties、support_sha 为空。maps_sha 绑定实际参与的 A 或 A、8、24 顺序字节。
- `arm_checks.json` 的 summary 按 dataset、product、role、size、parent_branch、arm 分组。所有值为组内累加，images 为分母。p_min 计分子为 1 的非半权图，ties 计真实输入与支持同值的总张数，fixed 计置换供体为自身。paired 对同统计量的真实和错配臂，parent、off、half 分别对 c18、R46 去覆盖和固定半权。overlap 为交集格数总和，除以 192×images 得平均重合率。same、order、first 分别计同集合、同全序、同首格图数。selected_a 累加所有入选格 A，除以 192×images 得均值。原 L、H 只作验收后分组。

## 构建与合成测试

在 E003 目录显式构建，加载时不编译新库。沿用 R01 已冻结的历史原生库核半权。

```bash
g++ -std=c++17 -O3 -fPIC -shared -fno-fast-math -ffp-contract=off -fvisibility=hidden \
  -I../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank \
  -I../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/extension \
  survivor.cpp -o "$R/build/survivor_v1.so"
"$PY" -B -m unittest test_survivor
```

冻结时将 D93 的 assignment.json、links.jsonl 和独立共享库加入 assets。CPU 父为 D93，全量再加 D01x。GPU 父含 R01、R19、R46、Q09 及相应前一小批。
