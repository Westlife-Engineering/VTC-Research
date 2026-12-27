# R47 · 锁定两个 Z 峰后，按空间距离交叉两组静态选格

[实现](anchor_cross.py)和[合成测试](test_anchor_cross.py)完成 Tier 2 静态编写。测试与正式实验均为 `unverified`。本页规定图内配对、优先序和验算字段。

## 先复原两条母序

沿用 [R26](records/R26.md) 的四场、支持统计和 [c18 去均值门](live_cuts.py)。L 侧在当前图运行一次原 LF，所有臂使用完全相同的动作和真实顺序。H 侧只做静态选择，使用 FP32 merger 距离 A 与四层分别标准化后同格取平均的 FP64 场 Z。

- S 对应 `c18_p_a`，按原 A 降序取 192 格。
- T 对应 `r26_z_a`，先把 A 的全部原值按 Z 降序赋给各格，再对赋值场降序取 192 格。以上排序都在同分时取格号小者。A 有并列时，T 的实际优先序可能与 Z 排序不同。
- 小批 `r47_identity_a` 和 `r47_identity_z` 分别保留两条真实母序，另用 [high_transfer.transfer 与 choose](high_transfer.py) 的静态路径逐项比对。两条对照均不补锚。

## 锁锚与配对

按原始 Z 降序、格号升序取前两格作为锚点。对每条母序，若有遗漏，从末尾删掉等量非锚格。保留剩余格的相对顺序，在尾部按 Z 峰顺序补入缺锚。得到 `r47_lock_a` 与 `r47_lock_z`。锁后两集合的交集恒留，各有 m 个独有格。

每个独有格到两个锚点分别计算 24×24 格网中的平方欧氏距离，取小值。两侧各自按距离再按格号升序排序，第 i 名配第 i 名。对齐的是名次，两格的实际距离可以不同。每对取一个格，令 h = floor(m / 2)。

|混合臂|从 Z 侧选择的名次，其余取 A 侧|
|---|---|
|r47_local_z|最前 h 名|
|r47_remote_z|最后 h 名|
|r47_blind|在可用名次内无放回均匀抽 h 个|

m 为奇数时，第 h 个零基名次始终取 A，盲抽也事先排除该名次。盲抽对升序可用名次作 PCG64 置换并取前 h 个。种子为 ASCII 字符串 `42|R47|{visual_hash}` 的 SHA256 大端无符号整数，使用完整视觉哈希。三臂都先输出两个原始峰，再将其余入选格统一按原 A 降序、格号升序排列。m 为 0 或 1 时混合臂与锁 A 的集合相同，顺序仍可能改变。LM 输入由工作器按原空间顺序构建。

## 接口与核对

纯 CPU 高侧入口 `select(a, z, visual_hash, arm)` 返回 NumPy int64[192] 优先序和名为 `TRACE` 的字段集合。也可调用 `pool` 一次，再逐臂用 `choose` 和 `describe` 核对。

- `anchors`、`added_a`、`added_z` 为原始 Z 两峰和两母需补的锚点数。`shared`、`m` 在锁后计算，总和为 192。
- `take_a`、`take_z` 是实际结果与锁后两侧独有集合的交集大小。锁后各臂两项之和为 m。原始 CHECK 仍按实际交集统计。`changed_vs_s`、`changed_vs_t`、`changed_vs_lock_a`、`changed_vs_lock_z` 分别记录相对四个基准的单边替换数，即 192 减集合重合数。
- `d2_sum_a/z` 与 `d2_mean_a/z` 分别统计实际保留的各侧独有格到最近锚的平方距离和与均值。空集合的均值为空。`d2_delta` 是全部 192 格距离和减锁 A 的全部距离和。两侧内部的名次不能替代实际距离统计。
- `z_sha`、`assigned_sha` 分别对应原 Z 与 T 的完整赋值场，后者在所有 H 臂上都指 T。`order_a_sha`、`order_z_sha` 是真实母序摘要，`lock_a_sha`、`lock_z_sha` 是锁后序列摘要。`pairs_sha` 对应 m×2 的格号数组，左 A 右 Z。`take_sha` 对应实际入选 Z 独有格的零基名次升序向量。各摘要按连续 C 序原始字节取 SHA256，场为 FP64 或 FP32，格号与名次为 int64。

工作器使用 `needs/pick`。小批为 `ALL = CONTROLS + ARMS`，全量只用 `ARMS`。两侧保留 gate_arm、branch、signals、maps_sha、merger_sha。L 另保留 gram_sha 和 LF 元数据，不输出高侧 TRACE。静态 H 使用 action 等于本臂名、steps 为 0、x 为空，省去 Gram 计算和摘要。当前图的 Fields 可以来自真实塔或已验证的 R01 缓存，选择器不读取母臂预测、标签、图号或其他图。新集合需要实际 LM 前向，既有输入复用遵循原工作器的同图验签规则。`audit` 仅转交外部 `anchor_cross_verify.audit`。
