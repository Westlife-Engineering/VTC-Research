# R46 · 低侧 LF 的距离、权重与覆盖

[选择器](residual_track.py)与[合成测试](test_residual_track.py)的进度见[核验](records/AUDIT.md)。两种直接最远优先轨迹另在送入原生内核的同一 FP32 Gram 上完整[独立重算](farthest.py)。本页说明实现、可识别的对比及数值边界。

## 固定门与轨迹

在每图 Fields 上调用 [live_cuts](live_cuts.py) 的 `_fit` 和 `classify`，重算 c18_p_j 的四图去均值门。H 侧仅运行 [joint.select](joint.py) 的 joint 轨迹，所有臂共用同图 J 结果。L 侧使用 [tracks.select](tracks.py) 的 X_RO_2_FO，每次返回 192 格优先序，LM 仍按原升序位置取行。设 G 是原 merger Gram，R 是原 10 邻居残差 Gram，A 是 merger 对正常库距离。各干预仅作用于 L 侧选择。

|臂|距离|A 权重|覆盖系数|覆盖基础相似度|
|---|---|---:|---:|---|
|r46_identity|按 R 秩分配 G 距离|2|0.1|G|
|r46_no_cover|按 R 秩分配 G 距离|2|0|无|
|r46_no_both|1−G|2|0|无|
|r46_rank_only|按 R 秩分配 G 距离|0|0|无|
|r46_raw_only|1−R|0|0|无|
|r46_plain_only|1−G|0|0|无|
|r46_raw_fixed|1−R|2|0.1|R|
|r46_raw_off|1−R|2|0|无|

- [E001 的原生参数](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/native.py)中 LF 采用固定 0.1 和原 Gram 覆盖，原生 residual_cover 关闭。权重归零时 `tracks._settings` 也撤去覆盖。A 仍参与首门。
- [E006 的 first_diversity 与 ScaleMap](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/extension/cross_routes.cpp)用入向列的非自身最小距离起步。选出首格后，每格距离改为各已选格到该格的最小距离。零权重的 raw_only 与 plain_only 从对应 Gram 中最孤立的格开始，随后最远优先。距离直接取 1 减 Gram，无额外夹紧。最高分同分取较小格号。
- mapped 在每步对未选格按残差距离升序排名，同分按格号，再把升序的原距离依次分配给这些格。若所有残差距离相同，直接使用原距离。原距离并列也可能使残差排序的区别消失。因此 rank_only 与 raw_only 即使都撤掉 A 权重也可能产生不同序列。
- [E001 Track::update](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/trajectory.cpp) 在已选格 j 的八邻域将覆盖更新为历史最大值与 max(0, Gram[j,i]) × A[j] 的较大者。打分为当前距离加权重乘 max(0, A[i] − 系数 × 覆盖[i])。raw_fixed 把 R 作为基础 Gram，距离与覆盖同时改变。判断原尺度重映射的影响应先比较 no_cover 和 raw_off。覆盖的条件效应分别看 identity 对 no_cover、raw_fixed 对 raw_off。identity 只在小批核验，正式比较使用已验证的 c18_p_j。

## 接口与核对

- `CHECK` 是小批身份对照，`ARMS` 含七条干预，`ALL` 为小批顺序。CPU 低侧入口 `select(arm, gram, merger_a, residual=None, k=192)` 返回 NumPy int64 序列和 info。Gram 输入均为连续 FP32 [576,576]，A 为连续 FP32 [576]，允许零参供应函数。未使用的矩阵或 A 不会调用供应函数。
- 工作器入口 `needs`、`pick` 和 `audit`。仅在同图 Fields 上复用门、原 Gram 和已实际需要的残差。no_both、plain_only 和 H 不请求残差。L 上的 CHECK 用原生 LF 另算全序并逐项核对。外层 `residual_track_verify.audit` 负责真实输入及重测验收。
- `settings(arm, branch)` 描述实际路径。`TRACE` 含 distance_mode、weight、schedule、coverage_mode、residual_used、residual_distance、residual_cover 与 residual_sha。raw 直接传 R 作基础 Gram，此时 residual_used 为真，两个原生残差秩映射开关均为假。H 使用 joint，weight 为空，schedule 与 coverage_mode 都为 off。没用残差的臂将 residual_sha 记为空，即使其他臂已算过它。
- `pick` 保留 gate_arm、branch、signals、action、steps、tracks、x 与 parent_arm，并提供 maps_sha、merger_sha、gram_sha。gram_sha 始终指原 G。依据 distance_mode 及 residual_sha 判断实际使用的矩阵。action 标明所属 LF/J 动作，具体干预由臂名和 TRACE 区分。质量路径共享同图输入，不提供独立时延证据。
- 依赖既有 frontend、route_arms、live_cuts、binary_gate、gate_replay、paired、tracks、joint 与冻结的原生 bank 内核及 `build/joint_v1.so`。合成测试用 NumPy 逐步重算距离、秩和局部覆盖，并覆盖并列回退、原生身份、最远优先、惰性取数与高侧恒等。
