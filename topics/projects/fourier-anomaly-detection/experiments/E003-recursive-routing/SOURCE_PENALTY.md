# R76 已选格的异常度决定抑制范围

本模块只处理单图的 FP32 异常度 A 和原始 FP32 merger Gram G。实际使用 n = 576，k = 192，合成检查允许 1 ≤ k ≤ n ≤ 576。A 各项在 [0, 2]，G 和 A 均须有限。内核不访问门、标签、语言分数或正常库。上游负责取得并验证真实输入。

## 更新式与对照

初始 u = A。每次从未选行取 u 最大者 p，完全相同取原行号小者。第一个胜者为 A 峰。若还有后续决策，对未选行 i 按以下顺序更新，距离、提出的分数和最小值均为 FP32。

    d(i,p) = 1 − clamp(G[p,i], −1, 1)
    q(i,p) = d(i,p) − offset
    u[i]   = min(u[i], q(i,p))

沿用 [R12](records/R12.md) 选中格所在的行，保留可能不对称的 G，不合并两次减法。每次更新只会压低或保持 u。即使全部非正仍依原规则选足，已选行用负无穷排除。没有分数阈值。优先序和最后按原位置的读出顺序分开。

| mode | offset | 提出新约束的时机 |
|---|---|---|
| source | A[p] | 每步 |
| peak | 首格的 A | 每步 |
| target | A[i] | 每步 |
| frozen | 首格的 A | 仅选完首格 |
| rotate | 轮换后的 source 序列 | 每步 |
| joint | 0 | 每步，对照 j12_joint |
| joint_frozen | 0 | 仅选完首格，对照 j12_frozen |

前五项依表序在 `ARMS` 中，后两项为验真。source、peak、frozen、rotate 共享首两格。target 的偏置属于被比较行，自第二格就可能分叉。其打分仍有 A 上限，与 [R33](records/R33.md) 单用 D−A 有别。

rotate 先按同一预算完整运行 source。取其前 k−1 个胜者的 A，首项不变，其余 m = max(k−2, 0) 项向左循环移动 ⌊m/2⌋。k = 192 时移动 95 步。轮换后第 t 项分配给本臂第 t 个实际胜者，沿用本臂当前行的距离。匹配的是每步向全格提出的标量偏置序列的多重集。各步仍未选的行数不同，实际受影响行、减量和获选中心均可能变化。额外执行另记，短预算的轮换顺序也会变化。

## 接口和审计

- `select(a, gram, k, mode)` 返回零起点 int64 优先序和 JSON 标量摘要。`reference` 同签名，独立以 NumPy 从完整前缀重算全部提议和最小值。
- `trace(a, gram, k, mode, *, oracle=False)` 额外返回数组字典。传 `oracle=True` 走 NumPy，默认调用预先编译的 C++。两条路径要求优先序、逐项数组和摘要完全一致。
- `steps` 在两种冻结臂为 min(k, 2)，其余为 k。`source_steps` 只在 rotate 为 k，其他为零。以下逐步量在冻结臂仍按实际取满的 k 个胜者记录。

每个长度 k 的数组按胜者所在步排列。每步先记录该步胜者受到的约束，再记录它的更新影响。

| 数组 | 口径 |
|---|---|
| score、proposal | 当步胜者分数以及所有活跃来源中最小的提议。首格的提议占位为 −1 |
| cap | A 严格小于、等于、大于最小提议，分别记 −1、0、1。首格记 −1，摘要三项 a_lt_d、a_eq_d、a_gt_d 只计后 k−1 步 |
| source、source_step、source_d | 最紧提议来自的原格号、从 1 开始的入选步和原始距离。提议同分取最早加入者。即使 A 更紧也记录。首格占位依次为 −1、0、−1 |
| nearest、active_d、nearest_cost | 到全部已选格的最近原始距离、到提出过约束的格的最近原始距离、所有并列最近活跃来源里最低的提议。首格均为 −1。冻结臂后两项只看首格 |
| farther | 胜者严格受提议限制，来源原始距离大于 active_d，且提议严格小于 nearest_cost，三者同时满足才记 1 |
| discount | min(A, active_d) 减胜者分数，首格为零。用相同的活跃前缀计算。摘要 discounted 是严格正的步数，discount_sum 是其总量 |
| affected、decrease | 此次更新真正压低的未选行数和这些行的总降幅。降幅由两项 FP32 各升至 FP64 后相减，按原行序累加。末次选中后无新提议，均记零 |

同名摘要 `farther`、`affected`、`decrease` 为各数组求和。受影响行次允许重复。严格更远的来源不能只靠与最近格序号不同来认定。例如对某候选，首格距离 0.875，偏置 1，第二格距离 0.625，偏置 0.5，首格以 −0.125 压过更近的第二格。若第二格距离改为 0.375，最低提议相同，仍记录首格，但不再计入更远且更罚。

摘要中的 `first_score`、`last_score`、`nonincreasing` 检查全序。首次非正步 `first_nonpositive` 从 1 计数，无则为 null。`nonpositive` 为非正后缀长度，`negative` 仅计严格负值。零分首格也在分母内。一旦胜者非正，后续胜者和最终未选分数均须非正。

## 终态、证据和限制

- `offset[k−1]` 是标量日程。target 没有共同标量，全部记 −1。冻结臂在未更新处记 −1。与可能为 −1 的实际得分分开解读。
- `final[n]` 在前 k−1 个更新机会结束并排除第 k 个胜者后取值，已选填零。总和为 `final_cost`，严格正的数量为 `remaining_positive`。按实数恒等式，初始 A 总和等于各步胜者分数之和、累计 decrease、final_cost 三者之和。不同臂施加的惩罚不同，这个总和无法单独判优。
- `joint_final[n]` 以所有 k 个已选格作不扣分的 J 记忆，未选行取 min(A, 最近原始距离)，已选填零。全部臂共用此尺度，其和为 `joint_cost`。终态计算不反馈给选择。
- `trace_sha` 为 int64 顺序及按源码 `_FLOAT`、`_INT`、`_DOUBLE`、`_FINAL` 顺序拼接的各数组 C 序原生字节 SHA256。`offset_sha` 对偏置数组取摘要，target 对 A 取摘要。`final_sha` 对 final 取摘要。哈希须与上游 A、G、臂名、预算、源码和共享对象版本共同绑定。

C++ 在已有 G 上每图 O(kn) 扫描，额外 O(n+k) 存储。独立 NumPy 全前缀复算用 O(k²n) 运算，仅供核验。这里不提供时延结果。

显式构建生成 `$R/build/source_penalty_v1.so`，内嵌 C++ 源 SHA，`native()` 首次加载时核对。合成检查另需已构建的 R12 共享对象。以下命令标为 `unverified`，由调度方在相应资源与锁约束下执行。

```bash
source env.sh
"$PY" -B source_penalty.py --build
"$PY" -B -m unittest -v test_source_penalty
```
