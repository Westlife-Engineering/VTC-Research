# R43 · 低侧同图等量替换

[选择器](band_dose.py)与[合成测试](test_band_dose.py)的验收分开记录，见[复核](records/AUDIT.md)与[进度](records/PROGRESS.md)。本页说明可复算的抽样规则与接口。登记和验收由外层完成。

## 同图配对

`select(order, merger_a, visual_hash, branch, arm)` 是纯 CPU 入口，返回长度 192 的 NumPy int64 优先序和扁平字典。输入为母臂原优先序、576 个 FP32 merger 距离 A、完整小写视觉 SHA256、母分支 L 或 H 和臂名。选格不读取路径、标签、母臂预测、其他图或模型分数。

1. 按 A 稳定升序排 576 个格，连续每 24 格成一箱，同分按格号。0–11 箱为 bottom，12–23 箱为 top。这是图内等级，和分派的 L/H 分支分开定义。
2. 每箱按上述顺序分成原选中、未选中两列，用该箱的独立生成器先后打乱两列，再逐对配齐到较短列的长度。原选 k 格时该箱提供 min(k, 24−k) 对。两半分别按箱号拼接配对池。
3. 两半的容量取小得到 m。每半对池下标作独立均匀置换，取前 m 个，属于无放回抽样。两半共用同一张图的母序，不跨图补量。所有臂共享这两组配对。
4. 仅 L 侧应用替换。`r43_bottom` 仅替换低半部 m 格，`r43_top` 仅替换高半部 m 格，`r43_both` 应用两组原配对，共 2m 格。新格回填母序中被换格的原位置。逐位置保持箱号，实际集合替换数等于变动的序位数。H、m 为零或小批 `r43_identity` 均保留母序。工作器按原空间顺序将集合送入 LM。

确定性种子为 ASCII 字符串 `42/r43/{visual_hash}/bin/{b}` 或 `42/r43/{visual_hash}/half/{h}` 的 SHA256，摘要按大端无符号整数传给 NumPy PCG64。b 取 0–23，h 取 0 或 1。无臂名、分支和样本先后顺序参与抽样。

## 返回字段

- `capacity_bottom`、`capacity_top`、`m` 为图内可用容量和匹配量。H 与恒等臂仍记录这些潜在值。实际替换见 `swap_bottom`、`swap_top`、`swaps`。
- `mean_a_before`、`mean_a_after` 为 192 个入选格的原 A 均值，FP64 累加。`delta_a_bottom`、`delta_a_top` 为两半实际替换对整张均值的贡献，每项均为替入减替出的距离和除以 192。二者之和等于均值差，允许 1e−12 数值误差。保留等级计数并不保证均值相同。
- `parent_order_sha` 为母序的小端 int64 字节 SHA256。`pair_sha` 为两半匹配抽样结果的同口径摘要，C 序形状 [2,m,2]，先 bottom 再 top，最后一轴依次是原格、新格，保留抽样顺序。m 为零时摘要对应空字节串。字段名由 `TRACE` 导出。

## 工作器

`needs` 沿用 [live_cuts](live_cuts.py) 的 c18_p_j 需求。`pick` 在当前图的 Fields 上用同一 `_fit`、`_execute` 重算去均值门与 LF/J 原选序。同一图的各臂共享母序和配对计划。全量可用经过校验的 R01 场，小批恒等臂额外调用原 R19 的独立 Host 路径核对。保留母臂 action、branch、signals、步数和摘要，另记 parent_arm 与 TRACE。新塔和缓存的传输路径不同，省略 bank_bytes，不作计时证据。

小批用 `ALL=[CHECK,*ARMS]`，全量用 `ARMS`。依赖 live_cuts、binary_gate、gate_replay、joint、frontend、route_arms、runio 和已有的 `build/joint_v1.so`。同图完全相同的输入可经工作器已有索引复用。任何新集合都需真实前向。`audit` 仅转交外层 `band_dose_verify.audit`。
