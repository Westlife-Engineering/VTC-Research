# A14 · 末段衰减三种子复查

2026-12-28 · gpu41 · Tier 3。本文记录[冻结预案](TAIL-SEEDS-EVAL.md)的实现与判读。预案 SHA256 为 `844e2169f058897318843b501cc6cf0962bd87d1e88bb09bf110e2b4fc67ae07`，同时核验工作树和 `$LT_ROOT/scores/a14-prereg/` 内的副本。下列正式命令标为 `unverified`，合成测试只验证程序行为。真实运行的状态以注册记录和验收文件为准。

## 只复查四个新终点

每个组合均固定第 384 步。架构为 MLP-512 与 Transformer-320，三个初始化种子共享 3,072 个训练工件。衰减臂继承前 288 步，在原序列末 768 件上完成 96 步，最后一步学习率为零。复查沿用 B3 三道单问，每题待检 64 个视觉token、正常参考 16 个视觉token，Global、DIV、均值按工件轮换。

| 初始化种子 | 恒定学习率 | 末段余弦 |
|---|---|---|
| 42 | 复用 A8 已验收的 A6 原始终点 | 复用 A8 已验收的衰减终点 |
| 17、2026 | 复用 A9 已验收的 original 终点 | 新增 A14 四次复查 |

[入口](../lt/tail_probe.py)在载入复查行前核对 [A14 训练](../lt/tail_seeds.py)的验收摘要、A9 原始轨迹、A8 复查验收表哈希、检查点及注册证据。每次只接受 `a6_recheck` 和本臂训练权重。沿用 [A9 评估函数](../lt/seed_probe.py)的私有实例，替换入口检查与收据版本。既有模块保持原样。配置生成无需 A9 复查结果，A9 与 A14 的推理可并行。执行 [CPU 评分](../lt/tail_recheck.py) 时须已取得 A8 和 A9 的正式复查验收。程序按来源表定位旧运行，只重读所需的八份原生输出，核验原选择凭据、训练文件与权重摘要、逐题首符号和菜单损失、逐工件布局及原汇总行。检查 A6 选步集和训练集仅用于确认工件隔离与历史来源。不在 A14 重新选步。

## 命令与阶段

在实验目录执行，以下 `A8_DIR`、`A9_DIR` 为对应的正式复查验收目录绝对路径，均应位于 `$LT_ROOT/scores/` 下。实际目录名可通过命令参数指定。首次只写 `configs/a14-recheck.json`，批次为 `A14.recheck`，四个标签为 `A14-recheck-{arch}-{seed}`。按实验[运行约定](../README.md)单独调度与注册。评分写入新目录。

```bash
source env.sh
A8_DIR="$LT_ROOT/scores/a8-recheck"
A9_DIR="$LT_ROOT/scores/a9-recheck"
taskset -c 44-47 timeout 1400 "$LT_PY" -B -m lt.tail_recheck --write-configs \
  --training "$LT_ROOT/scores/a14-training" --a8-recheck "$A8_DIR"
# 四个作业和 A9 复查均通过并登记后
taskset -c 44-47 timeout 1400 "$LT_PY" -B -m lt.tail_recheck \
  --training "$LT_ROOT/scores/a14-training" --a8-recheck "$A8_DIR" \
  --a9-recheck "$A9_DIR" --out "$LT_ROOT/scores/a14-recheck"
```

## 读表

- 主读数取 `comparisons.csv` 的 `metric=ce,subset=all,seed=mean`。每个工件先对可见性、类型、位置三问的菜单 CE 取均值。逐种子计算末段余弦减恒定，再对同一工件的三个差值等权平均。负值表示损失降低。交互项 `arch=interaction` 取 Transformer-320 的差减 MLP-512 的差，`before` 与 `after` 分别存这两个架构中 MLP 和 Transformer 的差值。
- `endpoints.csv`、`comparisons.csv` 各列出逐种子读数和跨种子均值。`seed_min/max` 给出三个种子的点估计范围。`lo/hi` 是以 24 个产品为簇，使用相同的 2,000 次配对重抽所得的 2.5% 和 97.5% 分位数，随机种子 20261228。每次按该子集实际抽到的工件数归一。全体分母为 576，正常件 144、可见件 288、不可见件 144。两类负例合并为 `negative`。区间反映产品重抽波动，无法代替新初始化或新数据划分。
- `readout=menu` 以候选分数计算 CE 等指标，`readout=native` 以全词表贪心首符号严格计分。比例均为 0 至 1。可见件的 `vis_alarm` 是召回，两类负例分别为误报。无效回答另列。`singles` 表示三问全对，`up/down` 分别为同件救回和丢失。对报警指标则表示新增与消失的报警。均值行先按种子计数再平均，允许小数，分母保持原工件数。交互项不计翻转。
- `tradeoffs.csv` 同列损失、召回和两类误报的差值。`ce_down_recall_down` 标识损失与召回同时下降，`positive_negative_ce_down` 标识可见与合并负例的损失均下降。均为方向检查，需结合区间判读。`metrics.csv` 保留与 A8、A9 同口径的单臂指标。
- `sources.csv` 记录 12 个物理终点的证据、工件输出哈希、GPU UUID、进程时长、显存和缓存命中。`summary.json` 锁定命令、代码、版本、输入与文件摘要。成本按已验收运行的进程时长计，新增训练及四次新增复查单列，复用的八次推理另列。失败尝试见实验注册记录。这里的计时不能用作部署时延。

历史复查可包含多个登记依赖，评分核验完整的父运行列表和实际加载路径。A14 新作业只允许单一训练父运行。CPU 读入时可能只保留第一份正常参考，因此核验原始行或精确的一参考投影。

```bash
taskset -c 44-47 timeout 1400 "$LT_PY" -B -m unittest discover -s tests -p test_tail_probe.py -v
taskset -c 44-47 timeout 1400 "$LT_PY" -B -m unittest discover -s tests -p test_tail_recheck.py -v
```
