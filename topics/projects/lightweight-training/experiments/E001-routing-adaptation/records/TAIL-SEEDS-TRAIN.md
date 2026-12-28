# A14 · 末段余弦衰减的独立初始化复核

2026-12-28 · gpu41 · Tier 3 的 CPU 准备与验收。训练协议和以下计数为预定值。A14 当前 `static-ready`，执行里程碑 `not-run`，最近运行 `n/a`。须先取得 [A9](SEED-REPLAY.md) 正式训练验收，再生成四条训练配置。这里只处理训练证据。

## 每条轨迹如何配对

[训练入口](../lt/tail_seeds.py) 将 m512、t320 分别与种子 17、2026 组合。每个组合只增加一条 `A14-tail-{arch}-{seed}`。从同网络同种子 `A9-original-{arch}-{seed}` 的第 288 步继承 Adapter、AdamW 状态、调度器、采样顺序与位置、Python、NumPy、PyTorch CPU 和 GPU 随机状态。恒定学习率对照直接取这条 A9 的第 384 步，不重训。两个初始化共用同一训练序列，不能当作两批独立工件。

- 保留 [A8 末段实现](../lt/schedule_train.py) 与 [配置](../configs/a8-fork.json)。前 288 步为恒定学习率 0.0001。第 289 至 384 步按 `0.0001 × (1 + cos(π × (step − 288) / 96)) / 2` 衰减。第 336 步保存以便审计，**唯一候选是第 384 步**。该步仍计算损失、梯度并推进 AdamW 和调度器，学习率为零，参数保持不变。
- 只用 `a2_original_3072` 训练件，Global、DIV、Pool 按原位置轮换。输入语言模型前，每问待检图 64 个视觉token、正常参考 16 个视觉token。每步 8 件，每件可见性、类别、方位各一题，各题候选交叉熵先按件平均再按批平均。固定 BF16 SDPA 宿主，仅更新 FP32 Adapter。沿用 [实验计划](../PLAN.md) 的模型、数据、时间和设备边界。
- 每条支线追加 96 次优化器调用、95 次非零参数更新、768 件、2,304 题。含继承段共 384 次调用、383 次非零学习率、3,072 件、9,216 题。工件和问题计数按实际训练日志核对。四条支线复用同一批工件，跨支线求和只表示曝光量。

## 生成与验收

以下在本实验目录执行。`A9_TRAIN` 指向 [seed_training](../lt/seed_training.py) 的正式输出目录，须含 `summary.json` 和三张已校验的训练表。命令均不派发作业。下列生成与验收两条正式命令均为 `unverified`，由执行者在对应阶段运行。

```bash
source env.sh
taskset -c 40-43 timeout 1400 "$LT_PY" -B -m lt.tail_seeds --write-configs --a9 "$A9_TRAIN"
```

只新建 `configs/a14-train.json`，批次为 `A14.train`，锁定 A9 训练验收路径与 SHA-256、四个父状态路径与文件摘要。A9 有分片时，保留第 288 步所属运行及完成第 384 步的运行，以登记的续跑链拼接原输入。A14 自身仅允许从同协议且标记为未完成的后缀续跑。

四条 A14 全部训练完成并登记后，用一个尚不存在的目录验收。

```bash
taskset -c 40-43 timeout 1400 "$LT_PY" -B -m lt.tail_seeds --out "$LT_ROOT/scores/a14-training"
```

- `summary.json` 的 `reports[label]` 保存运行、命令、证据、源码、训练输入、累计曝光与位移。配对取 `saved["384"]` 和 `control`，其中 `run` 定位原始目录，`file` 是该步文件的 SHA-256，`model` 是 Adapter 权重摘要。
- `steps.csv` 对齐每次调用的学习率、损失、梯度、时间、累计曝光和 A9 恒定对照。继承段标记 `inherited=1`。A9 没有记录逐步参数位移，空值不作零处理。A14 核对逐步更新范数、相对位移、相邻参数范数，保存点再用 FP64 重算相对起点的位移，并用 AdamW 二阶矩核对累计梯度。第 289 步更新前的逐题损失和梯度范数须与对应 A9 相同。
- `costs.csv` 单列新增后缀的实际曝光、训练步耗时、优化循环、worker 墙时、进程占卡时间和峰值显存。恒定对照已有的 GPU 时数单列。各条完成链合计不含另行登记的失败尝试，不能据此推算推理加速。

## CPU 自检

2026-12-28 自检，非独立复核。下列命令的 7 项[测试](../tests/test_tail_seeds.py)全部通过。用合成运行路径检查四条配置、错种子、错父状态、非正式验收、输入分片顺序和异常日志。另只读核验 A8 两次通过的运行 [m512](../results/runs/20261228T071917Z-gpu41-9ae20e58023c4c2aa28f047ebce4c9e0.json) 与 [t320](../results/runs/20261228T071917Z-gpu41-2be718f0a3fd42639162582d5b8c4846.json)。历史证据测试用 A2、A6 代入对照位置，验证 A8 两个保存点的数值与训练输入。A9 的真实父链和 A14 的实际 GPU 续训仍需正式验收。

```bash
source env.sh
A14_CHECK_ORIGINAL=1 taskset -c 40-43 timeout 1400 "$LT_PY" -B -m unittest discover -s tests -p test_tail_seeds.py -v
```
