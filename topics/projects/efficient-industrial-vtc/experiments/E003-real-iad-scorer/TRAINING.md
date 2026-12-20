# Real-IAD S0 训练与复验

[实验计划 §3–4](PLAN.md)定义冻结宿主、固定 672² 几何与训练规则。训练入口为 `s0.fit4096`。它从已核验的 merger 缓存读 CPU BF16 原始行，每批送 GPU，在 FP32 打分支路做 LayerNorm。正常、可见异常及已核实不可见的视角使用同一硬标签损失。宿主输入行和坐标沿用原特征。自动选模只读设计组。

## 冒烟和主试验

在 E003 目录执行。以下命令使用授权的单张 GPU、缓存根目录、对应索引的预登记 SHA-256 和新的运行目录。冒烟要求 128 个训练视角，保留 80 次更新和一个末步状态。需同时查阅提取端的格序和掩码叠加记录。三次正式运行各自从种子 42 初始化，同一训练索引产生相同的 `schedule_sha256`。每轮 256 次更新，执行 20 轮，用 512 个独立设计视角评估。首步学习率为 0，第 256 步为 5e-4，第 5,120 步为 1e-5。

```bash
CUDA_VISIBLE_DEVICES="$S0_GPU" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$S0_PYTHON" -B -m s0.fit4096 --cache "$S0_CACHE" --train-sha256 "$S0_SMOKE_SHA" \
  --kind pointwise --smoke --out "$S0_RUNS/smoke-pointwise"

CUDA_VISIBLE_DEVICES="$S0_GPU" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$S0_PYTHON" -B -m s0.fit4096 --cache "$S0_CACHE" --train-sha256 "$S0_TRAIN_SHA" \
  --design-sha256 "$S0_DESIGN_SHA" --kind pointwise --out "$S0_RUNS/main-pointwise"
```

将 `--kind` 与输出目录中的 `pointwise` 一起换成 `local` 或 `global` 可运行相应的头。显式暂停用 `--stop-at <全局更新步>`，恢复时保留原输出、缓存摘要和训练参数，加 `--resume`，移除该停止步或传入更晚的步。状态每 32 次更新、每个轮末和显式停止时原子发布。恢复会核验模型、AdamW 动量和当前学习率，并还原 CPU 与 CUDA 随机数状态。系统中断后从最近已发布的状态继续。相同设备型号及软件环境可重跑，CPU 线程数和确定性设置由运行记录固定。

## 续训与单独对照

每次三头都到达同一完整轮次后，由外部调度逐头比较最近 5 轮与此前 5 轮的平均训练 BCE。任一头相对下降至少 0.5% 即同步为三头追加 10 轮。续训保留原 20 轮结果。从一个已完成源目录和其 `summary_sha256` 重载末步，在新的目录执行固定 10 轮，学习率保持 1e-5。每轮记录训练损失，每个 10 轮块的末轮评分并重载复算。保留独立的主试验最佳检查点，并比较已复验的扩展末轮与主试验最佳。相同分数保留较早记录。

```bash
CUDA_VISIBLE_DEVICES="$S0_GPU" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$S0_PYTHON" -B -m s0.fit4096 --cache "$S0_CACHE" --train-sha256 "$S0_TRAIN_SHA" \
  --design-sha256 "$S0_DESIGN_SHA" --kind pointwise \
  --extend-from "$S0_RUNS/main-pointwise" --parent-summary-sha256 "$S0_PARENT_SUMMARY_SHA" \
  --out "$S0_RUNS/extensions/pointwise/epoch30"
```

接续至第 40 轮时指定第 30 轮的完成目录和摘要。续训目录内的 `schedule.json` 从该块第一轮开始，轮号与停止步继续使用全程编号。恢复中断的续训时使用原源目录、摘要和输出目录。

方案允许依据已记录的震荡或过拟合证据新开对照。用 `--batch-size 32`、`--peak-lr`（1e-4 至 5e-4）或 `--expanded`，并传 `--adjustment-reason`。扩样指定单独冻结的 8,192 样本缓存根目录和 train/design 索引摘要，复核设计图相同、原 4,096 行仍为训练清单前缀。配方按实际总步重新计算 5% 预热。主试验的选模、证据与 E002 接口仍使用原 4,096 样本结果。

## 证据和交接

- `run.json` 绑定代码、宿主、数据及划分摘要，记录实际参数量、训练图序摘要、线性层每图 MAC 和格级正负标注计数。局部头每个中心格聚合 3、5 或 8 个有效相邻格，24×24 全图共 4,324 项邻接关系。全图头对 576 行求同一均值后逐行取残差。
- `events.jsonl` 记录实际命令、缓存读取耗时、每轮训练吞吐和显存。训练段包含批次提取、传输、前后向和优化更新。验证推理段包含传输、打分和分数回读，CPU 指标与末轮重载验算另计。两段分别记录 CUDA allocator 的 allocated 与 reserved 峰值。冻结视觉塔提取与磁盘占用见独立提取日志。
- `baselines.json` 保存设计组 Uniform 和 Token Norm。每个评估轮次的原始分数是 `logits-epoch-*.f32le`，按 `design-order.json` 的视角顺序、每图 576 个行序 FP32 值存放。损失、格级 AP/AUROC、正常图最高分分布及 72/192 行覆盖在 `summary.json` 的评估记录中。
- `latest.json` 指向带哈希的训练状态。每个评估轮都有单独的 `epoch-*.pt` 权重。主试验输出完成前从磁盘重载第 8 轮、最优轮和第 20 轮，在设计组复算并核对分数哈希和指标。保留相同轮号时只复算一次。
- 7B 接续使用 `s0.fit4096.load_evaluation_head`。传入运行目录、独立冻结的摘要与权重 SHA-256、`kind`、源与宿主 SHA-256 和设备。主试验的 `choice="reference"`、`choice="best"` 和 `choice="last"` 分别对应第 8 轮、20 轮内最佳与第 20 轮。已完成的续训块可用 `choice="last"` 直接重载块末权重。
- E002 固定 `kind="pointwise"`。同步续训结束后，用最后一块目录、其完成摘要、`extended_best.model.sha256` 和 `choice="extended_best"` 恢复累计最佳。加载器沿经摘要锁定的前序块定位实际保存权重的目录，并核对权重与复算结果。三头均在第 20 轮结束时，使用逐格头主试验的 `choice="best"`。
