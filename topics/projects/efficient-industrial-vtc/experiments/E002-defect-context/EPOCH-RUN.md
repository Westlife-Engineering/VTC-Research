# E002 设计组检查点复查执行入口

Tier 3 单卡质量诊断。执行范围为冻结 Real-IAD 设计组 96 对 Normal / Visible 工件视角，共 192 图、566 道原题。每题从同一未剪 672 px 宿主视觉特征生成 Full 和 24 个压缩臂。逐格、局部、全局头分别用第 4 轮、原召回优胜轮次（7、7、9）、第 20 轮和第 140 轮。每个检查点各留 192 和 72 行，保持原始行序和三轴位置。诊断证据归入设计组，E002 主协议继续使用原冻结逐格头。

初次生成覆盖 14,150 个题目与臂的组合。由同题 25 臂的原始输出共同判断重放。出现输出变化、阈值翻转或临界、选项并列时，同题全部 25 臂各重放三次。原设计 quick 的 8 图分别在首题上重新准备完整视觉输入，并用 eager B1 对账全部 25 臂。首次结果、重放、冻结输入、裁剪后位置、选格、生成标记和原始选项 logits 逐视角保存。Full、所有短输入和重放共用原有末位投影、校准阈值和已验证的 GraphB1 路径。

## CPU 核验

在独立 gpu41 工作树进入本实验目录。下面的 `inspect` 核验设计题单、宿主、图路径凭据、共同终局、两个训练块及 12 份权重和设计 logits。合成回读测试覆盖全部臂、重放、位置、请求绑定和分片完整性。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES=''
taskset -c 120-122 "$PY" -B -m diagnostics.epoch_probe inspect
taskset -c 120-122 "$PY" -B -m unittest discover -s tests -p 'test_epoch_probe.py' -v
```

## 单卡执行

在加载相同环境的 shell 使用原排他 launcher。默认覆盖全部 96 对，实际分片如下。每个分片重新装入 7B 和 12 个已冻结的 S0 检查点。

```bash
"$PY" -B -u -m diagnostics.epoch_probe launch "$epoch_gpu"
```

可按设计原顺序分配半开工件索引区间。同一区间失败后使用相同参数重跑。下例覆盖前 24 对。

```bash
"$PY" -B -u -m diagnostics.epoch_probe launch "$epoch_gpu" --first-pair 0 --last-pair 24
```

每个成功作业在 `$IVT_RUNS/E002/epoch-design/real-jobs/<id>/` 生成签名摘要链。该目录包含监控、进程退出状态、源码快照、作业协议、逐视角输入和原始读出。最大首次及重放生成量为 56,600 次，另有 200 次 fresh eager 校验。作业成本随实际重放量和图捕获次数变化，以 `exit.json` 中的现场时长与设备占用为准。

## CPU 回读

通过 launcher 的作业编号及 `exit.json` SHA-256 精确引用每个成功分片。向下列命令提供覆盖全部 96 对的分片，对覆盖缺口、重叠及任一校验失败停止读回。

```bash
CUDA_VISIBLE_DEVICES='' taskset -c 120-122 "$PY" -B -m diagnostics.epoch_probe verify \
  --job "$epoch_job_1" "$epoch_exit_sha_1" --job "$epoch_job_2" "$epoch_exit_sha_2"
```

Python 入口 `diagnostics.epoch_probe.load_jobs([(job_id, exit_sha256), ...])` 返回 `(views, evidence)`。每个视角项为 `(view_id, [(question_id, answers, replays), ...])`。两种映射都使用 `(head, epoch, divisor)` 键，Full 为 `("full", 0, 1)`。未触发重放的题对应空映射。`evidence["selections"][view_id][head, epoch]` 提供完整 `order`、`logits` 和按压缩除数索引的 `keep`。同次回读也附带闭合的作业、协议、校准和检查点记录。

## 真实分片检查

2026-12-21 北京时间，gpu41 的 GPU 0 上运行 `"$PY" -B -u -m diagnostics.epoch_probe launch 0 --first-pair 0 --last-pair 4`。源提交 `9b782a6c4b14999dc5b2d1fff16d05fcc3f624ee`，运行目录 `$IVT_RUNS/E002/epoch-design/real-jobs/20261220T230901Z-gpu41-3f9abc88e5b5433cbcb3c7dc9474c61c/`。退出码为零，`exit.json` 的 SHA-256 为 `83cd5134a9883c55662c5af0983fe097013c2590eaa52ef11d7c7fcd250bd520`。用 [verified_job](diagnostics/epoch_io.py) 核验 8 件、24 个问题，初答 600 次、重放 450 次、另有 50 次未缓存复核。后者与缓存路径上一致。监控峰值 18,598,789,120 字节，包含装载、建图和复核共 170.95 秒。此处 `local-measurement` 只用于分片规模和显存核验，同一分片计入完整设计组一次。

## 全量回读

2026-12-21（UTC+8）· gpu41 · `local-measurement`。沿用第一份成功分片，GPU 5 依次执行下列两份分片。三份作业的 [Run 记录一](results/runs/20261220T230901Z-gpu41-3f9abc88e5b5433cbcb3c7dc9474c61c.json)、[二](results/runs/20261221T000127Z-gpu41-28aae90d8d25449f878087a435fd9456.json)、[三](results/runs/20261221T003604Z-gpu41-a73ad5aba0c24e5b830ea06ca624dfd2.json)分别保存退出摘要、权重身份、快照与环境。未接触独立复核实物。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
"$PY" -B -u -m diagnostics.epoch_probe launch 5 --first-pair 4 --last-pair 50
"$PY" -B -u -m diagnostics.epoch_probe launch 5 --first-pair 50 --last-pair 96
p="$IVT_RUNS/E002/analysis"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
taskset -c 120-122 "$PY" -B -m diagnostics.epoch_effects \
  --job 20261220T230901Z-gpu41-3f9abc88e5b5433cbcb3c7dc9474c61c 83cd5134a9883c55662c5af0983fe097013c2590eaa52ef11d7c7fcd250bd520 \
  --job 20261221T000127Z-gpu41-28aae90d8d25449f878087a435fd9456 9ca2af94ebab0e806a7956cacdc16b4beb9077bc857093a8421f97d437c077d5 \
  --job 20261221T003604Z-gpu41-a73ad5aba0c24e5b830ea06ca624dfd2 f0eb90b7e13a5193c18d19f3925886257a19acd66193b957fb55912b9143f817 \
  --design "$p/design/evidence.json" --design-sha256 df7d9e8a1ce24468c065b589f84678330da5dd603514a785821a7e921b6cc2ee \
  --output "$p/epoch-all"
```

该命令记录原始目标，复算使用新的输出目录。96 对不同实物共 566 道题，三份作业依次初答 600、6,775、6,775 次。194 道题触发重放，全部 25 路各重放三次，共 14,550 次，另有 200 次未缓存路径对账。3 个作业共 4,104.64 秒，约 1.140 GPU·h，监控峰值最大 17.44 GiB，包含权重加载、建图和未缓存复核。另行执行的 CPU 回读未计入。Full 和逐格第 4 轮两档共 1,698 条逐题生成与主干预逐项对账，首位分数、输出 ID 和文本无差异。194 道重放题未观察到离散读出不稳或首位指纹变化。另 372 道题未触发重放。

[汇总证据](results/epoch-all/evidence.json)的 SHA-256 为 `5c0bf1409b8aacd269a4fc5e6ea5afdb57f3955dd857029ac848d9254d8b0df2`。[绘图来源](results/epoch-charts/sources.json)的 SHA-256 为 `00e391d12c4d24830cf423be60760787c77c0d660beac4b7afeaa1148d39e9c0`。本组只读设计数据，图和统计说明见[检查点结果](EPOCHS.md#四个检查点的实测结果)。
