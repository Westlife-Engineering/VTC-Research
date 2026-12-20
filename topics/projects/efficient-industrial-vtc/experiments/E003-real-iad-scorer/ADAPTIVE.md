# E003 三头同步验证与停训

此入口适用于后续独立的 4,096-view 运行。可启动完整的 20 轮主训练，也可凭三份已完成主训练的摘要 SHA-256，从第 20 轮的优化器状态接续。

[停训与选模规则](VALGATE.md) 只使用同一冻结设计集上的加权验证 BCE。训练前 20 轮每轮验证，第 20 轮汇总三头证据后首次判断。在满足三头的持续抬升或平台条件后共同停训。每头选择原始验证 BCE 最低的轮次，精确并列取最早一轮。

由 [training_interval](adaptive.py) 独立判断验证频率。若继续，三头最近五轮相对此前五轮的平均训练 BCE 都至少下降 5%，则下一块间隔十轮。任一头变慢，三头就在该十轮块的第 5 轮加查一次。若中点未停，先完成余下五轮并验证，再按当前降幅重新确定下一块的频率，允许恢复十轮间隔。单次验证抖动不改变频率。

## 启动与恢复

在 E003 工作区内使用空闲 GPU、独立输出目录和冻结的缓存索引摘要。本次在 gpu41 物理卡 6 从头执行，`RUN_ID=replication`。复现时改用新的目录名。

```bash
source ./env.sh
S0_TRAIN_SHA=9b829839c23853274bd40e915165f88df091b66970bd39a887f59bba62261785
S0_DESIGN_SHA=adae936f051dccd2e3580519571e797b4860df244c3108829e1a815d4d5e9ef8
"$PY" -B adaptive.py run --gpu "$GPU_INDEX" \
  --cache "$S0_RUNS/cache" --train "$S0_TRAIN_SHA" --design "$S0_DESIGN_SHA" \
  --run-root "$S0_RUNS/adaptive-$RUN_ID"
```

若从已完成的第 20 轮接续，追加三组参数。

```bash
--primary pointwise "$POINTWISE_DIR" "$POINTWISE_SUMMARY_SHA" \
--primary local "$LOCAL_DIR" "$LOCAL_SUMMARY_SHA" \
--primary global "$GLOBAL_DIR" "$GLOBAL_SUMMARY_SHA"
```

中断后原命令加 `--resume`。可传入 `--through-epoch` 限制本次允许到达的共同验证轮次。若下一个验证点超出该轮次，返回 `budget-paused`，可凭同一目录提高轮次上限后恢复。

## 暂停权重与证据

- 每个续训块由 [fit4096](s0/fit4096.py) 解析完整的十轮配置。当下一检查点位于块中间，控制器用 `--stop-at` 停在第 5 轮的全局更新步。三头共同继续时，同一续训块以 `--resume` 跑完。训练端记录 AdamW 状态、学习率调度器、随机数和样本顺序。
- `observations/epoch-*/<head>/` 保存第 5 轮权重、FP32 logits 和验证记录。中点记录绑定原训练配置、批序和暂停状态的 SHA-256。控制器重载中点权重，核对验证 BCE、评估指标和每个 logit 的字节。
- 每轮共同检查点的 `decision-*.json` 记录当前三头观察与上一个决策的摘要。共同停训时，`final.json` 记录各头胜出轮、权重和证据位置。主训练中胜出且早于第 20 轮的权重会独立重放，凭证保存在 `selected-replays/`。
- 本次训练和重放的 GPU 租约启动记录、监控、环境和源码快照保存在独立目录的 `launcher/jobs/`。原 20 轮续训入口保留的召回选模字段仍存在于原始训练摘要。验证 BCE 选模结果以本控制器的 `final.json` 为准。
- 每次读取一个训练或重放结果，还要验证对应 launcher 正常退出、设备未冲突、日志末行与文件摘要一致，防止中断后误用半成品。新运行的 `e003-s0-adaptive-v1` 记录服务于独立复验，与[主实验](VALGATE.md)的 `real-iad-s0-validation-v2` 记录分开。E002 始终读取已锁定的主试验权重。

CPU 合成测试覆盖三头同步换挡、授权轮次边界、在中点停止、重载历史胜出权重及中点继续训练。小样本测试通过原训练器核对完整十轮与暂停、验证、恢复后所得的逐步损失、学习率状态、权重和末轮 logits。

## 独立重训结果

2026-12-21 北京时间 · `local-measurement`。源提交 [7bb010b](https://github.com/Westlife-Engineering/VTC-Research/commit/7bb010b31bb091bc3d9d322a87b1570cacc6242f)。新目录从随机初始化开始，未传入 `--primary`。复用了原训练缓存和验证缓存，两次都用种子 42。训练与选模未读取第 20 轮以后的原始观察。原主训练用物理 GPU 4，本次用 GPU 6，均为 RTX 3090。原始作业位置为 `$S0_RUNS/adaptive-replication/launcher/jobs`，调度输出为 `$S0_RUNS/logs/new-controller.log`。

三个头都在共同的第 20 轮满足持续升高条件，第 4 轮权重各自单独重载并重放验证。6 个作业退出码为零且无设备冲突，共 1,013.30 单卡秒。三个头各 5,120 步训练损失、梯度范数和第 20 轮头参数、优化器、调度器、随机状态全部相同。60 对轮末的训练 BCE、验证 BCE、指标、FP32 logits 摘要和权重文件 SHA-256 一一匹配。计时及完整进程状态文件可能不同。该复验检查同种子实现的一致性。没有独立于选模的泛化证据，且真实运行在第 20 轮停下，未触发 5/10 轮切换。切换路径仅有合成测试。

[逐轮核对](results/replication/epochs.csv) · [重训及重放摘要](results/replication/evidence.json) · [20 轮后的原始对比](results/trajectory/changes.csv) · [可复算脚本](replication.py)

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES=''
scratch=$(mktemp -d /tmp/ivt-e003-replication.XXXXXX)
taskset -c 89-90 "$PY" -B -m replication \
  --replication "$S0_RUNS/adaptive-replication" \
  --original-sha256 1c7644a088b819288b5350810f60edbe68c4a705fa7aa93efb1510682b893e67 \
  --repeat-sha256 62690f5297cad24d56cd5217ebd933329ccf164fb6a1fa0f326fd623f92a475d \
  --out "$scratch/staging"
export PYTHONPATH="$PYTHONPATH:$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated"
taskset -c 89 "$PY" -B -m loss_snapshot --out "$scratch/trajectory"
```

六份作业按 `staging/install-runs.txt` 顺序经 [Run 登记命令](S0-REGISTRY.md#在-gpu41-导出和登记) 注册。重训练作业的父项指向主训练缓存和验证缓存，重放的父项为对应的新训练。原始 51 个作业的清单保持独立。
