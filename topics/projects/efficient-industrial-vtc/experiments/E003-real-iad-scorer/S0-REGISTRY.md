# S0 作业登记

[S0 执行约定](S0-LOCK.md)冻结样本、训练过程与原停训规则。登记器读取 gpu41 上 `real-s0/jobs` 中具备完整 `exit.json` 的作业。它校验退出凭据中的请求、日志、设备采样、源码快照和环境摘要，再核对成功作业指向的缓存索引、训练摘要或验证重放凭据。逐个作业沿用 launcher 的 Run ID。父链来自同目录续跑、输入缓存摘要、辅助分片摘要和续训的前序摘要。验证重放使用三条共同端点训练 Run 作为父项。已有相同记录的 Run ID 只保留一次。同 ID 内容冲突会报错。

退出码非零记为 `failed`。按计划在第 37 步暂停的冒烟作业记为 `incomplete`，恢复作业单独登记。冒烟首次全图头申请在分配设备前失败，日志位置为 `$S0_RUNS/logs/train-smoke.log`，该申请没有 launcher Run ID。三头都完成冒烟后为 `smoke-passed`，完整三头主训练和共同设计验证决策确认为 `small-scale-eval-done`。轮末的单头验证随作业记录，指标范围为 S0 的训练类设计图。

`jobs.csv` 每行定位一份原作业及其输出。`product_sha256` 对应 `product_uri`，提取作业为完整缓存索引，训练作业为完成摘要，计划暂停为训练配置，验证重放为输出日志。`selection_score`、`recall_72`、`recall_192`、`cell_auroc` 和 `cell_ap` 均取该作业的轮末设计验证结果。`best_*` 字段保存主训练最佳或续训累计最佳的历史选模记录，`best_model_uri` 记录实际权重位置。`decisions.csv` 逐头保留 `formal/decision-*.json` 中原共同轮末的训练损失降幅、继续条件和对照触发审查。两张表均为 `local-measurement`，GPU·h 按单卡 launcher 墙钟折算。

第 140 轮的 pointwise、local、global 三条训练子作业均以退出码 0 完成。根据更新指令手动停止原控制器的后续调度，过程见 `$S0_RUNS/logs/validation-halt-140.json`。停训要求[连续验证窗口](VALGATE.md)确认趋势，单次回升不足以触发。各头依验证损失选模，训练损失仅用于 10／5 轮间隔判断。原 `formal/decision-140.json` 的续训判定由 `formal/final.json` 的新版终止判定取代。

登记器核验新版终止判定、原第 140 轮决策摘要与 `validation` 阶段作业的退出凭据及重放结果。导出的 `final.json` 包括三头选用轮次、验证损失、对应训练 Run、训练摘要、权重与 logits 的位置和摘要，以及原决策和重放证据的定位。缺少新版终止判定时按原协议导出共同决策。

Run 的 `config_hash` 是原始 `request.json` 的 SHA-256，`exit.json` 保存 `request.json`、`output.log`、`monitor.csv`、`pip.freeze`、`snapshot.json` 和 `tracked.diff` 的大小和摘要。缓存索引及训练摘要里的大文件摘要随原证据索引保留。原始分片、逐图分数和检查点仍在 gpu41。证据状态 `available` 表示导出时可读。

## 在 gpu41 导出和登记

在本实验目录运行，导出到新建的 `/tmp` 目录。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR=/tmp
scratch="$(mktemp -d /tmp/e003-s0-registry.XXXXXX)"
stage="$scratch/export"
taskset -c 91-92 "$PY" -B s0_registry.py --staging "$stage"
```

核对暂存目录中的 `results/s0-registry/README.md`、`jobs.csv`、`decisions.csv` 及存在时的 `final.json`。`install-runs.txt` 按父链给出新登记顺序。分批登记时一并纳入所选 Run 尚未登记的父 Run。

```bash
repo="$(git rev-parse --show-toplevel)"
while IFS= read -r record; do
    taskset -c 91-92 "$PY" -B "$repo/tools/register_run.py" \
        --root "$repo" --topic efficient-industrial-vtc --experiment E003 --record "$stage/$record"
done < "$stage/install-runs.txt"
mkdir -p results/s0-registry
install -m 644 "$stage/results/s0-registry/"{README.md,jobs.csv,decisions.csv} results/s0-registry/
if test -f "$stage/results/s0-registry/final.json"; then
    install -m 644 "$stage/results/s0-registry/final.json" results/s0-registry/
fi
taskset -c 91-92 "$PY" -B "$repo/tools/build_index.py" --root "$repo"
```
