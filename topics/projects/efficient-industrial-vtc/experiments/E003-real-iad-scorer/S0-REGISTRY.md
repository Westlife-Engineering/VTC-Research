# S0 作业登记

[S0 执行约定](S0-LOCK.md)冻结样本、训练和停训规则。登记器读取 gpu41 上 `real-s0/jobs` 中具备完整 `exit.json` 的作业。它校验退出凭据中的请求、日志、设备采样、源码快照和环境摘要，再核对成功作业指向的缓存索引或训练摘要。逐个作业沿用 launcher 的 Run ID。父链来自同目录续跑、输入缓存摘要、辅助分片摘要和续训的前序摘要。已有相同记录的 Run ID 只保留一次。同 ID 内容冲突会报错。

退出码非零记为 `failed`。按计划在第 37 步暂停的冒烟作业记为 `incomplete`，恢复作业单独登记。冒烟首次全图头申请在分配设备前失败，日志位置为 `$S0_RUNS/logs/train-smoke.log`，该申请没有 launcher Run ID。三头都完成冒烟后为 `smoke-passed`，完整三头主训练和共同设计验证决策确认为 `small-scale-eval-done`。轮末的单头验证随作业记录，三头共同达到停止条件以 `formal/decision-*.json` 为依据。指标范围为 S0 的训练类设计图。交付检查点的条件见 [训练说明](TRAINING.md)。

`jobs.csv` 每行定位一份原作业及其输出。`product_sha256` 对应 `product_uri`，提取作业为完整缓存索引，训练作业为完成摘要，计划暂停为训练配置。`selection_score`、`recall_72`、`recall_192`、`cell_auroc` 和 `cell_ap` 均取该作业的轮末设计验证结果。`best_*` 字段采用主训练最佳或续训累计最佳，`best_model_uri` 记录实际权重位置。`decisions.csv` 逐头记录共同轮末的损失降幅、继续条件和附带的对照触发审查。两张表均为 `local-measurement`，GPU·h 按单卡 launcher 墙钟折算。

Run 的 `config_hash` 是原始 `request.json` 的 SHA-256，`exit.json` 保存 `request.json`、`output.log`、`monitor.csv`、`pip.freeze`、`snapshot.json` 和 `tracked.diff` 的大小和摘要。缓存索引及训练摘要里的大文件摘要随原证据索引保留。导出环节只读小型凭据、元数据和日志。原始分片、逐图分数和检查点仍在 gpu41。证据状态 `available` 表示导出时可读。

## 在 gpu41 导出和登记

在本实验目录运行，导出到新建的 `/tmp` 目录。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR=/tmp
scratch="$(mktemp -d /tmp/e003-s0-registry.XXXXXX)"
stage="$scratch/export"
taskset -c 91-92 "$PY" -B s0_registry.py --staging "$stage"
```

核对暂存目录中的 `results/s0-registry/README.md`、`jobs.csv` 和 `decisions.csv`。`install-runs.txt` 按父链给出新登记顺序。分批登记时一并纳入所选 Run 尚未登记的父 Run。

```bash
repo="$(git rev-parse --show-toplevel)"
while IFS= read -r record; do
    taskset -c 91-92 "$PY" -B "$repo/tools/register_run.py" \
        --root "$repo" --topic efficient-industrial-vtc --experiment E003 --record "$stage/$record"
done < "$stage/install-runs.txt"
mkdir -p results/s0-registry
install -m 644 "$stage/results/s0-registry/"{README.md,jobs.csv,decisions.csv} results/s0-registry/
taskset -c 91-92 "$PY" -B "$repo/tools/build_index.py" --root "$repo"
```
