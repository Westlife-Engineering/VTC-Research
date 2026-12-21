# 在同一份轮末权重上比较训练与验证指标

2026-12-21（UTC+8）· gpu41 · Tier 3 · [S0 训练](TRAINING.md) · [分轮验证曲线](CURVES.md) · [报告](REPORT.md)

主训练的每轮损失是参数边更新边统计的均值。训练时没有保存这 4,096 个视角在每轮结束时的分类指标。为配合研究者要求的分轮图，本次用固定权重重新前向，比较同一时点在训练与验证样本上的排序、分类和损失。已看过验证曲线，本次只做描述。原始日志、选模规则和 E002 权重均不变。

## 固定输入与口径

- 种子 42 原训练的 39 个主训练与续训作业，共三头各 32 份保存的权重。第 1–20 轮逐轮、第 30–140 轮每十轮，其他轮次不插值、不重训。逐一重载权重，核实运行身份、更新步数、父项、训练顺序对应的缓存和正格权重。按原评估批量 16，对 512 个验证视角重算 FP32 分数，须与原始分数逐字节相同。对第 4 轮的训练分数再重复一次。
- 在相同权重上重算训练数据的格级和图级 ACC、平衡准确率、AUROC、AP 等。图级分数取该视角 576 格的最大 logit，严格大于零判正，排序并列给半分，AP 同分整组处理。格级 BCE 按全部格平均，正格权重 20。与[验证指标](curve_metrics.py)共用实现。分数文件保存在服务器。只发布汇总和运行凭证。
- `train` 保留全部 4,096 个训练视角。1,365 个当前缺陷可见视角为正，正常与当前缺陷不可见视角为负。另报 `normal_visible`，移去 1,364 个当前缺陷不可见视角，剩 1,365 个可见与 1,367 个正常视角，便于和 256 正、256 负的设计验证组对照。训练样本直接参与了参数优化，构成、格级正例率及样本难度仍可能不同。差距不能当成无偏的泛化误差。
- 表中 `online_train_bce` 取原日志，始终是完整训练样本的在线均值。`replay_bce` 是该行所列子集上固定轮末权重的重算值。`validation_bce` 是原验证记录。按视角统计的图级 ACC、AUROC 不是 7B 的问答表现。

## 复算

在 E003 工作树运行。GPU 作业只用已确认空闲的单卡，沿用原始缓存与训练运行时，不加载语言模型，不做优化器更新。约 864 MiB 的新训练分数放在独立运行目录。退出状态和源码由同一个 launcher 归档。

```bash
source ./env.sh
replay_root="$S0_RUNS/train-replay-v1"
mkdir -p "$replay_root/launcher/jobs"
S0_RUNS="$replay_root/launcher" "$PY" -B gpu_run.py "$GPU_INDEX" train_replay
```

每次启动把分数写在各自的 `launcher/jobs/<run_id>/scores/`。如因共享资源冲突而中止，保留原尝试，释放设备后用新 ID 重新执行。原先共用输出目录的设计会妨碍重试，已在首跑前按作业隔离。从作业单读取运行 ID 和退出凭证摘要，用外部新目录按训练头、轮次、数据分组导出。检查验证分数、已登记父作业、全部训练分数摘要和源代码后，再按[登记办法](S0-REGISTRY.md)收录。

```bash
CUDA_VISIBLE_DEVICES='' taskset -c 88-89 "$PY" -B -m train_replay_summary \
  --job "$job_id" --exit-sha256 "$exit_sha" --out "$new_export"
```

在 CPU 端使用[与验证曲线相同的字体](CURVES.md)重绘。横轴用实际轮次的对数刻度，连接各保存点。图内将在线训练 BCE 改为轮末固定权重的损失，便于和同一时点的验证值比较。

```bash
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
CUDA_VISIBLE_DEVICES='' taskset -c 88-89 "$PY" -B train_replay_figures.py \
  --source "$new_export" --sha256 "$evidence_sha" --output "$new_figures" --fonts "$IVT_FONTS"
```

## 首跑前独立复核

2026-12-21 · `verified`，限输入和实现。39 组正式作业与续训父链、96 份模型和对应原验证分数的摘要逐项一致。另用分数并列组独立重算 96 个时点的格级与图级 ACC、平衡准确率、AUROC 和 AP，均与原表一致。双精度加权 BCE 与原单精度结果最大绝对差 4.17×10⁻⁸ 以内。复核指出失败后共用目录可能妨碍重试，现由 launcher 传入本次 ID，输出路径与读取端一起绑定，并已复测隔离逻辑。训练集新分数不在本轮首跑前检查范围内。
