# DScale10 · 如何从第 576 步分叉并核验更新

2026-12-28 · GPU41 · Tier 3。按[预登记](TILT-EVAL.md)固定终点。[权重设计](TILT-WEIGHTS.md)确定工件权重，[训练实现](../lt/tilt_train.py)负责恢复、更新和验收。此页记录训练协议与 CPU 核验范围。运行状态以登记及正式验收为准。

## 父项和数据边界

DScale3-new 的同一运行提供起始快照 `step-00576.pt` 和历史等权对照 `step-00672.pt`。每个网络只用自己的两份文件。下表为原始存档的 SHA-256，来源为相应登记中指向的 `evidence.json`。文件留在 `$LT_ROOT/runs/<run_id>/`。

| 父项登记 | 第 576 步 | 第 672 步 |
|---|---|---|
| [MLP-512](../results/runs/20261228T075538Z-gpu41-722cce0ed8414b79843440b5e46ef87e.json) | `f823e6c2a1e017d9c0c48e228dcc86446e8fb0a04a12036f53a25643635262b9` | `b90a569dc6fe78f805d1c39b04713ca310be00f873598be6c09762ea7c16ad0b` |
| [Transformer-320](../results/runs/20261228T075538Z-gpu41-22904bec4a10434e9294033d45697525.json) | `6dda007db65400d3211f2e32ec0c8c03604b43c3745f7eb7681bb5983845d37f` | `ef19108f495f505a0453673ead7f40446ca760f7bb0c654dc85a44ef6f0c9e44` |

- 训练验收依据为 `$LT_ROOT/scores/dscale3-select-20261228T083421Z-gpu41-d9a4e6ae-99ad-4583-be10-d8eb74d4111c/branches.json`，SHA-256 为 `af3a60d183837f73170dbc6b012b0bf7d8a69cb11d5e9ab0fbc712aa7603703e`。只取两项训练记录。继承已锁定的前缀和隔离证据，复核原训练流、更新日志和存档。训练模块不读取选择或复查题、不读取预测。
- 清单为 `$LT_ROOT/manifests/scale_new_2304.jsonl`，SHA-256 为 `d5696f8f64b635c4aff9b0178cff3c516cd607a665d2842abcbff7935dc595b1`。worker 的 `items=2304` 表示读入清单长度。实际新增 `suffix_events=768` 件，对应从零计数的 1536–2303 行。第 577–672 步每步 8 件，Global、DIV、Pool 沿原序各 256 件。每件三问，待检 64 个视觉token、参考 16 个视觉token。按每问一次计，新增 147,456 个待检、36,864 个参考视觉token。
- **local-measurement**　两份原训练日志的末 768 件经 CPU 逐件核对，`sl.Exposure.input_trace` 均为 `0855883579d319b24a4e3a0d247b2999dedde4e58b4ee3abffc56363a9692a0c`。训练流全长 5,376 件，`stream.json` SHA-256 均为 `fe6cd50bb5d9dd05e0bb81ca4ce6e4fe46048db458d8b50d93b0a8553c4c2f4b`。新增运行复用此顺序，每件还须匹配参考与待检锚点、来源组、路由、Adapter 前张量摘要、题号、题面摘要、候选 ID、选项、目标和序列长度。

## 更新和证据

每个网络各跑 soften、sharpen 一次。加载第 576 步 FP32 Adapter、AdamW、调度器、Python、NumPy、PyTorch CPU 与 CUDA 随机状态，再取快照逐项按位比对。沿用冻结宿主、缓存、原始任务 CE、恒定学习率 0.0001 和原更新函数。第 577 步首批三问 CE 必须与历史逐件完全相同，首个加权更新的梯度范数记录应出现变化。令 $w_i$ 为固定的正权重，每步目标为

$$
L=\frac18\sum_{i=1}^8 w_i\frac{\mathrm{CE}_{i,\mathrm{vis}}+\mathrm{CE}_{i,\mathrm{type}}+\mathrm{CE}_{i,\mathrm{loc}}}{3}.
$$

`inputs.jsonl.gz` 逐件保存原始三问 CE 与权重，`candidates.jsonl.gz` 保存候选及题面证据。`updates.jsonl` 的 `ce` 为等权均值，`objective` 为反向传播使用的加权目标。验收从逐件日志复算两列，校验每次更新、AdamW 二阶矩与全程梯度范数的一致性，以及随机状态、冻结参数检查、缓存命中、用时和显存记录。`fork_delta.json` 的逐参数位移用起点和终点的 FP64 差复算。另报路径长度与等权终点距离。中断保留记录，重试从原始第 576 步开始。

## CPU 核验和命令

在 E001 目录执行。[单元测试](../tests/test_tilt_train.py)开启历史证据检查时覆盖两种网络及两份权重，用内存样例检查梯度、错位和拒收逻辑。2026-12-28 静态检查时 8 项通过。此检查未执行新的训练、推理或质量评测。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TILT_CHECK_ORIGINAL=1 taskset -c 36-39 timeout 1340 "$LT_PY" -B -m unittest discover -s tests -p 'test_tilt_train.py' -v
```

下列是首次生成配置和四个新运行全部登记后的验收入口，静态检查时按 `unverified` 记录。两条命令分阶段使用，均拒绝覆盖已有结果。训练派发沿用 E001 调度器，标签 `DScale10-{soften,sharpen}-{m512,t320}`。

```bash
taskset -c 36-39 timeout 1340 "$LT_PY" -B -m lt.tilt_train --write-configs
# 由调度器读取 configs/tilt-train.json，待四个训练运行成功并登记后再验收
taskset -c 36-39 timeout 1340 "$LT_PY" -B -m lt.tilt_train --out "$LT_ROOT/scores/dscale10-training"
```

正式输出为 `steps.csv`、`costs.csv` 和 `summary.json`。每个标签的 `reports[label].saved` 提供运行 ID、存档 SHA-256 与模型权重摘要。复查调用 `accepted()` 绑定配置、源码、父项、运行登记及文件哈希后取回四项报告。四项须共享同一输入轨迹，各有唯一运行和终点权重。
