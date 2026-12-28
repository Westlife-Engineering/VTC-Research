# DScale9 · 用同一份 384 步状态比较两种重放策略

2026-12-28 · gpu41 · Tier 3 CPU · [实验约定](BALANCE-EVAL.md) · [清单构造](BALANCE-PANELS.md) · [训练配置](../configs/balance-fork.json) · [训练与审计](../lt/balance_fork.py) · [合成测试](../tests/test_balance_fork.py)

**四个配置均通过 CPU 预检。** m512 和 t320 分别从本架构同一个 384 步检查点分出 matched 和 random 两臂。同一臂在两个架构下的完整输入顺序一致。这里的 `local-measurement` 只覆盖清单、历史训练日志、CPU 状态回载和合成测试。训练协议与预期计数标为 `workspace-inference`。实际 GPU 轨迹和评分须另查运行证据。

## 什么发生了变化

在前缀之外，每臂接受同位的 1,682 个新工件和 622 张重放旧图，后缀内工件不重复。matched 给每个产品每个 96 步窗口各安排 16 次可见与 16 次非可见。random 在相同位置条件抽取旧图。两臂重放集合有 275 件相同。由此比较的是两种旧图选择策略。所选旧件的缺陷、难度和选项也会变，配平效果无法单独证明模型利用了产品捷径。

[清单复核](../lt/balance_fork.py)中的 `sources` 和 `paired` 按工件 ID 回查 [DScale3 锁定的两份来源](SCALE-FORK.md)。每一行与原题面、答案、图、机位和支持完全一致。零起始源下标模 3 和当前下标模 3 均指向同一路由。逐位核对两臂三状态、机位、新旧标记及共用新件，逐窗核对路由 × 机位 × 产品计数。每步 2 正常、4 可见、2 不可见，含 2 或 3 个重放位置。每窗每路三状态为 64 / 128 / 64。全后缀分路重放配额与[容量表](SCALE-DIFFICULTY.md)一致。matched 对各产品 24 / 48 / 24 三状态目标的正超额之和为 60。沿用原历史训练排除规则，只以摘要和 1,152 个禁用工件 ID 核验 A6 隔离。

## 监督和视觉输入怎么算

按完整执行预计，每臂单独累计。每次曝光监督三问，一个工件只对应一个待检视角，重放保留原图、原题及原路由。图题去重按待检视角 × 字段计。120 张首参考来自 24 个正常工件，另计。

|绝对步|累计曝光|累计重放|独立工件、待检图或路由视图各计|单问监督次数|不同图题|
|---:|---:|---:|---:|---:|---:|
|384|3,072|0|3,072|9,216|9,216|
|480|3,840|207|3,633|11,520|10,899|
|576|4,608|415|4,193|13,824|12,579|
|672|5,376|622|4,754|16,128|14,262|

沿用 [DScale3 的父运行、检查点与训练公式](SCALE-FORK.md)。Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5` 冻结，Real-IAD `6713deac4c5fb286c2139b2d674258a25af5ddde` 自定义 train。448²，BF16 SDPA。每问输入待检 64 个、第一正常参考 16 个视觉token，Global、DIV、Pool 轮换待检路由。先平均每件 vis / type / loc 三问候选字母交叉熵，再平均 8 件。只更新 FP32 Adapter，AdamW 恒定 10⁻⁴，权重衰减 0，种子 42，视觉缓存只读且必须命中。

## 从入口到验收

- [worker](../lt/worker.py) 先以 `precheck(c)` 校验单清单、完整训练配置、摘要、父作业和时间界限，再分派 `train(host,rows,c,out,start)`。标签 `DScale9-{matched|random}-{m512|t320}`。每个进程加载独立的 [DScale3 训练模块](../lt/scale_fork.py)，原模块保持不变。`balance_fork` 与 `balance_fork_sha256` 锁定 384 步快照，`balance_lock_sha256` 与 `balance_panel_sha256` 锁定发布回执和本臂清单。正式训练逐项恢复并比较权重、AdamW、调度器和 Python / NumPy / PyTorch CPU / CUDA 随机状态。追加第 385–672 步，保存第 480、576、672 步候选。软限额至多 1,580 秒，提前 30 秒收尾，进程超时 1,740 秒。中断续训另核上一分片和 `resume` 摘要。
- `fork.json` 中 `identity.witnesses` 记录同架构 A2 或 A6 原序前缀及 DScale3-new 后缀的输入日志位置与摘要。DScale3-new 仅提供历史输入核对依据。每次分片结束与登记后审计均按待检图逐条对照实际压缩前的来源索引、压缩后进入 Adapter 前的特征摘要、参考、题号与长度。另查 `candidates.jsonl.gz` 的候选、目标和提示摘要。混合臂的 `replay_verified=false` 沿用 DScale3 全量重放标志。实际核验数看 `result.json` 的 `historical_inputs_verified`，必须等于该分片全部新旧曝光数。
- 登记后从最终运行目录调用 `summary,evidence,history,book,own = lt.balance_fork.audit(job)`。`summary` 和 `own` 计新增训练，`history` 和 `book` 含父轨迹。`evidence` 记录分片、候选快照、清单和各保存点曝光。按 [SL1](SUPERVISION-LEDGER.md) 核算重复输入与有效监督，并检验每个候选的实际更新、对象、题号、图题、路由视图、视觉输入和视觉token 数。共享前缀与缓存成本另计。

## CPU 复验与来源

基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加工作树增量。gpu41，CPU 36–39。配置只在两份正式清单与回执发布后通过 `-m lt.balance_fork --write-configs` 新建一次。已有配置可直接复查。

```bash
source env.sh
export TORCH_HOME="$LT_ROOT/tmp" XDG_CACHE_HOME="$LT_ROOT/tmp" CUDA_CACHE_PATH="$LT_ROOT/tmp"
taskset -c 36-39 timeout 1400 "$LT_PY" -B -m unittest discover -s tests -p test_balance_fork.py -v
taskset -c 36-39 timeout 1400 "$LT_PY" -B -m lt.balance_fork --preflight
```

五项合成测试通过。小模型用模拟设备状态跑连续与中断恢复两条轨迹，最终快照逐位相同。篡改任一来源的输入指纹、清单、配对条件或累计监督量会触发拒绝。四组真实训练预检均通过模型、优化器与调度器 CPU 回载，核验 CUDA 随机状态保存长度，实际设备恢复留给 worker。预检日志各行依次为标签、384 步权重摘要、配对签名和完整顺序摘要。

原始记录位于 gpu41 的 `$LT_ROOT/scores/dscale9-prereg/`。发布回执含源清单与两份正式清单 SHA-256、独立核查脚本及统计。两份正式清单位于 `$LT_ROOT/manifests/`，各自摘要见[构造记录](BALANCE-PANELS.md)。

|证据|SHA-256|
|---|---|
|`balance.json`| `f660be1124b9312ba693dae04d1ae3650c1c58b9f7b7c473bfc6ae22922a4869` |
|`release.log`| `b1d8a5f30b0d24626c96b46df62e349bef71108f29bb8eccd5004fe717ccf5cf` |
|`tests.log`| `1a9e1ee085f775ec15f7341c4206d90f9bfbdf47efafb7dc225d0de1a7616b9b` |
|`preflight.log`| `f3a0b8b9c9e076a5d714d76e7516c81c838ef98d59e554bd0515feb9a1af481c` |
|`configs/balance-fork.json`| `f5032830930b974f6698a8560f84a70319d7bef0b5277e762ffeaffd27f33e8c` |
|`lt/balance_fork.py`| `c035d23f89e3534c8acc06f875cdff533216d780d289453d355cde86eed9cda2` |
|`tests/test_balance_fork.py`| `c8f394c702f2451a749a913f63f5b313fc12272bc4438cbd8813b82db51633c3` |
