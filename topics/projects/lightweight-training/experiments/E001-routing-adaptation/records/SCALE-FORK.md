# DScale3 · 从同一训练状态分叉

2026-12-28 · gpu41 · Tier 3 · [计划](../PLAN.md) · [清单](SCALE-PANELS.md) · [入口](../lt/scale_fork.py) · [CPU 测试](../tests/test_scale_fork.py) · [训练台账](SUPERVISION-LEDGER.md)

**固定同一架构的前 384 步，只替换后续 288 步的训练数据。** 本记录覆盖训练入口和 CPU 预验，实际 GPU 轨迹以各 Run 证据为准。配置、步数和隔离条件为实验约定，CPU 回读与夹具结果标记为 `local-measurement`，解释边界为 `workspace-inference`。

## 训练条件

每个独立进程只接收一份后缀，清单为 `$LT_ROOT/manifests/<panel>.jsonl`。从 `$LT_ROOT/runs/<祖先 ID>/step-00384.pt` 只读恢复 Adapter、AdamW 一阶与二阶矩和计数、LambdaLR、Python / NumPy / PyTorch CPU / CUDA 随机状态。逐项比较重建状态与历史快照。前缀和新后缀合计 5,376 次工件曝光，含 16,128 次单问监督。各臂更新 385–672 步，每 8 件更新一次。正式候选为第 480、576、672 步，超时分片另存断点。

|架构与父训练|祖先 ID|第 384 步文件 SHA-256|
|---|---|---|
|m512 · A2-original|`20261227T234132Z-gpu41-16b6b35b0376488aa740355a90d62dd8`|`dc97837aeb07c7564775af21797de06bc6b7610f89e0976d0a060f81fefc417d`|
|t320 · A6-original-t320|`20261228T061046Z-gpu41-78674eeac3a843b9846614273001a9ce`|`e78e899279c38990cf35bbf2b535adf2517e35c9d4dbdca8e1a971f9ea13a78a`|

前缀 `a2_original_3072` 的 SHA-256 为 `7c2b8f19c8626349275c6ccc2756e0d34f2f80576ec721fb2b87fdd9934f024a`。父证据索引锁见 [ORIGINAL](../lt/schedule_train.py)。读取前核验索引与输入、更新、配置、请求、退出、结果、顺序及快照文件。按日志重算 AdamW 二阶矩之和，核对总梯度、上下投影梯度和模型摘要。

|后缀|相对祖先的查询|SHA-256|
|---|---|---|
|`scale_new_2304`|新工件，排除历史训练查询|`d5696f8f64b635c4aff9b0178cff3c516cd607a665d2842abcbff7935dc595b1`|
|`scale_replay_2304`|同件同图同路由，按新顺序重放，逐件复核压缩视觉输入|`cd73ab2a6cc753b001183fc8e5f1e64d0c1a34961a7efea594ed2b0d2c092573`|
|`scale_camera_2304`|重放组的同一批工件，同类型异机位，正常参考同步换机位|`d0e8b55427f6193e30f5d54b664ff322386a2dd48ef012a5cf38c6e5d73e0e67`|

三组逐位固定可见状态、Global / DIV / Pool 路由和三问题面与选项，前 1,536 件另固定产品。联合摘要 `a5794e0fef470cd4984d592e48125ee96cf858f6bcd945068a484243af50583b`。每步为 2 正常、4 可见、2 不可见。核实支持和查询分离，保留两个正常支持的身份核验，只使用第一位。对于 `a6_select` 与 `a6_recheck` 仅校验文件摘要并取排除 ID。新机位可能改变象限和参考图，最后 768 件产品也未全匹配，故不能归因于单一的工件数量变化。

Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5` 冻结，BF16 SDPA，Real-IAD `6713deac4c5fb286c2139b2d674258a25af5ddde` 自定义 train，448²、第 16 块，待检图 64 个、参考图 16 个视觉token。只更新 FP32 Adapter。`vis/type/loc` 三道单问分别在候选字母间计算 Task CE，先平均三问，再平均八件。AdamW 恒定 1e-4，权重衰减 0，种子 42。A2 原训练允许写缓存，本轮统一预热后只读命中。

## 接入与回读

- [worker](../lt/worker.py) 在清单加载前调用 `precheck(c)`，训练分派调用 `train(host,rows,c,out,start)`。标签 `DScale3-{new|replay|camera}-{m512|t320}`，`scale_fork` 与 `scale_fork_sha256` 指向上表祖先。`parents` 包含祖先，可带预热作业与前一分片。`panels` 仅选一份，`epochs=1`，`require_cache=true`，`save_steps=[480,576,672]`。不用 `init` 或 `schedule`。软限额至多 1,580 秒，提前 30 秒收尾，进程超时 1,740 秒。续训使用相同配置和 `resume`，核对前一分片的不完整退出、文件摘要和状态。
- `stream.json` 保留前缀及后缀全部计划，`i` 在后缀从 0 重计。`fork.json` 保留父证据、两份清单摘要、状态比对、候选列表与字母 token ID。`inputs.jsonl.gz` 仅含分片实际输入，`step` 为更新前步号，首个为 384。`candidates.jsonl.gz` 逐件保存三问的备选 token ID、语义、目标与提示摘要。`updates.jsonl` 记录更新后步号、学习率、梯度、参数范数及实际单步位移。`fork_delta.json` 保存各断点相对第 384 步的逐参数 L2 位移、快照摘要和分片曝光。
- 完成登记后，只读调用 `summary,evidence,history,book,own = lt.scale_fork.audit(Path(最终运行目录))`。入口沿用 SL1 的收据、曝光、逐步更新及存档核算，分开验证前后两份清单。`summary` 和 `own` 计后缀，`history` 和 `book` 包含祖先，`evidence` 给出分片、候选、累计曝光与前缀快照。`full_gpu_s` 留空，祖先成本共享，缓存预热另计。SL1 旧入口的单清单约束保留。真实 GPU 运行和登记后验收在本次 CPU 测试中为 `unverified`。

## CPU 验证

从实验目录运行，gpu41 AMD EPYC 7742 的 CPU 20–23，Python 3.10.18。

```bash
source env.sh
DSCALE3_CHECK_TRAIN=1 CUDA_VISIBLE_DEVICES='' timeout 1400 taskset -c 20-23 "$LT_PY" -B -m unittest discover -s tests -p test_scale_fork.py -v
```

三项通过。两条祖先的 SL1 实际输入摘要同为 `54d73e70b2bd92c2cc982477c95e37d5a6278daa4a83430a62a5c1e63295ed0e`。两架构 × 三清单逐组回读了第 384 步的模型、优化器和调度器，检查了 CUDA 随机状态的保存长度。CPU 小模型夹具模拟 CUDA 随机状态，连续执行与中断恢复后的最终快照逐位一致。模拟收据验证分片计数，异常输入、候选、配置和摘要触发拒绝。GPU 上的真实随机状态恢复和首步数值留给 worker 检查。

原始记录在 `$LT_ROOT/scores/scale-fork-20261228T070429Z-1c957b9e-496b-400d-b401-562d3b2e07f3/`。`command.txt` 含源码指纹与命令，SHA-256 `bdd891c62c4e0ef474c8ef75e7842a9d12855d6d0da841fc9c33ab25a4224dba`。`test.log` SHA-256 `0824f431ac2f20e7805a6ba9a99f3943fb39adb1ff1c0cc120dc34b7e9baadb2`。
