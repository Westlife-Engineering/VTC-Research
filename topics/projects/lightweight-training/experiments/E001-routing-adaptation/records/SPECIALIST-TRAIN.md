# A13 · 专项训练验收和重放入口

2026-12-28 08:25 UTC · gpu41 · Tier 3。按[已冻结方案](SPECIALIST-EVAL.md)与[八条训练配置](../configs/a13-train.json)验收。这里记录 CPU 预检和门禁的边界。GPU 训练结果、选步和复查各有独立证据，本页不报告这些分数。

## CPU 预检

local-measurement。工作树基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 上新增 [specialist_train.py](../lt/specialist_train.py) 和 [specialist_probe.py](../lt/specialist_probe.py)，文件 SHA-256 分别为 `595730974bc4c2223c6b38b32ea805de4a47181763cd98afe51998c21d56cf2c`、`78819e81bcbc20376a4314fc2209c25d27f4eceafb4a45c89f0228b61bf4be5a`。使用 [env.sh](../env.sh) 的解释器与禁用 GPU 设置，在实验目录执行。

```bash
source env.sh
taskset -c 24-27 timeout 1400 "$LT_PY" -m lt.specialist_train --preflight
PYTHONPATH="$LT_EXP/tests:$PYTHONPATH" taskset -c 24-27 timeout 1400 "$LT_PY" -m unittest -v test_specialist_train test_specialist_probe
```

- [训练](../tests/test_specialist_train.py)和[重放](../tests/test_specialist_probe.py)共 8 项合成测试通过。覆盖错配参数、非空起点、优化器重置、分段曝光、同路输入匹配、菜单长度、特征漂移、起点与候选范围及复查放行。控制台输出未单独保存，可通过以上命令重查。合成重放用 CPU 替身，不能证明 GPU 质量或吞吐。
- [fit_training.inspect_run 与 compare](../lt/fit_training.py) 重核两个 A1 和两条原序预热训练。父作业及原始记录见 [m512](../results/runs/20261227T234132Z-gpu41-16b6b35b0376488aa740355a90d62dd8.json)、[t320](../results/runs/20261228T061046Z-gpu41-78674eeac3a843b9846614273001a9ce.json)，各自的 `artifact_uri/step-00384.pt` 文件锁见 `specialist_train.PARENT_SHA`。专项第 0 步直接用各自的预热权重重放。此处沿用 [learn.frozen_init](../lt/learn.py) 的严格权重载入，随后由 [worker.optimizer](../lt/worker.py) 新建 AdamW 和恒定日程。
- `preflight()` 对原序预热 3,072 件、专项 1,536 件和两个各 576 件的保留组做身份检查。工件、视角、文件和 RGB 摘要各有 5,760 个不同值。按索引 `train_extension.CATALOG` 查到 24 个训练正常参考件的 120 个视角，与上述查询无冲突。保留组仅取身份和图像摘要做隔离核对。训练锚点与专项清单前 192 件逐字节一致。缓存文件存在性检查覆盖 1,656 个键，实际命中依赖作业日志。

## 训练完成后的验收接口

以下命令为 `unverified`，待 8 条轨迹的末段均完成并登记后执行。数组 `passed_ids` 中每条轨迹只传入末段 ID。目录先在 `$LT_ROOT/tmp` 写全，检查 28 个重放条目后原子发布。

```bash
source env.sh
taskset -c 24-27 timeout 1400 "$LT_PY" -m lt.specialist_train \
    --runs "${passed_ids[@]}" --out "$LT_ROOT/scores/a13-training"
```

- `audit` 沿续训链复核每个分片的注册记录、源快照、父作业、原始输入、更新、缓存和权重哈希。调用 [supervision_ledger.inspect、process、saved](../lt/supervision_ledger.py) 核对每件三问和每步八件的损失，以及各检查点的 AdamW 二阶矩与梯度范数。专项第 0 步须继承非零残差，动量为空，调度步数归零。仅在分片续训时恢复优化器、调度器和随机状态。
- `training.json` 保留原作业 ID、证据摘要、分段损失和梯度、步级记录、缓存命中、实际路由、特征哈希与检查点映射。待检图和参考各 16 个视觉token，三问各自重放一次，每臂两侧各 73,728 个视觉token 输入。分路核对四臂实际输入一致，跨路核对菜单及参考相同，同网络同路线两学习率首步更新前损失和梯度相同。训练日志可核对题号、模板、选项真值与输入长度，未存逐题原始 logits，无法在 CPU 反算训练 CE。
- `verify(TRAIN_DIR)` 从原始作业重验。轻量入口 `accepted(TRAIN_DIR)` 按 `(arch, route, mode, step)` 返回文件路径 `init`、作业 `run`、模型哈希 `weights`、文件哈希 `sha256`、标签 `owner`、证据与配置摘要 `evidence` 和 `config`。起点为 `("start", 0)`，其余 24 个候选按 `base/slow` 和 48、96、192 步区分。切分训练时权重来源指向实际保存分片。

## 冻结后的逐件重放

`specialist_probe.plan(stage, arch, route, mode, step)` 每次只按一个固定路由执行，B3 含可见性、类型和方位三道独立问题。配置父代依次为对应阶段的 6 个 A6 缓存分片和实际权重作业。选步只允许 `a6_select` 加训练锚点。复查只允许 `a6_recheck`，先以 [specialist_choice.audit_receipt](../lt/specialist_choice.py) 核对冻结文件与放行权重。逐件记录 Adapter 前特征、原坐标和布局，核对训练锚点与同路训练输入相同，保存菜单分数和全词表贪心首符号。新入口不修改旧重放门禁。GPU 重放及真实评分由后续作业单独验收。
