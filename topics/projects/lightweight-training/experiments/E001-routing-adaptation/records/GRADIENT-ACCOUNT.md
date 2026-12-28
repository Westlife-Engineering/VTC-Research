# A10 · 训练验收、监督量和成本

2026-12-28 · gpu41 · Tier 3。按[训练方案](NULL-GRADIENT.md)和[冻结比较](NULL-GRADIENT-EVAL.md)，八臂训练完成并登记后、评测前运行[独立入口](../lt/gradient_account.py)。沿用 [A6 训练验收](FIT-TRAINING.md)的原 CE 对照，不读取任何评测题单或预测，不作选步。

## 正式入口

在 E001 目录运行。此命令为 `unverified`，须有八个完成且登记为 `passed` 的训练。目录必须是新的。若同名成功记录不唯一，在末尾追加 `--runs` 和八个明确的训练 ID，顺序不限。核对八个 ID 对应[冻结配置](../configs/a10-train.json)的八个不同标签。续训只传最终 ID，审计会追溯各分片。

```bash
source ./env.sh
out="$LT_ROOT/scores/gradient-account-$(date -u +%Y%m%dT%H%M%SZ)"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 42-43 timeout 1400 "$LT_PY" -B -m lt.gradient_account --out "$out"
```

只有退出码 0 且输出 `summary.json` 的 SHA-256 后才进入[选步评测](GRADIENT-CHOICE.md)。每臂调用原 [ng.audit](../lt/null_gradient.py) 核查训练来源、宿主冻结、续训、初始化、首批 CE、输入、候选梯度和优化器二阶矩。另按[监督账本](../lt/supervision_ledger.py)复核实际输入、压缩视图、题号、逐步日志和成本，逐段核对十条轨迹的曝光与输入指纹。若任一环失败，保留失败信息，不按部分臂继续。此次验收保留原选步程序中的再次审计，后续可逐字节比较两次 `branches.json`。

## 如何读表

- `summary.json` 记录命令、源码和各文件摘要、八臂的 Run ID 与合计 GPU·h。合计仅计八条完整训练轨迹及所需续训前缀，不重复计入历史控制。各臂证据、原始命令、GPU UUID、权重和分片见 `branches.json`。原 CE 来源见 `summary.json` 的 `a6` 与 `a6_sha256`。各 Run 文件在 `$LT_ROOT/runs/<run>/`。
- `training.csv` 共 80 行，用 `label,scope,last` 定位。每个标签的 `block` 是四个互斥的 96 步段，`prefix` 从第一步累计到 96、192、288、384。首个段与首个前缀重合。**全程比较只取 `scope=prefix,last=384` 的十行**。同架构原 CE 行为 `mode=original`，可按 `baseline` 对应其 `label`。三问在线 CE 混合了更新前的不同权重和工件，不能当作固定权重评测。
- `objects/images/rgb` 分别按工件、待检视角 ID、RGB 摘要去重，`refs/ref_objects` 为实际选中的正常参考图和工件，`questions/qids/semantic` 为单问曝光次数、不同题号、不同待检图与字段组合。`route_views` 按图对、路由和预算去重，`visual_inputs` 按图对及两图位置与压缩特征指纹去重，取 Adapter 前输入。原训练未存适配后指纹。每件三问各自使用待检 64、参考 16 个视觉token，`query_tokens/ref_tokens` 按每问进入语言模型的次数相加，`packed/padded` 包括文字。
- `steps.csv` 共 3,840 行，逐步保留 Run ID、学习率、训练 CE、梯度范数、实际步时与进程内累计峰值。汇总表的 `nonzero_lr_grad` 统计经 AdamW 步号核验的训练步中学习率和总梯度都非零的次数。`measured_changes` 留空，普通训练未记录逐步参数位移，无法独立统计每次参数是否变化。`grad_rms` 是总梯度范数的均方根，`up_mean/down_mean` 只取两个投影的权重梯度范数均值。
- [参数位移](../lt/recipe_motion.py)用同一时间段的起止权重作差，`move_norm` 是所有 Adapter 参数的净位移 L2，`move_control` 是同架构原 CE 的净位移 L2，`move_ratio` 为两者之比，`move_cosine` 为两条位移的余弦，`move_separation` 为段末两套参数的 L2 距离。分段净位移不可直接相加。更新力度的比较需区分候选分数、Adapter 梯度与实际权重。
- `step_s` 为该段更新计时之和，从清梯度到 AdamW、调度器和 CUDA 同步，含数据准备与梯度追踪，排除步后存档。全程行另报含存档的训练循环 `optimizer_s`、worker 的 `wall_s`、外层进程 `gpu_s`、缓存命中和写入、教师调用及峰值分配字节。续训时间求和，峰值取最大。缓存与追踪开销会影响时间，不能据此报告推理加速。
- `gradients.csv` 共 360 行，按 A10 标签、三问、正常／不可见／可见分组，`first=1,last=384` 为全程，其余为四个 96 步段。每步每问按 2／2／4 分组，原审计先逐步核查构成。还原单问缩放后，`norm/reference` 为实测代理梯度与同一分数下原 CE 梯度的平均 L2，`norm_delta/abs_norm_delta` 为范数差均值与绝对差均值，`shift` 为梯度向量差的平均 L2。`cosine_n` 排除任一范数为零的题。`treated` 计规则覆盖题数，`max_error` 比较实际反传与代理公式。matched_negative 匹配的是单题梯度范数，仍可有方向偏差。

## 已执行的 CPU 自查

**local-measurement** · 2026-12-28，gpu41 CPU 42–43，0 GPU·h。工作树 HEAD `67c791f3f5a24d0a0986d26682d841d947ef2040`，新增源码未提交。以下为开发自查，未独立复核。命令输出仅在终端，未另写原始日志。

```bash
source ./env.sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 42-43 timeout 1400 "$LT_PY" -B -m unittest discover -s tests -p test_gradient_account.py -v
```

[四项合成测试](../tests/test_gradient_account.py)通过，覆盖登记不全、重复或错误类型、续训跨段、四类梯度的理论值、零范数、控制输入或初值变化、非活跃更新、位移和成本分母。入口源码 SHA-256 为 `38fb1e35923cfbf7747e3d2afaf211d76a66386afa073757c2f4aa1413c47cc8`，测试为 `ac2d015eef2b867c8dbab8be47944e6efab6e2f00859a757ac5f81022c6c4fe6`。

另以相同 CPU 限制调用 `checkpoints`、`accounting` 和 `trajectory` 回读 [A2-original](../results/runs/20261227T234132Z-gpu41-16b6b35b0376488aa740355a90d62dd8.json) 与 [A6-original-t320](../results/runs/20261228T061046Z-gpu41-78674eeac3a843b9846614273001a9ce.json)。原训练摘要 SHA-256 为 `93d07886a43068c2572cc02941b5ab058c55bcc3de75ba442f1ac98f871e251f`。两条训练各 3,072 件、3,072 张待检图、120 张正常参考图来自 24 件、9,216 个题号、3,072 个不同压缩输入，全部分段与前缀曝光相同。以下仅供正式输出对账。

|原 CE 控制|1–384 步在线 CE|梯度 RMS|起点至终点净位移|步时之和（秒）|外层进程（秒）|缓存写入|
|---|---:|---:|---:|---:|---:|---:|
|m512|1.023097|2.082066|4.668903|1177.272|1198.357|1098|
|t320|1.019860|2.787117|4.004991|990.872|1012.509|0|
