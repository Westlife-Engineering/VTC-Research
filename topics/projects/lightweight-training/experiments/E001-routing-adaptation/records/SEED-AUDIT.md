# A9 · 三个初始化的训练与配对复查

2026-12-28 · gpu41 · Tier 3。按[预注册](SEED-REPLAY.md)和 [A6 拟合约定](FIT-CURVES.md)实施。冻结副本在 `$LT_ROOT/scores/a9-prereg`，方案 SHA-256 为 `c5364308af583e72eb3ffafbb202b68df1d669b882930c6d93a3087c354089fe`。下列样本数、步数和比较均为设计值。真实 A9 结果以运行登记和各阶段输出为准。

## 先验训练，再选步，最后复查

1. [训练审计](../lt/seed_training.py)核对两份冻结配置、训练清单、登记、运行快照、原始日志和保存状态。种子 42 沿用 [A1、A2 和 A6](FIT-TRAINING.md) 的三条短轨迹与六条长轨迹。对种子 17 和 2026 各验六条完整长轨迹。每次在 CPU 以同一种子重新初始化 Adapter，和第 0 步权重摘要比对。每步对齐工件、正常参考、路由、问题 ID、序列长度和视觉特征摘要。输入和标签曝光按轨迹在所有网络及种子间逐项一致。每次曝光使用 64 个待检视觉token、16 个正常参考视觉token。每条长轨迹有 120 个参考视角，来自 24 件正常工件。
2. 在同一网络和种子内核对首 768 件逐问损失、96 步学习率和梯度范数。共同存档核对权重、优化器与调度器摘要。A1 和 A6 可另比 24、48 步，A2 与 A9 只比 0、96 步。跨初始化检查首批 CE 不变，初值、更新轨迹与各检查点权重应有变化。每份存档复算 AdamW 二阶矩总量，相对误差限 1e-4。梯度日志只保存范数，无法复原全部逐步梯度方向。逐题 CE 可与步平均对账，完整训练 logits 未保存。
3. [冻结回放](../lt/seed_probe.py)仅接受两个新种子。每个网络、种子的 96 步复用新件轨迹，192、288、384 步分别取新件和重复。选步共新增 42 个作业，各查 a6_select 与固定训练前 192 件。复用种子 42 的 21 个 A6 作业，96 步权重来自已核对的 A1。三种子共 63 个唯一端点。A6 完整选步目录的 summary.json 摘要固定为 `d9078d76ec29dda9942f709f335300b21177c5c247fe5e42427e2f6a4e7649be`。
4. [独立选步](../lt/seed_choice.py)按每件三问平均菜单 CE 选最低点，完全相同取早。逐步回读种子 42 训练和选步损失，确认与 A6 原选择一致。冻结 `seed_choices.json` 后，复查仅放行其中 `evaluations` 列出的新增作业及权重。复查评分先从选步原始预测重新生成整张选择凭据，逐项一致再取复查集。种子 42 的复查端点均使用完整 A6 原预测，按 A6 源表校验运行、权重、配置和证据摘要。两阶段均核对样本次序、视觉布局、题面、位置、标签、首符号和从候选分数独立重算的 CE。

## CPU 命令

在 E001 目录使用。运行前设置 `AUDIT`、`SELECT`、`RECHECK` 为 `$LT_ROOT/scores` 下三个尚不存在的绝对目录。各阶段分别执行。GPU 任务须先按该阶段完成登记。第二次评分另需已完成的 A6 复查目录 `A6RECHECK`。以下实际 A9 审计、选步和复查命令均为 unverified。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp"
seed_cpu() {
  taskset -c 36-39 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$LT_PY" -B "$@"
}
A6SELECT="$LT_ROOT/scores/fit-select-20261228T070844Z-gpu41-b9e1d1ed-a373-465a-92fe-673b6a9fb7fe"
seed_cpu -m unittest discover -s tests -p 'test_seed_*.py' -v
seed_cpu -m lt.seed_training --out "$AUDIT"
seed_cpu -m lt.seed_choice --training "$AUDIT" --a6 "$A6SELECT" --out "$SELECT"
seed_cpu -m lt.seed_choice --training "$AUDIT" --a6 "$A6SELECT" --out "$RECHECK" \
  --recheck "$SELECT/seed_choices.json" --a6-recheck "$A6RECHECK"
```

训练默认按标签找唯一完成登记，也可加 `--runs` 明列 12 个 A9 训练运行 ID。仅核对种子 42 时另用全新输出目录，加 `--preflight`。预验不能用于选择。每个阶段的 summary.json 保存命令参数、所用模块和输出哈希。训练的 runs 字段索引原始文件、设备、配置、保存状态、日志和源码。回放阶段从 sources.csv 的 run 追至 `$LT_ROOT/runs/<run>/` 与对应的 [运行登记](../results/runs/)。

## 读表口径

- **训练**　steps.csv 为实际更新，segments.csv 每 96 步一段，costs.csv 每轨迹一行。整条轨迹的墙钟、优化器时长和峰值显存在各段重复，不能按段相加。A2-original 有首次建缓存，单标 cold。新轨迹要求每件两次命中且零写入。首段重复计算的成本保留，科学比较中只算一个端点。
- **选择**　grid.csv 含每一臂四步的固定训练 CE、选步 CE 与重抽获选频率。decisions.csv 为 18 个最低点。training.csv 为固定训练 192 件。metrics.csv 为各阶段实际检查点的读数和计数。96 步在实际检查点表只列 original。endpoints.csv 展开 96、384、old、chosen 四种读数。old 固定使用种子 42 的同臂选择，chosen 使用本种子自己的选择。重复组旧选择为 MLP-512 第 288 步，另两者第 192 步。
- **主要比较**　在复查 comparisons.csv 筛选 `arch=interaction`、`contrast=original_minus_repeat`、`policy=384`、`metric=ce`、`subset=all`。before 和 after 分别为 MLP-512 与 Transformer-320 的新件减重复，delta 为后者减前者。负数表示 Transformer 在新件相对重复上的 CE 变化更有利。另看各网络新件减重复、同轨迹两网络差，以及 chosen 时的交互。strata.csv 分列产品、可见性和可见异常类型的配对 CE 差，只用于排查差异来源。
- **旧选择迁移**　复查 transfer.csv 对重复组按种子列 384 减旧选择的固定训练、选步和复查 CE。train_falling 检查从旧选择到 384 步的每个固定训练间隔均下降。select_worse 和 recheck_worse 分别检查两组端点 CE 升高。以 MLP-1536 为主，结合 comparisons.csv 中 `contrast=384_minus_old`、`policy=repeat` 的配对区间解读。选步和复查不能混合作为独立重复。
- **分母和区间**　hit 为三道题实际首符号正确率的均值，singles 为可见件实际三问全对，joint_strict 为去空后两属性均唯一正确。vis_alarm 在可见件为召回，在正常与不可见件分别为误报。二元项逐种子列 up 和 down，误报上升为不利。seed=mean 先按同工件平均三个种子的配对差，再按 24 个产品有放回重抽 2,000 次，随机种子 20261228，取 2.5% 和 97.5% 分位。AUROC 依正负工件配对，平分并列，每次重抽按相同产品出现次数重算各个种子的 AUROC，再等权平均。seed_min 与 seed_max 是三个点估计的范围。该区间只反映当前产品重抽，不能估计独立初始化总体方差。

## 实施检查

2026-12-28 · CPU，非独立自查。上述 unittest 命令通过 11 项[训练](../tests/test_seed_training.py)、[入口](../tests/test_seed_probe.py)和[统计](../tests/test_seed_choice.py)测试。覆盖错误初值与重复更新、共享前缀、未选择权重、选择并列、重放不一致时阻断复查、四格交互、产品块重抽与 AUROC 并列。另在内存复核历史九条训练轨迹，核对 A6 选步原摘要。未启动 GPU、评分真实预测或读取 A6 复查预测。此处只记录实现验证，A9 训练和评测结果另行登记。
