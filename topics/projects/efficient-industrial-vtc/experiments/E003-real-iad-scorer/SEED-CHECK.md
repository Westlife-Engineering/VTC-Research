# E003 S0 随机种子敏感性

[原训练配方](PLAN.md#4小规模-s0-训练与停止条件) · [验证趋势和选模规则](VALGATE.md) · [三头同步判定](ADAPTIVE.md) · [种子 42 复验记录](results/replication/evidence.json)

本项用冻结的 4,096 个训练视角和 512 个设计视角，观察第 20 轮停训证据和验证 BCE 低谷对训练随机种子的敏感性。补充臂为种子 43、44 各训练逐格、局部、全图三头。训练器沿用 `Recipe4096`，每臂从头训练 20 轮、5,120 次更新，每轮验证一次。只将头初始化和训练批序的共同种子从 42 改为 43、44。缓存、样本、配方、监督、结构和评估沿用原设置。种子 42 的对照来自已完成的独立 20 轮复验，原长跑的结果定位见 [VALGATE](VALGATE.md)。

每臂取 1–20 轮加权验证 BCE 的最低点，精确并列时取最早一轮。作业在同一 GPU 进程重载该权重，逐字节核对 FP32 logits，并核对加权 BCE 与全部设计指标。CPU 汇总在三头都完成核验后调用 `adaptive.training_interval`，检查第 20 轮是否已有足够的停训证据。停训判定和训练损失给出的条件验证间隔都只供诊断。所有臂的窗口固定为 20 轮，结果单独保存于 `seed-sensitivity-v1`，E002 继续使用 [主试验锁定权重](VALGATE.md)。

## gpu41 执行

2026-12-21，Tier 3。从独立工作树的 E003 目录运行。种子 43、44 各三臂顺序使用当时空闲的 4 号 RTX 3090。下列命令中 `GPU_INDEX` 为选定卡号。复验时另开运行目录以保留原件。

```bash
source ./env.sh
seed_launcher="$S0_RUNS/seed-sensitivity-v1/launcher"
seed_cache="$S0_RUNS/cache"
seed_train=9b829839c23853274bd40e915165f88df091b66970bd39a887f59bba62261785
seed_design=adae936f051dccd2e3580519571e797b4860df244c3108829e1a815d4d5e9ef8
mkdir -p "$seed_launcher/jobs"
for seed_value in 43 44; do
    for seed_head in pointwise local global; do
        S0_RUNS="$seed_launcher" "$PY" -B gpu_run.py "$GPU_INDEX" seedcheck \
            --seed "$seed_value" --kind "$seed_head" --cache "$seed_cache" \
            --train-sha256 "$seed_train" --design-sha256 "$seed_design"
    done
done
```

每臂训练和重放共用一个 launcher Run ID。独立目录内的 `launcher/jobs/<run_id>/` 保存请求、输出、监控、退出凭证、源码快照和环境，`inputs/` 记录缓存、代码摘要和 GPU UUID，`fit/seed-<seed>/<head>/` 保存完整训练记录、20 个权重、原 logits 和 `seed-receipt.json`。有 `run.json` 的中断臂可用同一张 GPU 和原命令加 `--resume`。已通过证据核对的其他臂可直接复用。

## CPU 核对与汇总

沿用原本的 `S0_RUNS`。新建外部暂存目录，校验固定参考、按种子重算批序、核对缓存和运行时，再输出表格及可登记记录。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR=/tmp
seed_stage="$(mktemp -d /tmp/e003-seed-sensitivity.XXXXXX)/export"
taskset -c 90-92 "$PY" -B -m seedcheck_summary --out "$seed_stage"
```

- `results/seed-sensitivity/epochs.csv` 保存各头 20 轮的训练和设计 BCE、每轮的两档类宏平均缺陷格召回、命中率及检查点和 logits 摘要。72／192 指每图从 576 个 merger 后视觉行中取前 72／192 行。召回先按图计算，随后按类平均并取类宏平均。表内同时给出可见异常图和有效品类分母。训练和设计 BCE 使用训练集固化的正类权重，先在图内按格平均，再在图间平均。
- `heads.csv` 比较各头的低谷和第 20 轮，逐项给出窗口中位数和第 20 轮停止判定，可凭 launcher Run ID 和 GPU UUID 追溯。候选点相对种子 42 的 BCE 与召回差为同一设计集的描述性差值。
- `evidence.json` 记录三个种子的完整判定、源码摘要、运行时、真实设备、缓存和原始凭证。失败和无完整退出凭证的尝试保留在 `attempts`。缺少任一头的种子，其共同判定为空。仅完整完成并通过重放的臂进入曲线。
- `install-runs.txt` 给出暂存的 Run 文件读取顺序。完成与失败作业保留各自的 launcher ID 和缓存父项，续跑保留前次有完整退出凭证的尝试。复核后按 [S0 登记办法](S0-REGISTRY.md#在-gpu41-导出和登记)登记，发布轻量表格及证据索引。

本项只覆盖两个新增种子和同一个开发划分。种子同时影响头初始化和批序，无法单独归因。若这六臂与种子 42 对照使用不同实体卡，汇总记录这一差异。先前 42 已在原卡和复验卡逐项吻合，当前不同实体卡的结果仍按实情解释。规则源于已观察过的开发曲线，不能据此估计其他种子总体、封存集、留出类或下游问答的表现。低谷所在的确切轮次也不等于泛化转折点。

## 实测与独立复核

2026-12-21，gpu41，`local-measurement`。[三种子汇总](results/seed-sensitivity/evidence.json) · [逐轮数据](results/seed-sensitivity/epochs.csv) · [选点与第 20 轮诊断](results/seed-sensitivity/heads.csv) · [复验图与指标](SEED-FIGURES.md)

原件位于 `$S0_RUNS/seed-sensitivity-v1/`，分发表为 `dispatch/two.log`。六个新作业均正常退出，无卡冲突。合计 1,771.21 GPU 秒，卡 4。CPU 暂存为 `$IVT_RUNS/registry/seed-sensitivity-v1/cpu-v1`。证据摘要为 `bed73cd23f40c82a3cc2590ad493bf4be3852c2f5e4b02f8d33f0e4c2ddddbfd`。对照 42 引用卡 6 的异卡复训。原 42 和新增 43、44 同用卡 4，42 的两次训练前 20 轮在 60 份权重、logits、损失和指标上逐项吻合。三种子的训练样本与验证样本共用，训练和验证之间实物交集为零。

独立从 32 个验证分片和 256 个训练分片核对设计图序、目标格与缓存父记录，逐项核对 46,080 步训练损失、180 份权重及 FP32 验证 logits。另用双精度 softplus 重算加权 BCE，最大绝差 3.86 × 10⁻⁸。用并列分数组重算 AP、AUROC，固定 Top-K 重算两档宏召回及命中，全部吻合。复算 6 个新增 Run 及三份表和证据均逐字节一致。核验发现训练器的历史 `best` 字段按召回选点，种子 43 逐格头例如为第 10 轮。本次按 BCE 用第 3 轮，选择依据为种子复验记录及[各头汇总](results/seed-sensitivity/heads.csv)中的 `selected_epoch`。

三头顺序为逐格、局部、全图。三个种子的最低 BCE 轮次分别为 4/4/4、3/3/3、5/4/5。最低点之后还有 15–17 次验证。后两个五轮窗口的中位数逐窗抬升，较低的窗口仍高于更早的最佳五轮中位数 10.81%–39.17%。三组均在第 20 轮满足持续升高条件。种子 43 全图头最低点与次低点相差约 0.00016。结果支持把低谷记为早期区间，准确的最低轮次只用于重放。
