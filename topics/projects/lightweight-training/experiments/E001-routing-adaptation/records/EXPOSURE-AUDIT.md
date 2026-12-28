# A2 扩容后的固定工件与先验审计

[训练分布](TRAIN-EXTENSION.md) · [原序与随机](../configs/b5-a2.json) · [重复与分层](../configs/a2-controls.json) · [脚本](../lt/exposure_audit.py) · [单测](../tests/test_exposure_audit.py)

**判读目标**　先检查同一开发工件上的正确数、救回与丢失，再看增益是否集中于训练产品与机位众数变得正确的工件。若新权重在两期众数都错、联合组合仍未见的工件上持续进步，且同一产品机位中真值不同的两件能同时答对，可排除仅输出固定众数这一解释。其他产品特征、文字和选项先验、背景、报警偏移仍可能有贡献，不能单凭本表声称恢复了视觉证据。

## 固定比较

- 每个开发组独立统计。vis 使用 192 件，其他字段仅用 96 件可见请求。type、loc、joint 分别评价类型、象限和两道单问同时正确。binding 是单独的绑定题。first 使用实际首个回答，specific 去掉无缺陷选项再按分数取具体项，分数平手按原选项顺序。具体项分母含未报警的可见件。另报微小可见件，以及 vis 在正常、不可见和可见件上的 Yes 数与非法回答。
- 离线元数据基准取训练产品×机位内的语义众数。vis 统计 Yes 或 No，其他只统计训练可见件。joint、binding 取完整类型与象限组合的众数。无本地记录时回退到全局众数，平手按语义字典序。出现过要求本地确有该语义，回退猜中不算出现过。绑定先验没有看候选网格，另列 `available` 表示猜测在候选内的件数。类别、机位与开发真值仅用于离线分析。
- 固定以原序训练前 768 件和全部 3072 件为两端。所有检查点、调度、对照共用 `seen_warm`、`seen_added`、`seen_never`，依次表示首期已见、首期未见但终期出现、终期仍未见。type 和 loc 另按完整联合组合分 `joint_warm/added/never`。中间检查点的 added 含尚未接触的工件，不能视作当前已见。重复组即使 384 步也只见 768 个独立工件。
- 第二套分层为 `prior_00/01/10/11`，两位依次表示训练前 768 和完整 3072 的众数是否答对。分层建立后按同一工件集横比，`gid_sha256` 记录有序工件集合摘要。实际训练前缀的众数只在全分母上描述，避免训练越多、未见组越小造成假趋势。

| 固定分母，dev1 / dev2 | 首期已见 | 后续新增 | 最终未见 | 两期众数都错 | 同产品同机位异真值对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 可见性 | 187 / 186 | 5 / 6 | 0 / 0 | 56 / 73 | 69 / 73 |
| 类型 | 68 / 51 | 27 / 41 | 1 / 4 | 51 / 60 | 18 / 18 |
| 象限 | 67 / 68 | 27 / 26 | 2 / 2 | 57 / 43 | 17 / 16 |
| 联合 | 40 / 25 | 34 / 44 | 22 / 27 | 78 / 77 | 24 / 22 |
| 绑定 | 40 / 25 | 34 / 44 | 22 / 27 | 78 / 77 | 0 / 0 |

以上为 gpu41 CPU 清单核验（local-measurement）。最终未见象限仅各两件，优先看两期众数均错和联合未见分层。不同真值对要求相同正常支持。绑定双方均须提供对方真值，两组均无合格对。工件可参与多个配对，配对结果是描述性诊断，题面选项顺序也可能不同。

## 运行和读表

A2 命令 **unverified**。变量指成功的评估 Run 目录，`OUT` 指新目录。每个 `--pair` 依次是对比名、起点和终点，只比较同名路由交集，未配对路由保留单臂结果。另用新目录按 dev2 重跑。同一批只接收 448 双图、首个正常参考、待检 64 或 Full 256、参考 16 个视觉token。

```bash
source env.sh
timeout 900 taskset -c 8-13 "$LT_PY" -B -m lt.exposure_audit \
  --runs "$ORIG96" "$ORIG384" "$REPEAT384" "$STRAT384" "$STRATREPEAT384" \
  --dev dev1 --out "$OUT" --bootstrap 2000 --seed 20261228 \
  --pair scale original@96 original@384 \
  --pair fresh repeat@384 original@384 \
  --pair stratified_fresh stratrepeat@384 stratified@384
```

跨步数的 scale 同时改变优化步数与接触数据。fresh 与 stratified_fresh 分别控制原序和分层时的更新步数、样本曝光和路由，比较增加独立训练件与重复训练。分层和随机同一步数还可与原序比较。训练路由改变时，按训练配置分别解释。

- `arm.csv` 各臂每个固定分层的命中、非法和附和错误终期众数的件数。空组保留 n=0，准确率空白。
- `paired.csv` 后者相对前者。correct 与 reference_correct 是后者、前者命中数，rescued、lost、retained 为救回、丢失和保留。rescue_from_echo 为从错误终期众数转为答对，lost_to_echo 为从正确转向错误终期众数。delta 为准确率差，lo、hi 是同工件配对有放回重抽的 95% 百分位区间。未调整多重比较或同产品相关性。
- `prior.csv` 比较模型与 warm、final、actual 训练先验。此表的 reference_correct 指众数命中数，rescued、lost 相对该先验，echo_wrong 表示模型与众数同错且答案相同。绑定候选不足会影响其解释。
- `matched.csv` 按字段列同产品机位、不同真值双件同时正确数和给出相同答案的对数。零对无可用结论。`summary.json` 记录输入、输出摘要、模型及训练轨迹。脚本沿评估配置核对训练清单、轮次、逐件路由和题序、检查点文件与日志中保存的权重摘要，并核对原始预测与指定清单。没有重算视觉特征或加载模型。

## CPU 重放

gpu41 基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加未提交增量。以下为已有 A1 预测的结构兼容性和合成配对检查，未读取正式 A2 预测。脚本 SHA-256 为 `7e3e60b29d9971b6d9fefceefd72c3443b0c106084938fa6221c8a8919da6eb4`。证据目录 `$LT_ROOT/scores/exposure-audit-cpu-20261227T225410Z/`。其中 preflight.log 核验两组曝光计数，pre-dev1 为早期试读，dev1 和 dev2 为最终五路结果，check.py 与 check.log 核对分层计数、先验救丢恒等式与输出摘要，tests-final.log 记录五测通过。该 A1 兼容入口只接受 R69-dev-1-m512 的首图模式。

```bash
source env.sh
a=$LT_ROOT/runs/20261227T221747Z-gpu41-36b5ce81886d454db1986e51c08cdf13
out=$LT_ROOT/scores/exposure-audit-cpu-$(date -u +%Y%m%dT%H%M%SZ)
for dev in dev1 dev2; do
  timeout 120 taskset -c 8-13 "$LT_PY" -B -m lt.exposure_audit --runs "$a" --dev "$dev" --out "$out/$dev"
done
timeout 120 taskset -c 8-13 "$LT_PY" -B -m unittest discover -s tests -p test_exposure_audit.py -v
```

## 正式曲线核验

2026-12-28 · local-measurement。[预测](../configs/a2-curve.json)后调用 `lt.records --variant exposure`，每份登记记录均可追溯到具体命令、初始状态和输入。原序与随机共同评估 wide、Global、DIV、均值、Full。先验口径见 [S1-A2priors](../results/runs/20261228T001652Z-gpu41-a695f8793dc846bbbe4b1a70209b6128.json)、[S2-A2priors](../results/runs/20261228T001658Z-gpu41-b40ab4dc68154c4497dd9022f5d26f16.json)。原序第 96 步重放 `"$LT_PY" -B -m lt.matched_replay a2`，同题、同图和候选分差逐条核验，wide 和 Global 分别 1,536 次请求。日志 `$LT_ROOT/logs/a2-replay-1.log` SHA-256 `9050033ad3b1c30c12290b690433d9cc07fea3992e8cf062b21877c026f8fa09`。两条训练的 384 个更新及各 3,072 次输入已核对训练顺序、来源、题单、两图视觉token 数、逐件交叉熵与每批平均值。两份终点模型、优化器状态和学习率调度可由 CPU 原样重载。见[连续性核验](../lt/continuation.py)。
