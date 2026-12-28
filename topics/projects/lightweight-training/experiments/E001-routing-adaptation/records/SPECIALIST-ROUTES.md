# A13 · 专训后换用另一条路由，开发表现怎样变化

2026-12-28 · gpu41 · Tier 3。依据[专项预案](SPECIALIST-EVAL.md)、[开发评测协议](FIT-DEPLOYMENT.md)和[实验计划](../PLAN.md)。本页固定[双路部署评分](../lt/specialist_routes.py)口径。workspace-inference。训练域复查 CE 是 A13 的主判断。dev1、dev2 以前均已用于探索，两个面板共享产品。这里只检查已知开发题面的排序和迁移，不计作独立重复，不据此重新选步。

## 对齐权重与工件

- MLP-512、Transformer-320 各自使用原序预热 384 步的权重作为专项第 0 步。复用 A6c 的两条已登记开发基线 `A2-low-original-384` 和 `A6c-16-t320-original-384`。MLP 历史作业还包含其他路由，核验整份记录，只取 wide 和 DIV。
- 按[训练验收回执](../lt/specialist_train.py)生成 `a13-dev-fixed`。两网络 × 两种专训路由 × 两学习率各取 192 步，共八个作业。`base` 为 10⁻⁴，`slow` 为 5×10⁻⁵。每个作业都在同一权重下部署 wide 和 DIV。
- 读取[训练域选择回执](../lt/specialist_choice.py)后，用每个网络和专训路由独立选出的 `chosen` 权重补齐 `a13-dev-selected`。只补 48 或 96 步，最多四个新作业。选中 192 步直接复用同学习率的固定作业。选步比较包含学习率或训练曝光差异，等学习率和等步数的两组固定结果用于核查。
- 仅用 Real-IAD 自定义 design 的 dev1、dev2。各 192 件，包含可见 96、正常 48、异常但当前视角不可见 48。每件一个视角，同产品同机位的 bank 正常参考固定为第一槽。448² 双图中，待检图路由后 16 个视觉 token，参考池化后 16 个，均按进入语言模型的行数计，另有文字。每件四问一批，顺序为可见性、类型、位置和绑定。实际答案取全词表贪心首符号，题外符号判错。
- 评分核对训练与选择回执、配置快照、父作业、实际权重、清单、题序、菜单、首符号、参考及位置。A6c 的查询与位置摘要合并了两个预算。本次逐件对齐两条 16 档的原始开发记录，再核对 A6c 同预算历史点估计、区间和转移数。训练和开发查询与参考按工件、视图及图像摘要查交叠。

## 对照怎么读

以 W、D 指 wide、DIV。令 $Y_{ij}$ 表示专训用 $i$、部署用 $j$ 的指标，$S_j$ 表示对应预热起点。所有差值都取 `after` 减 `before`。先看两条路由各自专训后部署的比较，再看交换部署。

| effects.csv 中的 effect | 差值 |
|---|---|
| gap | $S_W-S_D$ |
| diagonal | $Y_{WW}-Y_{DD}$ |
| diagonal_change | $(Y_{WW}-Y_{DD})-(S_W-S_D)$ |
| gain_wide / gain_div | $Y_{WW}-S_W$ 与 $Y_{DD}-S_D$ |
| fixed_wide / fixed_div | 固定同一专训权重，$Y_{WW}-Y_{WD}$ 与 $Y_{DW}-Y_{DD}$ |
| train_at_wide / train_at_div | 固定同一部署，$Y_{WW}-Y_{DW}$ 与 $Y_{WD}-Y_{DD}$ |
| interaction | $(Y_{WW}-Y_{WD})-(Y_{DW}-Y_{DD})$ |

`reference=m512` 的行按同一对照取 Transformer 减 MLP。每个指标分别列 dev1、dev2 和 pooled。按产品整块配对重抽 2,000 次，种子 20261228，报告 2.5% 与 97.5% 分位数。合并主读数涉及 24 个产品。区间未纳入训练种子、重新选择或多重比较的影响。判断翻转须先查差值前后是否异号，再查各自区间和两个开发组的方向。

- `primary.csv` 摘取合并组的 `diagonal_change`，包括全体三问平均菜单 CE 和可见件三问实际全对比例。三问只含可见性、类型、位置，先按件等权。另列分题 CE、实际定位、类型与绑定、去除空项后位置和类型各自或同时严格胜出、可见报警、正常与不可见误报及三种可见性 AUROC。CE 和误报率越低越好。去空后并列最高不算胜出。AUROC 以 Yes 减 No 排序，平分计半。
- `counts.csv` 每个物理权重与部署只计一次。比例以对应行的 `n` 为分母。`effects.csv` 中二值单臂比较的 `up/down` 表示由 0 到 1、由 1 到 0 的工件数。命中率对应改对与改错，误报率对应新增与消除误报。差中差行只表示逐件差值增减。CE 和 AUROC 无逐件二值转移。
- `endpoints.csv` 从网络、专训路由与策略定位到实际步数、作业和权重摘要。起点两路共用预热权重，在 `counts.csv` 标成 `shared`。`summary.json` 保留输入、输出、命令与源码摘要，可按 Run ID 查 `results/runs` 下的登记。

## CPU 复核

[七项合成测试](../tests/test_specialist_routes.py)已通过。其余命令在本页编写时为 unverified。先完成训练验收，再生成固定配置。选择冻结后将 SEL 设为其实际目录的绝对路径。各配置由实验调度器另行执行，待需要的作业全部登记后，将 NEW 指向 LT_ROOT/scores 下不存在的新目录，再联合评分。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp"
taskset -c 52-55 timeout 180 "$LT_PY" -B -m unittest discover -s tests -p test_specialist_routes.py -v
taskset -c 52-55 timeout 1200 "$LT_PY" -B -m lt.specialist_routes --preflight
taskset -c 52-55 timeout 1200 "$LT_PY" -B -m lt.specialist_routes --write-configs
taskset -c 52-55 timeout 1200 "$LT_PY" -B -m lt.specialist_routes --write-configs --choice "$SEL/specialist_choices.json"
taskset -c 52-55 timeout 1200 "$LT_PY" -B -m lt.specialist_routes --out "$NEW" --choice "$SEL/specialist_choices.json"
```
