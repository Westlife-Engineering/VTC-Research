# DScale10 · 复查入口和配对评分

2026-12-28 09:46 UTC · GPU41 · Tier 3 范围内的 CPU 合成检查。此页记录评估代码交付时的状态。六项合成测试通过，评估入口为 `static-ready`。这里未读取真实题单、预测或权重，未派发作业。正式复查和评分在此检查时为 `not-run`，运行结果为 `n/a`。

## 怎样保证六个终点可比

- [复查入口](../lt/tilt_probe.py)按[预登记](TILT-EVAL.md)与其执行端副本核对 SHA-256 `db24062fe248cfc8e063d300a05d89dfbb39d759fc36b50900872bca5c2ec8c9`。调用 [tilt_train.accepted](../lt/tilt_train.py) 验收两种网络的 soften、sharpen。四项新复查只接受各自 672 步的存档，绑定训练摘要、唯一运行、文件和模型摘要。无选步入口。
- 每次复查使用 `a6_recheck` 的 576 个训练域工件，各一张待检图和一个正常参考，按原序轮换 Global、DIV、Pool。B3 以一件三问为一批。进入语言模型前为参考 16 个、待检 64 个视觉token。调用 [DScale3](../lt/scale_probe.py) 的独立模块实例，核对参考槽、工件顺序、题面和加载权重。
- [评分](../lt/tilt_score.py) 从 [scale_ranking](../lt/scale_ranking.py) 取历史选择、复查路径和摘要，经 [scale_prior.verified](../lt/scale_prior.py) 重算并核对历史来源表与指标表。只取两网络 DScale3-new 的 672 步等权对照，记作 `new`。再核对其与每条训练分叉记录的对照存档一致。以同一 A6 输入为准，经 [view_choice.new_run](../lt/view_choice.py) 和 [fit_read.triplet](../lt/fit_read.py) 复核逐件布局、视觉特征摘要、题号、候选顺序、目标、首词及交叉熵。六个终点均重验运行登记和父权重。

## 读表

| 输出 | 含义 |
|---|---|
| `direction.csv` | 按网络、训练臂和负例组成，列 HL、LH、HH、LL 的正负例件数、配对数、胜负平与 AUROC。分数为 Yes 减 No，同分计半 |
| `effects.csv` | 主看 `negatives=both`、`contrast=soften_minus_sharpen` 下的 LH 和 `signed`（HL − LH）。同看 HL 及 `absolute`（先在每臂取绝对值，再相减）。补充正常、不可见两类负例和各臂减等权 |
| `metrics.csv` | 每个终点一行。候选交叉熵、实际首词读数、分状态计数、可见件去空属性与总体可见性 AUROC |
| `comparisons.csv` | `after` 为减号左侧，`before` 为右侧。二元指标的 `up/down` 统计 0→1 和 1→0。正确指标对应改对和改错，`vis_alarm` 对应新增和消失的报警。可见件的 `singles` 是实际三问全对，`joint_strict` 是排除空选项后两项属性真值均严格领先 |
| `sources.csv`、`summary.json` | 每次运行的来源、成本和证据摘要，历史复用与新增开销分列。摘要绑定配置、清单、代码和五张表 |

[方向统计](../lt/product_direction.py)按原 H、L 组分别整组重抽 9、15 种产品，缺少相应负例时仅该指标跳过该轮，`draws` 记录有效轮数。常规指标按全部 24 种产品整组重抽。两种方案各用种子 20261228 重抽 2,000 轮，各自的网络、条件和比较臂共享抽样。区间为 95% 分位，不含重复训练波动。两网络分报，复用工件上的适应性分析不能作为新产品验证。

## 验证与复现

[合成测试](../tests/test_tilt_score.py)覆盖固定终点与配置、单参考与多槽存储的一致性、B3 路径与换题或换权重拒绝、历史表漂移、方向互换与稀少负例、双向翻转以及临时目录的命令入口与输出摘要。两臂全部方向统计与 `product_direction.analysis` 在相同合成数据上逐项相符。

在实验目录执行的 CPU 检查如下。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 48-51 timeout 1380 "$LT_PY" -B -m unittest discover -s tests -p 'test_tilt_score.py' -v
taskset -c 48-51 timeout 1380 "$LT_PY" -B -m lt.tilt_score --help
```

正式命令在本次检查时均为 `unverified`。沿用以上环境。训练验收后生成 `configs/tilt-recheck.json`。四项 GPU 复查均完成且登记后才能执行第二条。

```bash
taskset -c 48-51 timeout 1380 "$LT_PY" -B -m lt.tilt_score --write-configs
taskset -c 48-51 timeout 1380 "$LT_PY" -B -m lt.tilt_score --out "$LT_ROOT/scores/dscale10-recheck"
```
