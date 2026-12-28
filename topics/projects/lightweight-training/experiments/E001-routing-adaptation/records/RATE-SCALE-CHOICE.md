# DScale8 · 按 A7 学习率续训后的选步和复查

2026-12-28 · gpu41 · Tier 3。这里记录[预注册](RATE-SCALE-EVAL.md)的实现与 CPU 合成检查。真实选步与复查要分别以评分目录的 `summary.json` 和源作业登记为准。

## 复用与新增作业

[评估入口](../lt/rate_scale_probe.py)的 `plan(stage, arch, mode, step)` 生成单作业参数。四个架构各取 `new` 和 `replay` 两条后缀，训练父代由 [rate_scale_fork.audit](../lt/rate_scale_fork.py) 逐段核验。评估配置的 `init` 指向实际保存该步的分片。核验时区分文件 SHA-256 和所载模型权重 SHA-256。待检 64 个视觉token、第一正常参考 16 个视觉token，按 Global、DIV、Pool 轮换，逐件重放可见性、类型、方位三问。

| 阶段 | 读取的作业和数据 | 放行条件 |
|---|---|---|
| 384 步共同起点 | m128、m512、t320 取 A7 fast，m1536 取 A7 复用的 A6 original | 与 A7 九选一回执、训练前缀及现有逐题作业对应。选步还核对 A7 的来源表和原均值。四个基点各读一次 |
| `select` | 24 个新增候选，480、576、672 步，每次含 `a6_select` 576 件和训练锚点 `fit_anchor192` | 每条后缀在含 384 步的四点中按选步件等权三问菜单 CE 取最小，完全相等取早。锚点仅供诊断 |
| `recheck` | 只用 `a6_recheck` 的另 576 件。固定 576 步加各自选中点，复用共同起点并去重 | 每个新增作业先核验 `fit_choice` 和 `fit_choice_sha256`，只接受回执 `evaluations` 内的标签及权重。480 或 672 步只在该臂入选时复查 |

[选步程序](../lt/rate_scale_choice.py)先读 m1536 的 A6 原序作业，建立同件题号、参考、路由、布局、特征及位置的对照，再用 [A7 读取器](../lt/rate_grid.py)和[后缀读取器](../lt/view_choice.py)核验其余作业。[逐题核验](../lt/fit_read.py)区分菜单 CE 与全词表贪心首符号。两阶段均检查冻结评估函数及损失函数的一致性。A7 选步回执 `rate_choices.json` 的 SHA-256 为 `335e59d38f984dbd41a7da8f4d43e0c22c001cd716dbe5d4c98410f2f098a8ca`，位置见 [A7 路径常量](../lt/rate_scale_fork.py)。预注册副本 `$LT_ROOT/scores/dscale8-prereg/RATE-SCALE-EVAL.md` 的 SHA-256 为 `f9f54e726b9832d1ab46f9d7f0655a3a1fa39cb46bb3e41a2de1acafadddb842`。

## CPU 命令和证据

`local-measurement` · 工作树基线 `67c791f3f5a24d0a0986d26682d841d947ef2040`。新增选步与评估模块的 SHA-256 分别为 `482547ac0bd9b2a23d1c62b40180e953e2434f6b516b75d27cb1a00c417148da`、`89bef1d252ac3384546e525cdd3d41eeb16616cd559130b48cf8297df1a206b5`。[选步测试](../tests/test_rate_scale_choice.py)与[入口测试](../tests/test_rate_scale_probe.py)合计 9 项 CPU 合成测试通过。控制台输出未单独留档，可用下列命令复查。

```bash
source env.sh
PYTHONPATH="$LT_EXP/tests:$PYTHONPATH" taskset -c 44-47 timeout 1400 "$LT_PY" -B \
    -m unittest -v test_rate_scale_choice test_rate_scale_probe
```

合成检查覆盖并列早步、384 步重用、非入选步拦截、改变基点或未入选点后的重放失败、冻结源码、父分片、样本错配、逐题重算和配对差中差方向。复查前先重算完整选步回执，确认两组工件隔离。训练、推理和真实评分仍须各自验收。

以下真实评分命令为 `unverified`。在实验目录加载 `env.sh`，`A6_DIR` 取含 `choices.json` 的 A6 选步目录，`D8_SELECT` 与 `D8_RECHECK` 分别指向 `$LT_ROOT/scores` 下尚未创建的两个绝对路径。每个阶段完成作业登记后单独执行对应命令。

```bash
taskset -c 44-47 timeout 1400 "$LT_PY" -B -m lt.rate_scale_choice \
    --a6 "$A6_DIR" --out "$D8_SELECT"
```

选步后冻结 `rate_scale_choices.json`，按回执重放复查作业。确认全部放行端点的登记后再运行下式。

```bash
taskset -c 44-47 timeout 1400 "$LT_PY" -B -m lt.rate_scale_choice \
    --a6 "$A6_DIR" --recheck "$D8_SELECT/rate_scale_choices.json" --out "$D8_RECHECK"
```

## 读表约定

- `branches.json` 追踪八条续训链、监督曝光与快照。选步目录另存 `training.csv` 的固定训练锚点及 `exposure.csv` 的复见分层，按 replay 在相应步数是否复见来划分同批锚点。两阶段 `sources.csv` 中的 `run` 对应 `$LT_ROOT/runs/<run>/` 和 `results/runs/<run>.json`，`cost.csv` 中 `reused=1` 的历史成本单列。
- `grid.csv` 展示八条后缀各四个候选。共同 384 步在两条后缀中使用同一份作答，共 28 组不同读数。`decisions.csv` 记录八个选择，`summary.json` 的 `selected_steps` 包含命中 672 步边界的数量。`metrics.csv` 以 `mode=original` 表示共同起点，实际学习率见 `rate_mode`、`lr`。
- 复查 `comparisons.csv` 的主读数为 `metric=ce, subset=all, policy=576, contrast=new_minus_replay`。负数表示 new 的 CE 较低。`policy=chosen` 使用各自选中点。`interaction_new_minus_replay` 的 `delta` 为该架构的差减去 m512 的差。`new_minus_original` 与 `replay_minus_original` 各减同源 384 步。二元指标列出从 0 到 1 和从 1 到 0 的件数，误报的上升表示恶化。
- 同件作差后以 24 产品为簇配对重抽 2,000 次，种子 20261228，报告 2.5% 和 97.5% 分位数。复查沿用既有面板，区间反映固定训练结果下产品构成的变动。选择步数可能不同，672 步还涉及后缀末段的产品构成差异。跨架构比较包含各自预先选中的学习率。与 DScale3 原率的比较另行处理。
