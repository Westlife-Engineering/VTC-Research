# DScale7 · 原始三问的选步与复查

2026-12-28 · gpu41 · Tier 3 · [预注册](AXIS-EVAL.md) · [后缀题面与曝光](AXIS-QUESTIONS.md) · [DScale3 对照](SCALE-CHOICE.md) · [评测入口](../lt/axis_probe.py) · [分析入口](../lt/axis_choice.py)

**主读数取复查表前三行。** 在 `comparisons.csv` 筛选 `policy=576`、`contrast=factored_minus_reword`、`metric=loc_ce`、`subset=visible`。依次列 m512 和 t320 的配对差及区间，再列 t320 的差减 m512 的差。CE 负差有利于 factored。选步依据是另一项统计量，即选步面板全体工件原始三问的平均菜单 CE。

## 选步、锁定与复查

协议副本 `$LT_ROOT/scores/dscale7-prereg/AXIS-EVAL.md` 的 SHA-256 为 `70e07b11dbed22b36e4321c45eb9bbdfcdec31c42c8ce5a254cc16fa7706b3c2`。以下为预注册设计与代码约束。CPU 合成测试未读取真实评测输出。

1. **输入。** 用 `lt.axis_probe.plan(stage, arch, arm, step)` 生成评测字段。每臂 480、576、672 步的权重由实际保存该步的训练分片提供，按 `DScale7-{arm}-{arch}` 核验。即使训练用半幅题或改写题，评测一律恢复可见性、类型、主象限原题，使用首张参考，每清单从 Global 开始循环 Global、DIV、Pool，待检 64、参考 16 个视觉token。逐件核对题号、菜单、长度、位置和压缩输入，并由候选 logits 独立重算 CE。评测函数和面板核验函数沿用 DScale3 的数值路径，比较源码语法树。
2. **选步。** 只需 DScale3 选步目录的 `scale_choices.json`。核对其冻结输出及 A6 原序 384 步祖先，按调度标签索引查找已登记的对应作业。两个祖先与 replay、camera、new 的 18 个快照均复用，核对原来源摘要、候选网格、六个决定及权重。八条新轨迹新增 24 个快照。每条在 384、480、576、672 步独立取 `a6_select` 576 件的最小 CE，同分取早。单列 warm 首 192 件原题回放，核对实际清单和分层复见情况。选步阶段不读取复查运行。
3. **锁定。** `axis_choices.json` 记录面板和方案摘要、祖先收据、32 个候选位置、八个决定及对照决定。先锁定选步运行、训练链和全部候选权重，再由 `evaluations` 指定允许新增的复查作业和权重 SHA。每条新轨迹固定复查 576 和 672 步，只有选中 480 步时才增加该点。选中 384 步直接复用原序。总计新增 16 至 24 个复查作业。
4. **复查。** 每个复查作业携带 `fit_choice` 的绝对路径和 `fit_choice_sha256`，在读取 `a6_recheck` 前校验选择文件、代码、选步网格、来源、分片与权重。CPU 分析先重建选步阶段收据，完整一致后才读取获准的 576 件复查结果。对照保留自身已冻结选择。复查阶段不重新选步。

## 表格和解释边界

| 输出 | 读取方式 |
|---|---|
| `metrics.csv` | 逐快照报告 `visible_loc_ce` 与全体 `loc_ce`，分别以可见件和全体件为分母。另列首符号命中、三问全对和报警数 |
| `comparisons.csv` | 每行给出比较前后值、配对差、分母和 95% 分位区间。二元指标 `up/down` 为 0→1 和 1→0 的件数，`up_indices/down_indices` 是对应原面板从零开始的行号。误报上升是恶化。CE 和交互不计二元转移 |
| `grid.csv`、`decisions.csv` | 仅选步。每臂 CE、选中频率及相对所选点的差和区间 |
| `training.csv`、`exposure.csv` | 仅选步。固定 192 件回放和按 replay 已重放工件划分的子集。paired 表示属于该子集，revisit 记录实际复见条件 |
| `branches.json` | 八条新训练链和六条既有控制链。summary 给出后缀的进程 GPU 秒、优化循环秒、各步秒之和、非零学习率步数、实测权重变化步数、输入长度与后缀曝光。evidence 含分片、快照、父权重及全程曝光与输入摘要。共享祖先、复用控制不重复计费 |
| `sources.csv`、`cost.csv`、`summary.json` | 每个评测快照的来源、权重、分片和评测成本，及分析命令、模块和输出摘要。reused=1 的成本归原作业。评测进程秒数包含启动与保存，不能用于首词时延比较 |

各网络分别比较四臂相对 replay 的变化。两轴交互 `factored_minus_coarse_first_minus_coarse_last_plus_replay` 的 after 为 factored − coarse_first，before 为 coarse_last − replay。差值等于两轴联合替换的效应减去两次单独替换的效应之和。`arch=interaction` 始终是 t320 的差减 m512 的差。672 步单列，chosen 允许不同训练长度，应同时查各自决定。camera、new 与原序仅作次要参照。

按 24 种产品成块配对重抽 2,000 次，种子 20261228，每次在相应子集重新归一权重，取 2.5% 与 97.5% 分位。按 `visible` 查看原象限首符号命中、三问全对、排除空项后的双属性严格胜出及可见召回。按 `normal` 与 `invisible` 分看误报。可用面板行号交叉核对定位改对和召回丢失。

**workspace-inference**　四臂各自的完整轨迹计划曝光 5,376 件次、16,128 题次、3,072 个独立工件。两种单轴臂分别增加 2,304 个可判分题号，factored 与 reword 各增加 4,608 个。reword 的图与任务组合不增加，半幅语义由已有象限推导。选项宽度、类别比例与文本长度有差异。产品重抽仅描述这批产品的抽样不确定性，复用同一复查面板不增加独立证据。

## CPU 核验与调用

2026-12-28 · gpu41 · 基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加工作树增量。以下为 CPU 合成测试的 local-measurement，仅验证实现。DScale7 [评测入口](../tests/test_axis_probe.py)和[分析](../tests/test_axis_choice.py)共 10 项通过，相关回归 32 项通过。测试令未放行的模拟复查文件不可读，验证选步、重算失败和未选中的复查点均不访问这些文件。另查原题与面板隔离、父快照替换、选步与主指标分离、同分取早、交互方向、产品区间、逐件转移、重复曝光和成本。

`$LT_ROOT/tmp/axis-choice.E2QkL7rM/regression.log` 的 SHA-256 为 `1ecebcbe228c086056faaa33ab5542a1103bff33b85a7fca599226a47a83c81f`。[公用流程](../lt/view_choice.py)沿用 DScale4 默认行为，由 DScale7 显式传入各自的臂、训练审计、评测入口、收据和统计函数。原文件及摘要备份在同一临时目录。DScale4 的 [view_probe.py](../lt/view_probe.py) 未修改。

| 文件 | SHA-256 |
|---|---|
| view_choice.py 抽取前 | `3dece986806ca243a7ffa6aa14f612b564083997703843dd589915387b7d7559` |
| view_choice.py 抽取后 | `65d3be8f5e34b6d142da886caafd52cf098c86d39f0fa2181d399e475a0fdfa2` |
| axis_probe.py | `bb70b008a27a6441238728384add4a92ac287ef7d78fc70f6ea9b532f915035e` |
| axis_choice.py | `8eb6e0eeeefb9b7a65265a0a4b4e4b1e2079edb1b3aa56942f6d2cfe5878bd8c` |

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$LT_EXP/tests:$PYTHONPATH"
timeout 1200 taskset -c 44-47 "$LT_PY" -B -m unittest -v \
  test_axis_probe test_axis_choice test_view_probe test_view_choice \
  test_scale_probe test_scale_choice test_large_choice test_gradient_choice
```

**正式分析命令 · unverified**　SCALE 指向 DScale3 选步目录。SEL 和 CHECK 是 `$LT_ROOT/scores` 下两个尚未创建的绝对目录。第一条分析在训练和选步评测登记后执行。第二条须等 DScale7 与原控制的获准复查作业登记完成。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 1200 taskset -c 44-47 "$LT_PY" -B -m lt.axis_choice \
  --scale "$SCALE/scale_choices.json" --out "$SEL"
timeout 1200 taskset -c 44-47 "$LT_PY" -B -m lt.axis_choice \
  --scale "$SCALE/scale_choices.json" --out "$CHECK" --recheck "$SEL/axis_choices.json"
```
