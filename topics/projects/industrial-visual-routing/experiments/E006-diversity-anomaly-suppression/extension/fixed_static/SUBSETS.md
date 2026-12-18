# P46　公共静态子集与同位图配对

按 [P46 方案](PLAN.md)和[已签收配对重抽](DRAW.md)分别分析 P35 与 P43。每轮保留三库原 24 项均严格过半的候选。对路径和指定子集，在每库每次重抽同时要求胜过原 24 项及子集内的静态动作。将三库各自计数中的最小值与 1,000 比较，严格超过才记为过半。原样作为独立布尔判据保留。子集 0 对应只胜原 24 项。子集 63 对应再胜公共六项。

原 l/u 两种设定分别见 RGD341 与 RGD093，两者均以 3×3 为 B。配对使用覆盖三库校准和测试的完整高风险与集中高风险位图，两个位图均逐字节一致的路径才成为一对。每轮独立匹配。两条原 B 采用 5×5 的 P43 RGD095 路径单列。无匹配的两种背景按各自路径统计。配对差值的方向为 RGD093 减 RGD341，实际同时改变了两种动作，按该组合解释。

## 生产与复验

在 gpu41 的独立 E006 工作树运行。正式计算和复验放在 tmux。P35、P43 的输出分别在 `$R/extension/fixed_static/P35/subsets` 和 `$R/extension/fixed_static/P43/subsets`。相邻三库抽签目录是签收输入。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/fixed_static"
"$PY" -B -m unittest -v test_fs_subsets
run_subsets() { "$PY" -B -u ../operations/control.py run fs_subsets.py "$@"; }
run_subsets P35 --smoke
run_subsets P43 --smoke
run_subsets P35
run_subsets P43
run_subsets P35 --verify
run_subsets P43 --verify
```

小试从每种动作取首、中、末的少量路径，覆盖 RGD095 两条路径。程序逐块编码每次重抽所过的六项，先过滤原 24 项失败的重抽，再由 64 格直方图计算各子集的超集和。每块独立用大端位图重算原 24 项、六个单项、公共六项和六个逐一留掉的子集，并核对历史原样、本轮自身 L/U/B 位图、签收胜次和单删标签。配对记录同次两条路径都通过的计数。读入时核验输出哈希。完整复验重算并逐文件核对签收，临时产物在 `$R/tmp/fixed_static` 每次独立的目录中。

## CSV

每个研究分别出表。相同路径在原参数位置可能重复。P35 分研究来源的行允许跨来源出现同一路径，使用原位置映射计数。分数按该轮签收 W 的三库逐图 FP64 分数组去重。

- `subsets.csv` 每组覆盖 64 个子集。报告三库分别通过次数和三库最小值的最小、均值、中位数、最大值，另有严格过半、原样、两者皆满足及原 24 项单删强余量的路径数、位置数和分数组数。`complete` 要求三库严格过半和三库原样均通过，`complete_strong` 另要求原 24 项单删强余量。
- `steps.csv` 报告从 24 项起依次增加自身 L、U、B 和依次增加公共六项的胜负变化，另报告自身全三项切换到公共全六项的变化。
- `overlap.csv` 在原 24 项已通过的抽样内，逐库为每对静态动作报告双过、左单败、右单败及双败的总次数。
- `recovery.csv` 以公共全六项为起点，每次留掉一个动作，报告同抽恢复次数、受影响的路径数、原样与过半转变。
- `pair_changes.csv` 使用 RGD341 到 RGD093 的同位图路径对。逐库报告空子集、所有公共子集和各自 L/U/B 的胜负变化，`both` 依据两条路径同一次重抽的判定。包括保持过半、跨过半和原样变化。
- `full_pass.csv` 留存公共六项三库严格过半的路径、原位置首例、分数组、单删强标记、三库计数和原样。筛选 `public_original=1` 得到同时满足原样的路径。

`steps.csv`、`recovery.csv` 与 `pair_changes.csv` 的 `dataset=min` 行报告三库最小计数和三库联合原样的变化。逐抽胜负只在单库内定义。逐抽总数以路径与重抽配对为单位，用于分解约束。单删强标记是既有原 24 项判据。

## NPY 回读与第 3 项接口

```python
from fs_subsets import DATASETS, FULL, read, subset_mask

result = read('P43')
a = result.arrays
mask = subset_mask(('X_RO_2_LR', 'A5_side_3'))
count = a['counts'][:, mask, DATASETS.index('VisA')]
complete = (a['counts'][:, FULL].min(axis=1) > 1000) & a['observed'][:, FULL].all(axis=1)
own_counts, own_points = result.own()
positions = result.positions(('slot', 'owner', 'loc', 'cuts', 't_bounds', 'cp_bounds'))
paired = a['pairs']
matched_vis_a = a['pair_counts'][:, FULL, DATASETS.index('VisA')]
```

`counts` 与 `observed` 为路径 × 子集 × 数据库。静态面板按 [DRAW.md](DRAW.md)列顺序，首列对应子集整数最低位，数据库顺序为 VisA、MVTec、KSDD2。`single_counts` 与 `single_observed` 为路径 × 公共静态项 × 数据库，直接给该路径胜单个静态动作的判定。`score`、`strong`、`own_mask` 按路径。`pairs` 每行为 RGD341 与 RGD093 对应的路径号。`pair_index` 把每条路径映到配对号，未配对为 −1。`pair_counts` 为配对 × 子集 × 数据库，给两侧同抽的交集。`pair_own_counts` 为配对 × 数据库，分别以配对两侧自己的 L/U/B 为附加条件。使用 `read('P43', fields=('counts', 'observed'))` 可仅读取指定数组。

下例把原参数位置回映到去重路径，再求区间内全部逐点同次通过公共条件的次数。先按待核读的真实阈值段选取 `position_rows`。P35、P43 的原读数、产品数据、开下端与闭上端来源见 [P35 复验接口](../structure_pressure/API.md)和 [P43 位置接口](../mixture_pressure/INDEX.md)。

```python
import numpy as np
from fs_draw import STATIC, count

rows = np.unique(positions['slot'][position_rows])
vis_a = result.draws('VisA')
bitmap, per_path, original = vis_a.intersection(STATIC, rows=rows)
support = count(np.bitwise_and.reduce(bitmap, axis=0))
union = count(np.bitwise_or.reduce(bitmap, axis=0))
source = result.positions(('mask', 'ends', 'line'))
left, right = paired[0]
assert np.array_equal(source['mask'][left], source['mask'][right])
```

`result.table(name)` 返回已签收 CSV 路径。签收单记录三库抽签、历史汇总、位置回执与当前计算代码的哈希。全量结果由生产命令生成。
