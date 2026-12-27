# R25 · 按未覆盖总距离分配下一格

[接口](mass.py) · [CPU 内核](mass.cpp) · [独立合成对照](test_mass.py) · [R12 纯 D 定义](JOINT.md)

## 机制与反例

以下是 workspace-inference。固定分派、另一侧动作与视觉预算，检验当前最远格所在的组是否值得立即再选一格。每次将剩余格归到最近的已选中心，优先处理未覆盖距离合计最大的组，再取这个组内距已选集合最远的格。该规则不计算十近邻、局部残差或额外权重。A 只影响首格，调用者负责图级分派和模型读出。

例如已有两个中心。一个组仅有一个距离为 1 的孤点，另一个组有四个距离为 0.4 的重复格。总距离规则先从重复组取一个代表，其余三个重复格的距离随即降到零。纯 D 先选孤点。若孤点是唯一缺陷且预算耗尽，优先照顾大组就会失败。组内总距离描述当前未覆盖量，不能直接当作加入一个代表后实际减少的距离。

## 选择与同分规则

首格为 A 最大的格，同分取最小原格号。记 S 为按入选先后排列的中心序列。每步先排除所有已选格。对每个剩余格 i，维护

\[
D_i=\min_{j\in S}\{1-\operatorname{clip}(G_{ji},-1,1)\}.
\]

使用最新中心对应的 Gram **行**更新。多个中心距离相同，归属取最早入选的中心。组内只含剩余格，空组跳过。对每个非空组 C，先取 D 最大、同分原格号最小的候选 w。各组按下表主分数从大到小比较，同分比较候选的 D，再同分取原格号更小的候选。全零距离时仍可选足预算。

| mode | 主分数 | 分组规则 |
|---|---|---|
| `mass` | 组内 D 之和 | 每步按全部已选中心更新归属 |
| `max` | 组内最大 D | 同上，分组取最大再取全局最大，严格等价于 R12 的 `diverse` |
| `count` | 组内剩余格数 | 同上，隔离组大小偏好 |
| `frozen` | 组内 D 之和 | 选出两个中心后以这两个中心固定归属，后续 D 仍对全部已选中心更新 |

第 2 步只有一个组，四种模式都选离首格最远者。第 3 步分组时 `frozen` 与 `mass` 仍相同，最早第 4 步分叉。冻结的是归属，已选格仍及时移除，剩余格的 D 与组分数每步重算。分组总量和密度对照均不保证所选格的 D 单调下降。

逐格距离在 FP32 夹紧、相减、舍入后比较，不设容差。组内按原格号递增用 FP64 累加。对于这里的 FP32 余弦输入，距离小于 0.5 时由靠近 1 的 FP32 数相减得到，距离大于等于 0.5 时其自身间距已至少为 2⁻²⁴。因此 D 是 2⁻²⁴ 的整数倍，最多 576 个非负项之和不超过 1152，可由 FP64 精确表示。每步扫描新增中心的行和当前各组，选择本身为 O(kn)，额外工作数组为 O(n)。接口另需检查整张 Gram 的有限性，开销为 O(n²)，非连续输入可能产生副本。

## 调用与核查

```python
import mass

order, info = mass.select(a, gram, 192, "mass", inspect=True)
library_path = mass.native()._name
```

输入为有限的 FP32 A[n] 和 Gram[n,n]。实际 n=576，合成检查允许 1 ≤ k ≤ n ≤ 576，A 取值在 [0,2] 内。调用者负责行归一化、原始光栅顺序和 Gram 的语义。允许只读和非连续数组。输出是零基 int64 选择顺序，调用方负责按原位置送入模型。运行时仅加载预编译内核。

`inspect=False` 返回空字典。开启时，`first_score` 是首格 A，`last_score` 是末步组主分数，`last_mass`、`last_distance`、`last_owner`、`last_size` 分别为末步选取前获胜组的总距离、候选 D、所属中心原格号及剩余格数。k=1 时除首格 A 外上述末步字段均为 None。其余三个计数仅包含实际决策所用的更新，不在末格选中后多更新一步。

- `reassignments` 累计剩余格改变归属的次数，不计首次赋组，冻结臂仅第二个中心加入时可能改派。
- `split_steps` 统计至少有两个非空组的决策步数。
- `nonmax_steps` 统计所选原格号不同于同一当前前缀下纯 D 下一格的步数，包含 D 相同但格号不同的情形。它不比较两条独立轨迹。

## 合成复核

2026-12-26，gpu41，local-measurement。仅在 E003 的 CPU 核 52–55 和共享计时锁内构建并执行合成测试。8 项通过。原始日志为 `$R/logs/mass-synth-01.log`。完整前缀 NumPy 对照每步从头分组，另用无分组的纯 D 核对 `max`。逐项核对次序和统计，覆盖 72 与 192 预算、单步与全取、跨步只读输入、孤点、重复格、空组、改派、等距中心、舍入与非法输入。未验证真实输入、任务质量或时延。

| 文件 | SHA-256 |
|---|---|
| mass.cpp | `48dbe390dca3bdb32b26eebea36ec59840ea086f52ce16e8818a24c63b5384ce` |
| mass.py | `9bcd38984ce6df637b40be5591d252ed1eed2ab7f0142256ff0daa08fc17a878` |
| test_mass.py | `c977d8f864eec5577b1233d0a2380c939119540f7a58be8cb5ee7afd9ee222e6` |
| `$R/build/mass_v1.so` | `be44000d52b2b1e95ea182dabaa5ed4bf0a85a7ac6fdb7dd0a9f711daa042be2` |

首次构建与测试命令如下。使用独占创建日志和新库路径检查，以免覆盖已有证据。

```bash
source env.sh
taskset -c 52-55 "$PY" -B - <<'PY'
from control import R, lock, sha, now
with lock('timing', shared=True):
    from contextlib import redirect_stdout, redirect_stderr
    import subprocess, unittest
    log = R / 'logs/mass-synth-01.log'
    with log.open('x', buffering=1) as out, redirect_stdout(out), redirect_stderr(out):
        import mass
        print(now(), 'gpu41 taskset -c 52-55 timing shared')
        assert not mass.SO.exists()
        cmd = ['g++', '-std=c++17', '-O3', '-fPIC', '-shared', '-Wall', '-Wextra', '-Werror',
               '-fno-fast-math', '-ffp-contract=off', 'mass.cpp', '-o', str(mass.SO)]
        print(' '.join(cmd))
        subprocess.run(cmd, check=True, stdout=out, stderr=out)
        import test_mass
        for p in ('mass.cpp', 'mass.py', 'test_mass.py', mass.native()._name):
            print(p, sha(p))
        tests = unittest.defaultTestLoader.loadTestsFromModule(test_mass)
        result = unittest.TextTestRunner(stream=out, verbosity=2).run(tests)
        print(now())
    print(log.read_text())
    if not result.wasSuccessful():
        raise SystemExit(1)
PY
```
