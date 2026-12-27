# R12 · 正常库和已选查询格共同决定下一格

[Python 接口](joint.py) · [C++ 内核](joint.cpp) · [独立合成对照](test_joint.py) · [原始输入](frontend.py)

## 定义

以下机制与对照解释均为 workspace-inference。使用同一产品的正常 merger 库。对查询格 i，A[i] 是到库中所有行的最小余弦距离。`Fields.a` 提供该图，`Fields.gram` 提供归一化查询行之间的 FP32 内积矩阵 G。三臂首格均取 A 最大者。若当前已选集合为 S，令

\[
D_S(i)=\min_{j\in S}\bigl(1-\operatorname{clip}(G_{ji},-1,1)\bigr).
\]

每步仅在尚未入选的格中取分数最大者，首格及后续同分都取最小原始格号。所有距离和分数采用 FP32，比较舍入后的值。后续三臂均沿用首格，差异如下。

| mode | 第 2 步起的分数 | 可检验的问题 |
|---|---|---|
| `joint` | min(A[i], D_S(i)) | 新格是否需要同时远离正常库和已选格 |
| `frozen` | min(A[i], D_{首格}(i))，只排一次序 | 首格确定后，继续更新是否有用 |
| `diverse` | D_S(i) | 给定异常首格，后续是否仍需正常距离 |

联合库中任一行来自正常库或已选集合，故到两者并集的最小距离就是两个最小距离中的较小者。`joint` 直接按该距离执行最远优先。这里不使用中秩、温度、风险权重或留一统计。该等式不依赖三角不等式，也没有给出近似保证。若同一异常区域有多个相似格，选中一格后，其余异常格可能被压低。若低异常度格仍需保留以提供上下文，纯多样性对照可能更好。只有在同图、同预算、同首格且其余读出相同的条件下，才能解释这些差异。

## 接口与审计

```python
from joint import select, native

order, info = select(f.a.cpu().numpy(), f.gram, 192, "joint", inspect=True)
library_path = native()._name
```

输入须为 FP32 的 A[576] 和 G[576,576]。A 必须在 [0,2] 内，G 的有限越界值在求距离时夹紧。允许只读或非连续数组，拒绝非有限值。调用方负责生成归一化 Gram 和正确行序。预算为 1 至 576 的整数。输出 `order` 是零基 int64 决策顺序，送往主机模型时由调用方排序并保留原始位置。选择器只接收两个数值数组及选项。

- `inspect=False` 返回空字典，内核不累计统计。开启后，`a_lt_d`、`a_eq_d`、`a_gt_d` 分别计数选中格的 A 小于、等于、大于 D 的步数，总和为 k−1。冻结臂始终比较首格距离，纯多样性臂的 A 比较只用于分析。
- `first_score` 是首格 A。`last_score` 是最后一个后续步骤的实际分数，k=1 时为 `None`。`nonincreasing` 检查第 2 至 k 步的所选分数是否单调不升，零个或一个后续步骤时为真。纯多样性的第 2 步分数可高于首格 A。
- 每增加一格，剩余候选集收缩且各候选的 D 不增加。因此动态两臂的最大分数都不增加，冻结臂由排序保证同样的性质。内核每步读取最新所选的 Gram 行，更新逐格最小距离。已选格的内部距离固定为 −1，严格低于包括零在内的全部有效分数。

## CPU 复核

2026-12-26，gpu41，local-measurement。在 E003 目录、指定 CPU 核心和计时共享锁下执行。先构建一次独立动态库，已有产物时跳过构建，直接核验哈希。运行选择器本身不会编译。

```bash
source env.sh
taskset -c 56-59 "$PY" -B - <<'PY'
from control import lock
with lock("timing",shared=True):
    import subprocess
    import joint
    from control import sha
    assert not joint.SO.exists()
    subprocess.run(["g++", "-std=c++17", "-O3", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror",
                    "-fno-fast-math", "-ffp-contract=off", "joint.cpp", "-o", str(joint.SO)], check=True)
    print(joint.native()._name, sha(joint.SO))
PY
taskset -c 56-59 "$PY" -B - <<'PY'
from control import lock
with lock("timing",shared=True):
    import unittest, test_joint, joint
    from control import sha
    for file in ("joint.cpp", "joint.py", "test_joint.py", joint.SO):
        print(file, sha(file))
    unittest.main(module=test_joint, verbosity=2)
PY
```

7 项合成测试通过。NumPy 逐步从完整前缀重算，核对顺序、统计和无审计路径。测试包含随机单位向量、拼接联合库的直接下一格、72 与 192 两档共享前缀、576 格全并列、单步、最新近邻与更早近邻、冻结比较、夹紧与 FP32 舍入并列、只读跨步输入及非法值。终端输出未另存。未验证真实输入、质量、GPU 或时延。

| 文件 | SHA-256 |
|---|---|
| joint.cpp | `6b55183e72337168ccb15682d3361cbb7827d3a36b14ad93479d2403e6e622de` |
| joint.py | `dce4e59da2a5692a4f965f4873f55f6a1d862236518da038961d25be7f18866f` |
| test_joint.py | `8fad437298add1aa1e9f2e3ba8a2e4628c723ac0615783f117826bd75228910a` |
| `$R/build/joint_v1.so` | `65484019a5906ce420d0c53b1b3954bfc48fdf8f091a09beccce65b54881c111` |
