# R23 供体依赖的敏感性检查

R23 在固定父臂 `c18_p_j` 的产品、角色和分支内盲换 192 个格号。某图既输出自己的报警，又为另一图提供格号，两图的结果可能相关。[PLAN §4](PLAN.md) 的原组配对统计仍为主表。[swap_blocks.py](swap_blocks.py) 另报一套保留供体依赖的区间，用于检查结论是否依赖重抽单位。以下为 workspace-inference。

## 输入与接入

`analyze` 只做内存计算。先由上游核验清单和两臂预测的来源、ID 唯一性、同分支交换、供体原选集、接收图的原位置及真实读出，再按接收图 ID 组装三个字典。传入完整的 A 和独立正常校准数据。

- `samples[sid]` 为原清单行，含 `id, group_id, dataset, product, role, label, tiny`。若另附父臂 `branch`，还会核对受体和供体的分支相等。单靠清单标签和两个分数无法验证同分支。
- `donors[sid]` 为提供格号的图 ID，含自供体，是当前所有 ID 的全排列。单例必须显式出现。跨库、跨产品、跨角色的供体边或原组均拒绝。
- `scores[arm][sid]` 为该接收图实际前向的有限分差。恰含 `c18_p_j` 和 `r23_swap`，各覆盖同一批 ID。校准图同样需要两臂读出。

下面给出与 [paired.py](paired.py) 主评分的核对示例，正式数据尚未运行（unverified）。主评分设计需包含候选减父臂这对比较。

```python
from swap_blocks import analyze

report = analyze(samples, donors, scores, reps=2000, seed=42)
for row in report["pairs"]:
    main, = (x for x in summary["pairs"]
             if all(x[k] == row[k] for k in ("dataset", "candidate", "reference")))
    for metric in ("tiny_recall", "recall", "fpr"):
        assert row[metric]["point"] == main[metric]["point"]
    assert row["transitions"] == main["transitions"]
```

## 抽样和解释

1. 每库、每产品、每角色单独建图。把同一 `group_id` 的成员相连，并将每条受体到供体的边视为无向边。取传递闭包的连通分量。原双图组能把不同置换环并在一起，整块必须共享同一抽样次数。
2. 按库、产品和 ID 排序，以块内最小 ID 确定块序。用 NumPy `SeedSequence(42)` 依次分出 A、校准两条独立随机流。层内有放回抽原块数，每次抽中整块的所有成员。两臂共享同一重数。单块层恒取一次。
3. A 不再按标签组合细分。盲换可形成跨正常、微小、其他异常的混合块，按构成继续分层可能锁死少见组合。代价是每次的标签比例和图数可以改变。因此与主表的区间差异同时反映分层和分块，不能完全归因于供体相关性。
4. 每次按产品和臂从重抽的校准图中取第 $n-\lfloor n/20\rfloor$ 小分数，$n$ 是含重数的图数。严格大于阈值才报警。按库合并各产品分子、分母，按图计算两臂百分率，再取 `r23_swap` 减 `c18_p_j`。误报差正值表示变差。
5. `pairs` 的三端点均报百分点 `point, lo, hi, valid`。区间是有效重抽差的 2.5% 和 97.5% 线性分位数。分母为零的重抽无效，全缺则区间为 null。`transitions` 与主表同向，正常图消除误报算救回。`products` 给出两臂在原分差单位下的各产品阈值及区间。

`blocks` 逐产品、`totals` 逐库列出 A 和校准的 `images, groups, blocks, largest`。`cycle_sizes` 是供体环长直方图，长度 1 表示自供体。`block_sizes` 是合并原组后的连通块图数直方图。二者的键为十进制字符串，值为相应环或块的个数。

`pairs[].support[端点]` 给出两臂报警分子、同一分母、原组与块数、变化原组与变化块数。变化指该端点至少一图报警改变，组内反向变化不抵消。端点直方图只计该端点成员。`variable_blocks` 只计来自多块层的块。`effective_blocks` 用 $(\sum_b m_b)^2 / \sum_b m_b^2$ 描述块大小不均衡，$m_b$ 为相应块贡献的图数。该数值不能证明独立性，也不能作为推断自由度。

所有重抽固定这一次已经验收的置换和分支，不重新配对。区间不包含重新选择供体的随机性，不提供置换检验或部署收益证据。单块层、变化块少、有效次数不足或区间退化时，须保留这一限制。

## 验证范围

[test_swap_blocks.py](test_swap_blocks.py) 在合成数据上检查混合组并环、不同块大小引起的校准图数变化、严格同分、稀疏端点、单块层、输入异常、字典重排及两库多产品点估计。独立参照先显式展开每次抽中的图，再排序定阈并计算差值分布。另以 `paired.quality` 核对三端点点估计和所有救丢计数。

local-measurement，2026-12-26 的 CPU 合成检查 4 项通过。加载 `env.sh` 后以 `taskset -c 56-59` 和 `control.lock("timing", shared=True)` 运行 `unittest` 的 `test_swap_blocks` 模块。日志为 `$R/logs/swap-blocks-01.log`。未访问真实数据。
