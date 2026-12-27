# E003 单分区配对评分

Tier 2 静态准备，合成测试和实际回归均 unverified。依据 [PLAN §§4–5](PLAN.md) 与 [STATS](STATS.md)。[confirmation_score.py](confirmation_score.py) 不打开文件，也不选择候选。它只处理上层验签、冻结且授权的单次输入。

## 接口

```python
summary, details = compute(
    split, design, evaluation, calibration, predictions, clock_samples, timings, cases
)
```

- split 显式为 A 或 B。五张输入表均为原始字典行的单遍迭代器。evaluation 和 clock_samples 必须保留该分区原角色，calibration 必须全为独立正常校准。predictions 仅含所需臂在评价和校准上的完整交叉，拒绝多余、重复或缺失行。timings 保留原执行顺序。预测和计时行也必须带 role，清单有 sha256 时逐行核对应值。全程不改角色。
- design 遵从 paired.py 的 arms、pairs、factorials、budgets、timed_arms。正式用途应显式冻结预算和全部计时臂。clock_samples 和 timings 同时为 None 只供质量回归，缺时延不能入围。cases 为外层提供的文本流，和 paired.py 一样包含逐图 ID，只可保留在受控运行端。
- 返回原精度 summary、details，summary 保留真实 split。计算直接调用 paired.py 的 per_product、quality_table、counterexamples、effects、weights、quantiles、interval 等函数，按库、产品、ID 和组排序。评价与校准按 seed 42 分流，计时重新用 seed 42。每个库分别生成 2,000 次共用配对重抽，混合计时使用相同库内权重，单删时另一库固定。质量的等权差在每次抽样上计算。
- 外层负责分区与时间锁、验签及全量校验、输入筛选范围、质量与计时同配置和同路径核对、输出原子验收和单次开启规则。接口不检查磁盘哈希，不判断预算真实性、硬件健康或是否已经复核过。出错时不可采纳任何部分产物。[判据函数](CONFIRMATION_STATS.md) 另行处理最终结论。

[测试](test_confirmation_score.py) 仅构造虚拟字典。生成临时合成 A 表交给原版 paired.py，逐项比较全部汇总、明细和 cases。独立生成另一角色的合成输入核对等值与角色隔离，另测错配、越界、拆组、两轮次序、阈值同分及覆盖分母。代码和测试都不定位任何真实分区或运行目录。
