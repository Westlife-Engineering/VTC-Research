# D96 语言模型调用前的六个分数

Tier 2 静态实现。下述公式和验收设计属于 workspace-inference。程序与合成测试均为 `unverified`。本模块不拟合复核带，不选择语言模型，不输出报警。

## 接口和来源

```python
import action_matrix as am
import early_fields as ef

rows, data = am.reload("D95")
scores, support, audit = ef.build(state, rows, data)
```

- `state` 为 [study.py](study.py) 冻结的 CPU 研究元数据。父级为 D95、D08、Q09、R00a1、R01。清单包括 support、A、calibration，允许外层额外冻结 latency_A，本模块不读取时延子集。配置代码清单含 `early_fields.py`、`test_early_fields.py`、`EARLY_FIELDS.md`、`action_matrix.py`、`map_store.py`、`gate_replay.py`、`paired.py`，另有 study 自动纳入的公共文件。原策略由 [gate_replay.py](gate_replay.py) 锁定 [policy.py](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/policy.py) 的 SHA256。无需新增模型资产。
- `scores` 为按下表顺序插入的字典，每列是一维 FP64 向量，按 [D95](action_matrix.py) 的 12,221 个原 ID 对齐。A 有 2,381 张，独立正常校准有 9,840 张。`support[(dataset, product)]` 有相同六列，按正常库原图序，每产品 32 张，toothbrush 为 12 张。只在支持图拟合。分数函数不接收标签、掩码、语言读出或分派。
- `audit` 可直接写入 JSON，含父回执、清单次序摘要、旧策略及证据索引摘要、每产品支持顺序和六列数值摘要、各角色数量、读取字节和旧分数复核数。各分数列以连续 FP64 原字节计算 SHA256。读取字节是 Q09 相似度文件的有效数据量，不能作为在线传输量。

## 计算

每行四场依次为 merger、8、16、24，各 576 个原格。查询用 [Q09](records/Q09.md) 完整库 `maxima`，按分片和文件偏移单次顺读，使用 [map_store.expand](map_store.py) 逐 patch 跨所有参考图取最大相似度，夹到 [−1,1] 后用 FP32 的 1 相减，再对中层格内四个距离取最大。每个连续产品批次计算后写回 D95 对应下标。入批前核对块摘要、整场摘要、16 层首模板和 R01 的输入及缓存索引签名。完整库的 `physical=0` 表示没有附加的缩库实验。历史物理缩库与遮掩缩库的 merger 存在舍入差，本模块拒用两者。

支持图用 R00a1 的 `products.json`、各产品 `verified.json` 和 R00cpu 的 `certified.json` 验证 `normal.npy`。该张量按整张图排除自身。Q09 中支持图没有 `maxima`，仅交叉核对身份、SHA、视觉及图号。每产品所有支持图的 LOO 场共同拟合一套统计，再给各自的 LOO 场计分。这里排除的是检索中的自图，统计层不再逐图重拟。

原距离转 FP64。每层对该产品 n×576 个支持距离以中位数和原始 MAD 标准化，分母下限沿用 1e−8。令 T 为一张场最高两格的算术均值，允许两格同值。PKB 将指定层标准化后逐格平均为 Z，计算原式 `1.375*T(Z) + (-0.375)*max(Z) - (-0.0625)*mean(Z)`。按支持图同式所得 n 个值再次用中位数和 MAD 标准化，再除以 1.4826。

| 键 | 所需原距离 | 最终分数 |
|---|---|---|
| PKB_p | merger、8、16、24 | 四层 PKB |
| PKB_m | merger | 单层 PKB |
| d8、d16、d24 | 各自中层 | 原距离的 T |
| d8d16 | 8、16 | 两层标准化后逐格平均，再取 T，无额外层权或尺度换算 |

两列 PKB 必须逐图等于 D95 的原分，共 24,442 项。另用 [D08](gate_scores.py) 的 54 个产品与分数对复核原阈值、校准同分数、严格超限数与 A 同分数。只验收已有点估计，复核结果不进入计分。全量缓存回放无法证明提前结束视觉塔或跳读的端到端收益，分段续算仍需独立验真。

## 合成复核

[单元测试](test_early_fields.py) 覆盖两种支持规模、逐行原策略、上下两层峰位错开、MAD 下限、FP32 转 FP64 次序、阈值并列和元数据损坏。内存分片模拟四个 patch 由不同参考图解释，检验先跨库后格内聚合、读取次序和逆序还原。待非计时阶段在实验配置中核查 `"$PY" -B -m unittest test_early_fields`，未运行。
