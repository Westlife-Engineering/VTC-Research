# G14 · 在相同支持图上交叉 merger 库和中层库

[数值函数](compact_gate.py) · [合成测试](test_compact_gate.py) · [G09 拟合和原始分派](reference_gate.py) · [原始二动作规则](binary_gate.py)

## 约定

以下为 workspace-inference。每个产品、每个上限独立调用。外层按 seed 42 对应的已锁随机顺序截取前 8 或 16 张，再把所选原库索引升序排列为 idx，最多取实际图数。函数不抽样，不载入数据，不选择或读出视觉行。四个键的第一位决定门的 merger 参考库，第二位共同决定 8、16、24 三个中层的参考库。f 表示全库，s 表示 idx 小库。

| 键 | merger 参考 | 三个中层的参考 | 查询图谱 |
|---|---|---|---|
| ff | 全库 | 全库 | full |
| fs | 全库 | 小库 | middle |
| sf | 小库 | 全库 | 实测 a 和 full 的后三张图 |
| ss | 小库 | 小库 | 实测 a 和 middle 的后三张图 |

**四门的拟合对象始终是 idx 中的同一批正常图。** 支持总数为 n、入选数为 m 时，对每个入选查询，f 查其余 n−1 张，s 查其余 m−1 张。ff 只沿用完整参考库，门统计仍按 m 张重拟。m 小于 n 时，ff 与沿用原 n 张拟合值的 b6_p_bin 是两种不同设定。若 m 等于 n，四个拟合和查询均应在相同输入下恢复原门。门与两种动作的物理库选择由调用方独立控制。

## 接口

所有距离输入为 NumPy FP32。每个库的参考图原始顺序必须对齐，idx 至少两项、严格递增且无越界。

- `train(normal, merger_pairs, distances, idx)` 返回四个 fit，每项含 layers 和 PKB0131。normal 为 [n,4,576] 的全库正常留一图谱。merger_pairs 为 [n,n,576] 有向距离，前轴是查询图，后轴是参考图。[R00 的自身项](support.py) 为 2，函数在副本上显式改为正无穷再取最小值。不会改变调用方输入。
- distances 按 8、16、24 排列，每项为 [n,n,2304]，自身对角必须全为正无穷。按 [D09](support_pairs.py) 对每个小 patch 独立跨参考取最小距离，再对同格四个 patch 取最大。先取格内最大会错误地强制共用同一参考图。全库四场必须逐元素复原 normal。fs 直接使用 `reference_gate.partial_fit(normal, distances, idx, "loo")` 的留一结果。每组支持图谱单独调用 `reference_gate.estimate`。
- `fields(full, middle, a)` 返回四个彼此独立、连续的 [4,576] 数组。前两个输入分别为 Q09 的 [全库与仅缩中层图谱](map_store.py)，均为 [4,576]。检查第一张完全一致及三张中层距离的嵌套关系。a 是 R14 实际物理小库得到的 [576] merger 异常度。原样使用它，避免用缓存重建或修改物理查询的数值。
- `evaluate(full, middle, a, fits)` 返回各键的 (branch, action, signals)，逐项复用 `reference_gate.route`。PKB0131 严格小于 1.255 走 L，动作 X_RO_2_FO，其余走 H，动作 X_OO_8_FO。实际动作的样本身份、选序、位置、同图得分与报警校准由下游核验。

## 合成核验

2026-12-26，gpu41 CPU，local-measurement。在实验目录执行以下命令，4 项通过。按独立枚举的参考图列表验证两档上限、异向距离、原始索引留一、不同 patch 命中不同参考、同子集 ff 重拟、fs 逐项恒等及全库退化。查询侧核对原分派完整三元组和实际 a 的逐元素保留。仅运行合成测试，未核查真实产品结果、读出或时延。终端输出未另存。

```bash
source env.sh
taskset -c 116-119 "$PY" -B - <<'PY'
from control import lock
with lock("timing",shared=True,wait=True):
    import unittest
    unittest.main(module="test_compact_gate",verbosity=2)
PY
```
