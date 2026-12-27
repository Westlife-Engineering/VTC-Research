# R22 · 中层参考库每格保留一行

## 输入和接口

`row_subset.compact(raw, method)` 处理一层、一个产品的全部正常参考图。只使用张量值和行序。返回两个独立的连续 CPU 张量。

| 张量 | 类型 | 形状 | 含义 |
|---|---|---|---|
| `raw` | BF16 | [n, 4m, d] | 每图连续四行构成一格 |
| `output` | BF16 | [n, m, d] | 未修改的原始参考行 |
| `local_indices` | int64 | [n, m] | 每格局部编号 0 到 3 |

[写库](support.py) 在每层用 [bank.router._patches](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/router.py) 按逆窗索引恢复格序，再按图拼接。[读取](support_pairs.py) 所见的 `layer8`、`layer16`、`layer24` 均为二维 [n×2304, 1280]。调用前用 `tensor.view(n, 2304, 1280)`，沿用库内图序及每格原有的四行顺序。真实网格为 24×24。每图每层只输出 576 行。实际部署的 pin、检索和计时由外层处理。

## 选择规则

- `cycle` 要求 m 是完全平方数。图编号 i、格行 r 和格列 c 均从零开始，选 `(i+r+c) % 4`。须一次传入全产品图序，不能逐图单独调用并将 i 重置。每层同图同格取同一局部编号。
- `typical` 和 `extreme` 逐格独立处理，也接受非方形的合成格序。沿用 [e007.features.normalize](../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007/features.py) 约定，将原行转为 FP32，按最后一维除以 L2 范数与 1e−8 的较大者。零行向量保持为零。计算格内四行的 FP32 余弦矩阵并截到 [−1, 1]，对角置零。对另三行的相似度求和，前者取最大，后者取最小。FP32 同分取最小局部编号。选择过程禁用 CPU 自动混合精度。
- 所有方法都拒绝空维度、非连续输入、非 CPU BF16、非四倍数行数和任意 NaN 或无穷输入。逐图验证和计算，除返回值外只需一张图规模的暂存。输入不变，输出直接取 `raw[i,4*j+local_indices[i,j]]`。

压缩只发生在支持库参考轴。查询侧仍应保留四行，做全局参考检索。LOO 须排除本图全部压缩行。缩小参考行数本身无法给出在线时延或报警结果。

## 合成测试

[test_row_subset.py](test_row_subset.py) 覆盖方格循环、图号回绕、手算余弦真值、零向量、排除自身、同分、原始位保留、自动混合精度和错误输入。计时期间禁止运行。以下命令尚未执行（unverified）。

```bash
source env.sh
taskset -c 52-55 "$PY" -B - <<'PY'
import control, unittest
with control.lock("timing", shared=True):
    suite = unittest.defaultTestLoader.loadTestsFromName("test_row_subset")
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
PY
```
