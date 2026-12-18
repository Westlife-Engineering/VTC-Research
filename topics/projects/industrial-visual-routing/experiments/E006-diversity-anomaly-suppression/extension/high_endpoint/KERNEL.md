# P18b 高档端点排序内核

用同一低端和多列高端计算每次分配的 AP 与 AUROC。Python 接口为 `evaluate(y, low, highs, masks)`。

| 输入 | 形状 | NumPy 类型 |
| --- | --- | --- |
| `y` | `(N,)` | `bool` |
| `low` | `(N,)` | `float64` |
| `highs` | `(N, A)` | `float64` |
| `masks` | `(B, N)` | `bool` |

分配行 `b` 与端点列 `a` 的样本分数为 `np.where(masks[b], highs[:, a], low)`。输出 FP64 数组形状为 `(B, A, 2)`，末轴顺序为 AP、AUROC。输入允许非连续步长、非本机字节序和非对齐存储。分数须为有限实数，精确相等时归为一组，正负零同组。标签只有一类时，AP 为 0（全负）或 1（全正），AUROC 为 NaN。支持 1 至 65,535 个样本，空分配或空列返回对应形状的空数组。

每列将固定低端与该列高端共同排序，按 FP64 实值编码等分组，所有分配共用这份编码。每行按掩码给分数分组累加正例与总例数。内核用两个 16 位字段保存这两个计数，排序方向为从高到低。

设组内正负例数为 $p_g$ 和 $n_g$，此前正例数为 $P_{<g}$，计入当前组后的正例数和样本数为 $P_{\le g}$、$T_{\le g}$，总正负例数为 $P$、$N_-$。

$$
\mathrm{AP}=\frac{1}{P}\sum_{g:p_g>0}p_g\frac{P_{\le g}}{T_{\le g}},
\qquad
\mathrm{AUROC}=\frac{\sum_g n_g(2P_{<g}+p_g)}{2PN_-}.
$$

AP 的精度取完整纳入当前等分组后的值。AUROC 的分子按整数精确累计两倍胜数，等分的正负样本对各得半胜。每次都从该行的掩码生成分组计数，同一行可独立重算。[C++ 内核](fast_pairs.cpp) · [Python 接口](fast_pairs.py)

## 构建与合成复核

从 E006 实验目录运行以下命令。`prepare()` 返回源码快照与编译参数共同确定的共享库路径，同一快照可复用。首次调用 `evaluate()` 也会准备所需版本。内核单线程运行。编译产物与构建日志在 `$R/extension/high_endpoint`。

```bash
source runtime.sh
export PYTHONPATH="$R/expert/isolated:$PYTHONPATH"
"$PY" -B -c 'from extension.high_endpoint.fast_pairs import prepare; print(prepare())'
taskset -c 173 "$PY" -B -m unittest -v extension.high_endpoint.test_fast_pairs
taskset -c 173 "$PY" -B -m extension.high_endpoint.test_fast_pairs --benchmark
```

**local-measurement**。2026-12-17 在 gpu41 的 AMD EPYC 7742 上固定逻辑 CPU 173，使用 GCC 9.4.0、Python 3.10.18、NumPy 1.24.4、SciPy 1.11.4 与 scikit-learn 1.5.2。9 项合成测试通过。入口用 sklearn 对小矩阵的全部掩码和全部列独立重算。覆盖交叉端点等分、正负零、相邻 FP64、次正规数、非连续输入、单类、随机数据和逐行重算。对 4,096 次分配、1,004 个样本、20 列另抽检 66 格，AP 与 AUROC 的绝对误差均不超过 `3e-15`。[合成测试](test_fast_pairs.py)

**local-measurement**。相同满尺寸的两个合成输入各一次预热、五次计时，包含 Python 校验、当次分数编码和所有指标计算。连续随机分数的中位耗时为 0.527235 秒，含并列分数的中位耗时为 0.163577 秒。每种输入各抽检四格，最大绝对误差为 `1.11e-16`。原始日志和退出码位于 `$R/extension/high_endpoint/synthetic.{log,rc}`。C++ 源码 SHA-256 为 `44df2921b4f3da948e8aa8470fd4a2848fba0768643c5ca8200501d4766dfddd`，测量二进制 SHA-256 为 `f62844b53ce3fad816b9b77cdcd09c8f67b0837df93a895a37992632a758ee08`。
