# P19 加权空间覆盖选择器

2026-12-17 · E006 Tier 3 CPU 算子验收。输入是 24×24 栅格顺序的 576 个 merger 原行间的 FP32 Gram。算子直接调用 P5 的 `_cosine_gram`，在 FP64 对称化、按对角归一化并将对角设为 1。随后取非负部分，保留原归一化输出中因舍入略大于 1 的非对角值。[P5 Gram](../challengers/dpp_routes.py#L17) · [E006 Gram 生成](../../features6.py#L268)

格坐标以一个 merger 格为单位。正带宽 `v` 是以格距平方计的高斯方差，`v=np.inf` 时全部空间因子为 1。

$$
\begin{aligned}
K_{ij}(v) &= [G^{\mathrm{P5}}_{ij}]_+\,\exp(-\|x_i-x_j\|_2^2/(2v)), \\
m_i(S) &= \max_{s\in S} K_{is}, \\
D_j(S) &= \sum_i w_i[K_{ij}-m_i(S)]_+, \\
C_j(S) &= \max_{s\in S} K_{js}A_s, \\
\mathrm{score}_t(j) &= D_j(S)+\lambda_t[A_j-\beta_t C_j(S)]_+.
\end{aligned}
$$

空集的两个最大值初始均为 0。每步从剩余原行中取最高分，等分优先较小原行号。`local=True` 将 $C_j$ 的已选格限制在距 $j$ 的 Chebyshev 距离至多 1 的范围，$D_j$ 仍用完整 $K$。

## 调用

```python
from extension.spatial_coverage.cover import prepare, select

# 同一张图、同一带宽的多组参数共用这份矩阵。
geometry = prepare(raw_gram)
kernel = geometry.kernel(v)
order, trace = kernel.select(w, anomaly, lam=lam, beta=beta, local=False)

# 单组参数可直接从原始 Gram 调用。
order, trace = select(raw_gram, w, anomaly, v=v, lam=lam, beta=beta)
```

`raw_gram` 是形状 `(576, 576)` 的 NumPy `float32` 数组。需求权重 `w` 与异常信号 `anomaly` 各为 576 个可转为有限 FP64 的非负实数。两者均沿用调用端数值。它们的尺度共同决定覆盖边际和异常加分的相对影响。`lam` 和 `beta` 各接受非负有限标量或形状 `(budget,)` 的数组，可独立设置。预算默认 192，返回 `int64` 原行号的贪心选序。`kernel.matrix` 给出该带宽的只读 FP64 矩阵。

`trace` 的 `D`、`A`、`C`、`adjusted_A`、`score` 是长度为预算的 FP64 数组，记录每步选中格对应的边际覆盖、原异常、抑制估计、扣减后的异常和总分。`weighted_coverage` 记录每步加入新格后的 $\sum_i w_i m_i$，`coverage` 给出最后 576 格的 $m_i$。`marginal_evaluations` 是完成该选序计算边际的次数，`dense_fallback` 标记是否触发全量穷举回退。送入 E006 视觉入口时按原行号恢复顺序，贪心选序仍可用于追踪。[E006 视觉入口](../../worker6.py#L75)

## 数值约定

原栅格顺序就是需求求和顺序。C++ 按行号从小到大逐项计算 FP64 的差、取正、乘需求权重和累加。空间因子由 NumPy 对每个整数平方距离算一次指数。比较使用 FP64 原分，分数精确相等时按行号。构建参数关闭 FMA 收缩和快速数学优化，执行检查舍入到最近和渐进下溢。极窄带宽的指数允许下溢为 0。抑制乘法 $\beta C$ 溢出时，有限 $A$ 扣除后正部为 0。候选的 $C$、胜者的总分或应返回的加权覆盖超过 FP64 范围时抛出 `OverflowError`。

已选集扩张时各格的 $m_i$ 单调增加，因此过去按同一顺序求得的 $D_j$ 是当前边际的上界。$C_j$ 也单调增加，固定 $\lambda,\beta$ 时堆中旧总分仍是上界。任一系数变化时，使用当步的 $\lambda,\beta,C$ 和缓存的 $D$ 上界重建堆。候选入选前，使用重新求得的当步精确分与所有剩余候选的分数上界比较，两者均应用同一个行号规则。若发现重算结果违反单调上界，从空集重跑逐候选穷举。`dense=True` 可直接触发穷举以审计双方选序。[C++ 实现](cover.cpp) · [Python 封装](cover.py)

## 构建与复核

从 E006 实验目录运行。构建产物路径为 `$R/extension/spatial_coverage/cover.so`，运行路径由 E006 的 `runtime.sh` 提供。

```bash
source runtime.sh
mkdir -p "$R/extension/spatial_coverage"
g++ -std=c++17 -O3 -march=native -fPIC -shared -fno-fast-math -ffp-contract=off \
  -Wall -Wextra -Wpedantic "$E6/extension/spatial_coverage/cover.cpp" \
  -o "$R/extension/spatial_coverage/cover.so"
"$PY" -B -m unittest -v extension.spatial_coverage.test_cover
taskset -c 31 "$PY" -B -m extension.spatial_coverage.test_cover --sealed-geometry
```

**local-measurement**。gpu41 的 AMD EPYC 7742，GCC 9.4.0、NumPy 1.24.4、PyTorch 2.4.1+cu121（CPU），OpenBLAS 单线程。7 项单测通过，覆盖小矩阵、P5 全尺寸合成夹具、常数与相邻 FP64 分数、极端权重和溢出、逐步系数、空间带宽和邻域边界。独立 NumPy 参考每步从已选前缀重算全部未选候选，按原需求格顺序求和。测试逐项比较选序、每步五种得分量、累积加权覆盖与末步覆盖向量。[CPU 测试](test_cover.py)

**local-measurement**。使用 E006 签收正常库 KSDD2 `10162.png` 和 `10651.png` 的原 BF16 merger 行，两份行哈希均等于库回执。依照 E006 的 FP32 归一化在 CPU 生成完整 Gram，异常输入为签收留一距离。两图各做固定全局和逐步局部参数的 576→192 核对，选序与诊断均逐项等于独立参考。另用 KSDD2 dev 的 `10244.png` 和 `11574.png` 签收原 AP 与八邻域余弦做近似几何检查。`v=.002` 时格距平方 4 及以上的空间因子下溢为零，因此可用签收邻域、名义单位对角重建该窄带核。完整 dev Gram 的几何复核属于后续开发阶段。模型修订为 `cc594898137f460bfe9f0759e9844b3ce807cfb5`，正常库 `bank.json` SHA-256 为 `8aae728fd2da17fd5cb9283befdffc596d74492b19b73950dba46509526a3033`，输入和选序哈希见原始日志。[签收邻域编码](../../contract6.py#L180) · [复核入口](test_cover.py#L252)

**local-measurement**。同样两张正常图各预热一次，固定单核跑 10 次。计时从 CPU 原始 Gram 与既有异常向量开始，包含 Gram 校验与归一化、五个带宽的矩阵构造、选点及诊断。20 组的中位数为 45.638 和 46.368 ms，最大 50.480 ms。50 组的中位数为 113.727 和 114.579 ms，最大 119.344 ms。所测参数只用于算子计时。原始日志和退出码在 `$R/extension/spatial_coverage/geometry-03.{log,rc}`，对应二进制 SHA-256 为 `7b2688505bd5b2ac175347fc99d40058bc50852b178e6ab3ee17a9d35dee3cfd`。
