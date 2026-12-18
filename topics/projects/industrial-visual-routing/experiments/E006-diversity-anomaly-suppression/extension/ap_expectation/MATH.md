# 独立抽路下的 AP 期望

每图按给定概率独立抽取一个端点分数。输入为有限 FP64 分数矩阵 \(s\)、固定的布尔标签 \(y\) 和逐图概率矩阵 \(p\)。按分数阈值分组计算非插值 AP。若第 \(i\) 张正图抽到 \(v\)，其 precision 是所有 \(S_j\ge v\) 图像中的正图比例。每个同分正图都在该阈值贡献一次，等价于用该组 recall 增量乘以同分组结束后的 precision。

## 条件期望

设 \(P\) 为正图个数，\(p_i(v)=\sum_{\ell:s_{i\ell}=v}p_{i\ell}\)。条件于 \(S_i=v\)，其余图的 \(B_j=\mathbf{1}\{S_j\ge v\}\) 相互独立，且 \(q_j=\Pr(B_j=1)\)。该图的条件期望 precision 为

\[
\begin{aligned}
E_i(v)
 &= \mathbb{E}\left[\frac{1+\sum_{j\ne i:\ y_j=1} B_j}
                           {1+\sum_{j\ne i} B_j}\right] \\
 &= \int_0^1\left[\prod_{j\ne i} F_j(x)\right]
       \left[1+\sum_{j\ne i:\ y_j=1}\frac{q_jx}{F_j(x)}\right]dx,
 \qquad F_j(x)=1-q_j+q_jx.
\end{aligned}
\]

等式用到 \(1/(1+b)=\int_0^1 x^b\,dx\) 与
\(\mathbb{E}[B_jx^{B_j}]=q_jx\)。展开后是一个至多 \(n-1\)
次的多项式，因此 \(\lceil n/2\rceil\) 点 Gauss–Legendre 求积在精确算术下成立。

\[
e_i=\sum_{v}p_i(v)E_i(v), \qquad
\mathbb{E}[\mathrm{AP}]=P^{-1}\sum_{i:\,y_i=1} e_i .
\]

零正图时 API 返回 AP 0 和空数组，全为正图时返回 AP 1 和全 1 数组。此量描述重新独立抽路的重复试验，条件于给定图像和标签。

## 降序同分扫描与误差

将所有得分降序排序。FP64 精确相等的得分属于同一组，包括正零与负零。每组先合计同图同分的概率，再将整个组纳入各图的 \(q_j\)，最后求该组正图的贡献。零概率项跳过，新概率组复用同一次排序。

每个节点 \(x\) 维护 \(G=\prod_j F_j\) 和 \(H=\sum_{j:y_j=1}q_jx/F_j\)。单张图的 \(q\) 增加到 \(q'\) 时，用 \(F(q',x)/F(q,x)\) 更新 \(G\)。若该图为正，用恒等式

\[
\frac{q'x}{F(q',x)}-\frac{qx}{F(q,x)}
=\frac{x(q'-q)}{F(q',x)F(q,x)}
\]

更新 \(H\)。任一正图的被积函数可由
\((G/F_i)(1+H-q_ix/F_i)\) 得到。用 \(x+(1-x)(1-q)\) 计算各因子，在内部节点严格为正。节点乘积非增，从节点最左端移除乘积小于 \(2^{-100}\) 的节点。移除后，即使除去条件图的因子，所有被省略节点合计的贡献仍由 \(2^{-100}n/\min(x)\) 控制。\(n\le1004\) 时最小节点约为 \(5.726\times10^{-6}\)，该上界小于 \(1.4\times10^{-22}\)。该界同时适用于每张正图的加权 precision 及 AP。

概率的组内累加与求积节点、权重的构造用 C++ `long double`。内核对各行概率归一化，以 FP64 更新乘积，并对正图和、求积分及逐图累加做补偿求和。零概率不影响分数阈值，有概率的最后一组后 \(q_j\) 精确为 1。内核遵循有限精度舍入，乘积链的误差会随更新次数增加。求积规则构造缓存于 Python 进程内。对 \(k\) 个端点，排序时间 \(O(nk\log(nk))\)，每次计算时间 \(O(kn^2)\)，存储量 \(O(nk+n)\)。

7 个 CPU 合成测试通过。每个正图的期望 precision 和 AP 对照绝对容差为 \(5\times10^{-14}\)。对照涵盖穷举、独立计数动态规划、0/1 概率、相邻 FP64 分数、1004 张图确定选择与全同分，以及二项分布闭式。长扫描检验先更新 18,054 个互异得分，再在条件阈值上与二项闭式比较。502 点求积对 0 至 1003 次幂的实测最大绝对误差为 \(5.55\times10^{-17}\)。

## 运行

在 E006 目录运行。共享库写入 E006 的运行目录。Python 仅需已有的 NumPy。

```bash
source ./runtime.sh
mkdir -p "$R/extension/ap_expectation"
/usr/bin/g++ -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off -fPIC -shared \
  "$E6/extension/ap_expectation/expected_ap.cpp" -o "$R/extension/ap_expectation/expected_ap.so"
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B \
  "$E6/extension/ap_expectation/test_expected_ap.py" -v
```

调用方需将 `$E6/extension` 加入 `PYTHONPATH`。`precision` 按输入中正图的顺序返回。`probs` 各行须非负，行和距 1 不超过 `1e-11`。

```python
from ap_expectation.expected_ap import ExpectedAP, expected_ap

plan = ExpectedAP(scores, y)
ap, precision = plan.evaluate(probs)
ap_second, precision_second = plan.evaluate(other_probs)
positive_images = plan.positive_indices

ap_once, precision_once = expected_ap(scores, y, probs)
```

2026-12-17 在 AMD EPYC 7742 上用单线程测试。固定 1004 张图、502 张正图与每图 19 个端点，概率经 Dirichlet(1) 生成，随机种子 2081。15 次计时中位数如下，求值含 Python 参数校验。

| 得分支持 | 排序准备 | 每组概率求值 |
| --- | ---: | ---: |
| 连续随机得分 | 1.64 ms | 9.93 ms |
| 32 个离散分值 | 0.98 ms | 7.46 ms |
