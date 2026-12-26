# 筛分、模态合成与 Fourier 对照

[operators.py](operators.py) 的 15 个响应各自只用单幅查询图。各档独立，使用该档完整的有效像素和 FP32，禁止跨档传值。所有参数固定，不使用标签或参考图。以下是机制假设与检验条件（workspace-inference）。质量、时延和统计判据由外层实验协议定义。

## 三种分解与两种合成

令 $X=Y-\bar Y$，$R_0=X$。第 $j$ 层以 $R_{j-1}$ 为输入，保留带符号的 $u_j$，再令 $R_j=R_{j-1}-u_j$。至多三层，未得到的模态补零。常量图所有响应为零。两种响应为

$$
E=\sqrt{\sum_{j=1}^3 u_j^2},\qquad S=\left|\sum_{j=1}^3u_j\right|=|X-R_3|.
$$

| 分解 | E | S | 唯一的分解规则 |
|---|---|---|---|
| 完整筛分 | `BFull` | `BFullAbs` | [原求解器](../expansion/modes.py) `_bemd_fit`，与 `BEMD` 的主响应共用同一算法 |
| 每层一次筛分 | `BOne` | `BOneAbs` | 用本层首筛更新余项，下一层继续在新余项筛一次 |
| 固定空间高通 | `TentE` | `TentAbs` | 每层以半径 4、8、16 的可分离帐篷核低通当前余项，取输入减低通为细节 |

完整筛分沿用 [MODES.md](../expansion/MODES.md) 的反射边界和上下包络。每步对当前 $x$ 求包络均值 $c$，以 $x-c$ 替换 $x$。至少两步且 $\|c\|^2/\max(\|x\|^2,10^{-6})\le0.01$ 时收敛，每层最多八步。单筛版沿用相同的极值、包络和空模态检查。固定帐篷一维核为 $t_r(k)=\max(r-|k|,0)/r^2$，由 `_tent_step` 按间距 $1,2,\ldots,r/2$ 倍增级联，每步二维结果乘 $1/4$。全过程保持像素网格。

- 同列比较完整筛分、一次筛分和固定高通。若同一读出下完整筛分与单筛持平，则没有证据把收益归给重复筛分。单筛与固定高通的差异还含极值插值、自适应尺度与响应频带差异，固定核未匹配实际频响。
- 同行比较 E 与 S。两者平方相差跨模态交叉项 $S^2-E^2=2\sum_{i<j}u_i u_j$。若固定核也出现相同的 E 优势，应优先解释为合成时保留各层能量、减少符号抵消。
- `BFirst` 仅对完整筛分成功提取的层，在各自原始 $R_{j-1}$ 重算首筛，再合成 E。它与 `BFull` 保持层输入、层数和位置一致。与 `BOne` 比较时，后续余项及成功层数都可能变化。首筛拼合不能当作一个独立可重建分解。
- `BLong` 只将完整筛分上限从 8 改为 16，输出 E。检查原触顶子集的收敛和响应敏感性。未触顶的查询应与 `BFull` 一致。延长版只做敏感性分析，不纳入选优。

## 两个频域检验

记 $F$ 为四边各反射延拓 32 像素后的正交二维 Fourier 变换，$I$ 为相同尺寸的实逆变换并裁回原图，$\varepsilon=10^{-6}$。使用半谱计算，诊断按共轭权重折回双边总量。

**相位替换。** 对完整筛分的有符号模态直接求 $U_j=F(u_j)$，不再减均值。源谱为 $A=F(X)$。`BFft` 以 $I(U_j)$ 合成 E，仅引入 FFT 往返。`BPhase` 以 $I(V_j)$ 合成 E，其中

$$
V_j(k)=\begin{cases}
|U_j(k)|A(k)/|A(k)|,&|A(k)|>\varepsilon,\\
U_j(k),&\text{其他频点}.
\end{cases}
$$

先核实 `BFft` 与 `BFull` 近似相等，再比较 `BPhase` 与 `BFft`。幅谱守恒只针对逆变换前的延拓谱，裁回后的图内能量可变。所有模态共享源相位，同时改变模态间相位关系。回退能量大时有效干预弱。该检验仅支持判断筛分后的相位结构是否影响定位。

**白化位置。** 令 $C(z)=F(z-\bar z)$，$W(z)=I(\mathbf 1_{|C|>\varepsilon}C/\max(|C|,\varepsilon))$。沿用 Q11 的单位相位和弱频点清零。令 $G$ 为原图范围内反射边界、半径 6、$\sigma=2$ 的单位和可分离高斯平滑。五种响应均在平方合成后平滑。

| 分解与白化 | 逐层平方均值 | 先加总有符号层再处理 |
|---|---|---|
| 完整筛分与白化 | `BWhiteEach` $G(\sum_j W(u_j)^2/3)$ | `BWhiteSum` $G(W(\sum_j u_j)^2)$ |
| 完整筛分原模态 | `BFullSmooth` $G(\sum_j u_j^2/3)$ | `BHighSmooth` $G((\sum_j u_j)^2)$ |
| 固定帐篷与白化 | `TentWhite` $G(\sum_j W(u^{\rm tent}_j)^2/3)$ | 无 |

缺模态仍以三为分母。原模态平滑臂不再去均值，也不做 FFT。同行比较检验白化前合并和逐层保留的差异，结合未白化同行区分普通能量合成的影响。白化与未白化之间还包括去均值和弱频点掩码的改变。只有 `BWhiteEach` 相对 `TentWhite` 的比较固定了白化与合成方式并改变分解方法。不得把平滑、放置和分解同时改变产生的差异单独归给白化。

## 按包诊断

`compute(names, query, *, diagnostics=True)` 返回按请求顺序排列的响应和扁平 JSON 诊断。每个响应均为原尺寸、连续、非负的 FP32 张量。单名计时关闭诊断，只计算所需分解与读出。不同包同一前缀的字段含义与数值一致，汇总按查询去重。

| 包 | 方法 | 前缀 |
|---|---|---|
| 1 | BFull、BFullAbs、BFirst、BPhase、BFft | `b_full_`、`b_phase_`、`b_fft_` |
| 2 | BOne、BOneAbs、TentE、TentAbs、BLong | `b_one_`、`b_tent_`、`b_long_` |
| 3 | BWhiteEach、BWhiteSum、BFullSmooth、BHighSmooth、TentWhite | `b_full_`、`b_tent_` |

- 四种分解均给出 `reconstruction_max_abs`（有符号模态加余项的重建最大绝对误差）、`residual_energy_fraction`（余项能量除以至少为 $\varepsilon$ 的输入能量）。模态并不要求正交，余项能量比没有强制上界。
- `full`、`one`、`long` 的 `iterations` 为所有尝试层实际筛分总次数，`extracted` 为成功层数，`degenerate` 表示不足三层。`stop` 记录分解终止原因，取足三层为 `mode_limit`。`m1_` 到 `m3_` 分别记录 `sifts`、`stop`、末次更新能量比 `ratio`、最后检查的极值数 `maxima` 和 `minima`、曾用的最大半径 `largest_radius`。未尝试层记 `not_run`，未更新的比值为 null。
- 层级 `stop` 为 `sift_limit` 才计入 `limit_modes`，至少一层触顶则 `sift_limit` 为真。第八或第十六次恰好收敛仍记 `tolerance`。有提取且所有尝试层均达到容差时 `converged` 为真。常量图或单筛版此项为 null。单筛版正常层记 `single_pass`。
- `b_fft_m{j}_max_abs` 和 `b_fft_max_abs` 记录各层与所有层的 FFT 往返最大绝对误差。`b_fft_response_max_abs` 记录 `BFft` 相对 `BFull` 的响应最大绝对误差。
- `b_phase_total_bins` 和 `b_phase_fallback_bins` 分别记录双边延拓谱的频点总数和弱源频点数，均按公共频率网格只计一次。`total_energy` 和 `fallback_energy` 是模态在所有频点和弱源频点的谱能量。`fallback_fraction` 先跨模态加总能量再相除，总能量为零则记零。`magnitude_max_abs` 和 `magnitude_max_rel` 是替换前后模态幅谱的最大绝对误差及以 $\max(|U_j|,\varepsilon)$ 为分母的最大相对误差。两项能量、两项幅谱误差另按 `b_phase_m{j}_` 保存，缺层记零。

[合成 CPU 测试](tests/test_operators.py) 检查原算法逐点复刻、成包与单名逐值一致、全谱独算、触顶语义、短边与缺模态，以及 2448×2048 图。重建、FFT 往返及响应最大绝对误差、相位替换最大相对幅度误差均按 $10^{-5}$ 检查。绝对谱幅误差随谱幅尺度变化，仅记录。此类测试不提供任务质量或 GPU 性能证据。
