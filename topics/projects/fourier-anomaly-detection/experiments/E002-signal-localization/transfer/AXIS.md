# 固定局部方向后，二倍相位失配还能改善定位吗

2026-12-26 · E002 迁移的条件候选 · [实现](axis.py) · [合成核验](tests/test_axis.py) · [H 的原读出](../harmonics/LOCAL.md)

**锁前假设（workspace-inference）。** 原 Harmonic 与各对照分别取六向最大值。因此，比较结果同时受读出和最终方向选择影响。若正常结构的弱方向偶有较大的相位失配，按共同幅度选择方向可能减少此类背景高响应。缺陷也可能恰好破坏原有的强方向，使真正异常的方向被舍弃。首轮迁移的分支证据决定是否启动。此处未接触实图，未进行 GPU 核验或质量判定。

## 唯一变化是如何合并六个方向

沿用 [H 单图实现](../harmonics/local.py) 与 [LogGabor 频率窗](../expansion/modes.py)。每次输入一张当前档的完整 FP32 RGB 图，按原式取去均值亮度，镜像延伸 32 像素，正交归一全平面 FFT。使用 complex64、波长 4 与 8 个当前档像素的复响应。六向为 0、30、60、90、120、150 度，按此顺序处理。每档独立计算。

令每向复响应为 \(z_4,z_8\)，幅度为 \(A_j=|z_j|\)。幅度严格大于 \(10^{-6}\) 时 \(u_j=z_j/A_j\)，否则取复单位 1。定义

\[
w_\theta(x)=\min(A_4,A_8)\,\mathbf{1}_{\min(A_4,A_8)>10^{-6}},
\qquad \theta_*(x)=\text{按原顺序首个使 } w_\theta(x) \text{ 最大的方向} .
\]

每个方向先独立计算原读出。令 \(b_p=u_8^p\overline{u_4}\)，取 \(8\le\lVert d\rVert_\infty\le16\) 的 864 个方环偏移。所有项都用同一个方向，边缘反射且不重复端点。令

\[
\mu_p(x)=\frac{\sum_d w_\theta(x+d)b_p(x+d)}{\max(10^{-6},\sum_d w_\theta(x+d))},\qquad
R_p(x)=w_\theta(x)\,[|\mu_p(x)|-\Re(b_p(x)\overline{\mu_p(x)})]_+ .
\]

输出像素仅取 \(\theta_*(x)\) 方向的读出。方环中邻居各自的最强方向不参与该中心的计算。全部权重为零时所有输出均为零。空环的相位与相干度响应为零，中心幅度按原值保留。常量图全部返回零。

| 输出 | 选定方向的值 | 对应的原读出 |
| --- | --- | --- |
| AxisPhase | \(R_2\) | Harmonic |
| AxisShift | 仅将 \(u_4\) 在裁后图向下、向右循环平移 \(\lfloor H/2\rfloor,\lfloor W/2\rfloor\) 像素，再算 \(R_2\)。中心与环的权重、方向均不移动 | HarmonicShift |
| AxisOne | \(R_1\) | HarmonicOne |
| AxisThree | \(R_3\) | HarmonicThree |
| AxisCoherent | \(w_\theta \lvert\mu_2\rvert\) | HarmonicCoherent |
| AxisWeight | \(w_\theta\) | HarmonicWeight |

## 判读和否证

- AxisPhase 与 Harmonic 的直接差异检验合并方式。每个新读出的逐像素值都应不超过对应原读出的六向最大值，图内排序和选窗覆盖却可以升降。AxisWeight 必须与 HarmonicWeight 逐位一致，作为实现核验，两者不能重复算作独立证据。
- AxisPhase 对 AxisWeight 检查相对共同幅度的增量，对 AxisCoherent 检查中心与邻域关系的增量。若未同时胜过这两项，不支持中心相位失配的独立贡献。若未同时胜过 AxisOne、AxisThree、AxisShift，不支持特定二倍关系与原位对应。滤波器通带重叠、低幅度失活、循环接缝和近同分换向都可能影响解释。
- 沿用 [E002 固定窗](../PLAN.md#window)，四档分开，原图 1% 热点、双窗名义合计 10%。同图背景高响应处的缺陷召回与双窗半域覆盖分别核对，报告完全漏窗及逐域双向变化。前者上升、覆盖未提高时，不主张定位改善。强对照、启动与统计门槛由外层方案冻结。无参考、无跨档融合、无按图路由。

## 接口与代价

`compute(names, q)` 接受非空、无重复且属于 `NAMES` 的名称和 `Spectral` 查询，按请求顺序返回连续、非负的 FP32 H×W 热图字典。禁用自动混精，CPU 库单线程。非恒定输入一次正变换、十二次逆变换。逐方向流式更新最强幅度和同一掩码下的各输出，无须存储六向堆叠。设 \(P=(H+64)(W+64)\)，\(k\) 为请求读出数。时间为 \(O(P\log P+kHW)\)，张量空间为 \(O(P+kHW)\)，另计 FFT 工作区。未请求 AxisWeight 时另需一个 FP32 最强幅度平面，方向更新用一个布尔平面。实际设备峰值与速度待核。

**CPU 合成核验（local-measurement）。** 在 E002 目录用 gpu39 独立 Python 环境，清空可见 GPU，单线程，E001_RUN 与 E002_RUN 指向临时空目录，禁用字节码与 pytest 缓存。下列两套合成测试合计 24 项通过。核对了六向堆叠后按幅度取首个极大方向、与原法的逐像素关系、独立和打包调用、同幅异相并列、弱幅度门槛、空环、反射小图及常量输入。原 H 测试另含双精度频谱和方环核验。正式执行前仍须在目标后端复核。

```bash
/home/zengzx/vtc-envs/fad-e002-gpu39/bin/python -B -m pytest -p no:cacheprovider \
    --import-mode=importlib -q transfer/tests/test_axis.py harmonics/tests/test_local_harmonics.py
```
