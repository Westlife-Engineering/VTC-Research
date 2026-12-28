# A10e · 已知输入、隐藏标签时，哪些候选梯度在真概率处抵消？

2026-12-28 · gpu41 · Tier 3 仅 CPU。[A10 代理梯度](NULL-GRADIENT.md) · [逐类统计的口径](GRADIENT-SEMANTIC.md) · [合成测试](../tests/test_gradient_stationary.py)

**workspace-inference**　若只在阴性题上均分空项判别梯度，零点要求具体项条件分布相对均匀分布的偏移放大到真值偏移的 \(1/a\) 倍。这里 \(a\) 是给定输入的真实非空概率。放大后可能出现负分量，因而不存在能让所有期望导数同时为零的预测。匹配阴性范数会进一步收紧条件。只均分阳性题则向均匀收缩。两侧一起均分与原 CE 都保留真概率零点。

## 固定同一输入求期望

以下推导和算例均为 **workspace-inference**。固定一问及模型所见的输入 \(x\)，包括视觉token、题面和选项顺序。令 \(z\) 表示非空，\(a=P(z=1\mid x)\)，\(r_j=P(y=j\mid z=1,x)\)。模型在空项和 \(C\) 个具体项上给出 \((1-p,pq)\)，\(u_j=1/C\)。先取 \(0<a<1\)，把每个候选分数当独立自由变量。有限分数要求 \(0<p<1\) 且所有 \(q_j>0\)，反过来取联合概率的对数即可，允许整体平移。

把空项判别梯度分给具体项的向量在阴性、阳性时分别写作 \(w_0,w_1\)。沿用 A10 的停止梯度操作，保留非空题的条件项。按所有可能标签加权，具体项与空项的期望反传量为

\[
G=(1-a)p w_0+a(p-1) w_1+a(q-r),\qquad G_0=-\mathbf 1^\top G.
\]

原 CE 用 \((q,q)\)，negative 用 \((u,q)\)，positive 用 \((q,u)\)，both 用 \((u,u)\)。这四种均有 \(G_0=a-p\)。因此先令 \(p=a\)，再解 \(G/a=(1-a)(w_0-w_1)+q-r=0\)。记 \(d=r-u\)，\(b=1-C\min_j r_j\)。

|规则|真值 \((a,r)\) 处的 \(G/[a(1-a)]\)|零点要求的 \(q\)|有限零点条件|
|---|---|---|---|
|CE|0|\(r\)|全部 \(r_j>0\)|
|negative|\(-d\)|\(u+d/a\)|\(a>b\)|
|positive|\(d\)|\(u+d/(2-a)\)|总有|
|both|0|\(r\)|全部 \(r_j>0\)|

对 \(r_j<1/C\) 的项，negative 在真值处仍有正导数，负梯度会降低该分数。它要求 \(q_j-r_j=-(1-a)(1/C-r_j)/a\)，positive 的反向偏移则为 \((1-a)(1/C-r_j)/(2-a)\)。当两解均可行，前者绝对偏移是后者的 \((2-a)/a\) 倍。两者都保留具体项内部排序，不能从偏移直接推出答对率变化。这里的稀有程度取决于同一输入下的 \(r_j\)，不能把 A10c 跨输入的类别频率直接代入。

## 匹配阴性范数也会改变非空概率

matched_negative 取 \(w_0=\alpha(q)u, w_1=q\)，其中 \(\alpha(q)=\sqrt{1+\|q-u\|^2/(1+1/C)}\)。在真值处 \(G/[a(1-a)]=\alpha(r)u-r\)，空项也残留 \(a(1-a)(1-\alpha(r))\)。零点需同时满足

\[
p[a+(1-a)\alpha(q)]=a,\qquad p(q-u)=d.
\]

第一式来自空项，第二式来自对具体项减去分量均值。令 \(D=\|d\|^2/(1+1/C)\)，代入 \(q=u+d/p\) 得

\[
a p+(1-a)\sqrt{p^2+D}=a.
\]

左侧在 \(p\ge0\) 严格递增。由于所有 \(q_j>0\) 等价于 \(p>b\)，且左侧在 1 处大于 \(a\)，故**有限分数对应的概率零点存在且唯一**的充要条件为

\[
a>\frac{\sqrt{b^2+D}}{1-b+\sqrt{b^2+D}}.
\]

若 \(0<b<1\)，阈值严格高于 negative 的 \(b\)。可行时 \(p<a\)，条件分布的放大倍数 \(1/p\) 更大。若 \(r=u\)，五种规则都在 \((a,u)\) 抵消。

**反例**　取 \(C=2,a=0.5,r=(0.74,0.26)\)。negative 仍可取 \(q=(0.98,0.02)\)。匹配后 \(D=0.0768\)，唯一可能的 \(p=(1-D)/2=0.4616\)，低于 \(b=0.48\)，要求第二项概率为负。匹配逐题范数不能恢复真值零点。

**边界**　两条严格阈值在取等时只给出含零分量的极限解，低于阈值则连概率闭包中也无解。若有 \(r_j=0\)，CE 与 both 只能逼近真值，positive 有内点但给该项正质量，两个仅改阴性的规则无解。另看完全可分的非空判别，\(a=0\) 时五种都要求 \(p\to0\)，\(r\) 无定义、\(q\) 任意。\(a=1\) 时都要求 \(p\to1,q\to r\)。两端均无有限零点。

## 两侧使用同一向量时，二阶矩怎样变化？

仍取 \(0<a<1\)。若两侧共用依赖 \((x,p,q)\) 而不依赖标签的概率向量 \(w\)，则 \(G=(p-a)w+a(q-r)\)。在真值处，单题反传向量可写成 \((a-z)(-1,w)+z(0,r-e_y)\)。后一项在给定非空时均值为零，交叉项期望消失。含空项的期望平方范数等于协方差的迹

\[
M(w)=a(1-a)(1+\|w\|^2)+a(1-\|r\|^2).
\]

因此相对原 CE，降低该量当且仅当 \(\|w\|<\|r\|\)。均匀向量使其最小，减少 \(a(1-a)\|r-u\|^2\)。这一结论限于真值处的候选空间。若一个共享参数对三项分数的导数为 \((0.8,1,0)\)，\(a=0.5,r=(0.8,0.2)\)，原 CE 的空项判别分量投影恰为零，both 反而使该参数梯度的二阶矩增加 \(0.5^2(0.8-0.5)^2=0.0225\)。

这里的校准仅指真实条件概率能否让期望反传量为零。代理向量甚至未必是某个标量目标的梯度。例如 both 下，\(G_0\) 对具体分数 \(s_j\) 的偏导为 \(-p(1-p)q_j\)，\(G_j\) 对空项分数 \(s_0\) 的偏导为 \(-p(1-p)u_j\)，两者一般不同。共享 Adapter 还会跨输入、跨题累积投影，不能据此断言参数无驻点、训练收敛、真实网络失准或效果升降。

## 合成复核

**local-measurement**　2026-12-28 11:50 UTC，gpu41 CPU 34–35，GPU 用量 0。[工作树](https://github.com/Westlife-Engineering/VTC-Research) HEAD `67c791f3f5a24d0a0986d26682d841d947ef2040`。未提交的 [lt/null_gradient.py](../lt/null_gradient.py) 中 `correction` 所在文件 SHA-256 为 `64e80d0f4426198096499e5bf3c0ef299f506d8532685dbd9d775b3de206b6b4`，[测试文件](../tests/test_gradient_stationary.py) SHA-256 为 `b2c66d310981a732a3eb311bd006bdd93113aa287c8f600ad3f54350b64c3800`。

在 E001 目录运行。用 FP64 枚举空项和所有具体真值，对原 CE 加实际修正函数做自动微分，再按真实概率加权。随机算例固定种子 41，涵盖 1、2、4、8 个具体项。另验内点、阈值两侧和取等、端点极限、二阶矩及投影反例。零概率用 \(10^{-13}\) 从内部逼近，向量核对绝对容限 \(2\times10^{-12}\)。自检未读取真实数据、权重或逐题预测。命令及原始输出内嵌如下。

```bash
source ./env.sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 taskset -c 34-35 timeout 300 "$LT_PY" -B -m unittest discover -s tests -p test_gradient_stationary.py -v
```

```text
test_boundary_limits (test_gradient_stationary.Stationary) ... ok
test_expected_gradients (test_gradient_stationary.Stationary) ... ok
test_feasibility_thresholds (test_gradient_stationary.Stationary) ... ok
test_internal_roots (test_gradient_stationary.Stationary) ... ok
test_second_moment_and_projection (test_gradient_stationary.Stationary) ... ok

----------------------------------------------------------------------
Ran 5 tests in 0.251s

OK
```
