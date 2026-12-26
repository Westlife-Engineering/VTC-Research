# 同一模型格内的亮度频带与定位重排

**问题。** 在同档查询的完整 14×14 像素块上，亮度高频占比能否为模型异常分数提供位置证据？固定每图有效分数的完整集合及其重复次数，只更改分数落在哪一格。定义与判断依据为 `workspace-inference`。这是独立开发诊断，与仅接收分数格的 [Z](../postmap/OPERATORS.md) 分开。四档分别比较，禁止跨档挑选、根据标签选择算子或重写冻结结果。

## 输入和可用信息

[transform(grid, valid, rgb)](operators.py#L108) 只接收三个内存数组，输出以 [SPECS](operators.py#L32) 为序的九张同形 FP32 分数图和 JSON 标量诊断。外层负责匿名配对和来源校验。算子不访问文件、类别、真实标签、掩码或其他图。运行时只用 CPU 单线程。

- `grid` 是 [E001 §4.2](../../E001-resolution-sensitivity/PLAN.md#L65) 封存的 `{arm}.M.ref.16` 二维 FP32 网格。有效值必须有限且在 $[0,2]$ 内。该分数使用固定 M 正常参考，与所有有效参考格匹配。参考与查询格数可以不同。模型的上下文范围可以跨过 14 像素的格边。
- `rgb` 是同一张查询图同档的有效区域，形状 `[3,h,w]`，FP32、RGB 顺序、范围 $[0,1]$。不含模型补边。`valid` 为与网格同形的布尔矩阵，必须恰为左上起 $\lceil h/14\rceil\times\lceil w/14\rceil$ 的有效矩形，见 [有效几何](../postmap/OPERATORS.md#输入与还原)。任意相交都有效。全补边格一律输出零。
- 只重排左上起 $\lfloor h/14\rfloor\times\lfloor w/14\rfloor$ 的完整格，部分格逐位保留原分，部分格内 RGB 不参与任何计算。平滑和锐化沿用 Z 的有效邻域，可以读相邻部分格的原分。没有完整格或只有一格时，九法均保留原位置。

## 频率与空间对照

[块内计算](operators.py#L65) 沿用 [Q09 的高频判据](../signalops/spectral.py#L221)，将边长改为 14、步长改为 14，不做重叠平均。每格亮度 $Y=0.299R+0.587G+0.114B$。对去均值的 $Y$ 做二维正交 DCT-II，令 $E_{uv}=C_{uv}^2$，$u,v=0,\ldots,13$。DC 项置零。定义

$$
T=\sum_{u,v}E_{uv},\quad H=\sum_{u+v\ge 7}E_{uv},\quad
F=H/(T+10^{-6}),\quad
G=\frac{\sum(\Delta_xY)^2+\sum(\Delta_yY)^2}{T+10^{-6}} .
$$

$T$ 是未除像素数的总 AC 能量，按 Parseval 等于块内离差平方和。$G$ 仅取格内相邻像素的一阶前向差，横、纵各 $14\times13$ 对。它等于将每个 DCT 项按 $4\sin^2(\pi u/28)+4\sin^2(\pi v/28)$ 加权求和，再除以同一分母。因此与 $G$ 比较可检验硬频带划分相对普通梯度加权的增量。梯度比允许大于 1。

195 个 AC 项里有 168 个高频项。DCT 系数为实数，打乱时不作 Fourier 共轭配对。将高频布尔掩码按行展平，保留第 0 项为假，对剩余 195 个**标签**执行一次 `np.random.Generator(np.random.PCG64(42)).permutation`，按原顺序填回。所有图和四档共用同一掩码。新掩码与原高频带共享 142 项，各自独有 26 项。重排后 14×14 掩码按行转为 uint8 的 SHA-256 为 `2e6edae5365f3b3ca5898407e1dada36fdb7a9dfb13ffa7b8ffc4b73e4a6f18e`。一次乱带是固定对照，不能估计随机化分布。

## 九种读出

设 $R$ 是原分，$S$ 是以当前格为中心、含自身的 3×3 有效均值，复用 [Z 的局部计算](../postmap/operators.py#L38)。$r$ 为当前图完整格内的两倍中秩，最小单值秩为 2，同分组共用整数秩。联合读出用 $r(R)+r(A)$，两个分量固定等权。以下为排序键中的信号 $A$。

| 方法 | 排序输入 | 可核查的因素 |
|---|---|---|
| `Raw` | 原分原位 | 统一基准 |
| `DctJoin` | 联合 $F$ | 主假设，与其余八法逐一配对 |
| `DctOnly` | 仅 $r(F)$ 作首键 | 模型位置秩的附加作用 |
| `TotalJoin` | 联合 $T$ | 普通亮度离差 |
| `GradJoin` | 联合 $G$ | 同块能量归一化后的梯度 |
| `Smooth` | 联合 $S$ | 仅模型分数的局部平滑 |
| `Sharpen` | 联合 $2R-S$，允许有符号，排序前不截断 | 仅模型分数的局部锐化 |
| `RotateJoin` | 联合完整格矩形旋转 180° 后的 $F$ | 同一图、同一频率分布下的位置错配 |
| `ShuffleJoin` | 联合乱带能量除以 $T+10^{-6}$ | 保持频点数量、更换频带成员 |

[重排实现](operators.py#L96) 按首键升序、原分升序、格位置行优先升序排列完整格，再逐个填入这些格原有分数的稳定升序序列。并列时优先保留原有次序。无信息的常量辅助图不会重排原分。`DctOnly` 仍依赖原分的分布、同分决策、部分格和模型参考，不能视作纯前端方法。`Smooth` 与 `Sharpen` 也遵守相同重排规则，数值有别于直接输出 Z 的平滑图。

**守恒检查。** 每图每法在所有有效格逐项比较按 uint32 位型排序的原分和输出，保留重复值和正负零。有效格最高任意固定数量的有序值逐位不变。门控建议复用同一份 Raw 图分，避免分别用分区算法后无序累加引入 FP32 末位差。此性质只适用于网格，双线性还原会改变原图像素分布。全部方法沿用同一窗口数量、面积和并列规则。另核对不插值的格内常值投影，判断收益是否依赖还原方式。

## 数值边界和解释限制

- 正交变换矩阵按解析式算好后一次舍入到 FP32。图像计算为 FP32，排序用整数。去均值前先减格内左上角，避免常量产生虚假 AC。频带外置零后用与总能量相同的加法顺序，防止跳过频点导致子集能量因舍入超过总量。零能量块的比例为零，低能量块不删除。
- `valid, invalid, full, partial` 分别为有效、全补边、完整、部分格数。`zero_ac, low_ac` 分别统计 $T=0$、$T\le10^{-6}$ 的完整格。`dct_levels` 是完整格中 $F$ 的不同值数，`rotate_equal` 是旋转前后比例相等的格数，`shuffle_overlap` 是两种频带共享项数。`方法名_key_levels` 为完整格中首键的不同值数。`_levels, _moved, _reversed, _split, _merged` 沿用 [Z 的有效格诊断](../postmap/operators.py#L110)。分数集合相同仍可能有原同分组被拆开、不同分组被合并。
- 高占比可能来自噪声、压缩、降采样边缘或正常纹理。每格 14 个当前档像素对应的原图尺度随图形和档位变化。旋转可能保留中心或对称重复位置。若普通梯度、离差、平滑、锐化、错位或乱带可以解释变化，不将增量归因于同格特定高频。封存后再关联 GT。仅报告开发组，模型与像素前端的权限和成本分列。

## 单线程合成复核

2026-12-26，gpu41 主机 CPU，Python 3.10.18、NumPy 1.24.4、SciPy 1.10.1。以下命令从 E002 目录运行 [合成测试](tests/test_operators.py)，20 项通过（`local-measurement`）。逐一核对所有 195 个 AC 模式及 DC、两种分带的纯带混合、独立 SciPy DCT 与空间梯度、穷举中秩和并列规则、部分格与无效位、常量与边界、位型守恒。测试不需要真实输入。

```bash
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$HOME/vtc-envs/fad-e001/deps"
"$HOME/vtc-envs/block-local-official/s2prune/bin/python" -B -m pytest -q -p no:cacheprovider regrid/tests/test_operators.py
```
