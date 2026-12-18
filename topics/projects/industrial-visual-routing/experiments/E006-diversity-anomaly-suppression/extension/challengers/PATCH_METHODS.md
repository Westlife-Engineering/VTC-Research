# 第 16 块 patch 选点对照

这些对照使用 E006 的同一张查询图和同一产品正常库。调用 `patch_routes.select(q, bank)`，`q` 是恢复空间顺序的 `[2304,1280]` BF16 原始第 16 块输出，每个 merger 格对应连续四行。`bank` 是 `[B×2304,1280]` FP32 已单位化正常库，按冻结参考图顺序和格序排列。两张量位于同一 CPU 或 CUDA 设备。模块关闭 autocast，要求调用环境的 FP32 matmul 为 `highest` 且 CUDA TF32 禁用。

返回 `(orders, maps, trace)`。`orders[arm]` 为降分选出的 192 个 `np.int64` 原格号，同分取较小格号。进入语言模型前按原格号升序排列。`maps[arm]` 为用于排序的 576 个 `np.float32` 分数。`trace` 含库中图数、最近正常图的零基序号与中心余弦、平方 L2 温度、温度是否触底，以及各分块存在跨 top-5 边界并列的查询行次数。图像预处理、视觉塔、提示、原始 merger 行与位置、语言模型读出及每臂校准由原实验或其追加执行器控制。[原实验](../../PLAN.md) · [追加设计](../PLAN.md)

## 七个排序分数

对 patch $p$，$a_p$ 为到整库最相似 patch 的余弦距离，$r_p(j)$ 为它与正常图 $j$ 中任意 patch 的最大余弦。记 $M_g(u)=\max_{p\in g}u_p$，$j_0$ 是库中第一张图。对每张图平均全部 2,304 个单位 patch 向量，再将中心单位化，取与查询图中心余弦最高的库内图 $j_*$。同分取较早的库内图。零中心经原归一化下限得到零向量。

| 配置 | 用于格 $g$ 的分数 |
|---|---|
| `AN16` | $M_g(a)$ |
| `AP192` | $M_g(a)[0.5+0.5M_g(r(j_0))]$ |
| `PA_mean5` | $M_g(\lVert q_p-\frac15\sum_{m\in N_5(p)}m\rVert_2)[0.5+0.5M_g(r(j_0))]$ |
| `PA_soft5` | $M_g(\lVert q_p-\sum_{m\in N_5(p)}w_{pm}m\rVert_2)[0.5+0.5M_g(r(j_0))]$ |
| `PA_image` | $M_g(a)[0.5+0.5M_g(r(j_*))]$ |
| `PA_patch` | $M_g(a_p[0.5+0.5r_p(j_0)])$ |
| `PA_local` | $M_g(a_p[0.5+0.5r_p(j_*)])$ |

`PA_image` 保持整库异常分，只替换 AP192 的参考图。`PA_patch` 保持首参考图，把乘法提前到同一个 patch 上。`PA_local` 同时使用这两个改动，参考图内部仍在整图检索。可通过 `AP192 → PA_image` 与 `PA_patch → PA_local` 比较换参考图，也可通过 `AP192 → PA_patch` 与 `PA_image → PA_local` 比较乘法位置。AnoPrune 原论文先分别取两个格内最大值，主实验还包括参考图输入和动态预算。SPADE 为先检索整图参照再做局部对应提供了先例，这里的做法仅把最近整图用于 AP 的相似度乘子。[AnoPrune v1 §3.3 式 1–2](https://arxiv.org/html/2612.05432v1#S3.SS3) · [SPADE arXiv:2005.02357v3，PDF 第 5–6 页 §§3.2–3.4](https://arxiv.org/pdf/2005.02357v3#page=5)

两条质心路径共用同一批全库最近 5 个 patch，允许来自同一参考图。质心保留在原线性空间。`PA_soft5` 用 FP32 的真实平方 L2 距离 $d^2_{pm}=\lVert q_p-m\rVert_2^2$，按 $w_{pm}=\operatorname{softmax}_{m}(-d^2_{pm}/\tau)$ 加权。$\tau$ 取 512 个查询 patch 对应的 2,560 个距离的 `torch.median`，下限为 $10^{-8}$。用独立 CPU `torch.Generator` 的种子 42 固定抽样位置，保持调用方的 RNG 状态。官方 ProCon 同样使用 512 个位置、平方 L2 中位数和该下限。官方实现以 `cdist` 重新检索并使用当前设备的随机置换，本适配在 E006 稳定余弦近邻上计算实际平方 L2，复用单次检索。原作还使用 DINOv2 与多层多库共识，本适配固定 Qwen 第 16 块和单库。[ProCon arXiv:2607.04894v1，Soft Projection and Auto Temperature](https://arxiv.org/html/2607.04894v1#Sx7.SSx4) · [官方固定实现 `auto_tau`、`soft_projection_bank`](https://github.com/jw-chae/Procon/blob/2af181a543a21c7b34fe13b71b7a9a0246dfd1eb/procon/consensus/soft_projection.py#L24-L72)

## 数值回归与预算

保持 E006 的 FP32 `q @ b.T`、2,304 个查询行和每块至多 4,608 个参考行。原端点先对未截断余弦取最大，再截断并变成距离或参考权重。最近五个 patch 按截断后 FP32 余弦距离排序，同分取较小的全库行号。每块取前六个以检查第五、六位是否并列，只在跨边界并列的行上重新取最小索引。块间仅对至多十个候选进行稳定归并。`AN16` 和 `AP192` 的映射与选序同原函数逐项对拍，新臂也与独立完整矩阵和稳定全排序的合成参考对拍。[原 `patch_scores`](../../features6.py#L115) · [原 `AN16`、`AP192`](../../routes.py#L426) · [合成 CPU 测试](test_patch_routes.py)

七臂共用一次正常库检索。每张图的矩阵乘约需 $13.59 B$ GFLOP，与同库的 `AN16`、`AP192` 原检索相同。增量来自参考中心、块内 top-5、从库取回五邻居以及两个质心残差。正常库和查询特征已经在调用设备上。最大单个相似度矩阵约 40.5 MiB，全部选中近邻约 56.25 MiB。按张量尺寸估算，编排中的额外计算张量峰值低于 0.17 GiB，另计调用器常驻张量和后端工作区。CUDA 峰值与速度有待同卡测量。若两条锚点复用既有读出，正式评估每图增加 5 次 192 行语言模型读出。

合成 CPU 计时从 BF16 查询块和已单位化 FP32 库开始。gpu41 单核、Torch 单线程、每档计时两次，单位为秒／图。

| 参考图数 | 原 `patch_scores` | 七臂完整选点 |
|---:|---:|---:|
| 1 | 0.195–0.200 | 0.310–0.327 |
| 3 | 0.555–0.562 | 0.721–0.728 |
| 12 | 2.233–2.245 | 2.571–2.578 |
| 32 | 5.937–5.948 | 6.651–6.713 |

计时未包含图像编码、正常库构建或语言模型读出。CPU 合成结果只描述 CPU 路径。
