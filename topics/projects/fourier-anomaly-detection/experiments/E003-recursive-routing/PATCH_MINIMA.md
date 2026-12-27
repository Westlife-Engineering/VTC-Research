# R09 按参考图保留最近匹配

[实现](patch_minima.py) · [合成测试](test_patch_minima.py) · [Fields](frontend.py) · [merger 检索](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/router.py) · [中层检索](../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007/features.py)

## 接口

调用方把查询和参考图恢复成相同的光栅格序。中层每格四行相邻，格内沿用原来的子格顺序。每张参考图的行必须连续，依次按原库顺序拼接。查询和库均为同设备原始 BF16，输出留在该设备，为 FP32。

| 函数 | 查询形状 | 参考库形状 | 夹紧前的最大余弦相似度 |
|---|---|---|---|
| `merger(q, ref)` | 576 × 3584 | (n × 576) × 3584 | n × 576 |
| `patches(q, ref)` | 2304 × 1280 | (n × 2304) × 1280 | n × 2304 |

`x[j, i]` 是查询行 i 与参考图 j 的**全部行**的最大相似度。图号从 0 开始，指传入 ref 的图位置。函数不读标签、路径、缓存或模型状态。例中 `subset` 为原库图号序列，`probe` 为用作查询的支持图号。

```python
import patch_minima as pm

m = pm.merger(q_merger, ref_merger)
p = pm.patches(q16, ref16)
a = pm.pool(m)                       # Fields.a
layer16 = pm.pool(p)                 # Fields.layer(16)
s = pm.template(p)                   # 第 0 张图对应的模板相似度
ids = [int(j) for j in subset if j != probe]
loo_a = pm.pool(m, ids)
loo_16 = pm.pool(p, ids)
loo_s = pm.template(p, ids[0])       # 仅当子库首图用作模板时
```

`pool(x, indices=None)` 默认用全库。显式子集须为一维非空、无重复、未越界的整数图号，支持列表、元组和整数张量。图号在 CPU 校验，传设备上的图号会产生额外同步。留一时必须删除整张查询图。输入若已是物理子库，则图号也须重映射到该子库内的位置。`template(x, index=0)` 只接受中层结果，显式图号不受之前的 pool 调用影响。

## 归约顺序与范围

1. 用 E007 的 `normalize` 按行转 FP32 并归一化，检索中关闭 autocast。沿用调用方的矩阵乘法精度设置。merger 按 `bank.router._similarities` 的 2048 行分块，跨块参考图的两段在乘法之后取最大。例如第 3 张图跨过 2048，前段 320 行，后段 256 行。中层按 `e007.features.patch_scores` 对原始 BF16 的路径每 4608 行归一化和相乘。`Fields.layer` 会先归一化整库，再执行同样的分块乘法。
2. 对每个查询行 i，先取所选参考图的最大值，再算 `d[i] = 1 - clamp(max_j x[j,i], -1, 1)`。merger 直接返回距离。中层返回每四个相邻 d 的最大值。不同子格的最佳匹配可以来自不同参考图。若先把同一参考图内四个距离归约成格分数，再跨图取最小，会错误要求四个子格共享一张最佳参考图。
3. 模板取单张指定参考图每四个查询行的最大相似度，最后夹紧到 [−1,1]。三种输出均为 576 个 FP32 值。逐图最大值无法恢复近邻行号或前十近邻残差。

对同一组已算出的相似度，子集归约精确。物理删图后重新分块可能改变 GEMM 宽度和浮点舍入。在目标设备沿用相同精度配置，分别与全库及物理子库的 Fields 核验后，才能判定是否逐值相同。复用全库结果只适合离线分析，不能据此报告缩库时延或传输节省。

## 载荷估计

下表为 estimate，按每个 BF16 两字节、FP32 四字节和 n = 32 计算。每一项均为单张查询、单个信号的张量字节数。

| 项目 | merger | 单个中层 |
|---|---:|---:|
| 原始参考库 | 132120576 | 188743680 |
| 归一化查询 | 8257536 | 11796480 |
| 最大归一化参考块 | 29360128 | 23592960 |
| 最大相似度矩阵块 | 4718592 | 42467328 |
| 逐图输出 | 73728 | 294912 |

每次调用遍历一次参考库，32 图时 merger 有 9 次矩阵乘法，每个中层有 16 次。逐图输出为每张参考图每个查询行四字节，合计 merger 加三层为 958464 字节。函数不保留整库 FP32 副本或全部相似度块。归一化临时张量、算子工作区、显存分配器和显式子集的索引副本另计。表中数值不代表实测峰值或实际主机传输量。

## CPU 复核

在 E003 目录执行。共享锁与计时任务互斥。

```bash
(
  source env.sh
  exec 8< "$R/locks/timing.lock"
  flock -s -w 300 8
  taskset -c 56-59 "$PY" -B test_patch_minima.py -v
  sha256sum patch_minima.py test_patch_minima.py
)
```

2026-12-26，gpu41 CPU，基线 `97e377afaa98635fcd0a0c9694c2cdb6bda0baeb` 加 E003 工作树实现。7 项合成测试通过。测试将完整相似度矩阵重新按参考图拆分，零容差核对逐图输出。另用 Fields 对照 8 图 merger、3 图中层、完整库、整图留出、重排后的模板，覆盖负相似度、夹紧、不同子格分别命中不同参考图和非法输入。仅复核合成张量，未运行模型、真实支持库、GPU 或计时。测试结果由终端直接输出，无独立日志文件。

| 文件 | SHA-256 |
|---|---|
| patch_minima.py | `ada4af8e43dd265109a505da89754845736db1e7a7806ec5a19e43cd542c88a1` |
| test_patch_minima.py | `652e30071f0aa6602ef6a12a35d8d9914dc43cc31fd6d5227113578e26b74ebe` |
