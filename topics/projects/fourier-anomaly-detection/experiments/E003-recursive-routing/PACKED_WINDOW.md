# R138　把视觉塔的局部注意力拆成完整窗口

Tier 2 静态实现。尚未运行测试、模型、设备或测速。只支持单图 672×672、BF16、关闭 TF32、外部 RoPE 的既有视觉塔。按图用 [R126](MASK_REUSE.md) 的 reuse 作为稠密对照。改变 SDPA 输入形状可能影响数值、临时内存、后端选择和耗时，须在相同输入上分别核验。

## 调用

```python
import packed_window as pw

source = pw.preflight(host)
with pw.packed_mode(host, audit=True) as receipt:
    prompt = prepare(host, image, edge=672, check=True)
pw.check_receipt(receipt, audit=True)
```

在计时前对实际模型调用一次 `preflight`，返回值与 [mask_reuse.preflight](mask_reuse.py) 完全相同。沿用 Transformers 4.49.0 模型源码 SHA256、设备、类型、线性权重与注意力实例核查。返回的 edges 属于 R126 的预检记录，本路径只接收 2,304 个 patch。上层须保证 672 方图、单请求、eval、推理模式及开启 Python 断言。计时用 `audit=False` 并将上下文进入和退出计入请求。每次恰好一次完整视觉塔调用，退出成功后才读取回执。保留外层已有的中层输出钩子，禁止同实例并发或与 R126 嵌套。

## 数据路径

1. 沿用 R126 的边界读取、逐层校验、32 个实例方法临时绑定及请求结束清理。局部和全图各首次从实际 int32 cu 取一次主机列表，分别核对 0 至 2,304 每隔 64 的边界及整图首尾。后续同类层要求同一张量实例。正式路径不额外读回网格内容或设备数值。审计还核对真实 grid 为 `[[1,48,48]]`、cu 内容未被原地修改、输入和注意力结果有限。
2. 全图层 7、15、23、31 按零起始编号，直接调用 R126 reuse 的原实现。其余 28 层沿用相同 QKV 线性投影、分头、旋转与转置。视觉塔已将 patch 排列成 36 个连续窗口。对 Q、K、V 各自将 `[h,64*w+p,d]` 放到 `[16*w+h,p,d]`，实际张量从 `[16,2304,80]` 变成 `[576,64,80]`。每层仅调用一次三维 SDPA，使用全真布尔掩码及 `dropout_p=0.0`。输出先按窗口和窗内 patch 恢复原顺序，再按原头顺序组成 1,280 维输入并执行原投影。模型自己的窗口逆置和 merger 保持原样。
3. 每请求复用一份 `[1,64,64]` 局部掩码和一份 `[1,2304,2304]` 全图掩码。两份合计 5,312,512 个逻辑字节。这个数不含打包拷贝、SDPA 临时区、审计副本或分配器额外占用。塔结束释放本次请求中保留的张量。正常与异常退出均撤销实例覆盖、钩子、审计观察器和作用域标志。没有全局改写算子或注意力类。

## 审计和回执

`check_receipt(receipt, audit=False)` 用纯 CPU 结构检查，通过返回 True。基础字段含 mode=packed、edge、patch_rows、layers、global_blocks、local_cu、global_cu、local_calls、global_calls、source_sha 及 mask_builds、mask_shape、mask_bytes_each、mask_bytes_built、mask_bytes_retained。形状与单张字节数分别按 local、global 存放。审计字段仅在 `audit=True` 存在。

- 线程作用域的 TorchFunctionMode 核对真实 SDPA 入参与调用顺序。逐层按实际 cu 切片、连接每个窗的完整头组，逐字节对照打包 QKV。独立按 16 头一组切开结果、沿 patch 维连接，核对还原输出及投影输入。全图层复用原检查。要求 verified_calls 为 32。出现无预期的 SDPA、顺序变化、错误掩码、非有限或字节身份失败时拒收。
- 局部层另对本层同一组旋转后 Q、K 和原 V 执行一次 R126 稠密 SDPA，使用真实 cu 构造的块对角掩码并逐层与二维窗口标签独立核同。只作对照，结果不回流模型。dense_checks 为 28。mask_sha 是两种正式掩码的逻辑字节摘要，dense_local_sha 另记审计稠密掩码。visible 按单头整幅图的允许位置对计数，local 为 147,456，global 为 5,308,416。
- drift 中每条按局部零起始层号 layer 排列。packed_shape 与 restored_shape 分别为 `[576,64,80]` 和 `[16,2304,80]`。记录投影前的 max_abs 最大绝对误差、max_abs_ref 参考绝对最大值、l2_relative 为全张量差的 L2 范数除以参考 L2 范数与 1e−30 的较大值、finite 为真、n_changed 为数值不同的标量数。顶层比较还原输出与同输入稠密输出，FP64 计算差和范数。正负零按数值相同处理，布局还原检查仍核原始字节。
- 第 0 与 30 层另将全部 36 窗口分别切出，直接按 FP64 的 `softmax(Q @ K.T / sqrt(80)) @ V` 计算参考，无 SDPA。packed_fp64、dense_fp64 记录两条路径对该参考的同五项量，其他层这两个字段均为空值。fp64_checks 为 2。CPU 检查层号、尺寸、掩码摘要、指标范围、计数与零差一致性。允许有限数值漂移，具体限值留给上层预登记。

这些比较使用打包塔当前层已收到的输入。它们不能量化两个独立视觉塔从首层累积的漂移。上层仍须在同图核最终视觉行、中层读数、门、动作、位置和语言读出。保持三维接口也不能保证底层始终选择同一内核。

[合成测试](test_packed_window.py) 覆盖正式维度下的非连续输入与窗口索引、均匀注意力真值、CPU 小宽度四窗口 32 层替身、额外调用、边界损坏、错误头序、回执损坏、跨图隔离与异常回滚。测试入口 `"$PY" -B -m unittest test_packed_window` 尚未执行（unverified）。
