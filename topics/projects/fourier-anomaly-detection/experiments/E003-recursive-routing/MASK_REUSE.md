# R126　视觉窗口边界和稠密掩码的请求内复用

Tier 2 静态实现。单图输入，未执行测试、模型或计时。假设为 workspace-inference。固定图像处理、模型与完整读出时，消除 Python 切片对设备标量的逐窗访问，或消除同一请求重复建掩码的工作，可能减少等待。节省幅度与是否影响其他流的重叠均需实测。

## 接入

```python
import mask_reuse as mr

source = mr.preflight(host)
with mr.mask_mode(host, "bounds", audit=False) as info:
    p, order, trace = route.route(host, rgb, 192)
# info is now complete. The normal compaction and scoring still follow.
```

每个进程在计时外、模型加载后调用一次 `preflight`。上例只示意已有 R94 入口。其他路径也必须在上下文里完成一次完整的 `host.vi(...)`。读出、同步和上传边界沿原协议。不要在同一上下文额外重跑视觉塔。计时中 native 直接走原无钩子入口，另外的 native 审计使用上面的上下文和 `audit=True`。启用断言，只支持同一模型一次处理一图，禁止嵌套或并发调用。

静态核对本机 `~/vtc-envs/block-local-official/s2prune/lib/python3.10/site-packages/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py`，版本 4.49.0，SHA256 为 `076a9b98955abe003ad90f9240372996bbc72d9f24e303346f23b77735106cd7`。定位到 `apply_rotary_pos_emb_vision`、`Qwen2_5_VLVisionSdpaAttention.forward`、`Qwen2_5_VLVisionBlock.forward` 及 `Qwen2_5_VisionTransformerPretrainedModel.get_window_index/forward`。首次静态源码核对后只缓存源模块及原始方法引用。预检确认 eval、32 个独立 SDPA 模块、16 头、1280 维、BF16 权重和设备。拒绝已替换实例方法的注意力。

## 只改变掩码生成

原视觉塔逐块向注意力传入同一对 int32 累计边界张量。全局层按零起始编号为 7、15、23、31。其他层使用排除填充后的局部边界。每窗 4×4 merger 格，每格四个 patch。沿用原窗口顺序和 RoPE，局部可见范围在原 [1,N,N] 布尔张量上由各方形对角块给出。每次先读取模型实际产生的两类边界，逐一核对几何，不用预设边界替换真实值。同类后续层须传入同一张量实例。核查所有层的顺序、输入形状和完整视觉塔返回。

| 模式 | 边界与执行 | 每图掩码张数 |
| --- | --- | ---: |
| native | 只观察，原注意力接收原设备张量，每层自行逐窗切片 | 32 |
| bounds | 局部和全局首次各调用一次 `cu_seqlens.tolist()`，逐层向原始实例方法传同一类 Python 整数列表，保留 HF 的原逐层分配、循环和调用 | 32 |
| reuse | 使用相同的列表，在每类首层按原切片规则创建布尔掩码，后续层直接引用对应张量 | 2 |

reuse 的实例方法保留原始 QKV 投影、分头和 permute、HF 外部位置嵌入与旋转、三次转置、原始 SDPA 的位置参数与零 dropout、输出转置和投影。没有拆短注意力或改精度。入口、出口只在塔实例加临时钩子。原始中层查询钩子保持不变。退出时撤销本次实例覆盖、钩子与标志，异常同样清理。掩码和边界张量在塔返回时释放引用，禁止跨图复用。没有改类、算子或全局模型配置。

## 取证和字节

退出后 `info` 含 `mode, edge, patch_rows, layers, global_blocks, local_cu, global_cu, mask_shape, mask_builds, mask_bytes_each, mask_bytes_built, mask_bytes_retained, source_sha`。N 为单图 patch 数，532、616、672 对应 1444、1936、2304，局部非空窗数分别为 25、36、36。单张掩码为 N² 字节。`mask_bytes_built` 为累计逻辑分配量。`mask_bytes_retained` 为塔内刻意留给后续层复用的最大掩码字节，reuse 为 2N²，其他两项为零。该数不含算子临时区或审计副本，不能代表实际峰值和设备分配器保留量。

`audit=True` 用线程作用域的 `TorchFunctionMode` 观察视觉塔内 SDPA 实收参数。独立按原 patch 二维坐标分配 8×8 窗口标签，排序模拟窗口打包，以任意两行标签相等重建 CPU 布尔矩阵。逐层核对形状、类型、连续性、内容、顺序和 reuse 实例身份。额外给出 `verified_calls` 和按 local、global 分开的 `visible`、`mask_sha`。前者统计单张布尔矩阵的真值数，后者为逐层核等的 CPU 矩阵连续原始字节 SHA256。未观察到全部 32 次原 SDPA 调用即拒绝。正式 bounds 和 reuse 不启用该模式，除各类首次取边界外，检查不额外回读设备标量或掩码，不作现场哈希。

[test_mask_reuse.py](test_mask_reuse.py) 包含三档完整几何和原 HF 小宽度随机 32 层 CPU 合成用例，比较裸调用、中层钩子输出、末态、两种掩码、异常恢复、同值异对象、二次调用及跨图隔离。CPU 用例将尺寸临时改为 168、宽度改为 8、头数改为 1、精度改为 FP32，不能替代真实 BF16 逐项核验。实际应逐图比较原始视觉行、检索证据、分派、优先序、位置和读出。共同骨干的节省应在同样修改的锚点上单列。研究范围只覆盖执行差异。
