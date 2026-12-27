# 单格提名的中层距离

[数值内核](patch_shortlist.py) · [CPU 合成测试](test_patch_shortlist.py) · [建库时的行序](support.py) · [原始检索入口](frontend.py)

## 输入约定

三个函数只接收张量、模式或待排除的参考图序号，不接触路径、图像标签、掩码、样本 ID 或预测。均在推理模式下计算，归一化和余弦乘积使用 FP32，CUDA 路径要求关闭 TF32。下列规则为 workspace-inference。

- `nearest(q, ref, exclude_image=None)` 接收同一设备的原始 BF16 merger 查询 [576, 3584] 和参考 [N×576, 3584]，返回同设备 FP32 异常度 a 和 int64 第一近邻 nn，两者都是长度 576 的向量。
- `distances(q, ref, nn, mode)` 对同设备张量作直接查表。q 是已经恢复到原始格序的 BF16 中层行 [2304, 1280]。ref 是连续 BF16 中层库 [N×2304, 1280]，其图序和格序必须与 merger 库一致。nn 指向完整库中的格，范围 [0, N×576)。格 j 对应中层第 4j 到 4j+3 行。返回查询设备上的 FP32 距离 [576]。
- `shortlist(q, ref_host, nn, mode)` 从主机中层库按提名提取子行，返回同一距离和传输记录。nn 可在 CPU 或与查询相同的设备。两种距离接口均可用 `(q, None, None, "within")`，该模式不读取参考或索引。

## 数值与对照

[bank.router](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/router.py) 的 `_similarities` 和 [e007.features](../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007/features.py) 的 `normalize`、`unit_rows` 提供原分块和归一化。第一近邻在已经截断并换算为 FP32 距离的值上取首个最小项，分块之间只在严格变小时覆盖。直接按原始相似度最大值取索引可能在距离舍入并列时改变结果。支持图留一时，`exclude_image` 使用零起始图号，把该图全部 576 格的距离置为正无穷后再取最小值。其他行保持原分块和全库索引，不压缩库。

| 模式 | 每格计算 | 判别范围 |
|---|---|---|
| near | 提名格的 4 个参考 patch 分别与 4 个查询 patch 求余弦距离，每个查询取最近参考距离，再对 4 个查询取最大 | merger 提名是否保留有用中层证据 |
| roll | 将提名向量整体循环平移 288 格，查询不动，使用相同 4×4 运算 | 对照同一参考多重集、提取行数与传输量下的对应关系 |
| within | 每个查询格的 4 个 patch 取 6 个无序异位对的最大余弦距离 | 无参考库的格内异质性对照 |

各余弦值先截到 [−1, 1] 再以 1 减去。within 排除对角项。roll 不去重，也不在单张参考图内平移行号。若提名本身呈半周期重复，roll 可能完全不变，分析时需报告实际提名变化率。支持图留一标定也应沿用各自模式。within 本身不需要 merger 搜索。

## 传输边界

near 和 roll 在主机按完整索引一次提取 576×4 行，重复提名照搬。CUDA 查询使用锁页暂存区，按原 `_upload` 路径只上传选中行。直接查表版供数值复核，全库已在设备的路径不能作为子行传输计时。

| transfer_info 字段 | near 或 roll | within |
|---|---|---|
| mode | 对应模式名 | within |
| rows | 2304 | 0 |
| gathered_bytes | 5,898,240 | 0 |
| upload_bytes | CUDA 查询为 5,898,240，CPU 为 0 | 0 |
| download_bytes | CUDA 索引为 4,608，CPU 索引为 0 | 0 |

字节按张量元素数与类型宽度计算，表示一次调用的有效载荷。若多层分别传入设备索引，每层都会回传一次。独立统计 merger 库、最终分数或信号回传、完整主机常驻库及暂存区。线上计时应含索引回传、主机提取、暂存与上传，不能从这些字节推断节时。

## 验证

2026-12-26，gpu41 CPU，local-measurement。基线 [97e377af](https://github.com/Westlife-Engineering/VTC-Research/tree/97e377afaa98635fcd0a0c9694c2cdb6bda0baeb) 加 E003 实现。确认非正式计时后在实验目录执行，使用 [env.sh](env.sh) 的 R 路径。

```bash
flock --shared --nonblock "$R/locks/timing.lock" taskset -c 48-51 bash -c 'source env.sh; "$PY" -B -m unittest -v test_patch_shortlist'
```

5 项合成测试全部通过。覆盖与原十近邻首列及全库稳定排序相等、跨 2048 行分块整图排除、距离舍入并列、逐 BF16 子行与独立索引一致、直接查表与主机提取同值、重复提名平移和 within 零参考访问。终端输出未另存。未读真实样本、预测或库，未验证 CUDA 实际传输、设备数值、模型质量或时延。
