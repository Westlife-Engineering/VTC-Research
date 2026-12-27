# R122 的 616 像素正常参考库

## 边界与调用

Tier 2 静态实现，未运行测试或建库。沿用 R69 的 typical、UEN、MAD 规则。按产品单独建库，输入为外层已经验证的支持图原始记录。只用 32 张正常训练图，MVTec/toothbrush 为 12 张。产品和支持顺序与 `support.check_refs()` 绑定，拒绝重复 id、重复组及混入其他角色。

```python
images = support.check_refs()[name]
raw, meta = resolution_bank.build(host, name, images)
resolution_bank.validate(raw, meta, name, images)
```

`build` 在返回前已调用 `validate`。外层负责存储、锁定文件和签名，在重新载入后可再次仅在 CPU 调用 `validate`。成功时返回原 `meta`，失败抛出异常。文件名、分片等写入外层记录，不能追加到已签名的 `meta` 内。调用端应使用与 E003 相同的环境并开启断言。

## 重取视觉行

由 `runio.rgb` 校验原图，按 `frontend.prepare(host, image, frontend.TAP, edge=616, check=True)` 一次完成原生方形双三次缩放和视觉前向。没有旧尺寸的特征输入。检查 44×44 patch、22×22 merger、37 个文本位置及 Yes/No 词元，不调用语言模型读出。独立按窗口行、窗口列、窗内行、窗内列排序，还原 4×4 窗口和底部、右侧不满窗的原格顺序。临时钩子核对同一次 merger 输出重排后与实际视觉行一致，异常时也解除钩子。三层调用上游 `_patches`，并核对每个原格四个连续角的显式行号。

返回的 `raw` 只含按图序、图内按格序排列的连续 CPU BF16 张量。

| 键 | 每图行数 | 维度 | 选行 |
| --- | ---: | ---: | --- |
| merger | 484 | 3584 | 全保留 |
| layer8、layer16、layer24 各自 | 484 | 1280 | 各层各格独立调用 `row_subset.compact` 的 typical 规则 |

四角分别作 FP32 单位化，余弦夹至闭区间 [−1,1]，排除自身后求和最大者胜，同分取小角号。重算得分并校验所选 BF16 原行的存储位。按形状估算，四张量合计每张支持图 7,186,432 字节，另有一个 FP64 门槛。建库期间保留本产品完整的中层四角查询，逐层完成留一后释放。分片、证据元数据和建库临时内存不计入上述张量字节。

## 留一与门槛

每次留出整张图。merger 走 E007 的 `unit_rows` 和 `loo_distances`，按 2048 行分块遮掉本图全部参考行。以物理删除本图后调用原 `_similarities` 作复查。中层主路径沿 Q22，先从紧凑库物理删除本图 484 行，再用该图全部 1936 行调用 `patch_scores`，参考分块宽度为 4608。每个查询角独立取最近余弦距离，再取四角距离最大值。复查保留完整紧凑库，在每块按图号遮掉自身列。两条路径都用 FP32，GPU 禁用 TF32 和自动混合精度。

按 Q22 留一核验容差，任意格差大于 1e−5 即失败。不同 GEMM 尺寸可能带来浮点差，`checks.fields` 分层列出检查图数、差异格数与最大绝对误差。`checks.alt_cut`、`cut_delta` 和 `high_disagree` 分别给出复查路径的门槛、相对主路径的有符号差及两路径各用自身门槛时的支持图分派差异数。复查值不参与主拟合。

主路径四场先转 FP64，按 merger、8、16、24 顺序逐格相加，取最高两格之和为每图 `loo`，相同值按小格号记录。以支持图 `loo` 的中位数为 `median`，绝对偏差的中位数为 `mad`，非正即拒绝。门槛 `cut = median + 1.255 × 1.4826 × mad`，`high` 为大于等于门槛的支持图数。分数和门槛都沿用 R69 比较时的未乘 8 尺度。另按 G66 的两峰各乘 8 算式及独立中位数实现逐项等值复核。这是路由门槛，未使用独立告警校准或实际待判图。

## 证据与核验范围

- `keyset` 由 `support.keyset` 给出，`revision` 为视觉模型修订，`ids` 保持原序。`fields` 沿用 `support.compare` 的张量字节 SHA256、形状、字节数和类型。
- `refs` 逐图绑定图像、视觉、位置及输入词元哈希。各层另记四角原查询、保留行、int64 格内角号的原始字节 SHA256 和四角使用次数。每图另记两峰格号与数值。`normal_sha` 为主路径 [n,4,484] FP32 留一距离按 C 顺序的字节 SHA256。
- `signature` 为去除本字段后的 `control.digest`。CPU 验证可复查所存各张量和各图切片、图序、两峰和及门槛。丢弃的其余角和完整留一地图不能仅靠紧凑库复算，须由外层核原始签名。令牌位置和输入哈希只核对同产品的一致性，实际提取时另核网格与窗口行序。
- 合成测试覆盖非整窗、错误重排、钩子清理、典型行同分、全图排除、独立 NumPy 双精度距离、门槛尺度和重签后篡改。状态为 unverified。冻结本目录 `resolution_bank.py`、`test_resolution_bank.py`、`RESOLUTION_BANK.md`、`row_subset.py`、`support.py`、`frontend.py`、`minimal.py`、`runio.py`，并沿用 E003 启动代码和 E001、E007 上游源码版本锁。
