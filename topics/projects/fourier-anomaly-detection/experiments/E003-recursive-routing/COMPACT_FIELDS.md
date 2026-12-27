# D101f 四场紧凑副本

D101f 只做证据转换，供多个 CPU 研究共用。沿用 D95 查询顺序、Q09 的全库合并和 D96 的整图留一口径，不定义新指标、门、拟合任务或实验轮次。静态检查所及，D96 保留六个标量读数，Q22、Q56、Q62 的中层来自选行或替代库，均不能替代原全库四场。支持侧直接复用已认证的 `normal.npy`。

## 固定输入与核验

- [配置](compact_fields.py) 由 `config(name="D101f")` 生成，走 [study.py](study.py) 的 CPU analysis。父级为 D95、D96、D08、Q09、D09、R00a1、R01。清单为 support、A、calibration。D08 参与 [early_fields._parents](early_fields.py) 的既有来源验证。D96 的 latency_A 不参与数值计算。
- [action_matrix.reload](action_matrix.py) 给出 12,221 个查询的固定 ID 轴，其中 A 有 2,381 张，独立正常校准有 9,840 张。两条轴各自锁定 ID 顺序、角色计数及逐行 ID、角色、数据集、产品、group_id、图像 SHA 的联合摘要。两轴 ID 不交叉。
- 按 Q09 的分片与偏移顺读 maxima 一次，通过 [Evidence.read 与 expand](map_store.py) 核每图字节签名并散写回 D95 行号。依照 [early_fields._query](early_fields.py) 检查 R01 索引、视觉身份、模板与四场签名。FP32 下先对供体取最大相似度，夹到 [-1,1] 后用 1 减去，三个中层各自再取格内四个距离的最大值。无需读取辅助图、提示缓存或原始特征。
- 844 张支持图按清单行号存放，产品内部沿原图号排序。每产品 32 张，toothbrush 为 12 张。由 [early_fields._support](early_fields.py) 核对 R00a1、正常库证书、支持清单和 Q09 身份。由 [D09 汇总](support_pairs.py) 核实每产品 normal 与来源签名及全量核验计数，复用整图排除自身的正常场，省去重读逐供体距离文件。
- 写后只读重开。每个查询对 Q09 四场摘要，每个支持产品对原始 FP32 正常场字节。按 D96 的支持参数计算方法从落盘值复算 `PKB_p, PKB_m, d8, d16, d24, d8d16`。查询逐列对 D96 的 audit 与 scores.npz，支持逐产品对 D96 的 audit，共 78,390 个 FP64 读数以字节摘要核对。前两列另对 D95。D96 的支持端只保存逐列哈希，可检出差异，无法从摘要单独定位有误的支持行。

## 产物与复用

| 文件 | 内容 |
| --- | --- |
| x.npy | 小端 FP32，C 连续，形状 [12221, 4, 576] |
| support.npy | 同格式，形状 [844, 4, 576] |
| audit.json | 轴、清单、配置、代码、父级和两数组文件签名，索引签名与六列复算摘要 |
| summary.json | 通道顺序、行数、产品数、载荷字节、读数核验数及审计签名 |

两数组通道均为 merger、8、16、24，格序为原 24×24 光栅。按形状估算净载荷 120,407,040 字节，另有 NPY 头、JSON 与登记材料。预留 300,000,000 字节。后续 study 的直接父级建议包含 D95、D96、D101f，清单至少包含 support、A、calibration，代码清单包括 compact_fields.py、action_matrix.py、paired.py。

```python
import action_matrix
import compact_fields

rows, data = action_matrix.reload("D95")
x, support = compact_fields.load(state, rows, data, tag="D101f")
normal = support[rows[0]["dataset"], rows[0]["product"]]
```

加载器要求 D101f 为已登记且签名匹配的直接父级。核对冻结配置、下游共用代码、清单和共同声明的父级收据，再检查两轴和文件 SHA、形状、类型、范围。返回只读内存映射及按产品组织的只读正常场，清单中产品不连续时仅该产品取副本。每次加载仍顺读紧凑文件做完整性检查，不再打开 Q09 maxima。允许另锁 latency_A。

四场只保留合并结果，无法恢复各供体的排名、单独四角、子库重算或 LM 输入。这里的存储变化也不能用来推断在线时延。

## 静态准备

以下命令均为 unverified，待授权执行。第二条需先由调度方把 `config()` 写入约定路径。依赖 NumPy 和 E003 既有环境，需启用 Python 断言。

```sh
"$PY" -B -m unittest test_compact_fields
"$PY" -B study.py configs/D101f.json
```

[合成测试](test_compact_fields.py) 覆盖角色换位、身份及收据漂移、分片顺序和间隙、交错支持行、只读与非法数组，以及跨批复算和一个 FP64 可表示步长的偏差。未执行测试或真实转换。
