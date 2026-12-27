# U09 · 在前八张中层参考足以判低侧时结束检索

[预设](records/U09.md) · [辨因边界](records/R09R10-review.md) · [G09 重放表](results/G09/prefix.csv) · [路由组件](prefix_router.py) · [合成测试](test_prefix_router.py)

## 比较内容

G09 的逐参考重放在开发 A 的 random、8、all 行中给出的理论可跳过中层字节比例为 MVTec 11.52493% 和 VisA 20.87731%（local-measurement，来源见上表）。分母是该库全部开发图的完整中层参考载荷之和。校准图另计。这里固定这一种前缀，在真实检索路径上验证分派与动作。实际时延需覆盖分段、上传、回传和同步。下述设计解释为 workspace-inference。

| 臂 | 中层参考检索 | 风险及动作 |
|---|---|---|
| `u09_full` | 原始整库上传与原始分块 | 直接调用 [binary_gate._pick](binary_gate.py) 的 b6_p_bin |
| `u09_staged` | 先传前缀再传补集，始终补齐 | 先算上界，合并后用完整风险分派 |
| `u09_early` | 先传前缀，不能判低侧时再传补集 | 仅在上界通过余量判别后直接执行低侧 |

三臂均查询完整的 merger 正常库，使用原始四层全库拟合统计和同一对动作。每次新建 [binary_gate._online_fields](binary_gate.py) 的延迟检索对象。低侧 X_RO_2_FO 将已算出的 merger 相似度换成距离并稳定提取十近邻和残差。高侧 X_OO_8_FO 直接使用 A 和查询 Gram。主机接收零基原始格号的决策顺序，排序、原位置保留及首分投影由公共入口完成。质量分支也忽略传入 Fields 中的缓存值。

## 分段和数值

- 由 [reduced](reduced.py) 验证 D01 来源和完整排列文件，核对产品有序 ID 摘要与行数。取 seed 42 随机排列前八张，再将入选图和其余图分别按原库图号升序复制成连续 CPU 张量。原库为锁页内存时两个分片同样锁页。不修改共享产品的原始行。
- 每个阶段逐层上传实际的 BF16 参考张量。块 8、16、24 的查询先还原到光栅格序，每格四个子格相邻。每个阶段的库按原 [Fields.layer](frontend.py) 对整段做 FP32 行归一化。每次相乘的参考宽度仍为两张图的 4608 行。12 张和 32 张产品的两段都能整除该宽度。分段实现拒绝改变末块宽度的库。
- 先保留每层每个查询 patch 在该段所有参考 patch 上的最大原始相似度。补齐时，对两段各 2304 个值逐位置取最大，再算 `1 - clamp(sim, -1, 1)`，最后对每格四个距离取最大。若各段先归约成 576 格，会丢失同格不同 patch 各自在不同段找到最佳参考的情况。
- 首次与最终求值均用 [binary_gate.classify](binary_gate.py) 原算式、全库标准化及固定阈值。实数运算下，缩小候选集不会降低任何最近距离。格内最大、正分母标准化及跨层平均都保持该偏序。风险原式在实数下展开为最大值、次大值与均值的正权重之和，故前缀风险是完整风险的上界。实际运算保留历史操作顺序，不将该展开式写回实现。
- `eligible` 严格要求上界小于 `1.255 - 1.e-10`。等于边界仍补齐。若补齐，检查完整风险不超过上界加该余量。质量模式还要求 merger 映射相同、三个前缀距离图逐格不小于完整结果。余量沿用预设，尚无跨设备舍入误差上界证明。完整分块、物理拆分、真实早退三个路径的逐图对照均不可省略。

## 同图验收

`ARMS`、`needs`、`pick(f, arm, k=192)` 供 [worker](worker.py) 使用。`config()` 沿用 D01 和 R00 的轻量来源。依赖包括 binary_gate.py、gate_replay.py、paired.py、reduced.py、refs.py、frontend.py、route_arms.py、minimal.py 与 runio.py。选择器不接收样本 ID、标签、掩码或报警分数。

| 字段 | 核验口径 |
|---|---|
| `signal_scope`、`signals`、`maps_sha` | 真早退时为 prefix，记录上界及其真实四层输入摘要。其余为 full，记录完整风险和完整输入摘要 |
| `bound`、`margin`、`near_cutoff` | 分段上界、1.255 减上界、绝对差是否至多 1.e−10。整库原臂前两项为空，标志为假 |
| `eligible`、`early_exit` | 前缀是否可判低侧及是否实际跳过。staged 只记录资格，仍执行补集 |
| `merger_sha`、`prefix_maps_sha` | 质量阶段的本图 merger A 摘要和首次判别使用的四层输入摘要。full 无前缀摘要 |
| `prefix_n`、`suffix_n`、`loaded_n` | 计划前缀数、计划补集数、实际每层加载图数。full 的两个计划数都是 0 |
| `bank_signature` | 原库文件、正常统计、参考图 ID 原序摘要及两个有序分片的联合摘要。整库原臂的分片为两个空列表 |

先对齐同图完整提示和视觉输入。full 与 b6_p_bin、staged 与 full 应有相同的完整映射、风险、分支、动作、次序、选集、位置和读出。early 与 staged 应有相同的前缀摘要和上界。补齐时再逐项核对完整结果。真早退时要求早退风险等于 staged 的上界，余量通过、staged 完整决策为低侧且完整风险不超过上界加余量。三臂都应核对同一 merger 输入、实际动作及最终读出。真早退后无法从该臂单独获知完整风险，同图完整见证由另两臂提供。

## 传输与常驻

`bind(shared, arm)` 供 [Online](online.py) 批量预装。产品原始库和统计由 Online 单独计数。分段两臂共享额外的一套中层分片。第一次构造时通过 Online 的增量计数字段 `new_statistic_bytes` 加一次分片总量，元数据另列 `extra_split_bytes` 说明来源。每个臂的部署 `tensor_bytes` 都含全量 merger 和全部中层参考，`statistic_bytes` 只含原有层统计与 PKB 统计。单臂 `preload(name, arm, pin=True)` 在构造结束后仅保留该臂所需的库布局。计时请求不访问历史查询或预测。

`bank_bytes` 按实际上传逐次累计，并核对加载键集及 merger_bytes、whole_bytes、prefix_bytes、suffix_bytes 四项之和。其中 whole_bytes 只计算一次性完整中层库。真早退时 suffix_bytes 为 0，saved_bytes 等于未上传的补集载荷。按 BF16 和张量形状估计，每少传一张图的三层参考可少传 3 × 2304 × 1280 × 2 字节。所有臂仍须持有完整参考，跳过比例不能用于推算墙钟节时。

## CPU 合成复核

2026-12-26，gpu41，local-measurement。按下列命令运行，无独立日志文件。

```bash
source env.sh
taskset -c 116-119 "$PY" -B - <<'PY'
from control import R, lock, sha
with lock("timing", shared=True, wait=True):
    import unittest, test_prefix_router
    assert (R / "build/e001-bank-0411767661d40dd40a2c1a3d.so").is_file()
    for name in ("prefix_router.py", "test_prefix_router.py"):
        print(name, sha(name),flush=True)
    unittest.main(module=test_prefix_router, verbosity=2)
PY
```

5 项合成测试通过。采用 10 张参考的 8+2 分段、实际 2304 × 1280 中层 BF16 形状和 8 维合成 merger。覆盖前缀与补集各自命中不同子格、与原 b6_p_bin 的真实选择路径比对、上界不同但同为低侧、移除补集张量后仍可早退、高侧强制补齐、阈值邻域、错误图号与共享存储计数。未运行 GPU、主机模型读出或正式计时。

| 验收入口接入前的测试版本 | SHA-256 |
|---|---|
| prefix_router.py | `e5e51252269318671031337240dbd4a0c478dab9166f98b4aacbba1935a652b6` |
| test_prefix_router.py | `c046daffeb8a9b6bf659dcc77b19c9cf89ec979b830f62e43d3260daf675a8d6` |
