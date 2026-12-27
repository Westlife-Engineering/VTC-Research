# R19 · 去掉背景均值与替换高侧选择器

[在线组件](live_cuts.py) · [合成测试](test_live_cuts.py) · [原门](binary_gate.py) · [原始选择](route_arms.py) · [联合最远优先](JOINT.md)

## 对照范围

以下为 workspace-inference。三个候选都使用完整的产品正常库、相同的四个异常图和同一低侧动作。各自独立检索、分派和运行选中的一条轨迹。原 b6_p_bin 是两项干预都未开启的比较点。与原门配对时，应分别比较只改分派、只改高侧和两者联用的结果。若门发生变化，整臂差异也受进入各动作的图像组成影响。

| 臂 | 回放依据 | 门 | 低侧 | 高侧 |
|---|---|---|---|---|
| e17_p_no_mean | [G17](simple_gate.py) | 去掉背景均值 | X_RO_2_FO | X_OO_8_FO |
| m15_p_lf_j | [G15](dual_memory.py) | 原 PKB0131 | X_RO_2_FO | j12_joint |
| c18_p_j | [G18](two_cuts.py) | 去掉背景均值 | X_RO_2_FO | j12_joint |

三臂的输入按 merger、块 8、16、24 排列，每层有 576 个 FP32 距离。用原正常支持图的逐层位置和尺度在 FP64 中标准化，再沿四层取平均，得到 576 个格值。对去均值门，将格值升序排列为 s，保留 G17 的操作顺序。

```python
1.375 * s[:, -2:].mean(1) + (-0.375) * s[:, -1:].mean(1)
```

每张支持图先取该式的值，再按历史 location_scale 规则重估这项统计量的位置和尺度。查询按同式求值，依次用该组统计标准化、除以 1.4826。达到或超过 1.255 时进入高侧。去掉的是原式最后的 576 格背景平均项。层间平均和最高两格的平均均保留。m15 沿用 b6_p_bin 的原始运算、统计和阈值，只替换高侧动作。

## 独立执行与计费

[worker](worker.py) 调用 `needs` 和 `pick`，[Online](online.py) 用 `bind` 在计时前准备主机对象。单独预装可用 `preload`。每臂每图都新建 [binary_gate._online_fields](binary_gate.py) 对象，不读父查询的任何检索结果。先得到四层映射，分派后只运行选中的动作。低侧复用此次 merger 搜索的原始分块，临时求稳定十近邻与残差。高侧直接释放这些分块，使用原始 A 和查询 Gram。X_OO_8_FO 调用原生贪心内核，j12_joint 调用 [joint.select](joint.py)。两条高侧路径都无需邻居排序和残差。无窗口、双轨或预先计算另一动作的步骤。

按张量形状估计，每张正常参考图需搬运 576 × 3584 × 2 加 3 × 2304 × 1280 × 2 字节，合计 21823488 字节。每次检索核对实际读取的键集合和累计上传量。每臂独立部署统计为四层各一对位置与尺度，加门的一对位置与尺度，共 10 个 FP64 值，即 80 字节。独立常驻载荷是四个张量和这 80 字节之和，不含模型、分配器或 Python 对象开销。

多臂同时预装时，公共 Product 已计入原库、留一表和已有统计。三个臂共用原库和逐层统计，m15 也直接复用原门统计。两个去均值臂共用一个新拟合的 FP64 数值对，首个绑定者报告新增 16 字节，后续绑定者报告 0。此增量只用于总执行载荷，不能从每臂独立部署用量中扣除。查询时仍逐臂独立搬库。字节数无法证明墙钟节时。

## 验收口径

- `branch` 为 L 或 H，`action` 为实际选择器。`steps` 等于预算，`tracks` 仅包含所选动作及步数，`x` 为空，`dual` 和 `local_used` 为假。只有 L 的 `residual_used` 为真。`bank_bytes` 为当前臂实际上传量。
- `gate_arm` 在 e17、c18 为 e17_p_no_mean，`signals` 仅含 gate_value。m15 的 `gate_arm` 为 b6_p_bin，`signals` 仅含 PKB0131。应逐值核对原回放分数、分支、动作、步数、完整选择次序、排序后的行号、视觉与提示签名、位置以及读出。
- 质量阶段另记 `maps_sha`、`merger_sha`、`gram_sha`，分别校验四层映射、第一层 A 以及原始 FP32 Gram 的连续字节。G17 和 G18 保存了四层签名。G15 的 [copy_action](binary_inputs.py) 没有保留四层签名，可另与 G06 的 b6_p_bin 对齐。新运行的读出归属由 worker 根据同图同行号确定，原回放的来源记录仍按各自父运行核对。
- [在线计时](timing.py) 不计算上述三个哈希，不访问回放结果。接口可运行 72 和 192 两档，三份父回放的逐项对照仅对应 192 档。审计入口延迟转给 live_verify.audit，由独立验收程序负责。

组件依赖 binary_gate.py、gate_replay.py、paired.py、joint.py、frontend.py、route_arms.py、minimal.py、control.py、runio.py 和历史 bank 与 e007 路径。联合选择器需 [joint.cpp](joint.cpp) 对应的 `$R/build/joint_v1.so`，其余使用已冻结的原生选择内核。simple_gate.py 仅供测试复核 G17 公式，正式选择路径不导入离线回放脚本。

## CPU 合成复核

2026-12-26，gpu41，local-measurement。在 E003 目录执行。终端直接输出，未另存日志。

```bash
source env.sh
taskset -c 52-55 "$PY" -B - <<'PY'
from control import R, lock, sha
with lock("timing", shared=True):
    import unittest, test_live_cuts
    for name in ("joint_v1.so", "e001-bank-0411767661d40dd40a2c1a3d.so"):
        assert (R / "build" / name).is_file()
    for source in ("live_cuts.py", "test_live_cuts.py"):
        print(source, sha(source), flush=True)
    unittest.main(module=test_live_cuts, verbosity=2)
PY
```

5 项测试通过。12、32 张合成支持图覆盖随机与退化统计、与 G17 公式逐值对齐、阈值及背景扰动。另以两张完整尺寸的合成参考图运行三臂的低侧和高侧，核对独立物理检索、单动作选择、联合最远优先的 NumPy 全前缀对照、质量签名、常驻和上传字节。未使用真实支持图、真实查询、历史预测或 GPU。尚未验证真实回放等价、模型读出、质量或时延。

| 文件 | SHA-256 |
|---|---|
| live_cuts.py | `17c0b679159f3a211baff70d86066c3c7d1ab08c50155414c494348b6231f192` |
| test_live_cuts.py | `6ac9fcefd6fff75b10e4d49de6b8a125a0e137c53a292d1cbc8a680a3aa882ae` |
