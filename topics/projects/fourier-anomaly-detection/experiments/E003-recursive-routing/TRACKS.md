# P61 与 Merger-only 的轨迹消融

[实验计划 §2](PLAN.md) · [按调用配置的轨迹](tracks.py) · [CPU 核验](test_tracks.py)。以下实现约定为 workspace-inference。外层决定风险分支和异常度来源，轨迹选择器只接受数值、动作和预算。它不接收样本 ID、标签、掩码或任务分数。

## 复用的运算

[frontend.native](frontend.py) 载入既有 [Python 绑定](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/native.py)。每次调用自行构造参数与指针，不修改原参数表。使用相同的 [C++ Track](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/trajectory.cpp)、[首格距离与 ScaleMap](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/extension/cross_routes.cpp) 和原生 FP32 扣分日程。构建目录在 `$R/build`。

首格的多样性距离取到其他格的最小值，后续取到已选格的最小值。距离按原算式直接用 FP32 的 1 减 Gram 矩阵元素。候选分等于多样性距离加上 λ 乘以扣除 β 倍覆盖度后截到非负的异常度。同分取较小格号。覆盖度沿 3×3 邻域累积最大值。残差距离或覆盖开启时，按残差原型的顺序重排相应的原尺度数值，原型恒定则回退到原值。

| 原动作 | λ | β 日程 | 残差距离 | 残差覆盖 | 异常度 |
|---|---:|---|---|---|---|
| LOW_FIXED | 2 | fixed | 开 | 关 | 原始 A |
| LOW_LINEAR | 2 | linear | 开 | 开 | 原始 A |
| UP_RANK | 8 | fixed | 关 | 开 | 原始 A |
| UP_BASE | 8 | fixed | 关 | 关 | 原始 A |
| SIDE | 4 | off | 关 | 关 | 三格窗口局部标定并恢复原秩尺度的 A |

`weight` 改变 λ。`schedule` 可取 `fixed`（0.1）、`linear`（从 0 到 0.2，含两端）或 `off`（同时停掉邻域更新和残差覆盖）。`residual_distance=False` 使用普通多样性距离，`residual_cover=False` 仍按普通覆盖扣分。参数默认沿用动作本身的设置。λ 为零时覆盖和异常项失效，仍保留选定的距离路径。禁用扣分后显式要求残差覆盖会报错。简单单轨 `SIMPLE` 需要显式 λ，默认关闭覆盖和两种残差。

## 调用示例

输入与 [Fields](frontend.py) 一致。相似度矩阵为 576×576，异常度为长 576 的向量，均要求连续 FP32。可传入零参函数延迟取值，双轨共用同一份残差。输出顺序为决策顺序，送模型前按 [canonical](route_arms.py) 升序收集并保留原始位置。以下为接口示例，未运行真实样本。

```python
import tracks as t

raw = lambda: f.a.cpu().numpy()
res = lambda: f.residual
args = (k, f.gram, raw, res)
# 已冻结原动作的低风险图，只改残差距离
low, low_info = t.select(t.LOW_LINEAR, *args, residual_distance=False)
# 分散侧只替换 A，原动作与参数不动
local, _ = t.select(t.SIDE, k, f.gram, lambda: f.local)
plain, _ = t.select(t.SIDE, k, f.gram, raw)
# 集中侧先保留原始赢家
base, ref = t.select(None, *args, trace=True)
# 同一干预分别运行单轨、保留双前缀但固定原赢家、在线重分派
solo, _ = t.select(ref["action"], *args, residual_cover=False)
locked, meta = t.select(None, *args, residual_cover=False, fixed_winner=ref["action"])
online, info = t.select(None, *args, residual_cover=False)
# 单轨自行指定参数
simple, _ = t.select(t.SIMPLE, k, f.gram, raw, weight=4, schedule="fixed")
```

- 直接传原始最终动作只跑该轨，适合冻结分派的选格诊断。若原动作来自另一次前向，不能省略真实分派成本来宣称在线节时。
- `action=None` 始终先跑 UP_RANK 和 UP_BASE 两条前缀，参数覆盖应用于两轨。前缀集合单向差的格数 x 达到阈值时续跑 UP_BASE，否则续跑 UP_RANK。192 格的前缀长 178、阈值 4，72 格的前缀长 67、阈值 2。只续跑胜轨，`steps` 分别为 370 和 139。指定 `fixed_winner` 仍记录反事实的 `online_action`，实际动作记在 `action` 中。启用 `trace` 可核对两轨前缀。
- 在原 U 参数下，两轨只差残差覆盖。将其关闭后，两轨重合，x 必为零。此时动作翻转并不蕴含选格变化。对比时分别核对动作、前缀、完整顺序和最终选集。
- 轨迹函数不重算上游 [policy](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/policy.py)。需要在线重分派整个系统时，调用方须用当前设置重新生成风险、分支及异常度。只有必要的路径才能提前读取残差或局部标定，取值前先做依赖判断。

## 验证范围

2026-12-26，local-measurement。gpu41 CPU，基线 `97e377afaa98635fcd0a0c9694c2cdb6bda0baeb` 加 E003 本地实现，在实验目录执行 `source env.sh` 和 `"$PY" test_tracks.py -v`。7 项合成测试通过。两预算下原五动作和双轨均与原生接口逐格及元数据一致，另核验前缀差恰好达到阈值、固定赢家、信号按需读取、输入与下标安全及消融反例。测试复用相同内核，仅验证调用与干预语义。未读取真实研究图、运行模型或做时延测量。

命令、源码和动态库哈希见 gpu41 的 `$R/logs/tracks_cpu_01.log`，日志 SHA-256 为 `43007f28927ebe1b0fe60844105f096372eaf8c45e7d895764ab0b6a1376c599`。目录定义见 [env.sh](env.sh)。
