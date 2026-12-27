# 在两个父路由上拆除贪心组件

[PLAN §2](PLAN.md) · [选择入口](surgery.py) · [CPU 合成测试](test_surgery.py) · [原始轨迹参数](TRACKS.md)

## 对照和预期

以下是实验设计与由代码推出的约束（workspace-inference）。`sp_` 使用 P61-160510 的四张图和原正常门统计，`sm_` 使用 merger-only 的单图和对应统计。[bank.policy.policy](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/policy.py) 在原图上逐图决定 L、B、U 和 L 子动作。两种背景各自与自己的父版本配对，跨背景比较可检验结果是否依赖分流。这里保留低侧切换和中层门，不推断其必要性。

| 后缀 | 相对父版本的唯一干预或联动项 | 最直接的核验 |
|---|---|---|
| identity | 原样经过 [tracks.select](tracks.py) | 逐格顺序、分支、门信号、轨数、动作和 x 等于原生父路径 |
| rd_fo | 仅 L 固定扣分动作改用原始距离 | 该动作不再需要残差 |
| rd_lr | 仅 L 线性扣分动作改用原始距离 | 此动作仍请求残差覆盖 |
| rd | 两个 L 动作都改用原始距离 | 逐图等于相应的单拆，另两分支不变 |
| rc | 所有残差覆盖改用原始覆盖 | 保留扣分和 L 残差距离，U 合轨 |
| local | 仅 B 的局部标定改为原始 A | 窗口库消失，B 仍取 λ=4 |
| schedule | 仅 L 线性日程换为固定 0.1 | 保留原残差距离与覆盖，首格不变 |
| coverage | 关闭全部覆盖扣分及邻域更新 | U 合轨，L 仍用残差距离 |
| residual | 同时关闭距离与覆盖的残差重排 | 保留普通覆盖与日程，U 合轨，整臂无十近邻 |
| both | 关闭覆盖与残差两块 | U 合轨，L 用原始距离，整臂无十近邻 |

父版本、coverage、residual、both 构成 2×2。两机制共享残差覆盖，任一块关闭都会使该项失效。交互量按 `both − residual − coverage + 父` 计算。先检查 rc 和 rd 对应的局部效应，再解释交互。U 上 both 与 coverage 的顺序必相同，原赢家若为 UP_BASE，rc 和 residual 也必须保持父选格。L 上最小反例是 rd_lr 已去掉残差距离但仍需要近邻，不能据此声称省掉整套搜索。选格改变、缺陷入选、报警变化分别判断。

## 冻结赢家和重新分派

U 只在 rc、coverage、residual、both 下改变前缀规则。两轨原本只差残差覆盖，撤掉它或关闭扣分后，执行前断言两个生效的 Settings 完全相等。相同的初始输入、首格规则、更新公式和破同分规则保证每步顺序相同。双前缀若都运行，单向集合差必为 0，低于两个预算的正阈值，线上赢家必为 UP_RANK。即使强制保留父版本的 UP_BASE，仍得到相同的干预后顺序。这个等价性只比较同一干预下的两种分派，父轨迹本身可能发生变化。

[test_u_fixed_original_vs_online](test_surgery.py) 用原生父入口独立判赢家。在阈值恰好命中和两轨一致两类合成图上，分别运行强制父赢家双轨、在线双轨和部署单轨，比对两份前缀、完整决策序列和实际轨数。非合轨的 U 不改参数，继续执行原始双前缀。其他分支也照常重算原门。

## 可核对的执行记录

- [worker.py](worker.py) 的扩展名为 `surgery`，臂名见 `ARMS` 和 `SPECS`。`needs` 返回塔层和支持库字段，`pick(f, arm, k)` 返回决策顺序与元数据。质量路径可共用同图中间量，额外记 `maps_sha`。身份臂用于核验，已有等价父证据时无需重复完整读出。
- `base/intervention` 指明父版本和干预。`branch/signals` 是原门结果，`action` 是原动作模板名，实际胜轨参数由 `weight/schedule/residual_distance/residual_cover` 给出。`local_used/residual_used` 记录本臂实际请求的信号，含未胜出的 U 轨。质量共享时它们不能换算成本。
- `dual` 表示实跑双轨，`collapsed` 表示已证明等价后合轨。合轨只跑 UP_RANK，`x=0` 由参数推出，无实测 `prefix`，`tracks` 仅胜轨 K 步。原 U 双轨实跑 K 加前缀长度，192 行共 370 步，72 行共 139 步。其他分支都是单轨 K 步，`x=null`。
- [online.py](online.py) 以 `bind(shared, arm)` 复用已锁页的张量，逐臂仅保留所需字段与本门的拟合统计。`preload` 提供单臂入口。每次请求新建 Fields，校验实搬字节、所用字段、窗口标定与近邻实际生成状态，不做轨迹回放或哈希。residual 与 both 沿用原相似度分块及最大值算式，连后续近邻所需的稠密距离分块也不产生。其他臂保留供分支选择后使用的距离分块，按需执行近邻排序和残差 Gram。

## 核验边界

2026-12-26，gpu41 CPU，local-measurement。仓库基线 [97e377af](https://github.com/Westlife-Engineering/VTC-Research/tree/97e377afaa98635fcd0a0c9694c2cdb6bda0baeb) 加本地 E003 源码。实验目录使用 [env.sh](env.sh) 对应 Python 和导入路径，隐藏设备，单线程执行 `"$PY" -B -m unittest -v test_surgery test_tracks`，14 项通过。合成测试首次将三张中层热点错开导致 U 用例进入 B，改为对齐中层热点后核验真实门分派。独立用 [arm_checks.surgical](arm_checks.py) 检查 20 臂、两预算及五种合成分派组合，共 200 项通过。检查运行于终端，未另存原始日志。这里只验证合成选择与接口，未验证真实数据、模型读出、设备计时或质量差异。
