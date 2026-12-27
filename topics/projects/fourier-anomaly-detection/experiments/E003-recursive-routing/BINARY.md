# G06 · 两动作分派与反向对照

[PLAN §2](PLAN.md) · [G02 分派定义](GATES.md) · [实现](binary_gate.py) · [合成核验](test_binary_gate.py)

## 干预

以下为 workspace-inference。固定输入、正常支持图和原门常数，先按保留图的标准化均值计算 PKB0131。小于 1.255 走 L，等于或大于该值走高风险侧。臂名格式为 `b6_{背景}_{模式}`。

| 背景 | 异常图，第一张总是 merger | 对应原分派 |
|---|---|---|
| p | merger、8、16、24 | P61-160510 |
| m | merger | merger-only |
| h | merger、8、16 | r_no24 |
| s | merger、16 | r_16 |

h、s 只用同产品正常支持图留一图谱对保留层和分流信号重新拟合中位数与 MAD，和 G02 的 r 系列相同。集中度只看保留的中层，m 看 merger。所有选择动作只用 merger 特征和该产品正常库。

| 模式 | L | 高风险侧 | 实际省去的门或动作 |
|---|---|---|---|
| orig | MS0297 决定 LOW_FIXED 或 LOW_LINEAR | CP31 分 B 和 U | 无 |
| l | LOW_FIXED | 同 orig | MS0297 和 LOW_LINEAR |
| u | 同 orig | H 统一 UP_BASE | CP31、B 窗口标定、U 双轨 |
| bin | LOW_FIXED | H 统一 UP_BASE | 同时删去 l 和 u 两部分 |
| swap | UP_BASE | H 统一 LOW_FIXED | 仅 p，和 bin 保持相同风险分界 |

动作沿用 [原生轨迹](TRACKS.md)。LOW_FIXED 用残差距离和普通覆盖，LOW_LINEAR 同时用残差距离与残差覆盖，UP_BASE 全用原始量。B 走局部标定的 SIDE。U 先比较两条轨迹的前缀，再续跑胜者。H 表示直接合并高风险分支，和 UP_BASE 作为 U 的胜者有不同成本。H 和 L 都是单轨，x 为空。swap 仅交换低、高两侧的动作，保持风险分支名不变，因此可能改变使用残差的图数和总成本。

orig、l、u、bin 构成每个背景内的 2×2。检验交互时可用 bin 减 l 减 u 加 orig。先按原 L、B、U 分开核对动作及选集，再比较同一组的读出和报警。H 合并使原 B/U 的分支标签必变，即便原 U 胜者恰为 UP_BASE 且选集完全不变。原 L 已选 LOW_FIXED 的图也可能在 l 下完全不变。若 bin 与 swap 表现相近，单凭分流存在无法证明动作方向合适。

## 登记和复用

由 [study.py](study.py) 传入 study.json 路径。设置 `program=binary_gate.py`、`kind=replay`、`parents=pred=["R01"]`、`samples=["A","calibration"]`。登记代码至少包含 [gate_replay.py](gate_replay.py)、[paired.py](paired.py)；合成测试还用到 [test_gate_replay.py](test_gate_replay.py)。输出沿用 G02 的 predictions.jsonl、summary.json、audit.json、groups.jsonl 和 actions.jsonl。省略 arms 默认输出完整的 11 个新臂。

- `ONLINE_ARMS` 有 17 个可部署名称。`ALIASES` 中四个 orig 的质量参照见上表，p_l 和 m_l 在 G02 分别叫 p_lf 和 m_lf。`ARMS` 仅含四个 u、四个 bin、h_l、s_l 和 p_swap，避免同样的预测重复计数。这里省略相同的选格和读出，真实上线的信号请求与开销仍需单独核验。
- G06 不读取 G02 结果。使用 [G02 的校验函数](gate_replay.py) 核对 R01 的两个原始父版本、五个真实固定动作、样本与缓存身份、完整及压缩后视觉位置、留一图谱、分数和实际读出来源。对 h/s 独立用 G02 原公式检查同图分派。从固定动作的真实轨迹重建所需 U 前缀差。复用预测只适用于相同选集、行序、位置和读出。
- 汇总的 parent 是对应背景的 orig，`parent_matches` 仅指核验过 R01 原预测的两臂。`recovered_gates` 包含另外两个由 R01 输入恢复并经公式复算的分派。图、组、动作转移和端点分母沿用 [G02](GATES.md)。后续质量比较可通过 R01、G02、G06 各自已有臂名取值，并按臂独立校准。
- predictions 保留原 ID、角色、图像哈希、完整视觉输入签名、压缩位置哈希、实际动作、读出来源、分数、选序和覆盖。signals 仅含用过的信号，maps_sha 对保留图按顺序取哈希。steps 和 tracks 由该门上线时需要的轨迹推得，离线回放不提供实测速度。

## 同源在线入口

`classify(arm, maps, fit, k=192)` 返回分支、动作和信号。输入 maps 是原四图按 `KEEP[bg]` 取出的 FP32 数组，形状为保留层数乘 576。fit 可取 `gate_replay.prepare(normal)[KEY[bg]]`。只有 U 返回空动作，在线由原生双轨决定胜者，192 行时执行 178 加 192 步。独立 72 行预算使用历史映射，离线 G06 只接受 192。

`needs` 指定塔层与库字段，`pick` 供质量入口使用。`bind(shared, arm)` 绑定计时进程的已锁页张量，`preload` 可独立准备单臂。每次请求重建 Fields，按需计算保留图，只有 SIDE 上传窗口，只有需要残差的动作或双轨才生成距离分块、排序十近邻和计算残差 Gram。线上不读取重放输出或生成图谱哈希。每次核对实搬字节和使用的信号。

每臂常驻量包含自身张量和门所需的 FP64 统计量。每对统计量按保留层逐层 16 字节，另计 PKB 的 16 字节，orig、u 再计 MS 的 16 字节。p/m 引用共享统计，h/s 额外分配的量由 `new_statistic_bytes` 提供。计时进程的物理总量需把这部分另加一次。

## 合成核验

2026-12-26，gpu41 CPU，local-measurement。仓库基线 [97e377af](https://github.com/Westlife-Engineering/VTC-Research/tree/97e377afaa98635fcd0a0c9694c2cdb6bda0baeb) 加本地 E003 实现。在正式计时结束、取得计时共享锁后，于实验目录执行下列命令。

```bash
source env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -B -m unittest -v test_binary_gate test_gate_replay
```

12 项全部通过，其中 G06 新增 7 项。核对了四种原门、两动作及反向干预、所用库字段与统计量、十近邻延迟计算、五个输出文件以及合成固定动作重放对真实选择内核的完整选序和门记录。终端输出未另存。未读真实数据或运行模型，真实重放、线上质量与实际计时待独立执行。
