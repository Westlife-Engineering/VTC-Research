# P61-1s 单参考测速对照

2026-12-28 · gpu41 · [代码](../lt/p61_timing.py) · [合成对照](../tests/test_p61_timing.py) · [单参考 R69](R69.md)

## 比较范围

`workspace-inference`。P61-1s 迁移的是 P61-160510 的检索、分流与五个动作。每次只给一张同机位正常参考。单图支持无法留一，因此借用 [R69-1s 的正常训练查询](../lt/r69_fit.py)，从正常图对拟合跨产品共享统计量。原法按产品留一拟合，使用多图正常库。这两种设定分别报告。旧单图二元首判的时间与本次双图问答不跨表计算倍数。

- 宿主和预处理遵循 [E001 计划](../PLAN.md)。448² 待检及参考各有 256 个 merger 视觉token，均取第 8、16、24 块。只在两个图像的中间层恢复一次栅格序，每层每格用全部四个 patch。R69-1s 在参考侧只取典型 patch。LLM 使用压缩后的参考和待检视觉token，保留原空间位置。
- 检索用 FP32，关闭 TF32。merger 取最近正常视觉token的余弦距离，各中层对每个 patch 作全图最近邻检索，再取格内四个距离的最大值。按 merger、8、16、24 顺序得到四幅偏离图。复用 [R69 依赖锁](../lt/routes_r69.py) 中的检索、残差和轨迹代码。两张图及中间特征始终留在原设备。四幅偏离图、Gram 矩阵和需要时的残差 Gram 矩阵传至 CPU。选序返回后由调用者排序，在原设备取视觉token。
- CPU 离线 `fit()` 校验训练清单 route 的 SHA-256 为 `0d34b6ea2ae1b87f2a7548a88be6148354255776f19f73f456517dc433c0e43a`，768 件中仅用 24 产品各 8 件正常训练查询及其第一个训练支持。工件、图像摘要和视角各自查重并隔离。按 [freeze_key](../lt/host.py) 定位 192 张查询和 103 张不同参考的三层缓存，缺失即停。输出为 JSON 兼容字典，含缓存文件摘要集合的摘要、偏离图摘要、统计量、作用范围和内容摘要。由调用者保存并锁定文件。拟合中不使用开发集或报警阈值，不补算缺失视觉特征。CPU 与 GPU 的 FP32 矩阵乘可能有舍入差异，在线使用同一份冻结统计量。
- 计时前调用 `prepare(fit_dict)` 反序列化并校验。在线 `select(routes, k, prepared)` 输入为该请求的图对，返回优先顺序与分支、动作和步数。支持统计和公共元数据可以预载。是否预载参考特征须与对手一致并单列。不能用拟合缓存代替待检图编码。

## 原算法与迁移边界

`workspace-inference`。上游为 [VTC-Research 基线 7da12db](https://github.com/Westlife-Engineering/VTC-Research/tree/7da12db7a8b0bb7196bf786b8d3208bfc1d35961)，所用源文件逐项校验见 [PINNED](../lt/routes_r69.py)。[bank.policy.fit、policy](../../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/policy.py) 的输入是正常训练图对的偏离图，形状为 192 × 4 × 256。沿用各层中位数、MAD 和风险标化。分支规则如下。

| 条件 | 动作 |
|---|---|
| PKB0131 < 1.255 | MS0297 ≥ 0.75 用固定抑制，否则用线性抑制。两条都取 merger 十近邻残差 |
| 其余且 CP31 ≥ 0.435696935861624 | 原覆盖与残差重排覆盖各走一个前缀，分歧达到门限就沿原覆盖继续，否则沿重排覆盖继续 |
| 其余 | 用 [local_stats](../../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007/features.py) 在训练 merger 偏离图上估计各位置截边 3×3 窗口总体均值、标准差。用它们重排偏离值，沿 SIDE 选择 |

[轨迹实现](../../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/native.py) 按保留 K 将原 192 档的 48、178、4 乘 K/192 并四舍五入，最低 1。K=64 时集中度为前 16 与前 64 的正部质量比，前缀 59，分歧门限 1。K=16 时对应 4/16、15、1。SIDE 在 CPU 复用已有偏离图计算局部量，可避免把参考特征或统计量往返搬运。计时要包含真实选序及所需的设备同步。

## 限定核验

`local-measurement`。2026-12-28，gpu41，CPU 合成输入，GPU 隐藏，PyTorch 使用 E001 环境。工作树基线见上，新增模块 SHA-256 为 `967aee0a1f4f5f5d8b67c05b9f17b74746accfbd88a65098cf3abe2fd80b1d22`，测试为 `63ce761751ad8ea3692714c56e58451f5d446a244300f9e03bb91220d2a62468`。从 E001 目录执行。

```bash
source env.sh
timeout 120 "$LT_PY" -B -m unittest discover -s tests -p test_p61_timing.py -v
```

核验三项通过。独立核对正常统计与截边窗口、错误的门与输入拒绝、K=16 及 64 下与 [BankRouter.route](../../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/router.py) 的一致性。最初随机样本未触发高集中原覆盖，增加低秩合成输入重测，两档合计覆盖五动作。对照共用单参考拟合参数，逐项核查四幅图摘要、门值、分支、动作、选序、已排序索引和轨迹步数。原始 CPU 标准输出仅在本次终端，未另存。真实标定另见下文，GPU 质量与计时以各自 Run 为准。本检查不能证明迁移版和原大库的精度或速度相同。

## 真实标定与复核

GPU41 的 CPU 104、105 读取训练区 192 个正常工件和 103 张不同支持，按上述方法拟合两次，耗时 34.85、17.79 秒（local-measurement，进程内含读取和核验，不计模块导入）。两次四幅距离图的合并摘要一致。输出[训练统计](../configs/p61-training-summary.json)按键排序、缩进 2 空格、末尾换行，SHA-256 为 `a626378ee0420ea3b38f7fb79268198a2ba65e6216e2186c9e323f29332d59e3`。只保留拟合后的统计和校验值，无原图、权重或逐图预测。以下为同一环境的只读复算。

```bash
source env.sh
taskset -c 104,105 "$LT_PY" -B - <<'PY'
from pathlib import Path
import json
from lt.p61_timing import fit, prepare
stats = fit()
prepare(stats)
assert stats == json.loads(Path("configs/p61-training-summary.json").read_bytes())
PY
```
