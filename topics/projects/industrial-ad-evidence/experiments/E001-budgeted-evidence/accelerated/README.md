# 当前 RGB 的低开销推理

[决策树](../results/accelerated/TREE.md) · [报告](../results/accelerated/REPORT.md) · [运行登记](../results/accelerated/runs.md)

适用设备为本实验 gpu39 的 RTX 2080 Ti，推理环境沿用 [T03](../kernels/README.md) 和 [M02 独立视觉塔](../contrast/standalone.py)。仅适用锁定的 3B/7B 图像处理器、PIL 单张 RGB、方形目标尺寸 392 或 672。视觉编码为 FP16，最近邻查库为 FP32，最高格求均值及层分归一采用 FP64。无语言调用。未更改公共实现、原始权重、词表或质量对照。

## 单塔接口

从带 GPU 锁的 E001 任务中调用。单实例服务单产品和一个串行请求流，当前策略为 7B 392，另可选择 `b18`、`b12_16_18`。下面的 `rgb` 是本次输入的 PIL RGB 图像。

```python
from accelerated.deploy import detector
from common import product_rows
from contrast.standalone import VisualOnly
from roles.data import load_rgb
from scorecard import read

m02_check = "20261226T205733Z-gpu39-1f6d7ffae372458eaa2393968ac237af"
engine = VisualOnly(read(m02_check)["source"], "7B")
p = "bottle_cap"
refs = product_rows(p, "extra", roles=("extra",))["extra"]
fit = product_rows(p, "trainfit", roles=("trainfit",))["trainfit"]
policy = detector(engine, "band16_23", list(map(load_rgb, refs)), list(map(load_rgb, fit)))
result = policy.score(rgb)
```

[deploy.py](deploy.py) 只接收既有模型、8 件训练参考与独立 16 件训练正常图像。参考和正常图像不能复用同一工件。固定融合取每层标准分等权平均。按需方案根据首层标准分距离该层拟合最大分不超过 1 决定是否继续。最终分数严格高于完整策略在 16 件拟合件上的最大值才报警。`result` 含 `score`、`alert`、`called`。`called` 专指触发按需续算，固定融合为假。按需触发与最终报警是不同事件。

## 直接调用及限制

- [front.py](front.py) 的 `Layout(engine, side)` 预先运行实际处理器生成查找表和位置。每次 `layout.begin(rgb)` 都重新缩放并复制当前图像，返回可续算的游标。`layout.advance(state, depth)` 原地推进，`state.raster()` 返回该层行优先合并格及四个子格特征。392 沿用缓存稠密掩码，672 沿用等长窗口分组。
- [static.py](static.py) 的 `Runtime` 只持有网格、参考库、分层归一参数与拟合阈值。在 `torch.inference_mode()` 中调用 `runtime.run(rgb, slot)`，其中 slot 来自 [M05](../contrast/runtime.py) 的 `plans()`。需要录图时先做一次 `runtime.capture(slots, reference_rgb)`。设备地址、图形对象、所有引用张量及模型需在运行时存活。运行后保留的输出会被同一图的下次调用覆写。低级 `stage` 用于数值审计，调用后缀前须在同一实例上刚刚执行同件前缀。业务侧通过 `run` 保持执行顺序。不要并发复用这些可写缓冲区。
- [stripes.py](stripes.py) 限 1024² RGB 输入。4 个 PIL 工作线程同时处理当前图像的四个输出带，同一工件内并行，未跨工件预取。销毁线程池时调用 `close()`。仅在审计过的 Pillow 和尺寸上主张实测逐字节一致。
- [fusion.py](fusion.py) 为 M06 单次及多次读数，固定多层可一次取回图分，按需始终先在主机读首分。各层用原始图像的同一个游标。跨塔则从同一原图独立缩放，避免从较小图二次放大。

## 证据重建

[核验输入](audit.py)、[同步拆解](stages.py)、[录图检查](capture_check.py)、[逐子格检验](equivalence.py) 与[缩放检验](stripe_check.py) 分开执行。[bench.py](bench.py) 现场配对 M05 和前端实现。[bench_fusion.py](bench_fusion.py) 对照 M06。[verify.py](verify.py) 对齐全部时序与质量记录。[mixture.py](mixture.py) 保持每品占比，分层重加权已测时序。[cold_launch.py](cold_launch.py) 在单卡锁内为每个策略启动独立 [cold.py](cold.py)，实际拟合和查询完才读取归档得分。

在 E001 目录运行下列指令可检查 CPU 实现和由既有登记重建表格。GPU 命令和代码快照见每个 Run。仓外输入与日志需要保留原始本地路径。

```bash
OMP_NUM_THREADS=1 PYTHONPATH="$HOME/vtc-envs/e008-train/site:$PWD" ~/vtc-envs/fourier-llava/env/bin/python -B -m unittest accelerated.test_cpu
python3 -B -m accelerated.export
```

## 有界二元判决

[binary.py](binary.py) 与 [U21](../decision/bounded.py) 使用同一个有界公式。给定本件首分 x、上限 r 和正常拟合切点 t，仅当 x−r≤t<x+r 才需要读末层。干预可能影响连续分数的排序。这里唯一对外的预测是报警，定时期间留存动作和实际执行过的每一层标准读数，方便事后核实。下例要求 1024×1024 RGB 和四个常驻 PIL 工作者，图像次序任意。模型和训练输入同单塔接口。

```python
from accelerated.binary import ARMS, OnlineBinary
from accelerated.binary_run import fit as fit_binary
from accelerated.front import Layout
from accelerated.stripes import Stripes
import torch

pool = Stripes(4)
try:
    with torch.inference_mode():
        runtime, fitted = fit_binary(Layout(engine, 392), list(map(load_rgb, refs)), list(map(load_rgb, fit)))
        detector_binary = OnlineBinary(runtime, pool)
        alert, continued, observed_z = detector_binary.score(rgb, ARMS["16_23.clip50.need"])
finally:
    pool.close()
```

该接口为同品五层同时驻留的比较实现。上例的报警有与固定 `16_23.clip50.all` 相同的切点和判决。更换为无界均值需要另外拟合切点。固定读数一次性回传，按需先读取首分再决定是否追加。打乱臂使用各产品已知追加总数，仅适合作为回顾对照。[binary_plan.py](binary_plan.py) 核验控制回放，[binary_run.py](binary_run.py) 实时计时，[binary_check.py](binary_check.py) 校验归档并逐件配对。

## 多级二元判决

[sequence.py](sequence.py) 按 [U22](../decision/sequence.py) 的有界修正规则逐级读取。读取新层后，当前层的可达区间若完全在报警阈值一侧就退出，否则读取下一层。当抵达最终层时比较两层原始均值与阈值。只对相同有界公式的二元决策保证等价。没有计算末层的请求无法提供完整连续分数。

```python
from accelerated.sequence import ARMS as stages, DEPTHS, Staged, cuts

pool = Stripes(4)
try:
    with torch.inference_mode():
        runtime, setting = fit_binary(Layout(engine, 392), list(map(load_rgb, refs)), list(map(load_rgb, fit)), DEPTHS)
        runtime.cut = cuts(setting["z"])
        service = Staged(runtime, pool)
        alarm, exit_block, z, raw = service.score(rgb, stages["tri12.need"])
finally:
    pool.close()
```

[sequence_plan.py](sequence_plan.py) 以已有单层记录验证控制器，[sequence_run.py](sequence_run.py) 实测 28 个策略。[fourteen.py](fourteen.py) 用原始慢处理器另做第 14 块固定参照，[sequence_check.py](sequence_check.py) 对照逐件实际读取的原始分、标准分、层数和退出深度。T4k 首次提交的脚本遗漏调用入口，原失败登记和修复后的重跑都在索引中。

[tail.py](tail.py) 从 T4i 的单次二元请求复核低异常率情景。条件概率保持产品及标签内的观测分布，按产品总件、正常件或产品等权比较。抽样重复工件，不拆开正反两次。固定产品总数和条件标签后分析响应尾部，没有改变模型、校准点或在线动作。

## 矩形分块检索

[tiled.py](tiled.py) 同卡对照原始 7×7 分块和 [P24](../retrieval/tiles.py) 的 2×7 分块。这里的尺寸表示检索矩阵如何分批计算，每个查询的 3×3 支持域和八张参考保持不变。实际读取 `bank(x).topk(2).values.double().mean()`。另设 [tiled_check.py](tiled_check.py) 核对 T4k 已归档的逐层原始读数、归一值、动作和实际时间。矩形实现需留意每个读出层复制更多参考向量的显存代价。

## 动态窗口与固定全图

[T5 分支](../results/accelerated/T5.md) 用 [retile.py](retile.py) 从 7×7 的 BlockBank 中移除每块外围的重叠键，按八参考和 196 个格重排，再重建原库检查顺序、键、掩码完全相等。随后才将这些向量打包成 2×7 库。可独立调用 `retile(block_bank)`。对象只支持本实验 FP32 八参考与 392² 输入。下例使用 [K21 的 Wide](../earlywin/width.py)，按所选空间预算单独拟合读出与终点切点。

```python
from accelerated.retile import StripedLayout
from accelerated.wide import install, policies, calibrate, Detector

pool = Stripes(4)
try:
    with torch.inference_mode():
        service = install(StripedLayout(engine, pool), list(map(load_rgb, refs)))
        width = "mean384"
        arms = policies()
        fitted = calibrate(service, width, list(map(load_rgb, fit)), arms)
        predictor = Detector(service, width, fitted)
        alert, exit_block, z, raw = predictor.score(rgb, arms["tri12.need"])
finally:
    pool.close()
```

[wide.py](wide.py) 中的 `calibrate` 只用 16 件同品训练正常图，不接触独立校准件。每个宽度和层都重新标准化。每次先选择该宽度下需要的完整窗口，后续只在已选窗口上逐层续算。在第 8、16 块全局注意力层，未选位置由训练参考均值的缓存键值补齐。全图入口绕过选窗和补齐。各策略只使用同一种宽度。

[wide_probe.py](wide_probe.py) 先核对 K21 格图。[wide_run.py](wide_run.py) 真图计时，[wide_check.py](wide_check.py) 用 U30、K21 核验原始分、决策和实际退出深度。[wide_bridge.py](wide_bridge.py) 对两组分批时序按全图重复入口逐件核对。所有实例仍需串行，复用时不要同时修改空间预算或线程池。
