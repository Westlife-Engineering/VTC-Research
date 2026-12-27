# K · 第 1–7 块前选窗与正常缓存

[结果](../results/earlywin/REPORT.md) · [决策树](../results/earlywin/TREE.md) · [运行清单](../results/earlywin/RUNS.md)

在 E001 根目录使用 `./run`。具体命令、程序快照、父 Run、硬件与样本角色均由运行清单链接。除 CPU 单测外，各次推理、打分和计时都须在包装器下运行。

- `core.py` 固定单视角六产品。按产品以 extra 8 件建正常库，trainfit 16 件拟合位置统计与图分阈值，dev 只评估。检查工件、视图 ID 和两种哈希不交叠。采用 7B 独立视觉塔及 T4 查表前端。每个请求只输入当前 RGB。固定随机对照另用输入顺序和全局种子，跨产品同一序号使用同一随机排序。
- `pilot.py` 全窗回归和粗略计时。它在中间同步，最终多层查三次库，计时请用 `bench.py`。`small.py` 处理完整 336² 输入。
- `measure.py` 每个产品一个 K02 Run，父依次为 M02 汇总、M01 视觉权重、K01r，正式再附 K02-probe。`observations.npz` 含逐层逐格分、窗口选择、B7 偏移、全图缩放、供体和路由信号。图像顺序、参考顺序、列名与拟合统计在 `design.json`，每图数组哈希见 `samples.jsonl`。
- `score.py` K03 按 `PRODUCTS6` 顺序接收 K02 Run。逐件核哈希。分值落盘后才接触正例掩码。每产品每臂按 16 件的自身最大值判定，严格大于为报警。另以同层全图阈值复核敏感性。融合时先将各层图分按拟合总体均值、总体标准差标准化，再等权平均。ROC05 和 AUROC 按产品等权，检出及误报合并计数。
- `bench.py` K04m 接收 K03、M01。按产品加载各臂库，完整计入路由和查表。探测时用 profiler 核实注意力输入长度，正式去掉 profiler。按工件哈希排序，每臂预热 10 件，再顺序和倒序各一次，反向同时翻转臂顺序。
- `pixels.py` K05 检查缩放后 RGB 字节。`exact.py` K06 接收 M02、M01、K05，逐图断言 RGB 命中与 CPU 字典一致，并另测 FP16 patch、B7 位模式及近零余弦误判。RGB 比较时先按合并格和窗口原序重排，再逐元素检查是否相等。每窗固定的 4 个连续行共同覆盖一个合并格，单行顺序不影响整窗字节比较。取第一件相同参考；无命中直接全算。索引和掩码每次在线产生，不复用开发查询。
- `time_exact.py` K07 接收 K06、M01、K03，复算实际动态长度、掩码及 B23 分。`latency.py` K10 接收 K04m、K07、K06，在各自硬件上同件对照。额外按拟合平均可节省行数选择整产品是否启用匹配，仅回放两种已计时路径。
- `context.py` K08 接收 K03、M01，重跑 mean 固定选择并逐件核对基线。block8、block16、neither 在相应全局块屏蔽未选 K/V，全部查询仍实算。它们用于机制诊断，无提速声明。`context_score.py` K09 接收 K08、K03。后缀 `_sel` 在峰值读取前屏蔽未选位置，未减少查库。未屏蔽的禁键对照会读到从实算查询位置接收上下文的正常填充行，应与只读选中行分列。

CPU 单测可在本实验环境执行下列命令。

```bash
PYTHONPATH="$HOME/vtc-envs/e008-train/site:$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
  "$HOME/vtc-envs/fourier-llava/env/bin/python" -m unittest earlywin.test_early
```

## 384 行常驻的后续实验

|入口|依次读取的父 Run|用途|
|---|---|---|
|`compact.py` K11|K03、M01、K09|原坐标 384 行全程执行。补 280² 完整图。|
|`bridge.py` K12|K03、M01、K09|在第 8、16 或两处临时恢复同位正常输入，计算全局块后收回所选行。|
|`compact_score.py` K13|K11、K12、K08|检查每图哈希，按开发件统计，单列近似偏差。|
|`cached.py` K15|K03、M01、K09、K12-probe|把同位均值先投影、旋转，预存正常 K/V。短序列只有 384 个查询，每个可读 784 个键。|
|`cache_score.py` K16|K15、K12|逐格、逐图、逐阈值比较 K/V 版与完整全局块。|
|`bench_short.py` K14|K13、K16、M01|短序列和补齐、缓存版及完整 280、336、392 的独立端到端核分与耗时。|
|`paired.py` K17|K14、K13、K16|同卡耗时差、回看 ROC05 差的工件级配对分析。|
|`swap.py` K18|K15、M01、K16|以相同 K/V 和窗口数改变选择，读取已存 K02 平均偏差，重放自己的选择必须复现 K15 全部格分。|
|`swap_score.py` K19|K18、K15|每种环错配各报，几何另算其余所有单件作为供体时的精确期望。|

计时用正式服务入口 `bench_short.Short.run(im,arm)`，传入一张内存 RGB 和事先固定的臂名，返回 Python 浮点分数。服务对象按产品由视觉塔、布局和 8 张正常参考建立，不接收查询清单或期望预测。K18 和 K19 的错配处理只作诊断，缓存中没有开发查询。

`decompose.py` K20r 的父 Run 依次为 K18、K19、首次 K20。当前图和三个错配的选中缺陷格集合比较只在评分后做。枚举位置覆盖的几何检查不为错配重新推理。K20r 分开列出微小与其余异常的分母，某个产品没有其余异常时该项留空。三次错配以同一件的平均增减汇报。

单测现有 15 项，覆盖窗口长度、选择、回填、同分判定、图分、位匹配、RGB 顺序、角色隔离、静态策略输入独立性、选区嵌套、精确机会积分、顺序贡献与共享正常阈值。

## K21　不同预算和配对可见性

L3f 额外读取 G02 同产品同类型不同工件的可见性配对。每产品一个 K21 Run，元数据和逐图哈希在 design.json、checks.csv。K22-score 的 summary.json 中 index 为产品到 K21 Run 的映射。下列接口校验归档、图序、每行哈希、选择数量和嵌套关系。

```python
from earlywin.width import load, ARMS, DEPTHS, Wide, FILL
from scorecard import read
from vision.analyze import reduce

p, rows, h, g, ref, maps = load(read(k22_run_id)["index"][product])
heat = maps["mean384", 23]
kept = heat != FILL
image_score = reduce(heat, 2)
```

行顺序为 `rows+h`。rows 为训练池拟合 16 件及开发工件，h 为另一件 C1 无标注但其他视角有异常的工件。g 中 pos、neg、ix 是 rows 的整数索引，tiny 为 rows 长度的布尔值，close 与 h 对齐。按 `rows[g["ix"][i]]` 对照 `h[i]`。只在 pos 与 neg 间算常规检出指标，绝不把 h 当正常件。

- maps[(arm,k)] 只读 float32，形状为 (len(rows+h),196)，原栅格 14×14 行优先，每格为 4 个子格的最远距离。未选格固定为 −10000，不能拿它做归一化。ARMS 为 mean256、mean384、mean512、fixed256、fixed384、fixed512、full。DEPTHS 为 8、12、14、16、18、20、23。
- 256、384、512 分别选择 3 整 2 半、4 整 4 半、6 整 4 半的窗口。每图同一策略的三个预算互相嵌套，所有深度选择一致。full 的 784 行包含底部右侧角窗。
- 在线单请求在 `torch.inference_mode()` 内先 `s=Wide(layout_392, images, depths=(12,16,23))`，其中 images 为按参考顺序的 8 个 RGB。然后 `st=s.start(im,"mean384")`，逐次 `s.advance(st,k)`、`x=s.read_map(st)`，或 `s.maps(im,"full")`。推进原地修改 st，不能回退或就地改变宽度。服务和查表前端在单串行流使用。收集逐层图时对每层都做检索，和真实只读部分层的费用要区分。
- `width_score.py` K22 先读 PRODUCTS6 顺序的 6 个 K21 Run，再读 P20-score。对全图在 7 层全部位置做独立的 P20 一致性核验。`wider.py` K23 接收 K22，拆分扩宽对原集合和新峰值的影响。后续未实测的宽度不外推时间。

## K24–K34　全图前段与实际收窄

[质量、诊断和实测](../results/earlywin/WIDTH.md)。K24–27 分别用 `factors.py`、`opportunity.py`、`bounded.py`、`stage_space.py` 对同批工件作分位置、同面积随机机会、阶段和共用覆盖分组的比较。后两项复现 U30 的有界读出。交叉分值仅用于解释差异。

K28 使用 K21 的正常上下文和标识顺序。K29 的 `summary.json` 按产品给出正式 K28 的 Run，`source` 指向 K22。以下代码按同一产品读取两套格分。

```python
from earlywin.taper import load
from earlywin.width import load as load_base
from scorecard import read

cfg = read(k29_run_id)
p, rows, h, g, ref, maps = load(cfg["index"][product])
maps.update(load_base(read(cfg["source"])["index"][product])[-1])
assert (maps["peak256_at8", 8] == maps["full", 8]).all()
```

- K28 的键为 `(策略+宽度+"_at"+收窄前层数, 层数)`。策略为 mean、fixed、peak、single，宽度为 256、384、512，收窄前层数为 8、12。格式和哨兵沿用 K21。前段格分与完整图逐位相同，后段传入实际前段输出和原坐标，仅更新所选行。只有 mean 取输入嵌入偏差，peak 和 single 取收窄前最后一层查库结果的窗内前二均值和最大值。
- K29 `taper_score.py` 将多层规则的实际读数、查库数和停止位置同全图、固定宽度对齐。其 `spatial.csv` 使用单层独立阈值。K32 `reversal.py` 使用实际停止策略，逐件分拆新增报警与撤回，另对共享 14 件正常对照的最大值阈值作精确积分。K33 `tail.py` 和 K34 `influence.py` 拆开删除峰值、真实续传和拟合件的影响，检查删一敏感性。
- K30 `taper_time.Detector` 从常驻参考、固定策略、trainfit 的 16×7 两格图分表初始化。在线在 `torch.inference_mode()` 内调用 `score(im)`，返回报警、末读层、检索次数和已读的标准分。完整初始化与 T5 的 4 线程、2×7 转换见 `taper_time.main`。每次只接收单张内存 RGB。K31 `taper_latency.py` 检查占用、正逆序、输出与读数，对同一工件的测量先取均值再做配对分析。
