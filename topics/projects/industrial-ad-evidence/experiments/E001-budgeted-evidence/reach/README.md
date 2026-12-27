# M07 · 正常参考的空间范围

[结论](../results/reach/REPORT.md) · [决策记录](../results/reach/TREE.md) · [运行清单](../results/reach/RUNS.md)

在 E001 根目录通过 `./run` 启动。运行清单链接了每次实验的完整命令、依赖、模型、样本切分、机器和仓外证据。各脚本按 `parents()` 次序读取父运行的核验文件。使用已准入的同一批六产品开发件。

- `reach/grid.py` 用 `contrast.standalone.VisualOnly` 和 `vision.prefix`，按 M02 的原位置顺序读取第 8、12、16、18、20、23 层。每塔、尺寸一片，逐品读取八张参考。查询和参考均用 FP16 前向，每个 14 像素子格单位化后做完整 FP32 矩阵乘，禁用 TF32。只保留三个支持范围下的最佳余弦距离，以及全库最佳位置在 28 像素网格的扁平索引。并列取行优先第一格，未保存具体参考编号。每品首件的左上、中央和右下格均另算直接乘积核对。
- `reach/score.py` 用 `contrast.score.load` 逐格核对 3×3 局部，另验证 DINO2 主读出。每种读出都在六品分别打分，报告产品宏均值和工件计数。配对汇总的方向是当前臂减去 `source`，每个位置统计使用实际读出格数。全表、分品、各对照分品、与 M02 最大差、每品逐件图分保存在 Run。
- `reach/attribute.py` 逐品替换局部和全局支持下的三组格分。在全体微小正例与异常标注相交的格上、其余格上及全体正常开发件上分别切换支持，枚举全部组合，只用于评分后归因。每种设定都核验替换前后的端点排序与主实验相同。另在固定的原局部峰位记录扩大支持时的距离下降和位移。
- `reach/budget.py` 通过 `accelerated.front.Layout` 或 `smalltower.encoder.Small` 读取固定层的特征，重复核准三个原支持范围的逐子格值。对每个查询位置在全图均匀无放回抽取候选格，使用固定随机表。每格均保留全部八件参考，每件含四个子格。与 3×3 或 5×5 的实际候选数精确对应。保存所有分数图与全图匹配位置。使用完整乘积后屏蔽，不计服务时延。
- `reach/budget_score.py` 验证候选表、样本哈希、三个原支持的格值和主实验指标。四个种子的每个运行结果独立算阈值和指标，取均值并给出范围，未将种子当作额外样本。

## 读取结果

```python
from reach.score import load
from reach.grid import LAYERS, SUPPORT
from scorecard import read
from evidence.verify import groups

cfg = read(m07_score_id)
job = cfg["index"]["7B"]["672"]
rows, hidden, g, ref = groups(product)
dist, nearest, local_m02 = load(job, product)
d = dist[:, LAYERS.index(16), SUPPORT.index("global")]
cells = d.max(-1)
```

行顺序固定为 `rows + hidden`。rows 的前 16 行是产品正常拟合件，其余为开发件。hidden 均为 C1 无标注但其他视角有异常的另一件工件，只做同品同类型可见性配对。dist 的轴依次是工件、层、支持、28 像素格、格内 2×2 子格，形状末两轴在 392² 下为 196×4，在 672² 下为 576×4。nearest 没有支持轴，只对应全图。local_m02 是 M02 局部原始读出，只有工件、层和格。M07b 的 `reach.budget_score.load(job, product, side)` 返回标签列表、合并格图和全图最近参考格索引。

## 合成单元测试

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$HOME/vtc-envs/e008-train/site:$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
  "$HOME/vtc-envs/fourier-llava/env/bin/python" -m unittest reach.test_reach
```

检查任一位置的候选数量与嵌套关系、与直接乘积的相等性、三类替换的端点等式、按拟合中位数缩放后的排序。只用内存合成数据。
