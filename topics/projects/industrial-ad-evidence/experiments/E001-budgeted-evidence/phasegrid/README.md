# DINO7 · 两倍尺度下的独立位置采样

[报告](../results/phasegrid/REPORT.md) · [计划与决策](../results/phasegrid/TREE.md) · [运行清单](../results/phasegrid/RUNS.md)

每个 Run 通过实验根目录的 `./run` 执行，参数、父依赖和硬件见运行清单。DINO7 延用 DINO3a 的八件正常参考、16 件正常拟合和 G02 配对顺序。仅使用六品开发材料。

- `grid.py LOW` 用同一套 DINOv2-S/14 完整第 12 块和最终 LayerNorm。低图由 PIL 双三次缩放。高图输入有两类，up 先缩到低图再放大两倍，native 从原 RGB 直接缩到高图。查询和参考各自独立。使用 FP16 编码与 FP32 归一化及检索，禁用 TF32。没有重新训练或改动塔。
- `score.py` 在预测保存后才读取掩码。低、高原生单图分数逐件回归 DINO3a。两种物理网格、四种高图输入对、每边四种固定相位加全部，共 200 个高图读出；另有两个低图读出。把低图距离复制四次的算术对照对全部 25 种位置选择均应严格等值。每个输出按其最终前两格计算图分及定位，并额外记录真实获胜 14 像素子格。每产品逐图分数和单臂汇总见对应 Run。
- `parts.py` 读取一或两组正式评分。先按相位组对每个独立读出的指标求平均，随后对 2×2×2×2 设计的 24 种变化顺序取平均贡献。另列同相位、错相位、单边恢复细节和逐品剔除。各指标只计算一次工件分母。

## 稳定读取

```python
from phasegrid.score import load, queries, region, support_index
from scorecard import read
import numpy as np

side, low, high = load(read(score_job)["job"], product)
z, phase = queries(high[:, 1, 1], "all", "01")
where = support_index(side)[np.arange(z.shape[1])[None], phase]
heat, patch = region(z, where, side, coarse=True)
```

`low` 的轴是工件、低图 28 像素合并格、格内四个原始 14 像素子格。`high` 的轴是工件、查询输入、参考输入、高图 28 像素合并格、查询相位、参考相位。每个值是给定查询子格在全部八件参考同一个固定相位中跨位置的最小余弦距离。输入 0 表示 up，1 表示 native。相位 00、01、10、11 为行优先。每件只固定一次相位，所有区域使用同一个偏移。每一查询子格可以独立找参考。参考全相位先取最小距离，再对查询全相位取最大。并列按行优先。示例输出 `patch` 为高图真实子格平面上的扁平索引。

工件顺序为 `evidence.verify.groups(product)` 的 `rows + h`。h 包含同产品同类型的另一异常件，其 C1 无标注而其他角度有可见缺陷，只作可见性配对。高图相位选择在完整编码后进行，未减少塔的计算。

## 测试

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$HOME/vtc-envs/e008-train/site:$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
  "$HOME/vtc-envs/fourier-llava/env/bin/python" -m unittest phasegrid.test_phase
```
