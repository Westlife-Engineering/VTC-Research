# DINO9 · 峰间距、网格平移和同面积对照

[报告](../results/peakspace/REPORT.md) · [决策记录](../results/peakspace/TREE.md) · [运行清单](../results/peakspace/RUNS.md)

在 E001 根目录通过 `./run` 启动。所有模型分数来自已有 DINO3a 的 B12 全库距离，不重新编码。每次运行的参数与父依赖见清单。单测只用合成数组。

- `peaks.py` 的 `select(x,n,arm)` 接收 (工件数, n²) 原始 14 像素 patch 行优先分数，返回图分、真实峰位置、最低入选分和可选的分区 ID。原网格先选各格最大，取两个格，格内并列按原 patch 顺序，格间并列按分区顺序。距离抑制则直接在 patch 平面取最大，并排除距它不超过指定半径的第二峰。平移网格严格截断边界。额外八格覆盖按每个 patch 到任意获胜位置的最近距离取八个，并列按行优先。
- `read.py` 依次读取 DINO3a、DINO4 和 DINO5，五档各独立重放。用局部 3×3 分数加 DINO5 的裕量作每个 patch 的上界，保留上界不小于最终末位峰的候选，逐件验证剩余集合仍得全部峰索引和图分。保存逐件位置、分数、定位、估算精查个数和哈希。每个分片的 `macro.csv` 对产品宏平均，报警和命中计件。`work.csv` 对 506 件按工件汇总。
- `pair.py` 读取 DINO9-read、DINO4。每个读出独立用拟合件标准化，完整表记录原始分数和实际调用，按 DINO4 的 ±1.5 规则求末读位置及报警。m14 联合定位按每个可能的 14 件最大分重新确定实际停止位置。
- `check.py` 读取 DINO9-pair、DINO9-read。重放同一对照的原分直接替换、只重拟标准化、再重拟阈值，用相同产品相同拟合件的成对删除复查。仓外保留按工件列出的正负交换。

## 稳定读取

```python
from peakspace.pair import load
from smalltower.pairs import formula, online

rows, hidden, groups, tiny, bank = load(dino9_read_id, product)
x = bank[280, "g2"]["z"]
y = bank[784, "far32"]["z"]
cut = formula(x, y, "r15")[:16].max()
alert, called = online(x, y, cut, "r15")
```

`score`、`z`、`need` 使用 rows + hidden 顺序。rows 前 16 件为正常拟合，之后为开发件。hidden 是同品同类型的另一件异常工件的 C1 无标注图，只用于可见性比较。各定位字段仅对应 tiny 的整数索引所指开发微小正例。引用已有完整分数仅用于离线回放。线上只在首分界限不确定报警时获取后者。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$HOME/vtc-envs/e008-train/site:$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
  "$HOME/vtc-envs/fourier-llava/env/bin/python" -m unittest peakspace.test_peaks
```
