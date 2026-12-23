# S0 · 逐轮损失、准确率与视觉行保留

2026-12-21（UTC+8），gpu41，Tier 3，`local-measurement`。本页补充[主报告](REPORT.md)，从已保存的验证分数复算。选模和下游权重保持不变。

[交互图表](results/curves/view.html) · [训练日志摘要](results/s0/training.csv) · [验证明细](results/curves/measured.csv) · [输入指纹](results/curves/evidence.json) · [训练和重放作业](results/s0-registry/README.md)

下载 `view.html` 后直接在浏览器打开，数据内嵌。选「1–20」查看早期波动，选「20–140」观察后期趋势。点击图中轮次或在图上按左右键，读出同一轮三头分数。切到「完整尺度」可分辨局部纵轴放大的小差异。静态图左段给前 20 轮更多空间，左右段横轴单位长度不同，同一指标共用纵轴。各指标的纵轴范围不同。

三头各有 140 轮训练日志。第 1–20 轮逐轮验证，第 30–140 轮每十轮一次，共有 32 个验证时点、96 份实测输出。第 24 轮只有训练数据，图表用空值表示未测验证指标。训练时未留存训练集分轮分类指标，不能从训练损失还原。异卡 20 轮重训见[复现记录](ADAPTIVE.md)，不重复计入曲线。

## 同一时点的训练与验证

[交互页](results/curves/view.html)中的「训练与验证对照」允许切换三个头。此时三条线分别为全部训练样本、只取正常件和缺陷可见视角的训练子集、固定设计验证组。横轴仍是实际训练轮次。13 项可选读数包括轮末加权 BCE，以及格级和图级各自的 ACC、平衡准确率、灵敏度、特异度、AUROC 和 AP。未保存权重的轮次留空。「概览」和「损失」的训练 BCE 保留原始在线均值，其他页仍按打分头比较。

![在相同检查点重算三组数据的格级与图级 ACC、图级 AUROC 和 AP。](results/train-replay-figures/accuracy-image.png)

固定阈值下的图级准确率会受训练组的正负比例影响。上图训练全体以缺陷可见的图为正，共 1,365/4,096，虚线子集为 1,365/2,732，验证组为 256/512。见[分母、复算和检查点对应](TRAIN-REPLAY.md)。

## 哪些格子的损失变大

![三头验证损失的正格和负格贡献，以及零阈值的图级检出率和特异度。](results/curves/components.png)

设一格分数为 z，分母 N 固定为 512 × 576 = 294,912。正格项累加 20 × log(1 + exp(−z)) 后除以 N，负格项累加 log(1 + exp(z)) 后除以 N。以双精度稳定形式求和，两项之和复现验证 BCE。另两列 `mean_weighted_positive_bce` 和 `mean_negative_bce` 只除以各自格数，不能直接相加。按正常与可见缺陷图拆分时，两组图数相等，组内均值再等权平均即可复现总损失。

| 逐格头 | 正格项 | 负格项 | 格级 TP / FP | 图级 TP / FP | 格级 AUROC / AP | 图级 AUROC / AP |
|---|---:|---:|---:|---:|---:|---:|
| 第 4 轮 | 0.09488 | 0.05056 | 1,156 / 3,471 | 248 / 175 | 0.9638 / 0.4987 | 0.8895 / 0.9060 |
| 第 20 轮 | 0.17046 | 0.01778 | 1,025 / 1,367 | 243 / 120 | 0.9606 / 0.5552 | 0.9240 / 0.9364 |
| 第 140 轮 | 0.24915 | 0.01066 | 956 / 915 | 234 / 96 | 0.9560 / 0.5486 | 0.9246 / 0.9380 |

第 140 轮的图级 AUROC 仍有 0.9246，但在固定零阈值下，256 张正常图中有 96 张误报。排序、阈值工作点和给定 Token 数时保住多少缺陷格回答不同的问题。阈值未经校准，不能由此声称达到了某个工业误报要求。选择验证损失的过程已经使用设计集，以上结果限同品类开发分析。

## 如何读数

- [格级准确率](results/curves/accuracy.png)把全部格合并。正格为与原掩码相交的格子，共 1,778 格。图级取每图 576 格的最大 logit，256 个正常视角与 256 个可见缺陷视角等量。两种单位都以严格大于零判阳，平衡准确率等于灵敏度与特异度的平均。二元预测与样本量一起列在离线页中。
- [AUROC 与 AP](results/curves/ranking.png)用连续分数。AUROC 给正负同分记半，AP 按不同阈值合并同分，以召回增量加权精确率。图级标签是视角可见性。此处未使用语言模型输出。
- [保留曲线](results/curves/retention.png)在每张图内排序，保留 72 或 192 行原视觉向量，命中至少一格记 1，召回为保住的缺陷格比例。先按图算，再类内平均，最后类间等权。全部可见组有 256 图、24 类，微小缺陷组有 163 图、23 类。后者要求掩码面积占比严格低于 0.25%。绝对阈值不影响这些数。
- [训练和验证损失](results/curves/loss.png)分别来自优化过程记录和轮末固定权重评估。分数来源、样本构成和权重更新时点不同，不用两值之比选择轮次。停训依据[验证窗口](VALGATE.md)，选模取实测验证 BCE 的最低点。[实物配对区间](VAL-SENSITIVITY.md)反映样本波动，不能替代独立种子或跨类迁移。

## 复算与复核

以 [E003 目录](README.md)为工作目录。第一组命令读取 gpu41 上的原始覆盖率、分数与日志。第二组只需仓库轻量表、画图环境与锁定字体。各输出均写入新目录。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES=""
out=$(mktemp -d "$S0_RUNS/tmp-reports/check-curves-XXXXXXXX")
"$PY" -B curve_metrics.py --runs "$S0_RUNS" --out "$out/recomputed"
for f in evidence.json measured.csv
do
    cmp "$out/recomputed/$f" "results/curves/$f"
done
```

```bash
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
export IVT_FONTS="$IVT_RUNS/provenance/plot-fonts" MPLCONFIGDIR="$IVT_RUNS/tmp/plot-env"
"$PY" -B curve_figures.py --root results --out "$out/chart" --fonts "$IVT_FONTS"
"$PY" -B browser_curves.py --metrics results/curves --training results/s0/training.csv \
  --replay results/train-replay a9ee9b791cfc0b2f5ac89721284db38b096c54880e036f7b663b59cd8d16b82c \
  --out "$out/view.html"
for f in "$out"/chart/*.png "$out/view.html"
do
    cmp "$f" "results/curves/$(basename "$f")"
done
```

Python 3.10、Torch 2.4.1+cu121、NumPy 1.24.4、Matplotlib 3.8.4。字体来自 [Ubuntu fonts-noto-cjk 20190410+repack1-2](https://mirrors.tuna.tsinghua.edu.cn/ubuntu/pool/main/f/fonts-noto-cjk/fonts-noto-cjk_20190410+repack1-2_all.deb)，包 SHA-256 为 `ef233024cd327b4175c745bc89693f0c60e75387be28ee1ea403a68a6f3851a6`。取 Regular、Bold 两个 NotoSansCJK 集合，分别以 fontTools 的 `TTFont(path, fontNumber=2, recalcTimestamp=False)` 导出简体中文 OTF。[静态生成器](curve_figures.py)校验两个字体及输入表摘要。[交互生成器](browser_curves.py)只嵌入轻量数表和证据摘要。

独立核查逐个验证 32 个设计缓存分片、39 个训练块和 96 份原始 logits 的摘要与顺序。独立算法重算混淆计数、AUROC、AP、宏召回、命中和分组损失，逐项与导出表一致。总 BCE 与训练时记录的最大绝对差约为 4.164 × 10⁻⁸。另行重建 2,000 次配对重抽，复核最低轮次频数、平滑低谷和差值区间。校核代码的边界条件见[数值测试](tests/test_curve_metrics.py)与[离线页测试](tests/test_browser_curves.py)。
