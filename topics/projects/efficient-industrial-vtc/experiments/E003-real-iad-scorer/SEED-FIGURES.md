# S0 · 随机种子复验图

图表读取 [20 轮种子复验](SEED-CHECK.md) 的 CPU 核验输出。种子 42 来自已完成的[独立 20 轮复验](ADAPTIVE.md#独立重训结果)。三头各自比较 42、43、44，缺少通过重放核验的臂时保留缺测标注。

- `loss.png` 的上排为训练加权 BCE，下排为设计集加权 BCE。种子对应不同颜色和线型。空心菱形标出第 1–20 轮设计 BCE 的最早最低点，灰带标出第 20 轮。同一排共用纵轴，便于比较同一指标在三头间的差异。
- `recall.png` 比较同一臂在最低验证损失轮和第 20 轮的缺陷格宏召回。横轴是召回率，右侧数字为第 20 轮减去最低验证损失轮后的百分点差。圆点可与菱形重合。每图从 576 行保留 72 或 192 行。召回率在 256 张可见缺陷图上先按图计算，随后类内平均，再在 24 类间等权平均。
- `figure-sources.json` 记录三份输入的 SHA-256、图中各臂的 Run ID 和缺测清单。两张 PNG 的元数据也携带同一组输入摘要。

固定设计集上的同臂时点差和跨种子差属于描述性结果。种子同时改变初始化和批序。图表范围是当前设计集的 MLP 打分与缺陷格保留。共同停训判定和设备身份见复验输出的 `heads.csv`、`evidence.json`。

## 从复验汇总生成两张图

在 gpu41 的 E003 目录执行。先按[复验步骤](SEED-CHECK.md#cpu-核对与汇总)导出汇总，并将 `seed_stage` 指向其外部暂存目录。生成器只读取该目录下的三份轻量文件，绘图写入新的外部目录。

```bash
source ./env.sh
cd "$E3"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
export MPLCONFIGDIR="$IVT_RUNS/tmp/plot-seed-sol" IVT_FONTS="$IVT_RUNS/provenance/plot-fonts"
seed_figure_root="$(mktemp -d "$IVT_RUNS/tmp/e003-seed-figures.XXXXXX")"
taskset -c 117-118 "$PY" -B seed_figures.py \
    --source "${seed_stage:?请指定复验汇总暂存目录}/results/seed-sensitivity" \
    --out "$seed_figure_root/charts" --fonts "$IVT_FONTS"
```

生成器核对输入 CSV 的证据 SHA-256、固定缓存和参考摘要、种子与头部覆盖、轮次、分母、指标范围，以及两个端点在逐轮表与头部表中的一致性。可加 `--evidence-sha256` 并传入汇总命令输出的 `evidence_sha256`，进一步固定证据文件。字体及其来源见[主曲线的复算说明](CURVES.md#复算与复核)。

## 已核对

CPU 测试使用仓库中已核验的 42 号复验摘要及其逐轮匹配的主训练轻量表，并经真实汇总函数的行导出接口生成夹具。合成夹具覆盖最低损失并列、最低点恰好在第 20 轮和整个臂缺测。2026-12-21 核对真实 9 臂 180 个验证点后，用固定证据在 CPU 独立复算，训练及验证[损失图](results/seed-figures/loss.png)、[召回图](results/seed-figures/recall.png)及[来源](results/seed-figures/figure-sources.json)均与提交版逐字节相同。

```bash
export TMPDIR="$(mktemp -d "$IVT_RUNS/tmp/e003-seed-figure-test.XXXXXX")"
taskset -c 117-118 "$PY" -B -m unittest discover -s tests -p 'test_seed_figures.py' -v
```

## 格级与图级验证指标

[格级图](results/seed-metrics/grid.png) · [每图最高格图](results/seed-metrics/image-max.png) · [逐轮汇总](results/seed-metrics/metrics.csv) · [证据和代码指纹](results/seed-metrics/sources.json) · [复算程序](seed_metrics.py)

两张图共用 9 条训练轨迹的 180 份 FP32 验证 logits。每轮先核对实物顺序、权重、训练记录、分数摘要和设计缓存。每图 576 格，二值格标签为变换后的掩码有交集，图标签为本视角缺陷可见。格级在所有格子上合并计分，图级每图取最大 logit。两种分类均以 `logit > 0` 为阳性。格级排序、全负诊断及并列值处理沿用[主曲线](CURVES.md)。没有使用语言模型答案或问答阈值。仅在 BCE 最低轮标记菱形，图上的其他峰值不参与选模。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=/tmp
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
export MPLCONFIGDIR="$(mktemp -d /tmp/e003-seed-metrics-mpl.XXXXXX)"
p="$IVT_RUNS/registry/seed-sensitivity-v1"
result=$(mktemp -d "$IVT_RUNS/tmp/seed-metrics.XXXXXXXX")
taskset -c 86-88 "$PY" -B -m seed_metrics --runs "$S0_RUNS" \
  --seed-source "$p/cpu-v1/results/seed-sensitivity" \
  --fonts "$IVT_RUNS/provenance/plot-fonts" --out "$result/metrics"
```

2026-12-21，gpu41。初次缺绘图库，复用本工作区已有的锁定环境。第二次图级 AP 纵轴整数显示会掩盖半个百分点，改为一位小数后输出至 `metrics-v3`，两次逐轮表完全相同。最终来源摘要为 `37e12f88ab564d12bd361a745c066ceca9242e60ac36e2c70defbb0afd2a3399`。另从已安装的 `results/seed-sensitivity` 重算，PNG 和 CSV 逐字节一致，来源索引只有输入目录不同。180 次格级 AP 和 AUROC 相对原记录最大绝差分别为 2.23 × 10⁻¹⁶ 以内和 0，42 号 60 次与主表的全部计数和指标相同。独立读取 180 份原始分数，核对两种粒度全部混淆计数和准确率，另直接枚举正负图对重算图级 AUROC，以每张正图分数为切点重算图级 AP，全部吻合。
