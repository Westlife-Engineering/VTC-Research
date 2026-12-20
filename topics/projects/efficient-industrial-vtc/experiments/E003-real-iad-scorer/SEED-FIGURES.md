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

CPU 测试使用仓库中已核验的 42 号复验摘要及其逐轮匹配的主训练轻量表，并经真实汇总函数的行导出接口生成夹具。43、44 的分值用于合成边界覆盖，包括最低损失并列、最低点恰好在第 20 轮和整个臂缺测。人工检查了部分覆盖和合成满覆盖两种成图。真实 43、44 发布表待复验后检查。

```bash
export TMPDIR="$(mktemp -d "$IVT_RUNS/tmp/e003-seed-figure-test.XXXXXX")"
taskset -c 117-118 "$PY" -B -m unittest discover -s tests -p 'test_seed_figures.py' -v
```
