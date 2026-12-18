# P24 证据定位与复算

从 E006 目录加载 `runtime.sh`，进入 `extension/switch_effects`。在独立 tmux 窗口中运行。新建副本的 P24 首次运行需先取得上游签收，调用 `se_compute.py seal` 一次，再以 `se_compute.py run --workers 7` 生成并签收证据，出表时去掉各自 `--verify`。已有封存的复算命令如下。

```bash
p24_cpu() { "$PY" -B -u ../operations/control.py run "$@"; }
p24_cpu se_compute.py check
p24_cpu se_compute.py run --workers 7 --verify
p24_cpu se_report.py --verify
export PYTHONPATH="$R/expert/isolated:$PYTHONPATH"
p24_cpu se_validate.py --verify
"$PY" -B charts.py --verify
```

计算封存 `$R/extension/switch_effects/seal.json`，运行指针 `$R/control/switch-effects-id`，签收位于指针对应的 `$R/runs/<run>/accepted.json`。逐分片比较哈希。所有查询保持原来分区的产品内次序。`results/cases.csv` 依次对应零起始的 459 个点。`origins.csv` 记录连续子段与来源，official 为全部原段，widest 为每条线的最宽原段，all12 为 12 种读法均过，point 为 5 个实数点，M15 和 iso26 为剔除相关检查，slack 为余量诊断。区间左开右闭。`rule` 低到高 12 位按 (原、严格、含并列) 报警、(原、归并) 两库宏 AUROC、(原、归并) KSDD2 AP 排列，AP 最快变化。`spare` 只在该点全部处理均过且两库三套报警允许少检一张并多报一张时为 1。

## 分片格式

`products/00..27` 对应 VisA、MVTec、KSDD2 的 12、15、1 个产品，同库按产品名。`order.json` 给出库、产品、cal/test 行序与哈希、端点列和产品专用别名。`input.npz` 保留端点顺序的 cal/test 分差、五种风险、原库行序号、置换索引、测试标签（0 正常、1 微小、2 其余异常），以及留一正常分、均值和线性插值的 95 分位。五种风险依次为 P4、MS0740、MS0165、MS0924、mean4。cal_perm、test_perm 每行给出一次整组置换，对原高档掩码作索引。用于当前端点的留一值必须齐全，无关的对照列允许缺失。

`effects.npz` 原始轴如下。d 为方向，先原后反。h 为分辨率，先原分后最近 1/8 严格报警。方法轴依次是 L、U、W、AP192、Bm、Rm、Am、Bq、Rq、Aq、原 L 的校准配 W 测试、W 校准配 L 测试。指标为微小检出、误报、总检出、AUROC、AP 与等 5% 误报率的微小插值检出数。库级数值在产品间累加后对 AUROC 和 AP 除产品数，最后一项除以微小图总数。所有排序指标在文件里均用 0−1 标度。

| 数组 | 轴 |
| --- | --- |
| controls / control_cuts | h × 对照 × 指标，或仅原始 24 个对照阈值 |
| counts | 点 × d × 低高档 × 校准图数、测试正常、微小、其余 |
| shift | 点 × d × 均值差、分位差 |
| observed / cut | 点 × d × h × 方法 × 指标，或去掉指标轴的阈值 |
| alarms | 点 × d × h × 方法 × 对照（L、AP192）× 低高档 × 三类真值 × 都不报、新增、消失、两者都报 |
| pair | 点 × d × h × 正例低高档 × 负例低高档 × L 次序 × W 次序。各次序为负、平、胜 |
| within | 点 × d × h × 低高档 × L、U、W、AP192 × AUROC、AP。缺类时为 NaN |
| shuffled | 点 × d × h × 两者、仅校准、仅测试 × 255 × 指标 |

在运行入口导入 `se_read` 后调用 `rows, links, data = se_read.read()`，核查输入及签收并恢复产品、库级数据。`data[d]['raw']` 的首轴为产品，置换单独保存在 `data[d]['shuffled']` 的库级聚合中。`data[d]['wins']` 为点 × d × h × 方法 × 24 对照，`se_read.quality(data)` 取三库交集。`all_controls.csv` 和分库 quality 表内的 24 位字符串从左到右按 `order.json` 前 24 列，1 为胜，按字符串读入。`pairs.csv` 的档内比较取可评价产品均值，高档是 U 减 L，低档是 L 减 U。`factorial.csv` 中 first/second 在 calibration 行组为校准与测试，在 mean/q95 为位置差与其余变化。interaction 已均摊。`shuffle_*.csv` 的 above 是随机值高于实测的次数，误报越低越好。
