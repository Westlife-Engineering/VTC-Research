# P44 完整通过位置、逐产品读数与配对重抽

[P44 扫描](ms_run.py)交叉 TM0133、TM0148、TM0177、TM0190、TM0448 的各 16,400 个风险状态与 16,398 个 CP31 状态，沿用 [P34 的八个动作](../threshold_surface/PLAN.md)。阈值状态用各轴闭上端表示。每条轴用独立的 `uint16` 下标，跨扫描片的累计偏移用 `int64`。索引保留所有 `spare_iso_omit` 完整通过位置，保留空扫描片的偏移。

每个产品按校准和测试原始分数的 FP64 位模式建立可逆码本。三库使用相同的扫描位置顺序，各库单独合并逐产品分数完全相同的位置。逐产品复核重算原读数、校准阈值和适用的单删余量。配对重抽沿用有序产品、样本分组与随机流，每次重算产品校准阈值。联合输出保留八项汇总计数、24 项逐对照计数和 2,000 位同次胜全部对照的掩码。

## gpu41 入口

从 gpu41 的 E006 工作树进入。扫描签收后封存索引，长任务通过 tmux 执行。以下 worker 数是可调起点。索引单进程，逐产品原读数支持 1 至 12 个 worker，配对重抽及联合比较支持 1 至 20 个。已有签收加 `--verify` 复验。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$E6/extension/mixture_surface"
run_surface() { "$PY" -B -u ../operations/control.py run "$@"; }
run_surface ms_index.py seal
for dataset in VisA MVTec KSDD2; do
    run_surface ms_index.py "$dataset"
    run_surface ms_points.py "$dataset" --workers 3
    run_surface ms_replay.py paired "$dataset" --workers 4
    run_surface ms_replay.py joint "$dataset" --workers 4
    run_surface ms_replay.py prior "$dataset"
done
```

运行标签依次为 `mixture-surface-index-<dataset>`、`mixture-surface-bootstrap-<dataset>` 和 `mixture-surface-joint-<dataset>`。索引方案、逐产品复核和重合点核验签收分别位于 `$R/extension/mixture_surface/index.json`、`points/<dataset>/accepted.json`、`overlap/<dataset>/accepted.json`。

配对重抽数组按每库 `sum(shapes) × 2,001` 值估算，VisA、MVTec 每值 4 字节，KSDD2 每值 8 字节。联合块约为每库 `distinct × 314` 字节。以上未计入索引、逐点结果及元数据。

## 读取接口

- [`ms_index.read_index(dataset, fields=None)`](ms_index.py) 返回签收与请求的只读 NPY 数组。以 `ms_run.tasks(axes)` 的顺序解释 `offsets[i]:offsets[i+1]`。扫描片中的 `u`、`line`、`state` 给出原坐标。`index` 每产品前 24 项为对照，随后为完整位置。用 `code00` 等码本恢复相应产品的原分数向量。`slots` 把完整位置映到同分组，`owners` 是各组首次出现的位置。
- [`ms_points.check(dataset)`](ms_points.py) 返回逐产品复核签收和只读评分表。产品顺序依 `categories`。
- [`ms_replay.boot.read(dataset)`](ms_replay.py) 返回按产品分块的重抽读数及 AUROC 分母。第 0 列为原样，其后为 2,000 次配对重抽。
- [`ms_replay.joint.read(dataset, requested)`](ms_replay.py) 返回库内去重后的 `counts`、`against` 与按需读取的 `mask`，省略 `requested` 时读取前两项。以 `result[name][slots]` 回映所有完整位置。掩码以大端位序打包，每行 250 字节。

## P39 重合核验

`prior <dataset>` 将 [P39](../tail_mixture/INDEX.md) 的 15 个 CP31 标签逐个映入 P44 闭上端状态，保持风险轴的 FP64 位模式、动作顺序和两项单删标记一致。标签即使映入同一状态，也各自按 P39 原位置核对。五个风险在 P39 的完整位置数依次为 9,976、10,036、14,220、13,566、8,499，合计 56,297。逐库通过签收分块读取涉及的得分组，逐值核对八项汇总计数、24 项逐对照计数与 2,000 位联合掩码。签收记录每个风险、标签所核对的位置数及三种结果数组的 SHA-256。

## 开发验证

```bash
"$PY" -B -u test_ms_index.py
"$PY" -B -u test_ms_index.py --prior
```

开发日志位于 `$R/tmp/mixture-surface-index-check`。合成测试覆盖索引写入和逐文件复验、FP64 邻值与有符号零、独立坐标宽度、空片与重复映入同一闭端的 CP31 标签，以及跨分块按请求顺序读取和单比特差异拒绝。

四项合成测试通过。真实小试在 CP31=0.435696935861624 处重算五个风险的原样切片，和 P39 的 7,445 个完整通过位置逐切片核对。每个风险再选七处，共 35 个位置，三库的原读数与适用单删余量最大绝对误差依次为 3.33e-16、2.22e-16、3.33e-16。对应三库的八项汇总计数、24 项逐对照计数及联合胜出掩码均与 P39 逐值相等。证据为 `unit.log` 与 `prior.log`。
