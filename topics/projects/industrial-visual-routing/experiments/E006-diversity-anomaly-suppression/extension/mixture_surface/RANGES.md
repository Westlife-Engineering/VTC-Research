# P44　完整位置的范围与代表点

以 [P44 扫描](PLAN.md)和[索引及配对重抽](INDEX.md)的签收为输入。使用五个风险、同一个 CP31 轴和八个动作。每个原样完整通过的扫描位置占一行。按实际启用的动作合并路径，按三库各产品的逐图分数合并同分位置，保留两种数量。联合胜出是每库在 2,000 次配对重抽中同时超过该库全部 24 项对照的次数。位置分层以三库胜出次数的最小值为准，所有门槛均取严格大于。

## gpu41 签收和复验

完成原生扫描、三库索引、逐产品原读数、联合重抽与 P39 逐点核验后执行。签收长任务在 tmux 中运行，在同一工作树单独执行复验。下列入口在子进程内限制虚拟内存为 48 GiB，并记录实际峰值驻留内存。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$E6/extension/mixture_surface"
range_logs="$R/tmp/mixture-surface-ranges"
mkdir -p "$range_logs"
run_surface() (
    ulimit -v 50331648
    /usr/bin/time -v "$PY" -B -u ../operations/control.py run "$@"
)
run_surface ms_ranges.py > "$range_logs/ranges-sign.log" 2>&1
run_surface ms_results.py > "$range_logs/results-sign.log" 2>&1
```

原命令加 `--verify` 后重算并核对数据及签收。日志分别写入 `ranges-verify.log` 和 `results-verify.log`。范围签收记录联合重抽、P39 核验和逐产品复核的签收哈希。结果签收绑定范围签收及各表哈希。验证联合结果时按签收块一次读取至多 8,192 个同分组的位图。范围 NPY 预计每位置 98 字节，按 6,000 万位置估算约 5.48 GiB，另加 NPY 头、CSV 和小型编译缓存。复验逐块比较已有数组，写入过程只在发布单个数组前保留一个临时文件。

## 读数与表结构

- [`ms_ranges.read(fields=COLUMNS)`](ms_ranges.py) 返回签收和只读内存映射。位置顺序为风险、CP31、动作、风险状态。风险顺序为 TM0133、TM0148、TM0177、TM0190、TM0448。`loc` 的五列为风险序号乘 16,398 加 CP31 序号、动作、风险轴状态、drop_fp、drop_both。五列均为 `uint32`，单轴与合并轴有不同的坐标范围。跨片偏移为 `int64`，包括空片。`slots`、`counts` 按 VisA、MVTec、KSDD2 排列。其他列为 `route`、`n_high`、`n_upper`、`score`、`weak`、`radius`、`strict_width`，与 [P34 读取接口](../threshold_surface/API.md)的语义一致。风险轴的连续段在未通过位置处断开，宽度按状态数计。
- [`ms_results.source()`](ms_results.py) 返回含坐标、计数、原生片及逐对照胜次的 P34 兼容 population。用 [`position(r, z, line, u, t)`](ms_ranges.py) 将指定实数映入左开右闭状态。返回值 `-1` 表示该位置未进入完整通过集合。`r.axis_bounds` 提供每个合并 CP31 坐标的起止偏移，可用于区间定位。
- 范围签收为 `$R/extension/mixture_surface/ranges/accepted.json`。表输出至 `mixture_surface/results/paired/`，包括位置分层、逐面汇总、严格过半状态段、逐对照分布、矩形、代表点和 P39 重合点计数。超出单表分块行数时使用 `-001` 起的编号。`rectangles` 按状态数、真实面积和尺度化最小边报告最大的逐点合格矩形，包括完整条件及 `drop_both` 两种范围。真实面积和最小边使用有限边界。门槛沿用 P34，增加 1,080、1,100、1,120、1,130、1,150。矩形表提供四个闭端状态下标和可直接重查的代表点。
- RGD341 的 `representatives` 保留 TM0133、TM0148 在 1.26 及 TM0177 在 1.30 的三个指定 CP31 档，同时保留 [PLAN](PLAN.md) 的外窗端点和 TM0177 窄窗端点。表中 `outside_full` 保留未进入完整通过集的位置及其两轴边界。各点独立达标矩形与整矩形的同次重抽交集是 [PLAN](PLAN.md) 中的两项验证。

## 开发核对

```bash
"$PY" -B -u test_ms_ranges.py
"$PY" -B -u test_ms_ranges.py --sample
```

原生 CPU 小试读取 CP31=0.435696935861624 所在的五个已签收扫描片。五片保留位置合计 714,720，逐片与原计数相符。TM0448 片的首个合并坐标为 71,256。45 个直接按逐图阈值分支重算的动作和人数探针与范围编码一致。日志 `$R/tmp/mixture-surface-ranges/native-smoke-02.log` 包含扫描协议、五片签收哈希和资源记录。六项合成测试通过，覆盖空片、邻接 FP64 端点、门槛等号、单删分层、重抽位图差异、指定点缺失及范围与结果两阶段的签收与复验。日志位于同目录的 `unit-03.log`。全域联合结果、正式范围签收和正式复验待调度。
