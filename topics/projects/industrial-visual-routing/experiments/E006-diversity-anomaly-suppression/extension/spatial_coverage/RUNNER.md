# P19 生产队列与回执

生产入口依照 E006 追加研究的 Tier 3 授权。空间覆盖使用独立的 `spatial_coverage` 队列。P17 九个阶段全部签收，且其 watcher 和 GPU worker 已释放后，队列才允许接收 P19 分片。研究试验前封存 [方案](PLAN.md)、选择器与测试、[本地核](KERNEL.md)、生产和验收源码以及两个实际加载的本地编译产物。签收与父证据原地核对。

## 分片与阶段

分片直接沿用 P17 的样本标识、产品分组与片段，合计 508 个分片、17,906 张不同图。开发表重用 16 张已签收的 smoke 图，另外运行 615 张。876 张正常图用对应产品的整图留一分片。每个校准需要 smoke、dev、normal 的 P19 签收。各库 test 还须相应库已签收的校准矩阵和阈值。正常表列是 `wc_routes.ARMS`，查询表列是 `common6.ALL + wc_routes.ARMS`。

| 阶段 | 数据库 | 新图 | 分片 |
| --- | --- | ---: | ---: |
| smoke | KSDD2 | 16 | 8 |
| dev | KSDD2 | 615 | 24 |
| normal | all | 876 | 55 |
| cal | VisA | 6,932 | 152 |
| cal | MVTec | 2,908 | 67 |
| cal | KSDD2 | 1,668 | 35 |
| test | VisA | 2,162 | 74 |
| test | MVTec | 1,725 | 61 |
| test | KSDD2 | 1,004 | 32 |

## 命令

从 E006 实验目录载入运行时。静态核对分片与 CPU 回执测试均可在 P17 完成前运行。

```bash
source ./runtime.sh
"$PY" -B -m extension.spatial_coverage.wc_plan static
"$PY" -B -m unittest -v extension.spatial_coverage.test_wc_runner
```

P17 关闭及源码就绪后，执行下面的封存命令。封存包含本目录的 CPU 单测，并将只读副本放在 `$R/extension/spatial_coverage/sources/<stamp>/`。

```bash
"$PY" -B "$E6/extension/operations/control.py" run "$E6/extension/spatial_coverage/wc_plan.py" seal
"$PY" -B "$E6/extension/operations/control.py" run "$E6/extension/spatial_coverage/wc_plan.py" check
```

在独立 tmux 窗格运行 watcher，并将日志保留在 `$R/extension/spatial_coverage/`。每个活跃 GPU 使用独立的 lane 进程，并由 E006 当前授权检查设备与剩余磁盘。选臂和原始图像保持在所属 lane 进程内。

```bash
"$PY" -B "$E6/extension/operations/control.py" watch spatial_coverage
```

从另一 tmux 窗格使用控制入口。每项 `accept` 按该阶段的生产回执重算选择器，写出 `index.json`、`scores.npy`、`accepted.json` 和校准阶段的 `cuts.json`。不同阶段可独立并行验收。

```bash
control="$E6/extension/operations/control.py"
process="$E6/extension/spatial_coverage/wc_process.py"
"$PY" -B "$control" run "$process" status
"$PY" -B "$control" run "$process" submit smoke KSDD2
"$PY" -B "$control" run "$process" accept smoke KSDD2
"$PY" -B "$control" run "$process" verify smoke KSDD2
```

其余阶段按上表替换命令中的阶段和数据库。查询失败片段时从 `$R/extension/spatial_coverage/fleet/failed/` 取原始任务键，去掉末尾的失败时间戳。确认原因后，用 `retry KEY` 重排同一指纹的任务。回执完整且身份匹配的图可从先前尝试恢复。每个尝试、失败与替代回执保留独立路径。全部阶段签收后运行 `finish`，等待 P19 worker 释放并通知 watcher 结束。

## 原始证据与复验

GPU lane 通过签收 P17 跟随原图、库、预处理、视觉张量和位置编码，正常图复验整图留一的 AP。将新建视觉输入行单位化，以 FP32 在 CUDA 上计算 `x @ x.T`。每张图的只读 `*.json.gz` 回执含完整 Gram 数据，保留下三角（含对角线）原始位串以及上三角相对镜像位置的逐位异或差。将两部分按行扫描并将同字节位分栏，Base64 编码，再和该图其他字段一起 gzip。这样即便上下两侧存在 FP32 位差也能恢复。恢复时核对完整 576×576 行序字节的 SHA-256。AP、signal 与 AP192 的顺序分别有从 P17 签收索引定位的 raw 回执、样本键和各自的摘要。处理时使用这些签收向量的 FP32 AP 和 FP64 signal。

CPU 验收逐行恢复所有 Gram 字节，重算各臂的 192 个选序和诊断，以 GPU 实际答复及反向回执为证据。两个 smoke 样本和每产品第一个正常留一样本重建输入，再按逆序独立推理所有臂，并记录新建 Gram 的原始字节摘要。P5 `FL_plain` 使用 P5 已签收的二进制在同一 Gram 上复算，必须匹配旧选序和算子诊断。与 P5 选择相同 192 个位置的任一 P19 臂还须匹配其位置和答复，验收记录同位置的图数及图臂对数。P5 对照采用已签收答复，P19 读出列由自身选择器定义。

`wc_accept.load_scores(phase, dataset, stamp=None)` 返回样本顺序及签收矩阵。`wc_accept.load_index(phase, dataset, stamp=None)` 返回可由 `contract6.read_row` 打开的原始回执定位。上游 P5、P17 的数据、版本和路径由 P19 封存清单、分片配置和每图摘要绑定。
