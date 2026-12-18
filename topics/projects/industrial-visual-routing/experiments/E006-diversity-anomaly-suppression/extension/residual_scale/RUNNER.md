# P25 生产队列与签收

P25 使用独立的 `residual_scale` 队列和 [现行授权](../current.json)。启动前核对 P19 九个只读签收、分片和矩阵摘要、三库校准阈值、失败任务处理、所有 worker 的结束记录，以及 watcher 临界区锁确已释放。封存以 [方案](PLAN.md)、[选点实现](SELECTORS.md)、原始控制器、本轮调度入口及相关选点与签收代码为准。两个阶段的 GPU 证据都保留在各自原始位置。

## 分片与产物

沿用 P17/P19 的样本顺序、划分和反向复验样本。共 508 个分片、17,906 张不同图。每图分别运行 71 个新增臂，15 个原参数见证只读回已签收答复。开发表原样纳入 16 张已签收 smoke 图，其余 615 张实际新增。876 张正常图按对应产品正常库整图留一，包含 toothbrush 的 11 张余库。正常签收矩阵为 71 列，查询矩阵依 `common6.ALL + rs_routes.ARMS` 排列，共 135 列。

| 阶段 | 库 | 启动门槛 |
| --- | --- | --- |
| smoke | KSDD2 | P19 放行，P25 源码封存 |
| dev | KSDD2 | P25 smoke 已签收 |
| normal | all | P25 smoke 已签收 |
| cal | VisA、MVTec、KSDD2 | P25 dev、normal 已签收 |
| test | VisA、MVTec、KSDD2 | 各自的 135 列校准矩阵和所有产品阈值已签收 |

各分片沿用原注册目录 `$R/runs/<run>/jobs/<key>/attempt-<n>/`。逐图 `*.json.gz`、对应 `*.ok`、`worker.log`、失败记录和替代分片都留在原路径。每一阶段的 `accepted.json` 绑定 `jobs.json`、`index.json`、`scores.npy`、所用 worker 日志及适用的 `cuts.json`。队列、显卡槽证据、运行日志及封存源码位于 `$R/extension/residual_scale`。

## 输入与签收

查询行从 E006 和 F155 签收索引读回原始答复，核对模型输入、FP32 A0、原相邻格余弦及 F155 top1024 索引摘要。正常行从 P1 与 P16 签收索引读回，并核对余库成员、首模板、整图剔除区间、BF16 原行、留一库 FP32 摘要、前 20 个近邻原始距离和索引、全部 1,024 个近邻摘要、原 Gram 和残差距离矩阵。FP32 CUDA 路径禁用 TF32，保留原分块、稳定并列顺序和十近邻的累加次序。原图、预处理、提示、位置哈希、库签收和实际装载绑定到逐图回执。

CPU 签收从逐图回执恢复 GPU 原 Gram、残差 Gram 和 A0 的精确字节，重算 86 条轨迹与诊断。逐一比较原 λ 为 2、4、8 的 15 条轨迹全部 192 步、最终选集及既有诊断。每个新增臂实际运行单 B1 读出。如果选集相同，核对原位置、yes/no、分差、生成文本与 token、停止原因及 KV 形状。两个 smoke 样本和每个产品首张正常留一样本重新准备图像、重算输入几何和选点，再按逆序重跑全部 71 臂并核对答复摘要。

`rs_accept.load_scores(phase, ds, stamp=None)` 返回签收样本顺序及 FP64 分数矩阵。`rs_accept.load_index(phase, ds, stamp=None)` 返回可经 `contract6.read_row` 读取的原始回执定位。正常行以 `dataset/category/held` 为读回键，查询行使用样本 ID。运行前后均核对阶段配置信息和对应上游版本。

## 操作入口

从 E006 实验目录载入运行时，在 gpu41 的 tmux 中运行长命令。以下命令受表中步骤门槛约束。静态命令可在 P19 释放前运行。

```bash
source ./runtime.sh
export RS="$E6/extension/residual_scale"
export PYTHONPATH="$E6/extension:$RS:$PYTHONPATH"
cd "$RS"
"$PY" -B -u ../operations/control.py run "$RS/rs_plan.py" static
"$PY" -B -u -m unittest -v test_rs_runner test_rs_routes
"$PY" -B -u ./rs_control.py check
"$PY" -B -u ../operations/control.py run "$RS/rs_process.py" status
```

P19 放行后，封存会重新校验前序签收和当前源码，运行 CPU 测试，并把只读副本写入 `$R/extension/residual_scale/sources/<stamp>/`。封存日志和其他长任务日志以 `runner-*.log` 保存。

```bash
OUT="$R/extension/residual_scale"
"$PY" -B -u ../operations/control.py run "$RS/rs_plan.py" seal > "$OUT/runner-seal.log" 2>&1
"$PY" -B -u ./rs_control.py watch > "$OUT/runner-watch.log" 2>&1
```

watcher 使用独立 tmux 会话。在另一个已载入同一运行时的会话中按门槛登记和签收分片。示例以 smoke 为阶段，其他阶段按表替换阶段和库名。

```bash
OUT="$R/extension/residual_scale"
"$PY" -B -u ../operations/control.py run "$RS/rs_process.py" submit smoke KSDD2 > "$OUT/runner-submit-smoke.log" 2>&1
"$PY" -B -u ../operations/control.py run "$RS/rs_process.py" accept smoke KSDD2 > "$OUT/runner-accept-smoke.log" 2>&1
"$PY" -B -u ../operations/control.py run "$RS/rs_process.py" verify smoke KSDD2 > "$OUT/runner-verify-smoke.log" 2>&1
```

失败时从 `$OUT/fleet/failed/` 取得任务键，去掉失败时间戳，核对原因后运行相同入口的 `retry KEY`。替代分片沿用相同任务指纹，完整且匹配的逐图回执可以恢复。九个阶段全部签收后运行 `finish`，检查 GPU worker 结束记录及 watcher 退出。
