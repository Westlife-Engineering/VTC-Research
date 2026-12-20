# E001 批量计时作业

[计时协议与结果字段](REALTIME.md) · [E001 实验计划](PLAN.md)

`real_eval.timewave` 把一组显式候选展开成有限清单。每个单元由样本范围、分片、分辨率、投影方式、候选、计时套件和长度集决定。一个物理卡的 worker 从头到尾持有 `real_eval.job` 共用的 GPU 锁。每臂由原 launcher 单独起进程，使用原有的 CPU 亲和性、GPU UUID、源码快照、监控和退出记录。两方向依次测 Full → 候选、候选 → Full。

## 建清单与执行

在 E001 目录加载运行环境，将路径和卡号设为本轮已分配资源。以下 GPU 命令为调用示例，清单、状态、导出和单元测试可在 CPU 上检查。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
export CUDA_VISIBLE_DEVICES=''
cal="$IVT_RUNS/E001/timewaves/cal-norm"
"$PY" -B -m real_eval.timewave plan --root "$cal" --scope cal \
  --projections last all --gpus 2 3 \
  --candidates resize-0.5 resize-0.67 resize-0.8 resize-0.9 resize-1 norm-3 norm-8

"$PY" -B -u -m real_eval.timewave run --root "$cal" --gpu 2 --deadline-unix "$deadline"
"$PY" -B -u -m real_eval.timewave run --root "$cal" --gpu 3 --deadline-unix "$deadline"
```

每个 `run` 命令只执行指定物理卡的分配，可在获配卡上分别启动。校准默认固定 8 ID 和 wall。每个投影栏的缩图曲线和全部目标使用同一物理卡。加入目标时须同时选齐五个缩图尺度。单个 `--gpus` 值可供 quick 或 cal 的全部所选投影栏共用。需要单栏时填 `--projections last` 或 `--projections all`。

main 默认四片，按分片顺序逐项给出 GPU。两个投影栏共享该分片映射，适用于同片的目标与缩图复测。允许显式重复卡号。可按实际资源指定 `--shards 0 2 --gpus 2 3`，之后用相同冻结配置补齐其他分片。按 [REALTIME](REALTIME.md) 冻结校准选择后，把该栏所选缩图加入 main 的候选列表。同一投影栏和分片内，每个获选尺度运行一次。

```bash
main="$IVT_RUNS/E001/timewaves/main-norm-last"
"$PY" -B -m real_eval.timewave plan --root "$main" --scope main \
  --projections last --gpus 2 3 4 5 --lengths 1 8 0 \
  --candidates norm-3 norm-8 "$chosen_1" "$chosen_2"
```

上例假定 `chosen_1` 和 `chosen_2` 是两个不同的校准尺度。重复尺度保留一次。其余实验组另用新的 `--root` 并显式给出候选。`--bank-root` 为有库候选提供冻结库。quick 可用 `--edge 1024` 测协议允许的分辨率诊断。`--suite segments` 单独建组。

## 进度、重试与汇总

```bash
"$PY" -B -m real_eval.timewave status --root "$cal"
"$PY" -B -m real_eval.timewave status --root "$cal" --json
"$PY" -B -m real_eval.timewave paths --root "$cal" > "$cal/accepted.txt"
mapfile -t accepted < "$cal/accepted.txt"
CUDA_VISIBLE_DEVICES='' taskset -c 93-95 "$PY" -B -m real_eval.timescore \
  "${accepted[@]}" --scope cal --freeze-calibration --output "$cal_summary"
```

`plan.json` 保存固定分配。`units/` 下的原子 JSON 更新保存方向、尝试、命令、时间戳、作业 ID 及验收路径。每次尝试有自己的 launcher 日志。失败及未完成证据保留在原作业目录。通过 `paths` 只导出健康的方向配对。只有两个方向均通过的单元才计为完成。汇总多个组时，合并无重复测量身份的精确路径。跨组不能复用 Full 配对。

普通失败使用同卡重新测该方向的两臂，默认至多重试一次。`--retries` 在建清单时设定。OOM 按 E001 计划跳过该单元并保留出错臂。退出信号会在当前单元结束后停止派发。`--deadline-unix` 或 `REAL_DEADLINE` 让已启动作业按原计时边界停止接收新请求。用同一清单继续可保留已验收方向，截止导致的部分尝试不占重试额度。硬中断后重新启动前须等在途 launcher 释放 GPU 锁。若最后一对已写完独立退出证据，worker 会先验收该证据再决定是否重跑。

worker 退出值为 0 时本卡分配全部完成，1 表示存在失败或 OOM 单元，124 表示抵达截止，130 表示收到停止信号后在单元边界退出。

## 同卡补测缺向

整组结束后用 `"$PY" -B -m real_eval.timewave repair --source "$wave" --root "$next" --extra 3` 冻结下一组。仅为未获健康配对且用尽额度的方向再分配三次机会。沿用原题、物理卡、投影、长度、预热与健康标准。父清单与每个单元状态以摘要绑定，所有历史尝试随新清单保留。已通过方向沿用首次有效配对，OOM 不补。新清单中仅在列出的卡上执行 `run`。汇总时仅导出最后一份清单，避免重复。补测次数依据告警和缺项确定，不按速度挑选。
