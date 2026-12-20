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

## 更换未产出有效方向的测量单元

2026-12-21 北京时间 03:16，以下补测分配已在 gpu41 写入独立计划。原有通过项保持冻结。换卡依据为设备健康拒收或分片尚未开跑，未用测得的时延或答题表现挑卡。相同正反向、Full 与方法的同卡约束保留。计时口径见 [REALTIME](REALTIME.md)。

| 原清单与状态 | 新清单 | 卡 | 新计划 SHA-256 |
|---|---|---:|---|
| `quick672-r3` 卡 3 的 `0001`，末位 prefix-8 正反各 12 次健康拒收 | `quick672-shift`，原流程零间隔 | 2 | `3e5e4689f4802e8ef4b0898820a649417ae894bb69b93838897012008c45bad4` |
| `seg672` 卡 5 分片 0，首配置两向各 3 次拒收，余下未启动 | `seg672-s0`，全部 23 臂 | 4 | `830c40d926f31fbce4d9bce434c46aa527513c17a85a461eb9339fa2b9334f53` |
| `seg672` 分片 3 未启动 | `seg672-s3a`，5 个缩图、Uniform 和 Norm 各两档、DIV-3 | 1 | `8c73ccf5a1cac319a29c60095a2b8bb3c2829c5a4124756cdf2d9888d3b6b334` |
| 同片 | `seg672-s3b`，DIV-8，另加 VS、Balanced 和 AP192 各两档 | 7 | `03a0fc6db2690ccfa2e0dd9fc44ddb63c97025c05c0f16fd5547cc2e8ce124f6` |
| 同片 | `seg672-s3c`，P61、merger-only 和 prefix 各两档 | 0 | `d8c5de1ef14e4dd51476b47ab84fc64602f27579141c757416b838150a083ddd` |

若原分段分片 1、2 用尽重试，补测清单使用 `repair --replaced-shards 0 3`。程序检查被替换整片没有已接受的方向、中断、显存失败或其他错误，并保留原尝试文件摘要。已换卡的同片各自用独立清单，原清单与补测链均进入[作业登记](REAL-REGISTRY.md)。不同板卡的分段绝对毫秒不能直接做因果相减。

## 恢复评分输入

[清单核对](real_eval/time_inputs.py)按计划核对设备、长度、冷启动检查、双向接受序号、作业路径及完整分母。输出交给 `real_eval.timescore` 复查每个原始作业。每条链只给最后的清单。下列示例从 E001 目录执行，`main_leaf` 是主表最后一份清单目录。补测后相应替换列表中的路径。

```bash
export CUDA_VISIBLE_DEVICES=''
time_root="$IVT_RUNS/E001/time"
"$PY" -B -m real_eval.time_inputs planning "$main_leaf" > "$stage/plan-jobs.txt"
mapfile -t plan_jobs < "$stage/plan-jobs.txt"
"$PY" -B -m real_eval.timescore "${plan_jobs[@]}" --scope main \
  --skip-projection-audit --output "$stage/wall-planning"
"$PY" -B -m real_eval.time_inputs quick "$time_root"/{quick672-r3,quick672-shift,quick1024} > "$stage/quick-jobs.txt"
"$PY" -B -m real_eval.time_inputs main "$main_leaf" "$time_root"/{seg672,seg672-s0,seg672-s3a,seg672-s3b,seg672-s3c} > "$stage/main-jobs.txt"
```

`planning` 是[定容协议](LATENCY-POWER.md)事先指定的 16 个候选、末位投影、4 片、双向、两侧，共 256 个进程。固定 1、固定 8 及自然生成一起核对。只用自然生成做定容，不等全投影或分段，也不提前取未完成单元。主表另合并两种投影、全部 23 臂和分段，重做投影一致性审核，并核对定容的 128 对进程及退出摘要与最终主表一致。

## 主表末位投影的同卡补测

北京时间 2026-12-21，`main672`（清单 SHA-256 `fef96c32f4687a482209c76b1e59639af7d33486ea8e402a818d91db7bafa026`）分片 3 的末位投影 Norm-3 正向连续三对因健康检查被拒收，反向在第二对通过。为避免[定容](LATENCY-POWER.md)等待不参与定容的全投影作业，可在四个 worker 都跑完正在处理的完整单元后换清单。使用如下规则。此项调度变动与题目答案、实测耗时无关。

1. 四片按原顺序运行至末位的 16 个目标均已完成尝试。只向自身 `real_eval.timewave run` 父进程发退出信号。worker 以整个单元为边界退出，保留运行日志。不得终止正在测量的 launcher 或模型进程。
2. 在全部物理卡的作业锁都已释放时，用下列入口生成子清单。仅允许原主表墙钟波次。所有已启动单元须处于终态。故障需为设备健康告警，未启动单元不能有任何尝试或已接受方向。记录原单元哈希、未启动 ID、父子清单互指和新重试额度。保留全部原次序、软硬件映射和双向约束。每方向额度由 3 增至 7，已通过的方向直接复用。
3. 后续只在子清单上启动，先补同卡失败方向的整对，再按原顺序推进。若仍缺方向，在同样的健康规则下另建补测清单。没有完整 256 个已接受主表进程、同片两向同卡和退出摘要，不能用于定容。

```bash
time_root="$IVT_RUNS/E001/time"
"$PY" -B -m real_eval.timewave repair --source "$time_root/main672" \
    --root "$time_root/main672-r2" --extra 4 --carry-unstarted
```

[回归检查](tests/test_timewave.py)覆盖活跃锁、未完成单元、先前已接受方向、历史尝试父级追溯、重复换清单和回执篡改。无未启动单元时沿用普通 `repair`。

## 配卡和定容证据核对

独立复核指出，配对时和登记时已核原件，汇总入口此前只核获选路径、长度、启动参数及单元状态。现 `time_inputs` 还沿补测链追溯每个已接受方向的原波次，核对历史单元摘要、启动请求、卡号、UUID、两侧 CPU 绑定、作业 ID、退出凭据、标签与健康信息。只访问该次任务所选的单元，未完成的全投影数据不进入定容。校准 84 对以及已关闭快检中成功的 30 对通过核验。三档生成长度须引用同一配对。

主表完成后以下列方式对照定容证据。两份摘要都需要独立记录的 SHA-256。按候选、分片、方向逐一比对 128 对实测进程的设备、两侧完整路径及退出 SHA-256，要求集合和映射均相同，最终表另须已执行投影复核。

```bash
p="$IVT_RUNS/E001/scoring"
CUDA_VISIBLE_DEVICES='' taskset -c 90-91 "$PY" -B -m real_eval.time_inputs compare \
  "$p/wall-planning/summary.json" "$planning_sha" "$p/time-main/summary.json" "$main_sha"
```

### 2026-12-21 首轮同卡续跑

北京时间 07:17:48 创建 `main672-r2`，计划 SHA-256 为 `285f9af97cf41ce7d26abd8169deb671ef38ef980f205bef2fb30f5a892fe794`，父清单为上面的 `main672`。父清单四个 worker 都在完整单元结束后退出，记录的返回码均为 130。共 123 个已执行单元，119 个两向齐全，4 个只有一个合格方向。共接受 242 个方向的配对，另有 78 次健康拒收。所有原始记录和 123 份单元摘要保留在 `$IVT_RUNS/E001/time`。新清单仅补四个缺向及 61 个未启动单元。

| 固定原卡 | 单元 | 候选 | 投影 | 补测方向 |
| ---: | --- | --- | --- | --- |
| 1 | `0024` | ×0.67 缩图 | 全序列 | 反向 |
| 3 | `0145` | Norm 192 | 末位 | 正向 |
| 3 | `0147` | DIV 192 | 末位 | 正向 |
| 3 | `0152` | Balanced 72 | 末位 | 正向 |

定容取其中末位投影的三项和其他已接受方向。在父清单上已有 125/128 个合格方向，完整分母为 16 个配置 × 4 片 × 2 向，每个方向都包含本次 Full 和候选两个独立进程。对分段与墙钟交叉解读时，参见[逐请求成本](SEGMENT-COSTS.md)。
