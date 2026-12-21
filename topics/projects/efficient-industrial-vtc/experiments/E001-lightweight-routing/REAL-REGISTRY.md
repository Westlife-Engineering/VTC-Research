# Real-IAD 作业登记

E001 和 E002 使用同一 [GPU launcher](real_eval/job.py)。本工具把已启动作业的回执登记为 [工作区 Run 记录](../../../../../protocols/reproducibility.md)，保留失败、拒收和重试。适用范围为 E001 质量、校准、对照、正常库和计时，以及 E002 干预、Full 对照、B1 等价性检查、设计组残差头补查与检查点复查。CPU 评分和统计汇总有各自的来源记录。

## 选择作业及暂存

在 gpu41 的独立检出中加载实验环境。每份显式清单一行一个 launcher UUID，也可用该次作业目录或其 `output/` 目录。相对路径从清单所在目录解析。可以在同一行追加用空格分隔的父 Run ID，例如失败后独立补跑的原始 ID。父记录必须在本批或已登记。重复输入会合并，父关系冲突会报错。

设计组补查使用两个 launcher 根目录。残差头的 UUID 清单用 `--runs E002/residual-design=<清单>`，检查点分片的 UUID 清单用 `--runs E002/epoch-design=<清单>`。也可在 `--runs E002=<清单>` 中逐行给出 `$IVT_RUNS/E002/residual-design/real-jobs/<id>`、`$IVT_RUNS/E002/epoch-design/real-jobs/<id>` 的实际作业路径。`E002` 清单中的裸 UUID 只指向 `$IVT_RUNS/E002/real-jobs/`。两种补查均登记到 E002。按 launcher 的 `START` 行收齐已结束作业的 ID，包含失败分片。重试可在新 ID 后追加原失败 ID。[残差头执行](../E002-defect-context/RESIDUAL.md) · [检查点复查执行](../E002-defect-context/EPOCH-RUN.md)

`--closed-wave` 使用指定的 E001 计时命名空间。先在调度端确认 worker 已停止。对有补测链的同一组仅提供最新的命名空间，工具会沿计划中的摘要绑定验证并回读各级父组。若有不同计划，例如退役校准及重新建清单后的校准，两份计划分别指定。停派的组可以保留未调度单元，运行中的单元会触发报错。答题、库和诊断只读显式清单中的作业，计时只读指定清单和调度回执定位的子作业。

下列示例使用已关闭的 E001 快检、校准、正常库以及 E002 Uniform 先导。旧校准波次曾触发热状态拒收，示例仍保留其每个已启动的臂。新批次用各自的作业清单和已关闭的计时命名空间替换示例路径。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
export CUDA_VISIBLE_DEVICES=''
stage_parent=$(mktemp -d /tmp/vtc-real-registry.XXXXXX)
cat > "$stage_parent/e001.runs" <<'EOF'
20261220T160500Z-gpu41-77faa897bf004f4886f612a40feaae0e
20261220T161922Z-gpu41-0e4d1ccc5ce7400e94c099c30e1f6428
20261220T162558Z-gpu41-976745f879df4dd9b6dc5758fc016593
20261220T162720Z-gpu41-4df90efba8f84eef9b12132af3160aaa
EOF

taskset -c 108-109 "$PY" -B -m real_eval.registry \
  --runs E001="$stage_parent/e001.runs" \
  --runs E002="$IVT_RUNS/E002/analysis/pilot-u.runs" \
  --closed-wave "$IVT_RUNS/E001/time/cal672" \
  --out "$stage_parent/staged"
```

## 核验依据

- 普通 Run 沿用 launcher UUID。命令、工作目录、GPU 放置、Git 提交、源码快照、退出及监控均来自该次回执。逐次转换以启动器的墙钟占用累计 GPU·h。字节计数取退出回执的文件清单，库的外部归档大小另记。
- 质量和 Full 对照要求摘要指向可回读的回答档。干预要求协议、逐视角摘要和归档的摘要、长度及逐视角覆盖互相吻合。B1 还要求固定先导的退出与摘要 SHA-256、完整比较计数以及对应的 graph 或 eager 执行证据。正常库逐产品核对 launcher 日志和 bank manifest，记录 archive 摘要及实际文件长度。
- 设计组残差头和检查点复查按该次回执核对运行参数、协议、逐视角归档和源码快照。成功的 graph 作业依赖已登记或同批登记的精确 B1 验证 Run。成功补查核对冻结 E003 `formal/final.json`、已登记的 GPU 重放及对应训练块，自动关联这些 Run。检查点复查逐分片登记，覆盖全部设计物件后用其 CPU 核验入口对账分片重叠和缺口。失败回执保留头别或物件区间及已有协议文件。
- 每个计时计划登记一份 Run。其 UUID 来自冻结计划，CSV 保留每次尝试的 launcher UUID、前序尝试、实际命令、GPU、退出、热状态和文件指纹。每片 CSV 至多 900,000 UTF-8 字节。被拒收的方向保留，即使两个臂各自以 0 退出。已验收的方向需有相应的两个健康且同卡的臂。一个计时单元完成要求两个方向都已验收。无有效配对回执的单臂按未完成登记。
- 原始回执及结果归档留在执行端，记录使用 `ssh://gpu41/…`、SHA-256、大小及 `available` 状态定位。计时首位 logits 大文件登记摘要和长度，以配对检查的全文件回读为依据。库归档登记建库时的摘要和本次读取的长度。运行登记只核对完成、证据和调度验收，质量分数与科学解释以对应评分器和报告为准。

## 首批登记

2026-12-21，gpu41，`local-measurement`。首批 35 个 Run 含 E001 非计时 24 个、计时 6 个、E002 先导与实现检查 5 个。E001 26 个通过，4 个失败，E002 5 个通过。6 份计时记录含 320 个实际启动的单臂 ID，另保留 1 次启动前拒绝，CSV 共 321 行数据。仅在实际启动有库候选时才绑定对应建库作业。含 S0 的干预核对逐点头第 4 轮的参数、选模结果和回放摘要，追溯到源训练与回放记录。

本批清单在 gpu41 的 `$IVT_RUNS/registry/base-v1/{E001,E002}.runs`，登记命令与核对摘要在 `$IVT_RUNS/registry/base-v3/`。计时登记范围为 `cal672`、`cal672v2`、`quick1024`、`quick672`、`quick672-r2` 和 `quick672-r3`。其中 `cal672v2` 42 个校准单元全部通过，`quick672-r3` 含父链验收 7/8。剩余项另列补测。此处统计为该批快照。

补测登记在 `$IVT_RUNS/registry/quick-shift-v1/`。[换卡清单](TIMEWAVE.md)用 `quick672-shift` 的单元 0000 替换 `quick672-r3` 链零接收的 0001。补测保留[全部 10 次进程](results/real-registry/timing-ef27e6d8bb6942e0895844292543d893-001.csv)，正向第 3 对、反向第 2 对各自首次通过，3 对健康拒收。两个分辨率合计接收 16 单元、32 对、64 个进程，[计时汇总](results/real-time/quick/summary.json)共 48 个配置，末位与全序列投影均含三个长度。该替换仅影响前缀计时对照。

## 合并到同一执行检出

暂存根目录沿用仓库相对路径，包含现有 E001/E002 Run、已有计时 CSV 和本批新增记录。与现存 Run ID 或计时臂 ID 冲突时先回读原始证据。比对暂存目录和当前检出中的 `results/runs/`、`results/real-registry/`，把核准的新 JSON 和 CSV 按相同相对路径加入检出。现存文件相同时可直接保留。以下命令仅预览两边差异。

```bash
repo=$(git -C "$E1" rev-parse --show-toplevel)
topic=topics/projects/efficient-industrial-vtc/experiments
for experiment in E001-lightweight-routing E002-defect-context; do
  rel="$topic/$experiment/results"
  for bucket in runs real-registry; do
    staged="$stage_parent/staged/$rel/$bucket"
    if test -d "$staged"; then
      rsync -rcni "$staged/" "$repo/$rel/$bucket/"
    fi
  done
done
```

安装经核对的文件后，从检出根调用 `tools/build_index.py` 重新生成汇总，再调用 `tools/validate_repository.py` 核对相对路径、Run ID 和父记录。以下 `repo_py` 指具备所列依赖的仓库工具解释器。Git 只收录轻量记录和已核验汇总。跨机器同步沿用仓库的 GitHub 流程。[仓库工具依赖](../../../../../tools/requirements.txt)

```bash
cd "$repo"
taskset -c 108-109 "$repo_py" -B tools/build_index.py
taskset -c 108-109 "$repo_py" -B tools/validate_repository.py
```

## 672² 主集登记

2026-12-21，gpu41，`local-measurement`。同一清单的重试只指定末次命名空间，保留父链。命令如下，当前已登记时需在清洁的源检出或新暂存路径核对。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
export CUDA_VISIBLE_DEVICES=''
waves=()
for wave in main672-r2 seg672-r2 seg672-s0 seg672-s3a-r2 seg672-s3b-r2 seg672-s3c-r2; do
    waves+=(--closed-wave "$IVT_RUNS/E001/time/$wave")
done
stage=$(mktemp -d /tmp/ivt-real-registry.XXXXXXXX)
taskset -c 108-110 "$PY" -B -m real_eval.registry "${waves[@]}" --out "$stage/registry"
```

本批含 11 份时序 Run 和 [11 份对应的分片表](results/real-registry/)。首轮有 5 份计划未全部通过，各自保留 failed，另 6 份 passed。2,034 个不同的单臂进程均正常退出，实际占用合计 58.124 GPU·h，含未接受尝试。复测前后共 1,017 个方向配对。端到端 472 对中接收 368 对，分段 545 对中接收 368 对。被拒的 281 对仍在表中，不能按单臂退出码纳入。两套合计 1,472 个接收臂的 UUID 与 `$IVT_RUNS/E001/scoring/time-main-jobs.txt` 一一对齐。登记回执在 `$IVT_RUNS/registry/main-time-v1/`，全表见 [Run 索引](results/runs.jsonl)，[尝试敏感性](HEALTH-SENSITIVITY.md)仅分析端到端。
