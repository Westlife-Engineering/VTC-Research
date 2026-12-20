# Real-IAD 作业登记

E001 和 E002 使用同一 [GPU launcher](real_eval/job.py)。本工具把已启动作业的回执登记为 [工作区 Run 记录](../../../../../protocols/reproducibility.md)，保留失败、拒收和重试。适用范围为 E001 质量、校准、对照、正常库和计时，以及 E002 干预、Full 对照和 B1 等价性检查。CPU 评分和统计汇总有各自的来源记录。

## 选择作业及暂存

在 gpu41 的独立检出中加载实验环境。每份显式清单一行一个 launcher UUID，也可用该次作业目录或其 `output/` 目录。相对路径从清单所在目录解析。可以在同一行追加用空格分隔的父 Run ID，例如失败后独立补跑的原始 ID。父记录必须在本批或已登记。重复输入会合并，父关系冲突会报错。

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
- 每个计时计划登记一份 Run。其 UUID 来自冻结计划，CSV 保留每次尝试的 launcher UUID、前序尝试、实际命令、GPU、退出、热状态和文件指纹。每片 CSV 至多 900,000 UTF-8 字节。被拒收的方向保留，即使两个臂各自以 0 退出。已验收的方向需有相应的两个健康且同卡的臂。一个计时单元完成要求两个方向都已验收。无有效配对回执的单臂按未完成登记。
- 原始回执及结果归档留在执行端，记录使用 `ssh://gpu41/…`、SHA-256、大小及 `available` 状态定位。计时首位 logits 大文件登记摘要和长度，以配对检查的全文件回读为依据。库归档登记建库时的摘要和本次读取的长度。运行登记只核对完成、证据和调度验收，质量分数与科学解释以对应评分器和报告为准。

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
