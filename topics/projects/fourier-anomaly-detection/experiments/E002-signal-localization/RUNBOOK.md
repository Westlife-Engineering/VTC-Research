# E002 在 gpu41 的复算与追溯

[实验协议](PLAN.md) · [接入和小试](P0-P1.md) · [统计](STATISTICS.md) · [E001 关联](CROSS.md)

## 本次运行

执行级别 Tier 3。GitHub 分支 `codex/e002-signal-localization` 的基线是 `663859f59bcea68adee15ee9bace6f707e4e3870`。当前实验代码和结果尚未提交。时间戳与 Run ID 使用 UTC，文档日期为北京时间。下列路径都在 gpu41。工作树和两个执行目录相互分开。

```bash
cd /home/zengzx/VTC-Research-fad-e002/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization
export E002_RUN="$HOME/vtc-runs/fourier-anomaly-detection/E002-signal-localization/20261225T171514Z-gpu41-910d0a9139ff494993a56ba1e2add09c"
export E001_RUN="$HOME/vtc-runs/fad-e001/campaigns/20261225T133935Z-gpu41-1aa9e82ca9134ec3bf92b1e897e6fa78"
```

E002 单独执行。E001 提供只读输入、冻结代码与可用的模型对照，未在 E001 工作树运行修改命令。E001 的数据锁位于 `~/vtc-runs/fad-e001/p0/20261225T124457Z-gpu41-b014a9188a9f4e37a4d852e8c20ff879/frozen`。源文件和解码摘要、可见性、角色与版本均继承自该锁。入口 [prepare.py](signalops/prepare.py) 保存依赖文件级 SHA-256 并检查 Python 实际导入位置。

| 核验项 | 记录 |
|---|---|
| P0 算子、软件、分组和配置 | `stages/P0/protocol.json` 的规范 JSON 摘要为 `87703a0efdd6d940be0442650c420360af4b362cbffe68ec597cebc179413fb8` |
| 运行期身份及输入清单 | `meta/inputs.json` 的文件 SHA-256 为 `718987d3fb9d549cc6df9ce49f9fe30e51394ccbe187ae0d7fe045205a7d3d73` |
| 父确认清单 | `confirmation.jsonl` 的文件 SHA-256 为 `e1d794ae03c56fe02bc28b32159a5a318c4a8552fddab06d2f485d0d01c43d2b` |
| 环境 | `meta/pip.freeze` 的 SHA-256 为 `f6e5a21449900e55e4971ad066c62942b42a287b263d1635120c2080822f4038` |
| CUDA 积分窗、回映和 AP | `build/integrals.so` 的 SHA-256 为 `815517896b7ef2b62c35e599f32c5ebd0449bcf9a8efb2fee4db7ab8670bac38` |
| 未提交实现 | `source/<attempt>/fingerprints.json`、逐文件副本、`git.diff` 与 `git.state`。每次启动保存独立快照，覆盖未跟踪文件 |
| 硬件 | 两路 AMD EPYC 7742，RTX 3090 24 GiB，驱动 620.70.06。见 `meta/{cpu.txt,nvidia-smi.txt,topology}` |

实验使用 `~/vtc-envs/block-local-official/s2prune/bin/python`（3.10.18）和只读的 `~/vtc-envs/fad-e001/deps`。PyTorch 2.4.1+cu121、NumPy 1.24.4、Pillow 10.4.0、SciPy 1.10.1、pandas 2.0.3。CUDA 辅助库由本机 nvcc 11.1.74 以 sm_86 编译。[run.sh](run.sh) 隔离缓存、禁写 pyc、设置单线程和确定性选项。仓库维护另用 `~/vtc-envs/fad-e002/repo/bin/python`（3.11.13）及 `tools/requirements.txt` 的版本。页面预览另用私有目录内 Playwright 1.52.0 和无 GPU 的 Chromium 136，不参与计算。

## 只复核现有证据

```bash
./run.sh test
./run.sh replay P2a sheet_metal N Q06
./run.sh replay P2b rice H R05 --ref ref3 --out "$E002_RUN/tmp/check-grid.csv"
./run.sh audit P2b --workers 8
./run.sh audit P3 --workers 6
./run.sh verify_rgb --workers 6
./run.sh publish --out "$E002_RUN/tmp/result-check"
./run.sh verify_export "$E002_RUN/tmp/result-check"
```

`replay` 可用 `--uid` 指定匿名查询，否则取该类首图。输出含每一候选的精确分数分子和分母、SHA-256 并列序及两次选择标志。面积和热点可用 `--area`、`--hot` 指定，默认分别为 10 与 1，单位为百分数。目标 CSV 要用新路径。完整的 [audit.py](signalops/audit.py) 会新增核验收据，不会覆盖阶段验收。它独立生成候选网格、重建每个窗口和并列选择，另从原始微小掩码的前景像素稀疏邻接图重算 8 连通域及直接入窗数。独立配对复算从逐图层次检验各项差值、可估区间与弱类敏感性。对有 20 个抽签的随机行保留逐抽签明细，不用其均值当作一个整数窗重放。

[verify_rgb.py](signalops/verify_rgb.py) 在正式验收后单独核查 M 档 Q01 与 Q11 的数值实现。P2b 和 P3 都取全部查询图，含正常图，不读 GT 或阈值。在 CPU 上用 SciPy Sobel、完整复频谱 FFT、镜像高斯和像素中心插值，调用 NumPy 选窗参照实现，核对图分、窗分和位置。FP32 在不同后端的舍入可能改变热点边界。逐图差异保留在 `audits/backend/<attempt>/`，不将 CPU 结果代入确认、校准或计时。

## 从头复做

以下命令为本次执行路径的串行等价写法。复做时先分配一个新 Run，禁止在已封存的目录重新执行准备、编译、评分和验收。设备调度只适用于本次同一位使用者的占位进程。需要精确复现并列顺序时，同一执行端在新目录初始化阶段私有复用 `meta/anonymous.key`，该文件严禁入库。另起映射会改变匿名 ID 及并列选择。不同构建或环境也须写新指纹。

```bash
set -euo pipefail
umask 077
old_run="$E002_RUN"
root=$(git rev-parse --show-toplevel)
toolpy="$HOME/vtc-envs/fad-e002/repo/bin/python"
run_id=$("$toolpy" -B "$root/tools/register_run.py" --new-id --host gpu41)
export E002_RUN="$(dirname "$old_run")/$run_id"
mkdir "$E002_RUN"
mkdir "$E002_RUN/meta" "$E002_RUN/logs"
install -m 600 "$old_run/meta/anonymous.key" "$E002_RUN/meta/anonymous.key"
git rev-parse HEAD > "$E002_RUN/meta/git-head"
git diff --binary > "$E002_RUN/meta/initial.diff"
nvidia-smi -q > "$E002_RUN/meta/nvidia-smi.txt"
nvidia-smi topo -m > "$E002_RUN/meta/topology"
lscpu > "$E002_RUN/meta/cpu.txt"
./run.sh python -m pip freeze > "$E002_RUN/meta/pip.freeze"
./run.sh prepare dev --workers 12
./run.sh build
./run.sh test | tee "$E002_RUN/logs/preflight.log"
./run.sh dispatch P0 check --tests "$E002_RUN/logs/preflight.log"
./run.sh dispatch P1 quality
./run.sh validate P1 --full

for stage in P2a P2b P3
do
  if [[ $stage == P3 ]]
  then
    ./run.sh stage freeze
    ./run.sh prepare confirm --workers 12
  fi
  S="$E002_RUN/stages/$stage"
  ./run.sh dispatch "$stage" quality
  ./run.sh validate "$stage"
  ./run.sh score "$stage" join
  ./run.sh supplement "$stage"
  ./run.sh dispatch "$stage" timer
  ./run.sh score "$stage" time
  ./run.sh cross --stage "$stage" --input "$S/scored" --out "$S/cross"
  args=()
  if [[ $stage == P3 ]]
  then
    args+=(--lock "$E002_RUN/stages/P2b/candidate-lock.json")
  fi
  ./run.sh statistics --stage "$stage" --input "$S/scored" --out "$S/tables" "${args[@]}"
  ./run.sh stage "$stage"
  ./run.sh audit "$stage" --workers 6
done
./run.sh startup
./run.sh verify_rgb --workers 6
./run.sh publish --out "$E002_RUN/tmp/result-check"
./run.sh verify_export "$E002_RUN/tmp/result-check"
```

本次实跑在质量验收后并行执行 CPU 关联和独占 GPU 计时。计时入表后，独立并行执行统计和可用的父阶段交叉分析。P2a 额外全网格审计与 P2b 开发并行，P2b 全量审计、锁定与锁后重读通过后才允许载入确认图像。任务链用 tmux 完成或出错事件唤醒。实际执行脚本、返回码和输出见 `logs/*.command`、`*.exit`、`*.log`，各轮 GPU 进程的准确命令、任务和快照见 `logs/<session>/{start,plan,finish}.json`。单个作业日志位于同目录的 `gpu*.log`。

## 运行与验收细节

- [调度器](signalops/dispatch.py) 用 UUID 给每个服务仅暴露物理卡 1–7 中的一张。0 留给 E001。GPU 服务启动之前执行授权的占位停止命令。服务全部就绪后，[reserve.sh](reserve.sh) 为已释放的卡恢复无人占用时才工作的守护脚本。tmux 3.0a 可能沿用旧环境，故将卡号同时写入新会话的实际命令，并检查窗格进程的环境变量与 GPU 0 标志。没有修改用户的脚本或 tmux 全局环境。
- 主计时为单卡独占、单图 FP32，禁 TF32，cuDNN 确定性，cuFFT 计划缓存上限 128，CPU 线程为 1。L 的 Q 和 R 组同在物理 1 上串行，M 的 Q/R 在 2/3，H 在 4/5，N 在 6/7。分别在任务前后查验 PID，另从日志核对计时区间的进程采样。P2b 复用 P2a 完全相同的已验记录。同档同权限在同一物理卡比较。
- 每个类与方法先记录一次首调用，然后按有效尺寸暖机 5 次，正反序各两轮。计时从内存 PIL RGB 到主机得到坐标、分数及开窗决策，包含构造档位、传输、配准、回映与选窗。起止同步。预计算、参考驻留、首调用与查询增量显存另列。计时进程可复用同一形状的 FFT 计划，首调用不等同于重启 CUDA 进程。质量运行的共享中间量不进入单方法计时。
- 正式计时每进程只计一次 [worker.py](signalops/worker.py) 的 `startup_ms`。为区分解释器启动、首次 CUDA 同步和首次查询，在 P3 验收后用 [startup.py](signalops/startup.py) 再运行一次同环境新进程，每卡一个，核对 UUID 和占用。以同机单调钟从父进程调用 Popen 前计到子进程完成后端初始化与同步。保留系统与驱动已有缓存。该补测没有读取图像、重新计分或改动正式计时。见[逐卡原值](results/startup.csv)。
- 质量按方法分片，整类评分时只从内存映射中取一个方法。选窗封存后才将 GT 接入逐像素 AP。AP 按类全量排序，跨图同分同时处理。连续 FP32 热图临时存于 `/dev/shm`，逐图核实 SHA-256 后释放。保留原始匿名 RGB、方法、几何、图分、响应摘要、候选窗阈值整数统计、近邻坐标和复算实现。每个分片及重试使用 `tasks/<task>/<attempt>/`，验收引用 `tasks/<task>/accepted.json`。可复用任务必须逐文件通过校验。
- `stages/<stage>/` 的 `quality-verified.json`、`scored/score.json`、`supplement/verified.json`、`cross/cross.json` 和 `accepted.json` 分别绑定质量、原始评分、诊断、交叉和验收。P2b 的 `tables/candidate-lock.json` 是统计草案。真正用于复核的是其上一级的 `candidate-lock.json`，连同 `freeze.json` 锁定清单、支持集、8 项主比较、方法列表和实现指纹。确认前再读回验证。
- 如父阶段验收晚于 E002 验收，保留原有缺项收据，在独立 `cross-late/` 目录补关联，命令为 `./run.sh cross --stage "$stage" --input "$S/scored" --out "$S/cross-late"`。本次登记前按此方式接入 E001 P2b，原 P2b 验收的缺项收据和锁均保留。父阶段验收指纹为 `2766e64ba7c310ab653a1e17bef3ac4d954ebb201cef99d8b208606bd3be90be`。早期复用由 P2a 验收指纹 `6b1cd80348e85f65a66205d22adeb34e6b59614d1d09bf13141da016f7941cd1` 追溯。E001 P3 仍在运行。后续如要再补分析，应以新 Run 引用已登记来源，保留本次登记的摘要、排名、阈值与判断。
- [发布脚本](signalops/publish.py) 导出聚合表与图件。[证据索引](results/evidence.json) 中列有各文件摘要及相应执行端收据。原始数据、逐图表和执行日志只在 gpu41 可用。本次未异机归档或声明独立持久化。

## 发布、登记与整包校验

本次 [Run 清单](results/runs/20261225T171514Z-gpu41-910d0a9139ff494993a56ba1e2add09c.json) 的 `artifact_uri` 指向执行目录，`snapshot_uri` 指向封存代码。父实验未在这个分支登记为本实验的推理 Run，故 `parent_run_ids` 为空。只读的父 Run、阶段、attempt、配置和已验收关联单列在 `external_dependencies` 和交叉收据。汇总结果由 [verify_export.py](signalops/verify_export.py) 从逐类表和原始计时额外复核。以下校验在 gpu41 已有运行上只读执行。

```bash
set -euo pipefail
./run.sh verify_export
run="results/runs/$(basename "$E002_RUN").json"
table=$(./run.sh python -c 'import json,sys; print(json.load(open(sys.argv[1]))["acceptance"]["run_index"]["index_uri"])' "$run")
expected=$(./run.sh python -c 'import json,sys; print(json.load(open(sys.argv[1]))["acceptance"]["run_index"]["index_sha256"])' "$run")
printf '%s  %s\n' "$expected" "$table" | sha256sum --check
(cd "$E002_RUN" && sha256sum --check --quiet "$table")
```

封存过程为 `./run.sh publish`、`./run.sh verify_export`、`./run.sh closeout`。最后一步校验各阶段和任务收据、输入 RGB、时间、导出和代码摘要，生成 `archive/<attempt>/SHA256SUMS` 和 `register.json`。索引包含运行清单、输入、构建、任务、分析、验收、日志及每次源码快照。排除私钥文件、可丢弃缓存、临时文件和封存作业自身的动态日志。私有匿名键仅通过执行端已有的哈希校验。封存源码目录中 `implementation.patch` 以本实验目录为根，涵盖新增实现、测试及说明。额外的 `git.diff` 记录仓库内已跟踪文件的改动。

仓库根目录使用隔离的 Python 3.11 环境，依次执行 `tools/register_run.py --topic fourier-anomaly-detection --experiment E002 --host gpu41 --record <archive 中的 register.json>`、`tools/build_index.py`、`tools/build_index.py --check` 和 `tools/validate_repository.py`。单条 Run 文件生成 [验收汇总](results/acceptance.json)、[指标表](results/metrics.csv) 与 [Run 汇总](results/runs.jsonl)。以上登记均限于当前工作树。
