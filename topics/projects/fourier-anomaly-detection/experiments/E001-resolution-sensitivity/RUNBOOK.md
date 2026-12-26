# E001 · gpu41 执行手册

2026-12-25 · [执行计划](PLAN.md) · [P0 报告](PREPARATION.md) · [GPU 运行报告](REPORT.md) · [冻结输入](results/p0.lock.json)

本轮授权 P0 到 P3。CPU 准备后曾暂停，用户确认继续后于 2026-12-25 手动启动。下面的命令均在 gpu41 当前工作树执行。不要从另一台机器搬运未同步内容。

## 新运行

先核对当前分支、HEAD、工作树和本机磁盘，不动其他实验改动。`start` 会创建新运行，已有运行请先核对记录。

```bash
cd /home/zengzx/VTC-Research
git status --short --branch
git rev-parse HEAD
git diff --stat
df -h /home/zengzx/vtc-runs
cd topics/projects/fourier-anomaly-detection/experiments/E001-resolution-sensitivity
./run.sh start
```

`start` 先复核 P0 数据锁、分片 SHA-256、处理器、六个源文件、环境与完整矩阵。只在 gpu41 上从无计算进程、显存占用低于 512 MiB 且利用率为零的 3090 中分配。无可用卡就退出。质量按图片 ID 分片，计时与 profiler 在同一阶段的同一独占卡分进程串行运行。每个子进程仅看到其分配的 UUID，检测到其他计算进程则当前尝试失效。用 `nvidia-smi` 采样检查无法保证排除两次之间很短的并发。启动时再次检查实际占用，避免干扰共享服务器。

每个阶段均先验收后继续。P1 只核流程和估算，P2a 生成三类首轮报告，P2b 先以首轮 Fabric 的 M 档做真实 AP 开销核验，再测最大 N 和双图。P2b 必须生成选档锁，P3 启动前复核锁及上游证据。确认读出不能用于回改选档。P3 完成即结束。若 OOM 或卡被抢占，先检查具体 attempt，不允许降低输入尺寸。若同一计时阶段需要换卡，应另立同卡复测记录，不能拼接两张卡的时延。

本轮已结束，最后的 GPU 作业于 2026-12-26 10:09 北京时间完成，0 号卡当时直接释放。P3 于 11:18 签收。下列运行和恢复命令用于追溯，复核现有结果请直接使用后面的离线命令。

## 证据与恢复

启动时打印绝对路径 `Campaign /home/zengzx/vtc-runs/fad-e001/campaigns/<run_id>`。只使用本次实际输出的路径。下列两行分别用于恢复和重评分。P2a 在单卡计时之后已验证恢复入口，独立重评分命令仍为 `unverified`。变量 `campaign` 指向原运行目录。

```bash
./run.sh resume "$campaign"
./run.sh score "$campaign" P2a
```

- `resume` 保留原逻辑 Run。对照当前源码和协议指纹，核查已验收阶段及原始文件，复用成功任务，在新 attempt 下重试未验收任务。不得手改收据或覆盖旧预测。若固定源文件变动导致预检失败，先判断是环境漂移还是新协议，保留原始证据。
- `score` 只读已验收父阶段的冻结预测，不启动 GPU。新记录写入 `~/vtc-runs/fad-e001/score-only/`，不能覆盖开发入选档。改变正式判定规则需明确标注新版本。
- 根目录的 `run.json`、`source/`、`git.diff`、`pip.freeze`、`matrix.json` 是启动证据。每个阶段按 `<任务>/<attempt>/<GPU序号>/` 保存 `task.json`、`worker.log`、`exit.json`、注意力验收、逐类结果和 OOM。任务 `passed.json` 指向对应 attempt 及文件摘要。各阶段 `accepted.json` 中的 `scores` 指向报告、曲线、逐类 JSON 和汇总，`P2b` 的该目录另含 `selection.lock.json`。主机进程异常中止时结合原始记录复核 GPU·h，不把缺失的进程账单当作零。
- 质量完成后应在本机审阅并登记终态 Run、失败和重试，提取轻量报告与表格，更新课题状态和索引。原图、逐图预测、完整日志及网格不入库。Git 提交与推送需分别获得授权。

## 本轮后半程的分配和恢复

2026-12-26 起按更新后的资源安排，P2b 短答计时及之后的任务只允许使用 gpu41 的 GPU 0。执行入口为 [parallel.sh](parallel.sh) 与 [parallel_score.py](parallel_score.py)。这里的并发仅指 CPU 评分。GPU 先通过原空闲检查，再要求序号为 0 且 UUID 为 `GPU-35f143fb-349e-472c-ca50-1f0c7a86f6b6`。进程切换后设备利用率可能短暂未归零，最多等 20 秒重新取样。仍不可用时退出。原 `./run.sh resume` 会选择全部可用卡，不能用它恢复本轮后半程。

阶段内从三类同时处理起步。每类将全部第 16 层及语言读出放在一起，第 8、24 层分别处理，第 32 层、同格最大池化、merger 的配对始终同进程。按空闲 CPU、可用内存和共享临时盘选择每类 1、3 或至多 6 个低优先级进程。分配前检查每个读出和每项配对恰好出现一次。所有子进程调用冻结的 `score_class`，逐项保留原图精确 AP、校准、改对改错和每次重抽样。类内合并后再执行原来的跨类汇总和签收。

在本实验目录执行。第一条只用于新核验，`proof` 需指向不存在的目录。恢复已有运行直接用第二条，保留原 proof。

```bash
campaign="$HOME/vtc-runs/fad-e001/campaigns/20261225T133935Z-gpu41-1aa9e82ca9134ec3bf92b1e897e6fa78"
proof="$HOME/vtc-runs/fad-e001/records/${campaign##*/}/schedule-v02"
./parallel.sh verify "$campaign" "$proof"
./parallel.sh resume "$campaign" "$proof"
```

核验只用 Sheet Metal 已参与 P1 的两张开发图及全部 19 张校准图，读取 P2b 的已签收预测，逐次比较原评分和分配后的输出。摘要仅排除每个读出的耗时。脚本、原始验收清单、环境与核验输出都绑定在 `verified.json` 中。每次激活均在本机 campaign 的 `cpu-schedule/` 留存源码、diff、环境、命令和 proof 摘要。每类的 `schedule.json` 进入本阶段签收文件树。GPU 进程仍执行冻结的 `fad.worker`。

## 验收后从原始输出复核

以下命令从本实验目录运行。只读原件，输出写入独立临时目录。主实验与复核脚本分开，后者不参与开发决策。导表之前先验收签收文件与各个 attempt 摘要。只验开发时，给 audit_results.py、export_results.py 和 tests/check_intervals.py 加 `--through P2b`，原图复核的循环也只取 P2a、P2b。禁止提前读取确认成绩。

```bash
campaign="$HOME/vtc-runs/fad-e001/campaigns/20261225T133935Z-gpu41-1aa9e82ca9134ec3bf92b1e897e6fa78"
python="$HOME/vtc-envs/block-local-official/s2prune/bin/python"
export PYTHONPATH="$PWD:$HOME/vtc-envs/fad-e001/deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d "$HOME/vtc-runs/fad-e001/tmp/recheck.XXXXXXXX")
"$python" audit_results.py "$campaign"
"$python" export_results.py "$campaign" "$out/tables"
"$python" figures.py "$out/tables" "$out/figures"
"$python" build_explorer.py "$out/tables" "$out/explorer.html"
"$python" tests/check_intervals.py "$campaign" "$out/intervals.csv"
for stage in P2a P2b P3; do
  nice -n 15 "$python" tests/check_real_ap.py "$campaign" "$stage" "$out/$stage-ap.csv" --arms L M H U
done
```

交互页生成器读取 results/explorer.html 作为模板，只替换其中的汇总数据。页面可以离线打开，文档链接按原目录结构解析。有 Playwright 和 Chromium 时可运行 tests/check_explorer.py 检查筛选和窄屏显示。原图 AP 复核按单类单档串行，临时内存以最大类别为准。运行中若目标会话有时限，可在独立的 tmux 会话里运行单次命令并保留输出和退出码。恢复只重做未通过的尝试，未经完整签收的输出不能写入汇总。

本轮附加复核的命令、环境、日志与校验表在 gpu41 的 `~/vtc-runs/fad-e001/records/20261225T133935Z-gpu41-1aa9e82ca9134ec3bf92b1e897e6fa78/`。查 `commands.json`、`checksums.json`、`verify.log`、`ap.log`、`intervals.log` 和 `suite-final.log`。主调度的三次尝试在同级运行根目录的 `launch/` 下，依次退出 1、1、0，见 [Run 清单](results/runs.jsonl)。前两次的已签收文件在后续恢复中通过重验。

## 可离线复核的准备工作

在实验目录执行，下列两条均已在 CPU 验证。

```bash
./run.sh check
./run.sh test
```

`run.sh` 关闭联网和可见 GPU，只有分配后的 GPU 子进程获得指定卡。环境复用 `~/vtc-envs/block-local-official/s2prune/bin/python`，将 `~/vtc-envs/fad-e001/deps` 放在导入路径最前。本次只在独立路径安装 SciPy 1.10.1、pytest 8.3.5 及测试依赖，原环境未修改。PyPI 直连超时后取镜像 wheel，文件清单与安装记录见 `~/vtc-runs/fad-e001/prep/{wheel-sha256.txt,download.log,installed.log}`。可用 [requirements-cpu.txt](requirements-cpu.txt) 在空目录重建补充依赖，固定散列对应 CPython 3.10 Linux x86_64。

本机根目录为 `~/vtc-runs/fad-e001/`。重建数据时按 [P0](P0.md) 所指三份 command.sh 使用**新输出目录**，核对 `manifest.jsonl` SHA-256。重做处理器预检入口是 `./run.sh prepare MANIFEST SHA256 NEW_OUT`，实际命令见 [Run 记录](results/runs.jsonl)。新结果与旧收据分别保存。无需为启动重新下载权重或重新划分数据。

原工作树中遗留了索引工具不接受的已忽略目录 `topics/fourier-backbone-landscape/…/__pycache__`。本次将 `git ls-files --cached --others --exclude-standard` 中的当前文件映射到临时树，以相同 Git 元数据对临时树运行 `register_run.py`、`build_index.py` 与 `validate_repository.py`。只取回 E001 的记录和生成区。未删除旧缓存。
