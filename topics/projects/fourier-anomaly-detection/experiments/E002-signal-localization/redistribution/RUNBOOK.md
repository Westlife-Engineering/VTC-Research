# gpu39 上的 E002 开发复算

[计划](PLAN.md) · [接手前检查](../MIGRATION.md) · [输入回放](sources.py) · [盲算与评分](service.py) · [验收](verify.py)

以下命令从 `E002-signal-localization` 目录执行。复算用新 Run，不覆盖旧回执。仅限授权的 gpu39 开发数据。源码基线为 [970d749d34b866815169cec7f4c70072fa2914c6](https://github.com/Westlife-Engineering/VTC-Research/tree/970d749d34b866815169cec7f4c70072fa2914c6)，还需要这一轮的增量源码。Run 内的 `source/<会话>/fingerprints.json` 和同目录完整文件记录执行时的版本，Git 差异不含未跟踪文件。

**复算范围。** 下面记录 gpu39 当次生成顺序。仓库若已有 `results/<研究>/`，优先用文末的离线校验。真实复跑应使用单独的输出位置或独立工作树，保留原记录和数据。公布表的导出保护会拒绝覆盖。各后续 Run 明确锁定当时的父 ID、摘要与源码版本。重做父项会生成新 ID，须在新的工作副本同步更新父引用和触发材料，再按次序重锁。不能把新输出接入已封存的历史 ID。下述命令块只对应本次各阶段，没有在新的空白主机上另做第二次全流程。

## 环境

本机有独立 CPython 3.10.18、uv 0.8.22、驱动 525.105.17 和 `/usr/local/cuda` 的 nvcc 11.8.89。实际环境为 `~/vtc-envs/fad-e002-gpu39`，[冻结表](requirements-gpu39.txt)取自该环境的 `python -m pip freeze`。初装经清华源，先装科学计算、绘图与测试依赖，再装 PyTorch。下列新建环境命令用冻结表一次指定版本，属于等价复算示例，未单独重装验证。

```bash
set -euo pipefail
umask 077
py="$HOME/.local/bin/python3.10"
uv="$HOME/vtc-envs/tools/bootstrap/uv-0.8.22"
export E002_ENV="$HOME/vtc-envs/fad-e002-gpu39"
if ! test -x "$E002_ENV/bin/python"; then
    "$py" -m venv "$E002_ENV"
    "$uv" pip install --python "$E002_ENV/bin/python" --no-cache \
        --index-url https://pypi.tuna.tsinghua.edu.cn/simple -r redistribution/requirements-gpu39.txt
fi
python="$E002_ENV/bin/python"
"$python" -m pip check
"$python" -m pip freeze | cmp - redistribution/requirements-gpu39.txt
"$python" -B additional/verify_handoff.py
git symbolic-ref --short HEAD
git rev-parse HEAD
nvidia-smi
df -h "$HOME" /dev/shm
```

## 本地数据

- `~/vtc-assets/datasets/industrial/MVTec-AD-2` 保持发布目录、说明和许可。全源审计需要 8 个来源类，算子仅用 Fabric、Rice、Sheet Metal、Vial 的开发划分。
- `~/vtc-assets/datasets/industrial/Real-IAD` 下使用 `realiad_jsons/{bottle_cap,mint,usb_adaptor}.json` 及 `realiad_1024/<类别>/` 的原图与掩码。旧审计器按 ZIP 定位，本机以[本地解析器](sources.py)把已核验成员映射到文件。发布清单来自 [Real-IAD 版本元数据](https://huggingface.co/api/datasets/Real-IAD/Real-IAD/revision/6713deac4c5fb286c2139b2d674258a25af5ddde?blobs=true)（2026-12-26，siblings 中 1024 版与注释的 SHA-256、字节数、相对路径）。按路径排序的 [31 行清单](real-release.tsv)与 E001 发布锁逐字节一致。清单中的压缩包名仅用于复原库存身份。下列操作离线可用，无须下载压缩包、模型或 E001 推理输出。
- [准备](prepare.py)先用无历史注记的完整源表复算分组、排除和矩阵，再用[历史回放](history.py)从已同步的旧抽样实现恢复曝光标记。初始 `meta/inputs.json` 中的 `manifest_reproduced=false` 保留准备当时的状态。后续 `parent/history/receipt.json` 与 `lock.json` 核验最终三份摘要。未转移旧私钥。新 Run 默认生成新的私有匿名键，遇到同分可能换窗。同一研究内部复算必须使用同一把本地键并重验坐标。

```bash
id=$("$python" -B ../../../../../tools/register_run.py --new-id --host gpu39)
export E002_RUN="$HOME/vtc-runs/fourier-anomaly-detection/E002-signal-localization/$id"
R="$E002_RUN"
mkdir -p -m 700 "${R%/*}"
mkdir -m 700 "$R"
mkdir -p "$R"/{logs,meta,assets/.download}
cp redistribution/real-release.tsv "$R/assets/.download/manifest.tsv"
"$python" -m pip freeze > "$R/meta/pip.freeze"
git rev-parse HEAD > "$R/meta/git-head"
git diff --binary > "$R/meta/initial.diff"
lscpu > "$R/meta/cpu.txt"
nvidia-smi -q > "$R/meta/nvidia-smi.txt"
nvidia-smi topo -m > "$R/meta/topology"
rec=redistribution/record.sh
run=redistribution/run.sh
"$rec" monitor-1 "$run" space &
monitor=$!
"$rec" build-1 "$run" build
"$rec" sources-1 nice -n 8 "$run" sources
"$rec" prepare-1 nice -n 5 "$run" prepare
"$rec" history-1 "$run" history --out "$R/parent/history"
"$rec" hardware-1 "$run" hardware
"$rec" prelock-1 "$run" python -m pytest --import-mode=importlib -q -p no:cacheprovider \
    tests expansion/tests explore/tests redistribution/tests \
    ../E001-resolution-sensitivity/tests/test_data.py ../E001-resolution-sensitivity/tests/test_geometry.py
"$rec" lock-1 "$run" runner lock --tests "$R/logs/prelock-1.log"
```

## 逐阶段验收

监控每 10 秒写 `logs/space.tsv`，低于 36 GiB 设置停止标记，保留 30 GiB 余量。调度器在每包前检查标记，按实时可用显存和共享内存同时限制并发。只处理当前 Run 产生的可再生临时文件。故障定位看 `logs/<名称>.log`、会话的 `failure-*.json` 和 `tasks/<任务摘要>/<尝试>/failed.json`。重试只改命令记录名称。通过同一协议与摘要核验的质量包可复用。计时须原卡、排他及完整会话，未验收的测量保留在尝试目录。

**尝试编号与异常退出。** 下方 `holdout-1` 是新 Run 的首次执行名。历史 D 的首次汇总失败，成功回执为 `logs/holdout-2.log`，见[纠错记录](../GPU39.md#纠错与保留)。各段开启了 `set -e`，命令失败可能使当前 shell 提前退出，后台磁盘监测可能仍在运行。中止该 Run 时先核实其工作进程均已结束，再在该 Run 目录下执行 `touch meta/monitor.done`，用 `logs/monitor-1.exit` 核对退出码。在原 shell 中还可用 `wait "$monitor"` 等待回收。继续运行前须确认监测仍在工作。

```bash
"$rec" pilot-1 "$run" runner pilot
"$rec" holdout-1 "$run" runner holdout
"$rec" probe-1 "$run" runner probe
"$rec" heavy-1 "$run" runner heavy --limit 2 --consumers 1
"$rec" anchors-1 "$run" runner anchors --consumers 4
"$rec" backend-1 "$run" runner backend
```

先查 `stages/redistribution/holdout/`，再查 `audits/backend/<尝试>/report.json` 与 `anchor-controls.csv`。N 档完整 AP 在同一张封存热图上用 NumPy 独立复算。跨机器只有历史分类汇总可比，另列阈值、AP 与同分扰动。跨机 AP 差的人工复核触发线取 1e−6 + 1e−5 × 当前 AP，与同图排序误差限 1e−12 分列。历史阈值代入本机图分产生的开关差仅用于诊断。

当且仅当上述门槛通过，继续 D 的盲计算、整数回放和评分。恪守 [D 组级比较](PLAN.md) 与 [附加读出](READOUT.md)。另算求解器和同分键的流程先封存全部匿名选窗，再读真值。计时和质量必须使用独立服务进程，保留同档同权限配对及 CPU 建树。首次调用、预热和测量区间见[计时代码](../explore/worker.py)。

```bash
"$rec" quality-1 "$run" runner quality --consumers 3
"$rec" verify-quality-1 "$run" runner verify-quality
"$rec" readout-blind-1 "$run" readout blind
"$rec" score-1 "$run" score
"$rec" readout-score-1 "$run" readout score
"$rec" timer-1 "$run" runner timer
"$rec" verify-timer-1 "$run" runner verify-timer
"$rec" analysis-1 "$run" analysis
```

每个独立 GPU Run 结束后先查完整评分、验证和计算进程释放，再结束本 Run 的磁盘观察。以下示例中，输出目录若已存在则停止。不得覆盖已发布的轻量表。运行记录先在执行目录生成，再用仓库工具登记。归档会核实所登记的 Git 基线。若已另起基线或不同数据身份，需要新配置和 Run，不得伪造旧摘要。

```bash
"$rec" release-1 "$run" resources
touch "$R/meta/monitor.done"
wait "$monitor"
"$rec" export-1 "$run" export redistribution
"$rec" archive-run-1 "$run" archive redistribution
"$python" -B ../../../../../tools/register_run.py --topic fourier-anomaly-detection \
  --experiment E002 --record "$(tail -1 "$R/logs/archive-run-1.log")"
"$python" -B redistribution/recheck.py redistribution
```

## 从同机已验收的 D 接续

[H](../harmonics/PLAN.md)、[R](../aggregation/PLAN.md)、[T](../ties/PLAN.md) 和 [I](../illumination/PLAN.md) 有各自的 Run 和停止条件。仅从已核准的 D 目录接续。H 校验父目录、协议、阶段回执和输入摘要，以符号链接复用本机父数据、匿名键和原编译产物。R 和 T 只重放已封存整数网格，不使用 GPU。复算一轮的每条命令都从本节上方定义的同一 `python`、`rec`、`run` 出发。要保留 D 和 H 的现场。未迁移匿名键时不能复刻跨主机并列决策。

```bash
D="$HOME/vtc-runs/fourier-anomaly-detection/E002-signal-localization/20261226T063244Z-gpu39-a762e02d4e2441e7be846ec3750d4b73"
begin_gpu39_followup() {
    local id
    id=$("$python" -B ../../../../../tools/register_run.py --new-id --host gpu39)
    export E002_RUN="${D%/*}/$id"
    R="$E002_RUN"
    mkdir -m 700 "$R"
    mkdir -p "$R"/{logs,meta,tmp}
    "$rec" monitor-1 "$run" space &
    monitor=$!
}
"$python" -B -m harmonics.trigger --check
tests=(tests expansion/tests explore/tests redistribution/tests harmonics/tests aggregation/tests ties/tests
       ../E001-resolution-sensitivity/tests/test_data.py ../E001-resolution-sensitivity/tests/test_geometry.py)
begin_gpu39_followup
"$rec" prepare-1 "$run" python -m harmonics prepare --parent "$D"
"$rec" prelock-1 "$run" python -m pytest --import-mode=importlib -q -p no:cacheprovider "${tests[@]}"
"$rec" lock-1 "$run" python -m harmonics lock --tests "$R/logs/prelock-1.log"
"$rec" pilot-1 "$run" python -m harmonics pilot
"$rec" holdout-1 "$run" python -m harmonics holdout
"$rec" probe-1 "$run" python -m harmonics probe
"$rec" stress-1 "$run" python -m harmonics stress
"$rec" quality-1 "$run" python -m harmonics quality
"$rec" verify-quality-1 "$run" python -m harmonics verify-quality
"$rec" score-1 "$run" python -m harmonics score
"$rec" timer-1 "$run" python -m harmonics timer
"$rec" verify-timer-1 "$run" python -m harmonics verify-timer
"$rec" analysis-1 "$run" python -m harmonics analysis
"$rec" release-1 "$run" resources
touch "$R/meta/monitor.done"
wait "$monitor"
"$rec" export-1 "$run" export harmonics
"$rec" archive-run-1 "$run" archive harmonics
"$python" -B ../../../../../tools/register_run.py --topic fourier-anomaly-detection \
  --experiment E002 --record "$(tail -1 "$R/logs/archive-run-1.log")"
"$python" -B redistribution/recheck.py harmonics
```

R 只依赖已封存的 D。盲态阶段重建原三面积、贪心和联合坐标。评分阶段在核验盲选摘要后读取 D 的掩码和域级诊断。R 的 `scored` 和 `tables` 必须与 `blind` 分别启动。

```bash
begin_gpu39_followup
"$python" -m pip freeze > "$R/meta/pip.freeze"
git rev-parse HEAD > "$R/meta/git-head"
"$rec" prelock-1 "$run" python -m pytest --import-mode=importlib -q -p no:cacheprovider aggregation/tests
"$rec" lock-1 "$run" python -m aggregation lock --tests "$R/logs/prelock-1.log"
"$rec" blind-1 "$run" python -m aggregation blind
"$rec" score-1 "$run" python -m aggregation scored
"$rec" analysis-1 "$run" python -m aggregation tables
touch "$R/meta/monitor.done"
wait "$monitor"
"$rec" export-1 "$run" python -m aggregation export
"$rec" archive-run-1 "$run" python -m aggregation archive
"$python" -B ../../../../../tools/register_run.py --topic fourier-anomaly-detection \
  --experiment E002 --record "$(tail -1 "$R/logs/archive-run-1.log")"
"$python" -B aggregation/recheck.py
```

T 的主表从已登记的 D 和 H 恢复。[择峰附表](../ties/PEAK.md)另需 R 的封存结果，因此 T 在这三个父 Run 完成登记后执行。两项评分采用[同一套封存与登记逻辑](secondary.py)，各自绑定源文件、输入证据和父协议。T 保留原双窗和所有同分候选的摘要，独立进程重建后再接入掩码。

```bash
begin_gpu39_followup
"$python" -m pip freeze > "$R/meta/pip.freeze"
git rev-parse HEAD > "$R/meta/git-head"
"$rec" prelock-1 "$run" python -m pytest --import-mode=importlib -q -p no:cacheprovider ties/tests
"$rec" lock-1 "$run" python -m ties lock --tests "$R/logs/prelock-1.log"
"$rec" blind-1 "$run" python -m ties blind
"$rec" score-1 "$run" python -m ties scored
"$rec" analysis-1 "$run" python -m ties tables
touch "$R/meta/monitor.done"
wait "$monitor"
"$rec" export-1 "$run" python -m ties export
"$rec" archive-run-1 "$run" python -m ties archive
"$python" -B ../../../../../tools/register_run.py --topic fourier-anomaly-detection \
  --experiment E002 --record "$(tail -1 "$R/logs/archive-run-1.log")"
"$python" -B ties/recheck.py
```

[I](../illumination/PLAN.md) 在 D、H 和 T 登记后执行，先复算匿名图分门槛再核对场景。三项追加的 CPU 评分共用 [secondary.py](secondary.py) 的归档代码。I 的登记项中，`model_revision` 描述原选窗的热点网格，`acceptance.inputs` 另列原始图分、校准阈值、域内像素与同分期望的来源。

```bash
begin_gpu39_followup
"$python" -m pip freeze > "$R/meta/pip.freeze"
git rev-parse HEAD > "$R/meta/git-head"
"$rec" prelock-1 "$run" python -m pytest --import-mode=importlib -q -p no:cacheprovider \
    tests additional/tests aggregation/tests binding/tests dispersion/tests expansion/tests explore/tests \
    harmonics/tests illumination/tests mechanism/tests postmap/tests redistribution/tests regrid/tests \
    sifting/tests ties/tests ../E001-resolution-sensitivity/tests/test_data.py \
    ../E001-resolution-sensitivity/tests/test_geometry.py
"$rec" lock-1 "$run" python -m illumination lock --tests "$R/logs/prelock-1.log"
"$rec" blind-1 "$run" python -m illumination blind
"$rec" score-1 "$run" python -m illumination scored
"$rec" analysis-1 "$run" python -m illumination tables
touch "$R/meta/monitor.done"
wait "$monitor"
"$rec" export-1 "$run" python -m illumination export
"$rec" archive-run-1 "$run" python -m illumination archive
"$python" -B ../../../../../tools/register_run.py --topic fourier-anomaly-detection \
  --experiment E002 --record "$(tail -1 "$R/logs/archive-run-1.log")"
"$python" -B illumination/recheck.py
```

## 执行端完整性

五个 Run 归档后，可在 gpu39 的实验目录执行 `"$python" -B redistribution/check_archives.py`。它按登记核对现场 `archive/*/files.json`、源码快照、各文件长度、SHA-256、命令退出码和共享内存释放状态。H 通过符号链接复用 D 的部分文件，两个清单的字节数不能相加估算实际占用。匿名密钥未放入该索引。

## 轻量复核

标准库核查不需要 CUDA、数据盘、模型、账号、原始匿名 ID 或安装训练环境。请使用 Python 3.10 或更高版本，不加优化开关。旧机与新机分别校验。核查的范围为来源、发布文件、分母、可从汇总表独立复算的数值、配对及判据。逐图掩码、坐标回放及 GPU 服务只能在现场复查。

```bash
python3 -B additional/verify_handoff.py
python3 -B redistribution/recheck.py
python3 -B aggregation/recheck.py
python3 -B ties/recheck.py
python3 -B illumination/recheck.py
python3 -B -m harmonics.trigger --check
python3 -B redistribution/viewer.py --check
```
