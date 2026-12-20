# E001 · gpu41 复验入口

[执行锁](FALLBACK.md) · [补测](SENSITIVITY.md) · [口径](SCORING.md) · [历史有库资产](bank/README.md) · [冻结学习头](visionselector/README.md) · [题单](mmad/README.md)

## 已核实的依赖与目录

在 gpu41 使用独立分支 `codex/efficient-industrial-vtc-gpu41` 的 E001 目录。原计划为 `e134d5a36eb3094c20bc043b3af45f14cab5c408`，质量路径冻结于 `e0c1b84deb7a3384f6ef77e41cd5f5de7ef47dcf`，计时于 `24ad5d7e65a52ee235d3001682ae0c3bb0e5ffff`，补测方法于 `0b7fd06b87b8e0012f50263e1d24391fe01c3880`。运行时的 HEAD、实际文件摘要和未提交补丁分别保留。各分片核对关键程序与冻结版一致。不同批次允许新增分析代码和文档。

- RTX 3090 24 GiB，驱动 620.70.06，Linux 5.4.0-216-generic。Python 3.10.18 与 PyTorch 2.4.1+cu121、Transformers 4.49.0、Pillow 10.4.0、NumPy 1.24.4、SciPy 1.14.1、nvidia-ml-py 12.570.86。实际包清单在运行根 `provenance/pip.freeze`，SHA-256 `d511562e71f7e0f84c709ca9b16314d810f9db537ad2271ea80f5630de92770e`。首次检查尚未包含旧环境的额外包目录，保留 `pip.before-extra.freeze`。
- [旧宿主及数据锁](../../../industrial-visual-routing/experiments/E003-industrial-quality/results/assets.lock.json)的 7B、S²Prune 与旧测试清单。宿主 `~/vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct`，修订 `cc594898137f460bfe9f0759e9844b3ce807cfb5`。S²Prune 目录 `~/vtc-assets/baseline-sources/gpu41-official/S2Prune`，源码 `de3e6d497bc03e286c29fd79a3e443d76864a140`，工作树补丁 `provenance/s2prune.diff`，SHA-256 `a5dae6389d3247afbf6a6e9e4ef283976c888ff4702723f8bc271f88323bbd12`。复用 E007 的 [masked_forward](../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007/vision.py)、[坐标与哈希](../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007/features.py)及[选点内核](../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007/kernel.cpp)。
- 运行根 `~/vtc-runs/efficient-industrial-vtc/`，不进入 Git。`mmad/` 保存题单及审计，`visionselector/` 保存头，`provenance/` 保存资产、环境及历史图清单，`matrix/` 保存调度规格与重试父链。主清单含本机绝对路径，按原目录复验可得到同一摘要。使用其他目录时先单独核对所有文件、ID 和内容哈希，不能把移植后的路径清单假定为同一份原件。

## 命令与重放

在 E001 目录执行。命令给出原环境的调用方式。新复验须准备独立输出目录，沿用既有工作树和原件的只读访问。已有独占创建的产物不会被覆盖。
下列 `IVT_RUNS` 指向已经有上列原件的运行根。首次准备 MMAD 时，按固定修订验 ZIP、对应图像文件和消息，不能把下载作为评分。

```bash
source ./env.sh
r="$IVT_RUNS"
dataset="$IVT_ASSETS/datasets/industrial/MMAD"
mkdir -p "$r/mmad"
set -o noclobber
sha256sum "$dataset"/{DS-MVTec,GoodsAD,MVTec-AD,MVTec-LOCO,VisA}.zip > "$r/mmad/archives.sha256"
"$PY" -B -m ivt.spec
"$PY" -B -m mmad.manifest --root "$dataset" --audit-dir "$r/mmad/audit" audit --archive-checksums "$r/mmad/archives.sha256"
"$PY" -B -m mmad.manifest --root "$dataset" --audit-dir "$r/mmad/audit" build --output "$r/mmad/manifest.jsonl"
"$PY" -B -m ivt.quality --lock
"$PY" -B -m ivt.matrix
"$PY" -B -c 'from ivt.ablate import save; save()'
"$PY" -B -c 'from ivt.implicit import save; save()'
"$PY" -B -c 'from ivt.bisection import save; save()'
"$PY" -B -m ivt.regions
CUDA_VISIBLE_DEVICES="" "$PY" -B -m unittest discover -s tests -v
```

在原 gpu41 运行中先用 `ivt.job <空闲卡号> smoke` 入口检查 KSDD2，再确认独立设备是否空闲。下列命令只示意首次调度。逐卡在启动时重新查 PID、显存和利用率。每次设备退出到新进程启动前留 2 秒让驱动更新利用率，再做完整空闲检查。旧版队列遇到空闲检查失败会立即退卡。发生这种情况时，等该队列结束再用相同名称续跑，它只跳过已有成功进程。禁止同时启动含相同标签的两个队列。

```bash
"$PY" -B -u -m ivt.queue --name mmad --gpus 0,1,2,4,5,6
"$PY" -B -u -m ivt.queue --name cal --gpus 3 --tasks "$r/matrix/cal.json" --retries 0
"$PY" -B -u -m ivt.queue --name pub-primary --gpus 7 --tasks "$r/matrix/primary.json" --retries 0
"$PY" -B -u -m ivt.queue --name pub-historical --gpus 1,2 --tasks "$r/matrix/historical.json" --retries 0
```

每个计时组按 `ivt.evidence 组名 --audit` 核查。完成全部名义请求后，如仍有故障块，使用唯一的批次名。例如 `"$PY" -B -m ivt.evidence cal --retry cal2` 后，仍按 `ivt.queue --name cal2 --gpus 3 --tasks "$r/matrix/cal2.json" --retries 0` 重测。重试清单只包含首个合格记录仍为空的完整长度，保留各自父作业。若因硬件中断而根本未派发，先续完原队列。退出码 0 与健康合格分开核对。

单图历史回看两列分开调度，末位投影用 1 号卡，全投影用 2 号卡。某一投影的队列结束后，可以用 `"$PY" -B -m ivt.evidence legacy --retry legacy2-last --retry-projection last` 单独生成这列的重测清单。全投影同理，改用 `legacy2-all` 和 `all`。随后按清单在原卡执行。继续重测时逐次增加批次号。只允许对已经尝试、尚无合格配对、且该投影已无活跃任务的长度生成清单。

- `cal` 先跑同卡。用 `ivt.tables 输出目录 cal` 锁定 `matrix/scales.json`。之后 `legacy` 按投影分卡，`segments` 是同步分解，`high` 是 1024 来源的开发图诊断。每次均由 `--tasks` 读取固定规格或其按投影分出的不交子集。
- `preindex` 使用预置 GPU 索引。`causal` 仅作开发图 SDPA 敏感性。公开双图计时组的 `soft` 为 VisionSelector 变体，`aspect` 为缩图，`parts` 为分段。独立诊断 `kernel` 与 `bridge` 使用单项任务字典，键为 `kernel.audit` 或 `bridge.audit`，值为相应模块名单元素数组。后者仅用无标签噪声张量检查宿主接口，未训练头。
- E003 增加直接读出后，沿用相同的 `--name bridge` 与相同的合成输入复查 7B 接口。附加的 `matrix/bridge-readouts.json` 为 `{"bridge.readouts":["bridge"]}`，按 `ivt.spec.put` 写入，SHA-256 为 `b57427f4095492a9420d86cd2fb37e9bce30700b527d359013cd8878a0e496ad`。三种头仍只初始化。逐项用 Python 稳定排序、`math.fsum` 和格中心坐标复核最大值、前 1% 的均值与最高格象限。该检查不读取工业数据，也不拟合阈值或探针。
- 独立审核后另以 `matrix/bridge-cells.json` 的 `{"bridge.cells":["bridge"]}` 复验。同一环境与输入，仅增加三个 `*-cells.json`，保留各头的 576 个 FP32 格分供离线复核。旧作业没有这三个文件。
- `implicit` 补测只在[开发图内核检查](CHECKS.md)通过后启动。新进程内用局部工厂创建宿主，预填充掩码由已经过核对的 `CausalMask` 提供。复用原始计时函数，Full 与候选均走同一路径，每对单独保存 `attention.json`。40 个区块的矩阵 SHA-256 为 `44d2689756c15f43a13fa89b8390064ac5c9ae1aa92a0e872364d9ec6471f417`。
- 纯视觉复核 `cutoff` 用 `{"cutoff.audit":["cutoff"]}` 作为任务字典，独立进程按锁中 152 图顺序读取每图首题的双图输入，开启选序追踪。模型不作语言生成，不用于计时。后续按查询图、两投影、每道题、两轮逐一核对同一选集及分数边界。
- `bisection` 在新进程内替换相邻对照，直接比较两个实现。按 `bisection-{last,all}-{3,8}.json` 四个文件分批，使用同名队列。无 Full，不能混入对 Full 的汇总。见[事后加测登记](SENSITIVITY.md#visionselector-的相邻实现对照)。
- 各作业只在 `jobs/<id>/` 内保留原始记录。`request.json` 有完整子进程命令、CPU 绑定、物理卡 UUID、配置和父链。`snapshot.json` 与 `code/` 保存启动时源码。`exit.json` 记录进程时长、退出码及原件摘要。`waves/<id>/requests.json`、`events.jsonl`、`result.json` 记队列任务、退出和重试。`timing.jsonl.gz`、`raw.jsonl.gz` 与逐臂分片均仅保存在服务器。使用 `time.perf_counter`，每条在线记录含同步边界与首 ID。CPU 后处理、逐 ID 核验、哈希和答案解析不占用所报在线时间。

## 计分

仅当全部 96 个质量分片已完成且唯一才可进入正式汇总。运行根、原件及代码修订保持不变。下列输出路径必须全新。汇总量与原始证据分开筛选。逐题的 `timed-join.json` 只用于同输入复验，严禁随汇总表推送。

```bash
out="$r/recheck/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
export CUDA_VISIBLE_DEVICES=""
"$PY" -B -m ivt.downstream "$out/qa"
"$PY" -B -m ivt.tables "$out/times" primary historical soft aspect parts legacy segments high preindex causal
"$PY" -B -m ivt.alarms "$out/legacy"
"$PY" -B -m ivt.agreement "$out/qa" "$out/timed"
```

本轮正式汇总用 [derive.py](ivt/derive.py) 在新目录下调用同一入口。以下命令自动登记 CPU 配置、源码、时间和文件哈希。具体 CPU 作业在 `analysis/<id>/`，标准输出为 `output.log`，结果为 `output/`。较早的独立单测与诊断日志另有原始定位。

这些是从空运行根开始的完整步骤，各组只登记一次成功的正式汇总。`tables cal` 在历史单图配对前执行，本轮已有成功记录 `20261219T234147Z-gpu41-672fe57c9a5c46849cf433b861fd3198`，接续时直接复用。后续重新计算某一张表用上面的无登记命令和独立输出路径。若正式汇总失败，保留失败记录，用 `ivt.derive --parent 失败ID` 后接原模块与参数重试。

```bash
# 本轮已完成，接续时跳过
# "$PY" -B -m ivt.derive tables cal
"$PY" -B -m ivt.derive tables primary historical soft aspect parts legacy segments high preindex causal
"$PY" -B -m ivt.derive alarms
"$PY" -B -m ivt.derive alarm_check "$alarms_run_id"
"$PY" -B -m ivt.derive downstream
"$PY" -B -m ivt.derive agreement "$downstream_run_id"
"$PY" -B -m ivt.derive attention "$downstream_run_id"
"$PY" -B -m ivt.derive explore "$downstream_run_id"
"$PY" -B -m ivt.derive discrimination "$downstream_run_id"
"$PY" -B -m ivt.derive soft_cost
"$PY" -B -m ivt.derive ledger
"$PY" -B -m ivt.records "$r/recheck/$ledger_run_id" "$ledger_run_id"
```

`ledger_run_id` 取自最后一项 `derive` 作业，须等所有派发结束。[ledger.py](ivt/ledger.py)逐项回读退出文件与原始文件、源码快照和设备时间区间，核对队列与作业一一对应。[records.py](ivt/records.py)只向新目录复制显式列出的汇总表，再按队列、独立诊断与 CPU 汇总分别生成 Run。GPU 时间按各单卡进程启动至退出累计，含加载、预热及输出；磁盘量为作业退出时保留文件合计，不含共享权重和旧库，未连续采样瞬时峰值。物理卡退出后再启动的子队列关联前序成功任务。CPU 读出只复用首个健康配对，健康重试另有完整父链。摘要中 `available` 表示在 gpu41 上回读可用，未做异地备份。

## 双图分段调度

先生成 `parts.json`，再在同一环境下执行以下脚本，按投影、图块和方法拆成 16 个互不重叠的任务文件。每个文件只交给一张卡，命令形式为 `"$PY" -B -u -m ivt.queue --gpus "$card" --name "$label" --tasks "$r/matrix/$label.json" --retries 0`。例如 `parts-vl0` 表示末位投影第 0 块，包含 VisionSelector 三种实现及五个缩图档。首轮分组让同投影、同一批图的三种实现留在同一卡上。重试单独核对设备。

```bash
"$PY" -B - <<'PY'
from ivt.spec import RUNS,put,read,sha
folder=RUNS/"matrix"
orig=read(folder/"parts.json")
todo={}
for pr in ("all","last"):
    for i in range(4):
        for g,n in (("b",8),("v",11)):
            tasks={k:v for k,v in orig.items() if v[3]==pr and v[1]==f"public-{i}" and v[2].startswith(("vs","resize"))==(g=="v")}
            assert len(tasks)==n and not set(tasks).intersection(todo)
            todo.update(tasks)
            path=folder/f"parts-{g}{pr[0]}{i}.json"
            if not path.exists():put(path,tasks)
            assert read(path)==tasks
            print(path.name,len(tasks),sha(path))
assert todo==orig and len(todo)==152
PY
```

分段作业为一轮同步插桩，取均值。首位归一化、投影和读回在 `projection_ms`，后续词表投影在 `decode_ms`。`residual_ms` 含未分配开销，包括同步插桩间隙。分段用于辨认时间花在哪里。计算 P50 与 P95 使用独立的正反轮墙钟记录。

## 查看与复算图表

在仓库的 E001 目录使用 Python 3.10。汇总明细只需标准库，图使用 Matplotlib 3.8.4 和 NumPy 1.24.4。两者均只读已归档的 CSV，不读取模型或逐题预测。输出路径必须未使用。本轮画图时单独在 `PYTHONPATH` 前段加了 gpu41 旧目录 `~/VTC-Research-routing-E006/.tmp/e006/expert/isolated` 以读取 Matplotlib，模型和计分环境未改。

```bash
preview="$(mktemp -d)"
python -B -m ivt.report_tables results "$preview/TABLES.md"
python -B -m ivt.figures results "$preview/figures"
```

明细脚本检查双投影各臂的四源七任务汇总、图与题的分母、转移恒等式，以及双图子集两条独立汇总路径的相邻 Full 区间。时延表中 `fixed=0` 代表自然回答。`timing/health.csv` 与 `attention/health.csv` 中 `alert_masks` 的 `掩码=计数` 按请求统计，前后两次采样按位或后应用拒收掩码，同一请求最多记一次。包含预热和反向轮。单次采样标志与设备累计微秒数分别报告。此前已归档的校准表保留原始列。

## 分段字段更正

2026-12-20 08:08（UTC+8）。用 1024 来源的 8 个作业试汇总时，投影策略与投影耗时都写到 `projection`，导致 Python 拒绝生成分段表。现将所有分段耗时列加 `_ms` 后缀。对保留的 864 条请求重新回读，得到 16 行分段均值和 8 行独立计时。另查出 P61 及 merger 分支的残差 Gram 计算会和未分配时间共用 `residual`。正式有库分段前把 Gram 的标签改为 `residual_gram`。只变更计时标签，未改分支、计算、边界或已测原件。源摘要由 `6c2c14de2f809b054d9daa030ce2d1f806b2887a78b5426612172eaf291c8db2` 变为 `626d6661a86763eff1413f8770d79be32e1c708a17556694f21d23cb30f2f9fb`，核验器仅放行能逐字恢复原版的该项修改。

`timing-by-task.csv` 在原图层和正反轮上按题型分别汇总，仍使用整批 152 图相同的 2,000 套分层权重。一图有多道同类问题时保留全部题，题型分母可能随重抽变化。单项尾分位数对应的独立样本比汇总表少，只作诊断。

## 中断记录

2026-12-20 08:20（UTC+8），`soft` 和 `causal` 首批的外层命令均以 143 退出，触发来源未查明。已核实原调度进程及其子进程消失，0 和 3 号设备空闲，相关锁可取得。保留两份中断的原始日志和部分压缩文件。先把未派发的 29 和 3 项分开接续。新批次放入独立 tmux 会话，运行环境和物理卡检查不变。先前已正常退出的 2 和 4 项依原健康条件判定，未完成的配对整组重测。

[中断登记](ivt/interruption.py)单独保存 `interrupted.json`，不回填 `exit.json`、`result.json` 或修改原事件流。确认停机时间 00:20:35 UTC 为结束时刻上界。两项截至该时的资源占用上界分别为 93.473326 秒与 44.858151 秒（`estimate`，由请求开始时间和最迟停机时间相减），计入资源总账。尝试表的 `end_is_upper_bound` 标出这些行，`free_min` 仅有启动快照，`rc` 留空，`supervisor_rc` 记录外层退出码。`exit_sha256` 在这些行指向 `receipt` 指定的中断文件，其他行仍指向进程退出记录。队列的 `interrupted` 与 `pending`、`failed` 分开计数。这两项对任何均值、分位数、置信区间和回答计分都没有贡献。

| 作业标识 | 原请求 | 中断文件 SHA-256 |
|---|---|---|
| `20261220T001901Z-gpu41-75c7af0b9ac14c9888000341d71ed5d2` | `soft.all.vs_fast-3.2` | `a213ca35b8f7b96e89dbe2dd370fd4754910b8c9002fe2603692e6a8f01f64a9` |
| `20261220T001950Z-gpu41-1135d24b648341c0b782bff940c40980` | `causal.implicit.all.3` | `f0135ce960df523733ac1a85a141801bab3991fa61e8e8b416cdb7eb3cade76b` |

核对原始事件的未闭合启动、最后文件时间、请求和原件摘要之后才登记。按 [tests/test_interruption.py](tests/test_interruption.py) 复核中断不算成功、禁止提前重试、拒绝冲突退出、原件改写及重试父链。

## 质量分片换卡与接续

2026-12-20 11:47（UTC+8），旧问答队列因进程退出后的设备占用检查，已从 6 张卡自然退到 3 张。为使余下的生成和集中计分有充足时间，在 39 个完整分片落盘后接续。旧队列没有显式交接接口。待分片 36–38 各自正常退出，分别在下一个解释器启动时暂停 39–41，核对三个新目录只有空日志、请求与源码记录，没有预测文件，随后结束旧调度器及这三个启动进程。旧队列外层命令返回 1，子进程退出码留空。三个未推理的启动只贡献资源占用上界，等待交接的时间也在其中。逐条登记为 `no_inference_output=True`，与上面的实际计时中断分开。交接日志为 `logs/mmad-handoff.log`，SHA-256 为 `6ae745ad01b46a085f2f4084c5f52af801845db3dcb7e3e133890d27f2010f1d`。

确认终止并重查 3–6 号卡空闲后，使用同一分支和运行根在独立 tmux 会话执行 `"$PY" -B -u -m ivt.queue --gpus 3,4,5,6 --name mmad`。新请求清单核对 0–38 号为先前成功项，按原规格完整执行 39–95 号。两批无并发重叠。新请求 SHA-256 为 `f380b86cf5865ec55ca3fd1f675e6373725ca0c0bcafce702472a8300869a0d7`。分片身份、图序、提示、生成和判分保持冻结，按最终成功分片一对一验收。

初次回读交接记录时，三个空日志的文件系统时间较请求的用户态时间早 1.15–4.49 毫秒，原先用文件时间推断进程开始的断言失败。现在按原队列的启动事件、请求开始和确认终止时刻核对顺序，另查文件清单、摘要和最后修改时间不晚于终止上界。没有重写旧文件。新增时间反例与空日志核验后，28 项 CPU 回归通过。
