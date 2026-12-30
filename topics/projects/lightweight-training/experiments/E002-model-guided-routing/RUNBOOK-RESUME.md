# E002 续接实验复核手册

[综合报告](REPORT-RESUME.md) · [判据与修订](RESUME.md) · [续接证据](results/continuation/README.md) · [四份父记录](RUNBOOK-INCREMENT.md) · [输入协议](README.md)

## 运行和样本关系

在 gpu41 工作树 `~/VTC-Research-lt-e002` 的 E002 目录执行。仓外原始位置由 [导出清单](results/continuation/manifest.json) 和 [Run 记录](results/runs/) 共同确定。P 为深入阶段。R 有逐参数清单。X 有 360 对的两批样本、图像与历史端点。Y、W 是其他发现批次，本次没有重复跑。Z 是本次子运行。字母指运行目录，和题中角色无关。

```bash
cd "$HOME/VTC-Research-lt-e002/topics/projects/lightweight-training/experiments/E002-model-guided-routing"
BASE="$HOME/vtc-runs/lightweight-training/E002-model-guided-routing"
P="$BASE/20261229-gpu41-deep"
R="$BASE/20261229T054014Z-gpu41-6d7a3d3576cb4642bec5374f509222da"
X="$BASE/20261229T061109Z-gpu41-df226ce91cc8434aae8dc2eb01494eae"
Z="$BASE/20261230T024259Z-gpu41-554524b5f01645379b35c522ef725b85"
export E002_RUN="$Z" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source env.sh
sha256sum PLAN.md "$Z/provenance/PLAN.md" "$X/dataset/data/MANIFEST.sha256" "$Z/dataset/data/MANIFEST.sha256"
```

冻结基线为 `c66779c00fd2a6c289c51d0c4ddf820d9e14acc0`。所有派发采用服务器更新的 PLAN，SHA-256 为 `4ce3935c00a323a8bc0fcf11b5bc5d033fbda1116cba043490b878f6fe0a27cc`。X 和 Z 的样本清单为 `b6bcb14f8cca54be59ebecdb64ce914bf377cbe2de8ae68b2a25d7ad5f10283e`。原始标题、两模型和数据集修订见 [pilot.json](pilot.json)。[初始化程序](e002/inc_continue_init.py) 从登记的 X 核验样本与顺序共 1,272 个文件。Z 的 `acceptance/parent.json` 对应 X 的记录、归档和数据清单。所有 X 中使用的像素、选择及自然输入均在发现阶段曝光。没有训练、重划或访问复查集。R1 和 R2 共用待检工件。O5 和 O6 也共用自然臂。

## 不启动模型的核查

```bash
"$E002_PY" -B -m e002.inc_continue_close --verify --raw
"$E002_PY" -B -m e002.inc_close --verify --raw
```

第一条使用临时目录重建本次所有紧凑表、交互页及清单，比对每个文件的字节指纹，随后重算 Z 的全部归档、统计表和验收输入哈希，核对实验内的三份汇总。第二条重验 R、X、Y、W 和 [上次导出](results/increment/manifest.json)。均为只读验证，临时产物在 `tmp` 中。原始文件已登记，核查时不要再以它们作为新输出。只拿到 Git 工作树也可以[用标准库复算](e002/inc_continuation_review.py)。在 E002 根目录运行下列命令。逐张检查行数和文件哈希，用第三件的逐对分差重算 V1，用改答重算 V7 的五个净差，用分品表重建 O5、O6 的效应和同机优势，用改答表复核每臂实答数，用 28 个头分别复算 O7。这个入口只验证紧凑表的点值和方向，不重估区间，也不核对 gpu41 上的原始生成。

```bash
python3 -B -m e002.inc_continuation_review
```

## 如何查到一个生成请求

1. 从紧凑表取完整的 `pair_id`、模型、支持和条件。V1 的 `pair_id` 表示定义 T、P、U 的工件对，第三件的物理 ID 需用 `peer` 查配对表的 normal，或直接查 `Z/summary/sender-stats/examples.csv` 的 `O_view`。其余实验沿用 `dataset/data/pairs.jsonl` 的 normal、visible 和 support。两种相机条件用 [同一分配函数](e002/inc_camera_inputs.py) 复算。两批的移动方向相反。
2. `Z/summary/<实验>/cases.csv` 给出逐题或逐对索引。每份 `audit.json` 列输入路径、脚本及表哈希。查 `Z/work/<阶段>/<分片>/provenance` 的实际运行头、`pairs.json` 和 `answers/*.jsonl`。每次实答均有题目、角色、支持、模型、原始 token、前五项、候选分、首 token 裁决、解析和物理输入。既有答案通过父路径、哈希、行号或完整键定位。复用只有存档请求，不能又计一次新生成。
3. `config/<阶段>.queue.json` 含物理命令、分区和数据哈希。`provenance/<阶段>/source.json` 指向同目录的 `source.tar.gz`、基线、全量文件哈希和 Git 差异。各工作进程的 `logs/latest.json` 可定位尝试、PID、设备 UUID、日志及退出码。`logs/timing.jsonl` 的末条列实际前传、生成、token 和显存。父运行已经有独立的路径清单，不复制其原始预测。
4. 核对 `summary/<实验>-stats/audit.json` 的参数和分母。连续分数由实际生成前的两个候选重算。原始回答按首词元裁决，严格整串、容句号与库默认值另计。所有区间按相同 18 品有放回配对重抽 4,000 次，seed 42。重复品按抽到的次数加权。区间为双侧百分位数，未校正多重探索。V1 在每次抽样内重用同品的第三件，不能另抽它。O5 与 O6 在每批每个留出品上以其余品正常件定 10% 目标门，每次重抽都重新定门。冻结门沿用同模型同支持自然同机训练侧。分数严格超过阈值才报警。观察实际命中和实际误报，不把目标率当成实得率。

## 本次执行链

下表列当时的操作顺序，属于运行记录。日期、剩余空间和占位检查仅适用该次授权。启动新派发前须根据当时授权重新设定运行目录和截止。不要复用旧队列的绝对输出路径。

| 阶段 | 入口与实质证据 | 统计和复核 |
|---|---|---|
| V1，`sender01` 与 `sender01b` | [三工件发送](e002/inc_sender.py)，原设计见[第一次跨窗](RUNBOOK-INCREMENT.md#第一次跨窗的发送者-v1)。按 X 的 `summary/sender-input` 复核全部端点，按锚点分片，每片都做两种读图支持。接收图形状、像素、交换前后和每种答题路径在 `provenance/items.jsonl` | [逐件验收](e002/inc_sender_check.py) 和 [统计](e002/inc_sender_stats.py)。前次序列化错误的记录保留在 `Z/logs/sender01-pause.json` 和对应工作目录。仅 `sender01b` 用于判读。初次离线验收因旧摘要缺 variant 中断。改用完整键回查父行，见下文 |
| V7，`compete01` | [原生末块竞争](e002/inc_compete.py) 和 [实际运算](e002/inc_compete_op.py)。验收包括 M7 坐标与子行、原样输入、写入和重放。两张图均用完整视觉塔。错误机位为离线对照 | [逐题验收](e002/inc_compete_check.py) 和 [统计](e002/inc_compete_stats.py)。`geometry.csv` 以 source 区分子行、格、头和工件。`cross_tasks` 重查三问变化的工件交集 |
| O7，CPU `affinity01` | [首层条件读出](e002/inc_affinity.py)。从 R 的 `summary/checkpoint` 核 K/Q、偏置与 RMSNorm。X 的 `summary/subspace-design/rows.bin` 取 arm a，核原始实际张量及 2,880 条选择，逐头重算 | [统计与逐头交叉核对](e002/inc_affinity_stats.py)。`summary/affinity/heads.csv` 是诊断量。早期统计错误、修复与回归见 `logs/affinity-stats.log`、`logs/affinity-stats-redo.log` |
| O5，`history01` | [正常前缀](e002/inc_history.py) 和 [干预](e002/inc_history_op.py)。X 的 J5 用原同机两参和 R2 邻机。R1 邻机在 Z 补算。正常库及下发凭据见 `provenance/items.jsonl`。原样、禁止前读、自身填充、反向各 28 层，每件每臂均核正常前缀 | [逐层验收](e002/inc_history_check.py) 和 [统计](e002/inc_history_stats.py)。带 `direct=1` 的首对另有独立重算误差。其余组中的零误差字段是未做独立重算，不能解释成精确无误差 |
| O6，`spacing01` | [图间距](e002/inc_spacing.py) 和 [旋转前操作](e002/inc_spacing_op.py)。读 O5 的原样请求和正常段哈希，只动待检行读取正常段的注意力。在 `answers/spacing.jsonl` 记录父项和每层实际剂量。原始模板和解码相位不移动 | [重复端点与第一层因子核对](e002/inc_spacing_check.py)、[统计](e002/inc_spacing_stats.py)。第一层的三条改变臂起点相同，后续是各臂的真实轨迹 |

### 命令索引

每个 GPU 阶段先以 `"$E002_PY" -B -m e002.inc_continue_queue 阶段名` 建新队列，再用 `"$E002_PY" -B -u -m e002.inc_dispatch 阶段名`。仅最后一波加 `--release-on-success`。新队列和输出禁止覆盖。CPU 统计均写新目录。以下列出生成验收的命令，原始存档已有结果，不能原地覆盖。

```bash
"$E002_PY" -B -m e002.inc_affinity --root "$Z" --inventory "$R/summary/checkpoint" --out "$Z/summary/affinity"
"$E002_PY" -B -m e002.inc_affinity_stats --root "$Z" --out "$Z/summary/affinity-stats"
for pair in compete:compete01 sender:sender01b history:history01 spacing:spacing01; do
    name=${pair%:*}
    wave=${pair#*:}
    "$E002_PY" -B -u -m "e002.inc_${name}_check" --root "$Z" --stage "$wave" --out "$Z/summary/$name"
    "$E002_PY" -B -u -m "e002.inc_${name}_stats" --root "$Z" --out "$Z/summary/$name-stats"
done
"$E002_PY" -B -m e002.inc_account --runs "$Z" --out "$Z/summary/account"
"$E002_PY" -B -m e002.inc_continue_release --root "$Z" --out "$E002_EXP/results/continuation"
```

物理分片用[新队列](e002/inc_continue_queue.py) 与[派发器](e002/inc_dispatch.py)，只接实时验证过的 0–7 号本人占位。日志同时保留每次交接的 PID、UUID、显存和逐卡核验。发生失败时停止领取新分片，等已启动的完成，再恢复占位。最终一波按研究者在 03:16 UTC 的更新，成功后由[最终释放核查](e002/inc_final_gpu.py) 比对本机、本账户、预存脚本指纹、8 张卡各自的控制器、内核启动时刻与同一监督进程，仅用已绑定的进程句柄结束这组占位。只发送给已停的自有占位控制器和监督进程，不按名称广泛清退。显卡后续被他人使用不属于残留。保留 `logs/release-scope.json`、`released-final.json` 与 `release-recheck.json`。

[资源核算](e002/inc_account.py) 的 GPU·h 为工作进程存续秒数之和除以 3,600，含载入模型、失败和重放。墙钟从首个工作进程启动到末个退出，去重合并区间得到至少一卡有任务的时间，其补集是整机空档。与单题热支持延迟不可互换。CPU、整理、无人值守等待不计入 GPU·h。最终由[导出程序](e002/inc_continue_release.py) 重建紧凑证据及[离线页](e002/inc_continuation_page.py)，[登记程序](e002/inc_continue_close.py) 维护 E002 的结果索引、运行记录和仓外归档清单。重验不写入已登记的运行记录。

## 两个源码版本如何核对

V1 工程重试 `sender01b` 已经运行时，研究者要求在最后一波直接释放占位。为此更新了离线的 [inc_account.stage_rows](e002/inc_account.py)，仅增加最终释放的账本核验。它不参与模型计算、装配、作答或评分，但列在工作进程的导入文件清单中。AD 的 16 份头记录的是派发版本，原生 16 份头记录的是补充版本。

- 原始文件在 `Z/provenance/sender01b/source.tar.gz` 的 `e002/inc_account.py`，SHA-256 为 `385c8b4a8e8de72109899f86899a94cff5890677af60665ea7c2a3144722718a`。
- 补充文件在 `Z/provenance/sender-accounting/inc_account.py`，SHA-256 为 `dff22b8c2a88e67e9df704f272a371ef8ab309b1cf39b379b8198ba4e28a435f`。[验收代码](e002/inc_sender_check.py)仅对这次 Z 的该重试和该模型指定实际版本。按语法树找出这一函数，逐字节核对函数之外的全部源码，并按各片对应版本重建完整嵌套运行头。原始头、旧快照与预测均未重写。第一次单独复核命令误传一个参数，在读头阶段中断。正确命令的结果在 `logs/sender-metadata-replay.log`。
- 初验 `logs/sender-evaluation.log` 在复用项处报缺 variant。历史摘要只投影了 [KEEP](e002/inc_subspace.py) 的 18 个字段。重验 `logs/sender-evaluation-2.log` 的 [bind_parents](e002/inc_sender_check.py) 先用 [index](e002/inc_sender_input.py) 重建 4,212 条来源索引，再按来源、模型、支持和完整键查 96 份旧原件。对每个复用项，核对旧记录的实际 variant、status、18 字段和传入的张量与位置，保留原始解码字段。无重新生成。回归见 `logs/sender-endpoint-tests.log`。
- 前四次增量运行及这次续接各有派发快照。归档取当时版本。交回工作树对 `inc_corner_strata.py` 和四个旧测试仅删去多余的文件尾空行。对应程序的历史哈希用运行快照核对。

## CPU 复核与独立性

`logs/continuation-cpu-final.log` 对应交回的 Python 文件。1,232 项中主轮执行 1,219 项，13 项跳过。其中 J8 与 O5 原件检查须切换数据根，两次单独运行分别通过 1 项和 3 项，后者有 2 项在主轮执行过。合计 1,221 项不同测试通过。余下 11 项是首轮 `test_lm.HostTests` 的 GPU 测试，本次未额外启动。24 题小批的 CPU 完整流程实际执行了 1,350 秒。它用测试模型核接口、恢复、评分与汇总，不能证明任务质量。GPU 验收由各次真实输入、回放和逐条件核对另行完成。

- 代码及小批清单的 686 份文件指纹见 `logs/continuation-cpu-final-files.sha256` 的第二行起。第一行为样本来源说明。`-j8.log` 与 `-o5.log` 记录切换真实归档后的测试。主日志中保留框架 autocast 弃用提醒与测试计行、汇总、账本读文件的 ResourceWarning，均未使断言失败。前两次回归使用当时的检查器，单列在 `continuation-cpu-1*` 和 `continuation-cpu-2*`。
- 另用 `python3 -B -m e002.inc_candidate --verify results/increment` 核对原生方案的 36 折、68 个跟踪实例。相对常调，R1、R2 的早退各损失 8 个异常检出，分别少 13、3 个正常误报。沿用 W 原始试验，无新取图或新生成。
- 仓库校验使用 gpu41 已有的 `~/vtc-envs/fad-e002/repo/bin/python`，Python 3.11.13、markdown-it-py 4.2.0、PyYAML 6.0.3，仅用于运行 `tools/validate_repository.py`。系统 Python 3.8 缺 functools.cache，模型环境缺 markdown_it。没有更改任一环境。

以下命令在新的临时副本执行，冻结小批不写入。运行前沿用本文首节的环境和 X、Z 路径。全套需要本机已登记的旧原件。

```bash
PILOT="$BASE/20261228T143034Z-gpu41-bb3525d0db8b4c2d8acac2c1cd2fd5f1"
CHECKS="$Z/logs/continuation-cpu-final-files.sha256"
test "$(sed -n '2s/ .*//p' "$CHECKS")" = "$(sha256sum "$PILOT/data/MANIFEST.sha256" | cut -d' ' -f1)"
sed -n '3,$p' "$CHECKS" | sha256sum -c --quiet -
U=$(mktemp -d "$Z/tmp/cpu-round-XXXXXXXX")
cp -a "$PILOT/data" "$U/data"
cmp "$U/data/MANIFEST.sha256" "$PILOT/data/MANIFEST.sha256"
(
    export E002_RUN="$U"
    source env.sh
    test -z "$CUDA_VISIBLE_DEVICES" && test -z "${E002_GPU_TESTS:-}"
    "$E002_PY" -B -m unittest discover -s tests -v
    E002_RUN="$X" "$E002_PY" -B -m unittest discover -s tests -p 'test_inc_semtrace_x*.py' -v
    E002_RUN="$Z" E002_CHECK_HISTORY=1 "$E002_PY" -B -m unittest discover -s tests -p 'test_inc_history_join.py' -v
)
```

## 最终资源账

按工作进程从启动到退出计费。下表是 gpu41 实测。工人通过只表示分片运行与校验成功，科学判据另见[续接记录](RESUME.md)。O7 全程 CPU，未占用显卡。[逐波归档](results/continuation/waves.csv) · [逐个进程与原件哈希](results/continuation/workers.csv) · [本次总账](results/continuation/cost.csv) · [前四次总账](results/increment/cost.csv)

| 波次 | 工作进程通过 / 启动 | GPU·h | 通过进程的作答记录 |
|---|---:|---:|---:|
| V1 初试 sender01 | 0 / 9 | 0.0650 | 0 |
| V7 compete01 | 16 / 16 | 1.0657 | 29,886 |
| V1 重试 sender01b | 32 / 32 | 6.9812 | 52,460 |
| O5 history01 | 32 / 32 | 4.1645 | 18,816 |
| O6 spacing01 | 32 / 32 | 3.3097 | 17,408 |
| Z 合计 | 112 / 121 | 15.5861 | 118,570 |

- Z 从 12 月 30 日 02:45:02.254 到 04:45:56.598 UTC，首末间隔 7,254.34 秒，至少一个进程运行 7,120.69 秒，无进程 133.65 秒。按八卡全窗口计，进程时间占 96.68%。采样显存峰值 17,874 MiB，框架分配峰值 16,848 MiB。最后一波直接释放，04:45:57.169 和 04:45:57.509 UTC 两次核实 0–7 各卡均无本次进程或占位。终点可用磁盘 89.2 GiB。
- 五次增量运行共 132.4838 GPU·h，含 51 次失败共 0.2204 GPU·h。共启动 1,680 个工作进程，合格进程记录 1,793,382 行作答。包含复答和诊断，直接复用的历史端点未作为该波的新生成计数。计数不能代替独立工件数。
- 自 12 月 29 日 05:46:46.851 UTC 到 Z 末次退出，首末相距约 22 小时 59 分 10 秒。两段派发之间约 4 小时 55 分 41 秒无工人，含暂停和恢复准备。两段内部的整机空档共 3,221.31 秒，至少有一个进程运行共 61,787.20 秒。上述各项独立取整，未把早于本次增量的父运行、占位、CPU 整理或讨论计入 GPU·h。

## 从 46,080 条记录独立复算 O5 与 O6 区间

在 gpu41 的 E002 目录、沿用首节环境执行。这个附加验收不导入项目模块。输入为 Z 的两份 `summary/<实验>/cases.csv` 和本工作树的两份 `results/continuation/*-main.csv`。核查脚本与输出留在 Z 的归档清单内，核查时不生成新文件。

```bash
sha256sum "$Z/acceptance/recheck_intervals_final.py"
"$E002_PY" -B "$Z/acceptance/recheck_intervals_final.py"
```

- 核查脚本 SHA-256 为 `c5d1e98c9d3442a57b45edee7825e4d13cbd861d28359059be165d282cbf7af3`。按工件与角色从首答和两候选分差起算，逐品做 20×20 原始分数比较。重新生成 4,000 次种子 42 的品类抽样，对两个模型及各臂共用抽样。
- 逐批留出同产品的全部副本。对待测分数 x，统计其余正常件中分数大于或等于 x 的加权数量。若该数不超过训练件数乘 10% 的下取整，x 才越过门。这样无需排序求分位数，也独立检验了等分时的界限。冻结门在每次重抽内固定到同批同模型同支持的原样同机训练侧。分别重建点值、每组配对差及区间端点，跨模型只核概率项。
- 初版在 O5 末尾检查表长时按少一项概率指标估计为 2,016，触发断言，见 `logs/recheck-intervals.log`。改为生成全部应有的键集合并逐项对照，18 个指标中 5 个只做模型内比较。O5 共 2,058 项，O6 共 2,940 项，点值和两端最大绝对误差分别为 3.56×10⁻¹⁵ 以内和 3.78×10⁻¹⁵ 以内。见 `logs/recheck-intervals-final.log`。未改评分、抽样或任何原表。
