# E003 在 GPU41 的执行与复核

当前运行按 [PLAN](PLAN.md)、[METHODS](METHODS.md)、[PROTOCOL](PROTOCOL.md) 执行。2027-01-01 已授权小试、全量开发实验及增量探索。仅使用 GPU41 自有占位卡。封存集、留出产品、dev3b 和外部评测不在本次范围。

## 从父实验重建

父工作树为 `~/VTC-Research-lt-e001`，版本 `70ba7cca95057dcd2e529e8f83dc0f9a04570046`。模型、数据和父代码只读。本机 `~/vtc-runs/lightweight-training/E003-few-shot-query-routing` 下的 `data-prep/cpu-data-receipt.json` 记录实际命令、原件、来源和排除规则。用 E001 原题型和选项顺序，按工件固定 A 与独立 Router 支持表。E002 历史发现池交集另见 `data-prep/e002-replay.json`。旧 A2-full 重训前用原序列化方式核对训练流。小试和正式实验分别从原始初始化开始。不得把小试权重传给训练或开发评分。

```bash
bash with-e001.sh --check
bash with-e001.sh -m pip check
bash with-e001.sh -u -m lt.locks
bash with-e001.sh -m verify stream
bash with-e001.sh -m unittest discover -s tests -v
bash with-e001.sh -m gpu_guard check
```

## 执行边界

- [dispatch.py](dispatch.py) 在取卡前锁定 Run、配置、清单、Git 基线、代码快照与哈希，按作业编号分配独立进程。每个 attempt 有自己的 `config.json`、`src/`、`source.json`、`dispatch.json`。工作进程目录下的 `resolved.json` 是含实际卡号与参数的记录。启动失败也留档。关键信息由原始记录生成。
- [gpu_guard.py](gpu_guard.py) 只接受对应 GPU 的唯一、同用户、同进程组、同脚本路径的占位进程。先建立独立会话的恢复进程，等待就绪回执后，仅挂起该卡的 shell 并终止已验证的占位子进程。新工作进程取得 CUDA 上下文即唤回原 shell，后者在显卡空闲时续占。在启动前退出时，管道关闭触发同一恢复动作。原有总守护始终运行。原脚本遇到连续五次非零短退会放弃该卡。发现连续四次后先保持该卡原占位进程运行至少 122 秒，重验身份及占用后才交接。任务终止后核对归属与实际显存占用。任务运行中不因额度或代理状态中断。
- 派发只在实时额度监控健康且有余额时进行。监控目录由 `E003_OPS` 指定。工作进程不读取额度开关。实际命令、父项和摘要见各批次 `config.json` 和 `resolved.json`，入口是 `bash with-e001.sh -u -m dispatch <已解析配置的绝对路径>`。复用历史配置时明确重试或分配新 ID。不要直接重跑生产任务。
- [engine.py](engine.py) 固定 BF16、SDPA、B1 视觉、原生 256 格、FP32 路由与训练头。每步八个工件，每件三个独立问题为一个 B3 微批，右填充并只取各自最后有效 token。训练用候选 CE，评分取全词表第一个贪心 token，非法答案计错。A 的 4×4 均值池化始终保留 16 个 token，位置取每组首格。Full / 64 / 16 的 LLM 总视觉数为 272 / 80 / 32。
- 正式质量评分和首词计时分开。质量允许只读复用同版本图像特征。计时从已解码 RGB 开始，B1 在线编码待检图，到首 token ID 回到主机。小试每件轮换一道题作为起始请求，其余两题共用同件选格。小试三问耗时与正式单请求、三轮计时分列。
- [study.py](study.py) 的 dev2 每臂绑定 dev1 权重末步、配置、支持种子、题序和阈值。仅在同一支持和同一题序内作对照。P4 兼容性实卡核验单独运行，改动限于当前解码器实例，用后恢复。位置条件使用已选格与原坐标，未向模型输入掩码或元数据。R3、R4 及指定的训练期类型辅助头使用训练集掩码，开发掩码仅在模型输出冻结后解释选区。

## 明确的复核点

1. 小试按三层 24、12、12 件和训练前 64 件验收。独立 CPU 入口 `bash with-e001.sh -m verify pilot <worker-0目录>` 从保存的 BF16 全词表逐行恢复首词和候选值，核对 E001 打分、等价性与分母。
2. 冻结图像缓存后，`bash with-e001.sh -m verify cache <attempt目录>` 对照授权清单检查每份分片的精确顺序、唯一性与完整性。
3. 训练分支只读父权重，重新建优化器。每条记录留存初始化、中间和末步检查点、输入索引、梯度、逐步 CE、运行时间与峰值。用模型哈希区分历史基线重放和新基线。
4. 对主干、选区和位置的解释依赖固定曝光、相同选项和同组工件。Pool 的锚点不用于原格覆盖统计。评测按产品配对重抽，记录双向变化，保持开发集结论边界。

## 重放开发分析

先从每个结果目录的 source.json 取源目录及摘要。质量评分读取已通过的 attempt 及其逐题预测，按完整工件而非批次配对。相同支持及选项下可用以下组件复核。

- [quality.collect](quality.py) 验收清单、题目、槽、原始格及权重。[design.main_design](design.py) 提供可用比较全集。为精确重建早期批次，取其 receipt.json 中的 contrasts、groups、controls 与 coverage，分别作为 quality.report 的 pairs、groups、controls 与 coverage 参数，输出到新目录。
- [publish.py](publish.py) 回读原始汇总文件并核验摘要。首批结果使用 `bash with-e001.sh -m publish <原始汇总目录> <新建导出目录> --focus configs/route-focus.json`。图示和近邻另用 [route_evidence.py](route_evidence.py) 与 [publish_routes.py](publish_routes.py) 按固定规则编制。示例仅含布局与语义标签。
- [replication.py](replication.py) 的 support、options、batch 各需要两组独立的 `--condition`，基准在前。seeds 顺次给训练初始化 42、43、44。每组可接受多个已验收的 attempt，取相同方法的交集。B3 是主评分，B1 只供批量敏感性复核，二者禁止合并。旧 T0、首批 Wide 专项只保存 vis 的打包张量摘要，其他题仍有选项、布局、位置和内容摘要。
- [timing_results.py](timing_results.py) 按同一 UUID 和配置检查轮转、预热、分母、计时边界、输出一致性。参数依次为常驻、独立分段、上传与冷启动的 attempt。仅常驻端到端的三轮作为主读数。另用 [bridge_results.py](bridge_results.py) 和 [bridge_joint.py](bridge_joint.py) 按同一请求对齐主质量评分、历史条件和计时。

## 等曝光与重复条件

[continuation.py](continuation.py) 把 Full 续训、单参考续训、跨路由和跨 K 移植与主要 T3 分开生成。T4c 必须用名称、部署选格、K、支持和初始化全部匹配的已通过 T4 末步。与 T3 一样重置优化器，重读同一训练前缀。重复条件可用 [replica_design.py](replica_design.py) 从已验收规格生成，单项改变支持、选项或题目批量。初始化复核只改变 seed 和相应父权重，同一路由头锁定。选格分数与原始格也须跨种子一致。

[utilization.py](utilization.py) 和 [gate_audit.py](gate_audit.py) 只读通过验收且来源唯一的逐题结果。前者比较同选格下各问变化，后者用固定报警和去空具体回答作机制诊断。全套参数见 gate 输出目录的 receipt.json。对照清单必须覆盖所需全部臂。首次尝试拼接 K16 训练表时发现单个分片缺 R2 专项，直接补首批表又会引入重复臂。程序拒绝这两次组合。由包含两档路由工件的原始分片重新生成唯一 `scores/usage16-source` 后复核通过。

## 独立计分记录

[analysis_record.py](analysis_record.py) 用原始 quality.report 的 receipt.json 回放全部臂和对照，可只登记选中的指标。输出路径使用新目录，位于执行根的 analysis 下。先验证父 Run、权重、输入证据、源码和逐文件摘要，复算后再按字段比较。重放选项中的 --arm 只影响收录指标。运行成功后从仓库根用 tools/register_run.py 登记 run-record.json，最后重建索引并校验。分支训练和 GPU 推理的 GPU 时数只在原运行登记。只计分任务的 GPU 时数为零。

```bash
CUDA_VISIBLE_DEVICES='' bash with-e001.sh -m analysis_record <原始回执> <新分析目录> --split dev1 --arm k16.wide_ab --arm k16.r2_ab
```

聚合表导出用固定环境执行。早期一次系统 Python 3.8 的位置汇总在 strict zip 处中止，残留的两表放入原始根的 tmp/heads-export-python38-incomplete。随后用项目环境全量重建。程序 [publish_checks.py](publish_checks.py) 先核对完整摘要，再导出限定的聚合表。逐件错误和训练明细仅留在执行根。

## 训练对照和独立复核

- [continuation.py](continuation.py) 产生 Full 与仅搜 A 的等曝光续训、双向预算移植与 T4c 末步。先从已通过的训练 attempt 用 `matrix.lookup` 找出锁定权重，再由 `continuation.evaluate` 构造部署臂。[audit_training.py](audit_training.py) 逐件核对训练数据顺序、末步、初值、前缀布局和梯度。
- [direction_signal.py](direction_signal.py) 读取历史 GPU 布局中的真实分数。运行 `CUDA_VISIBLE_DEVICES='' bash with-e001.sh -m direction_signal "$ROOT/scores/core-t3-v1/receipt.json" <新输出目录>`。离线判别类型错误用 `error_profile` 模块的 `--core --by-product` 模式。选格凸组合空间用 [envelope.py](envelope.py) 做 CPU 复算。每份结果及命令都由各自回执定位。
- [type_study.py](type_study.py) 对两种候选 CE 与三种掩码池化损失分别生成独立训练规格。仅训练期的分类头与优化状态一起存入检查点，部署只加载检查点中 model 字段的 Adapter。三条池化臂在训练中用完全相同的可见且有正格入选的工件，回查时重新解析训练掩码。
- [peak_direction.py](peak_direction.py) 单独构造 P5，用已选格的得分次序取峰值方向，保持原格、向量来源与坐标。每次推理保留分数和实际提示方向。质量验收时复算方向及摘要，零输出、错误方向和等幅随机方向另列。
- [replica_design.py](replica_design.py) 从已通过的父规格替换一个条件。[replication.py](replication.py) 用 `--condition` 指定各自的一组 attempt。按支持、题序、批量或初始化分别取严格交集。不将训练种子、换序题或替换参考当成更多工件。

## dev2 复核入口

[confirmation.py](confirmation.py) 先从明确列名的 dev1 条件提取已经登记的父 Run，重新核对预测、配置和每臂阈值。原始回答、第二套支持、选项换序、不同训练初始化或批量各自冻结。只有所有文件形成一套清单，才生成复核规格。每个 dev2 任务在取卡前重新核对整套清单，每个预测进程再次核对本条件臂和阈值。特征缓存和答题分别计时。先用 `--lock`，之后用 `--cache-name` 或 `--quality-prefix`，三种调用都只生成文件。实际 GPU 运行均走相同的逐卡守护。脚本、配置与单元测试不表示已执行 dev2。

## 补充复核与查表

- [R4 训练与推理](residual_router.py)固定 R3 训练清单、掩码、初始化与端点。用 `CUDA_VISIBLE_DEVICES='' bash with-e001.sh -m r4_audit --attempt "$R4" --threads 4` 处理已验收的训练目录。以 [publish_r4.py](publish_r4.py) 比较 CPU 与 GPU 的实际选区，再用 [projection_audit.py](projection_audit.py) 从已登记的逐图 A 和 B 分数核验整批工件的最少换格数。浮点分数摘要、入选集合和问答结果分开校验。
- [layout_transfer.py](layout_transfer.py) 补充等长度训练。每次训练先核对 T1 父项，`evaluate` 只产生缺的部署项。合并原有等量训练数据后按 `contrasts` 给出的方向计算交互。无参考选格的正常图 A 仍进入语言模型。
- [option_attribution.py](option_attribution.py) 只读选项重放的配对回执。原和换序判定校验后，按替换三问的六种顺序平均分摊。所有变化都可回溯到原工件。独立的 [peak_audit.py](peak_audit.py) 复核峰值方向、同幅度对照和读出变化，区分提示移除与独立训练的 P0。
- 在本目录运行 `python3 -B comparison_board.py` 生成[离线同件对照](results/compare.html)，以 `--check` 核对是否最新。它从已发布的聚合表重建，核对各表摘要、同名条件的读数、配对保留和救丢闭合，缺失条件不插值。浏览器端不请求网络。源表使用相对链接，打开后应保留本目录结构。

## 训练、质量推理与实际占卡账目

从 GPU41 的 E003 实验目录运行下列命令可在新目录复建资源表。`ROOT` 为 E003 外部执行根，`REPLAY` 取其下未使用的输出前缀。指定 `--source` 时严格采用已发布的 Run 清单，包含失败后重试的全部 attempt。计分、图表和审计在 CPU 执行，不计为 GPU 时间。

```bash
export ROOT="$HOME/vtc-runs/lightweight-training/E003-few-shot-query-routing"
REPLAY="$ROOT/tmp/replay-$(date +%Y%m%dT%H%M%S)"
bash with-e001.sh -m cost_report "$ROOT/runs" "$REPLAY-raw" "$REPLAY-tables" --source results/cost/source.json
```

- [cost_report.py](cost_report.py) 对照版本库 Run 记录与执行端摘要。[resources.py](resources.py) 读取 `dispatch.json`、`done.json`、`fit.json`、`steps.jsonl`、`quality-costs.json` 和正式计时的请求记录，逐项核对证据摘要。原始 `evaluation.csv` 逐臂记录工件、问题、重算选区次数和阶段耗时。它受同件特征与选区共享影响。核算一整轮质量成本用 `eval_s`，实时延迟用独立 B1。
- [lease_audit.py](lease_audit.py) 按 Run 与 attempt 定位外部 `logs` 下的逐卡释放、工作 PID 和恢复事件。逐项核对 UUID、独立守护回执、结束状态、恢复后的唯一占位进程、显存及事件顺序。交接前的防短退等待仍由原占位持卡。以交接到恢复验证计实际 GPU 时数，另列从等待开始算的调度时数。并行时用区间并集计任务墙钟。
- [replication.py](replication.py) 的 `seeds.csv` 逐项列出 42、43、44 三种初始化的原值、净变化、均值和范围。`seed-overlap.csv` 以同件净变化为单位记录跨初始化同增、同减、反转与每个初始化下的区间。先逐件对三个初始化取均值，再按产品重抽，得到给定三组初始化时的均值区间。误报增加表示变差。它不包含对新初始化的不确定性推断。

## 定位、题面与训练末步的增量检查

- [locmenus.py](locmenus.py) 只改固定训练前缀的定位题，按种子 42 分配相同语义下的选项排列。用 [audit_training.py](audit_training.py) 从源清单重放映射，并与未改变菜单的 T3 逐项核对初始权重、布局、支持和工件流。开发时的选项循环置换是独立因素。
- [joint_factors.py](joint_factors.py) 在可见件上交叉可见报警与回答具体选项的条件、去空答案的正确性。比较未经修正的原始三问和交叉后读数，单列候选并列等残差。[fixed_gate.py](fixed_gate.py) 仅换可见性一问的决策规则，其余两问保持各自的原始首选。
- [endpoint_fields.py](endpoint_fields.py) 先离线组合，再以早期和晚期末步同时加载，按问题字段固定取用。对每题核验打包摘要、首词、候选分数和端点。[postfit_position.py](postfit_position.py) 使用训练前固定的原位对照、同末步关闭干预和同末步保留干预，按 8 种三位状态核算每项贡献和反转。
- [peak_components.py](peak_components.py) 验证归一化后的共同分量与方向分量。[transfer_cue.py](transfer_cue.py) 验证供体、接收端和组合后的权重，负责移植与固定方向翻转。[peak_margin.py](peak_margin.py) 从保存的 GPU 256 格原分数重放方向领先幅度。常量与峰值头保持相同选区和相同冻结 Adapter。[direction_probe.py](direction_probe.py) 在预测完成后按已知象限取对应的定位读数，真实标签只用于 CPU 上的诊断。两个命令都接收一个新输出目录及重复的 `--attempt` 参数，每个 attempt 至少贡献一臂。额外支持和题序的方向探针限 `--stage t4`。
- [candidate_audit.py](candidate_audit.py) 用已登记且来源唯一的主条件产生非支配表。预算、更新路径和额外监督均进入可比组键。零输出、随机或等强度错配一类的机制检查独立标记。

### 固定复核的计分

[confirmation.py](confirmation.py) 的 `--score-tag` 逐条件检查完整锁、所有分片、全部臂及阈值，按事先列举的方向计分。`--repeat` 检查主条件和复核条件的锁与原始计分回执。复核的每条有向配对都必须存在于主条件，两次额外初始化还须有完全相同的配对集合。每次输出使用新目录。主条件和支持复核的命令结构如下，`locked` 指向已签定的全套配置，`parts` 是该条件的所有已登记 attempt 路径。

```bash
args=()
for attempt in "${parts[@]}"; do args+=(--attempt "$attempt"); done
CUDA_VISIBLE_DEVICES='' bash with-e001.sh -m confirmation "$locked" \
  --score-tag "$tag" "${args[@]}" --destination "$base/$tag"
CUDA_VISIBLE_DEVICES='' bash with-e001.sh -m confirmation "$locked" \
  --repeat support --condition main "$base/main/receipt.json" \
  --condition support "$base/support/receipt.json" --destination "$base/repeat-support"
```

交互随条件的复核也使用锁中同名的四个角和原方向。两套支持、两种题序或两种批量比较重复条件减去原条件的交互。初始化则先在工件内取三次交互的均值，再整组重抽产品。该方法保留多种操作作用于相同工件的相关性。

- [repeated_interactions.py](repeated_interactions.py) 计算同一四格在多个条件的交互。已用 K16 Wide / R2 × P0 / P2 的实际续训配置在原题与换序中对照 `quality.interactions`，11 项指标第一组、第二组、交互净值和交互区间逐项相同。
- [joint_factors.py](joint_factors.py) 的 dev1 命令以 `--attempt` 和 `--pair` 列全数据来源与配对。dev2 仅以 `--confirmed "$base/$tag/receipt.json"` 读取完整的事先锁定设计。同一配置中的 `factor_pairs` 必须为该条件有向配对的子集。没有这个字段或字段为空的条件不进行分解。

- 在授权 dev2 运行前，[dispatch.py](dispatch.py) 的 `check_confirmation` 逐条核对冻结清单，检查批量、选项顺序、支持抽样和每个方法的完整配置。从生成复核清单到读取复核结果，`confirmation_code` 绑定推理、对照和计分脚本。工作目录与运行快照均在交接占位前核验。固定条件和批次切分分开保存。
- 离线字段分配复查复用 [endpoint_fields.py](endpoint_fields.py)。`--peak` 指定 K16 T2 原始四行与去均值方向，默认比较同一 T4 与 T4c。两者检查训练父项、入选格、题文和支持，再取对应问题的原始首选与候选分差。原始证据留在 `scores/peak-fields-{main,support,options}-v1`。

### 冻结后的一致性审查

- [confirmed_pairs.py](confirmed_pairs.py) 分别接收全部条件的 dev1 镜像计分收据和 dev2 冻结计分收据。dev1 镜像用 [confirmation.resolve](confirmation.py) 重新读取已登记的相同预测，经 `quality.report(panel, out, **confirmation.comparisons(item))` 复算。检验与冻结时相同的题单条件、模型和阈值。两边的结果逐项对照，空格表示该对照未做。额外审查方向在复查清单中用 `deployment_pairs` 预指定。
- [candidate_ties.py](candidate_ties.py) 使用 `--lock "$dlock" --tag "$tag" --split "$split" --receipt "$receipt" --out "$out"`。重新读入预测，逐对核对首选转移和三问、定位两端计数。输出 `candidate-ties.csv`，工件级并列细节留在执行端 `tie-ids.json.gz`。严格口径的区间仍按产品重抽。

### 产品敏感性与离线查看

原题、训练初始化 42、支持排序 42、三问各自作答但同件 B3 是两个拆分的主条件。两个主条件导出都要给 `publish` 传 `--focus configs/dev2-focus.json`，保证分项覆盖所有 `deployment_pairs`。跨条件的 [confirmed_pairs.py](confirmed_pairs.py) 先核对训练初始化、冻结清单、登记来源与阈值。[产品诊断](product_stability.py) 对两份主表再核验 SHA-256、产品分母、救丢、三问和两种误报总差。逐一去掉产品的结果与原始区间分开。只在主表和分项均已验收后执行，输出目录须未使用。

```bash
python3 -B product_stability.py configs/dev2-selection.json \
  results/confirmation/dev1 results/confirmation/dev2 results/confirmation/products
python3 -B comparison_board.py
python3 -B comparison_board.py --check
```

[同件比较页](results/compare.html) 读取本机导出的轻量表，生成后可离线打开。每个配对的预算以右臂为准，范围选择区分所有已测、两个拆分都出现的配对和预定部署比较。缺少某一条件时跳过它。主条件的同分诊断保留全词表原首选，额外核对正确答案是否在合法候选中唯一最高。按原答案产生的保留、救回与丢失始终单独列出。先验收 [source.json](results/dev1-training/primary/source.json) 中指定的文件摘要，再核对每个同名条件的重复记录。

### 用同一清单重放 dev1

[确认脚本](confirmation.py)的 `--mirror-tag` 按清单逐个重读已登记的 dev1 来源，复算后检查阈值与冻结值完全一致。`--mirror-repeat` 用相同方向复核 dev1 内的敏感性和交互。实际使用的常规条件名为 `main`、`support`、`options`、`s43`、`s44` 和 `b1`。每个输出目录只能生成一次，复算使用独立目录。以下示例在锁文件已建立且监控在线时运行。原始收据、逐件报告及计算中间文件保留在执行端。

```bash
export CUDA_VISIBLE_DEVICES=""
dlock="$ROOT/locks/dev2-v1"
for tag in main support options s43 s44 b1
do
    bash with-e001.sh -m confirmation "$dlock" --mirror-tag "$tag" \
        --destination "$ROOT/scores/mirror-$tag"
done
bash with-e001.sh -m confirmation "$dlock" --mirror-repeat seeds \
    --condition main "$ROOT/scores/mirror-main/receipt.json" \
    --condition s43 "$ROOT/scores/mirror-s43/receipt.json" \
    --condition s44 "$ROOT/scores/mirror-s44/receipt.json" \
    --destination "$ROOT/scores/mirror-check-seeds"
```

其余三种复核的首个条件总是 main，另一条件依次是 support、options、b1，参数取 support、options、batch。dev2 使用 `--score-tag` 和 `--repeat`，并复核每个分片的锁索引。两个拆分独立计分。

### 补齐 K16 Wide 续训只搜 B 的一行

[触发条件](records/DECISIONS.md#仅搜第二张参考的触发与可比条件)满足后，对每个初始化分别构造下列规格。训练只载入本初始化的 T1。评测时按训练完成的 attempt 取回末步。变更排序时用同一份末步权重。额外支持只影响检索，送入 LLM 的参考始终是当前排序下的 A。

```python
import continuation as c
import matrix as m

def train_b(t1_attempt, seed):
    return c.second_only_training(m.lookup([t1_attempt]), seed)

def evaluate_b(fit_attempt, seed, support_seed=42, reorder=False):
    arms = c.second_only_arms(m.lookup([fit_attempt]), seed)
    return m.quality_spec('Only B in continuation search',
        'Does the B-only model match training with both A and B, with deployment held fixed?',
        arms, 1, seed=support_seed, reorder=reorder)
```

训练与标准评测用初始化 42、43、44。初始化 42 加做支持排序 2027 和原支持下的换序。按 [design.py](design.py) 的 `continued_support`、`continued_support_a_b`、`continued_support_b_ab` 分别算训练与部署的四格交互。原始运行参数以对应 attempt 为准。

## 从冻结清单查训练来源

[method_index.py](method_index.py) 只读主条件的冻结配置、每个相关检查点及其训练运行证据。导出[方法配置](results/confirmation/methods/recipes.csv)和[训练路径](results/confirmation/methods/branches.csv)。按 `arm` 查部署条件，按 `adapter`、`detail_override`、`head_source`、`router_source` 分别查主权重、细节问替代权重、位置头、选格头的 `branch`。训练表里 `parent` 对应初始化来源。T2 的 Adapter 沿用 T1，主检查点同时携带冻结 Adapter 和训练好的头。单独移植位置头时，Adapter 来自接收端。各字段为空表示没有相应覆盖。R3 选格头的训练不以部署 K 为输入。该导出只做来源说明，不参与评分。

```bash
dlock="$ROOT/locks/dev2-v1"
py="$HOME/vtc-envs/fad-e002/repo/bin/python"
CUDA_VISIBLE_DEVICES='' "$py" -B method_index.py "$dlock" --check
"$py" -B comparison_board.py --check
```

复查锁保留在[索引副本](records/dev2-index.json)及执行端。首次在新目录生成时去掉 `--check`。方法详情由 [comparison_board.py](comparison_board.py) 验证表头、摘要、预算和来源。表中 `which` 只描述检索。`arms.csv` 中 `shot` 对检索和语言端所用参考取并集。只搜 B 时，检索为一张、系统参考为两张。全图、池化、DIV 不搜参考，但仍使用语言侧 A。

## GPU 时间线

[逐卡时间线](cost_timeline.py)从资源表和登记记录重建，按上海本地时间排列。首次生成时在实验目录下用上面的 Python 执行 `"$py" -B cost_timeline.py`。随后追加 `--check` 逐字节核对。图中分别呈现交接前等待、启动、进程存活、核实原占位恢复、返回。多个分支用同一个进程时，不能把该进程的生命周期时间重复计给各分支。

## 复验全图初始化和正式训练

[首次正式训练](results/runs/20261231T201541Z-gpu41-56c4385d19394ccfb89f68b7e190d512.json)的 `attempt-01/worker-0/t1-s42` 从头完成 384 步。核对三种摘要时要区分对象。

| 对象 | SHA-256 | 核对入口 |
|---|---|---|
| Adapter 本身，保留 E001 的键名 | `86321daa2459cf8aea2898c497467295c03a121253f0210c59c98721f243fa6e` | [E001 的 acceptance.weights](https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/results/runs/20261228T015053Z-gpu41-050aea19b9004706b89c45d0f6be6429.json#L7) 与 [audit_training.inspect_fit](audit_training.py) 的 `adapter_out` |
| E003 分支容器的完整参数名和张量 | `b5e3a4a2c5393ef0bd74257b31264a0e687b6865a7fdcccf6697c35f063b552c` | [branches.csv](results/confirmation/methods/branches.csv) 的 `t1-s42.tensor_sha256` |
| 末步检查点文件 | `d7d7b0d3e3ed5e06f4ff522a4c8f854b627e8905c199c87f38308cccbced7715` | 同一行的 `sha256`，对应 `step-0384.pt` |

比较基线使用本轮重建的 T1。旧文件缺失，无法逐字节重放旧推理缓存。小试的 8 步 Adapter 没有接到本轮 T1 训练中。最初的训练核验文件在 `$ROOT/scores/first13-training.json`，SHA-256 为 `9a684262decbabc8ac6ec67f3c605ee8ffba40f73dde67eb5768572bf2d3c19e`。

所有正式适配分支结束后，CPU 合并检查 91 个已登记训练运行的 260 个不同分支。回读完整分层序列、布局、约束梯度、各快照和末步，逐项验证相同选格条件的前缀输入一致性。另复验小试 2,736 题的 BF16 全词表、父训练序列和依赖。用于 R3、R4 的独立掩码训练不计入 260。执行端目录 `$ROOT/scores/final-fit-audit/`，`command.sh` 记录命令，`training.json` 的 SHA-256 为 `7f8ff7a17e3ebc9a1090d4eb1ccdf2d19859905a601d2ab48aa9942501944c31`。小试重算与原 `cpu-verified.json` 相同。复验只读取已有实验，另写复核证据，复跑需换到空的输出目录。

## 从冻结表复算部署复查

在实验目录执行 `python3 -B deployment_map.py --check`。程序核对锁定清单、主表摘要、样本数、预算和逐臂差值，验证[复查图](results/confirmation/deployment.svg)逐字节可复建。图中只数登记的 100 对部署比较，同一比较只计一次。颜色表示三问净差的正负组合。单独打开 SVG，悬停可查看同一格涉及的配置。

冻结后[单独核验的 dev2 视觉特征](results/runs/20270101T013847Z-gpu41-102c6d86dd7a48b8b85132321faca235.json)共 941 个图像条目，包括参考图。H16 为 2,466,775,040 字节，merger 为 1,726,742,528 字节。联合张量 SHA-256 为 `cf539eb8cfe435020206b4792ecb163ca87b8e5f3753eae50a789235d750ee42`。外部校验记录 `$ROOT/scores/dev2-verified-features.json` 的 SHA-256 为 `a89b68838ca6ec4c6f3ab51d7b226d3a8788a06b69fa2b6c4c471d74d7008463`。

在实验根目录运行以下命令。测试只使用锁定设计和导出表，无需模型或原始图片。先校验表摘要，再分别将 191 对的分层计数加回主表，核对 699 对比较在六种条件下的缺测和方向、全部 1,978 行臂记录及 100 对部署比较逐层留下的数量。相同工件不跨条件合并。

```bash
python3 -B -m unittest discover -s tests -p test_published_review.py -v
```

[独立算术检查](tests/test_published_review.py) · [部署复查表](results/confirmation/README.md)。[跨拆分清单](results/confirmation/overview/manifest.json)的 `reports` 指向 12 份计分收据。用各自 `parent_runs` 回查训练及原始推理证据，完整记录留在执行端。
