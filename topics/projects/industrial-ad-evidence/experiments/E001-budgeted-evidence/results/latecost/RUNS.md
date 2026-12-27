# PU · 运行与核查

2026-12-27，gpu39，E001，Tier 3。每项由 ./run 单独登记并锁定源码、模型、MMAD 修订和清单。下表登记的 command、parent_run_ids、artifact_uri 定位命令、依赖和本地原件。各目录的 artifacts.json 存逐文件字节和 SHA-256，source.json 核源码。重读父件经 common.parent_file 核对。未做异地备份。[方案](PLAN.md)摘要 13879d6e9a9187dffca8572d74120e70273d24027a6e6a624b052e295afaee0b，测速前[补充](CHECK.md)摘要 43b2727025164fab57d56bc7aee8a64f18a628661026f4b461917de6bf635314。

## 如何核对

- [单测](../../tests/test_latecost.py)检查分段插入和正反调度。登记额外链接了项目状态里的 [L19-verify](../runs/20261226T212004Z-gpu39-a628d053d52c4a42be1abcadec87d282.json)，只作早期计时背景，未读取该任务任何数据。正式测速直接关联 [PC03-audit](../runs/20261227T120537Z-gpu39-f86c09f308ec4248972ce7547b1f75c2.json)。
- PU00-quality 仅读取 OJ00 24 件输入及 PK00 原提示、模板与工件身份，不读取标注选策略。首件逐词复现原生 generate，重算无图文字后同答。逐图核 36 层缓存、原生像素与工单输入、共享文字状态摘要。reports.jsonl 存模型输出。PU00-grade 在写完后连接 PK00a 真框与 OF 标签，核 ticket、摘要和顺序。
- PU01-time 只比 PU00 的请求代码多了记录第 16 词时刻的参数和两行判断记录。启动前回退该处字符串复算源码摘要，并核其余依赖、首词前文字缓存、模板和位置。latency.jsonl 存含预热的逐件测量与预测，occupancy.json 保存同卡占用抽样，topology.txt 为拓扑。准备时间测首次与 20 次热重建，后 10 次取均值。
- [PU01-kernels](../../latecost/kernels.py) 在计时进程退出后单独运行，抽查无图准备、工件索引 5 的三臂，按 32 个视觉块、36 个语言块和实际生成长度核 SDPA 次数。PU01-audit 检查日志、阶段、顺序、同卡 PID 抽样、GPU UUID、输出与计划。每件两遍只计一个样本。配对统计中的 saved_ms 为前者减后者，f、r 分别正反序。equal 是含终止在内的生成词元数相同，both_valid 是双合法，事后分组均受模型输出影响。
- [PU02-opening](../../latecost/opening.py) 保留原题，从 58 和 73594 两个首词各写一遍。核每件自由首选，首件各臂复现自由回答。指定词与原首词相同时直接沿用 PU00 的逐词序列，反之从首词位置续写并存 opening.jsonl。PU02 的独立评分回读冻结回答及两种开头，重算 PU00 指标并计双向变化。后续 PU03 另计直接提供符号的版本。

- [PU03-check](../../latecost/direct.py) 对 [ARRAY.md](ARRAY.md) 摘要 105c20ba6790aa4c99dfa212e82aa2dccd17fadfd6b5ab463ef1b88e27d0fd3c 做运行锁定。模板、预填位置和无图文字缓存核 PU00。三臂预编码同一个符号，不把工件、模型预测或标注传入固定首词构造。读取 PU02 的逐词预测仅供请求后比对。PU03-time、PU03-kernels、PU03-audit 沿用 PU01 对应脚本。探针另起进程，PU03 只跟踪实际视觉编码、预填和送回左方括号这一步，后续仍整件生成并验输出。

## 单卡测量范围

PU01 正式计时在 gpu39 卡 2，GPU-2381ad7f-7fc6-e6d6-cdb4-05cc23b34dc5，驱动 525.105.17。30 次预热和 144 次正式请求与质量生成逐词一致。占用采样 148 次，最大间隔 1.246 秒，未见同卡其他计算进程，不能排除采样间隔内或同机其他负载。抽查无图准备与三臂分别 72、788、752、824 次 SDPA，均走 efficient attention。质量、计时与探针使用相同型号，计时仅在同一张卡上串行完成。

PU03 正式计时在 gpu39 卡 6，GPU-699e1a2d-e94a-72ca-73a0-fda52114ffd7，同型号、同驱动。30 次预热、144 次正式请求全部逐词一致。占用采样 179 次，最大间隔 1.235 秒，未见同卡其他计算进程。抽查无图准备与三臂分别 72、104、104、104 次 SDPA，均走 efficient attention。

复跑时保留原始输入父件，依序将新登记替换到后续命令。原 PU00 生成先于第 16 词观测点的补充。原始快照通过逆向去掉该处两行与可选参数来核源码。为让现有版本从头生成后也能匹配，运行后调整 [wall.py](../../latecost/wall.py) 的源码检查，使两版逐字相同也能通过，未改变计时、解码逻辑或原登记。PU03 使用直接相同的分支核查。

## 运行一览

| 标签 | 登记 (UTC) | 状态 | 秒 | GPU·h |
|---|---|---|---:|---:|
| PU00-grade | [20261227T125611Z-gpu39-c05dde417efd4ab3afc8ba07238deb8e](../runs/20261227T125611Z-gpu39-c05dde417efd4ab3afc8ba07238deb8e.json) | passed | 5.66 | 0.000000 |
| PU00-quality | [20261227T125433Z-gpu39-276893c3d5eb4421a64e8e2fca01371c](../runs/20261227T125433Z-gpu39-276893c3d5eb4421a64e8e2fca01371c.json) | passed | 91.82 | 0.025506 |
| PU00-test | [20261227T125410Z-gpu39-123ee66c897a454380a742f46b7ecc1c](../runs/20261227T125410Z-gpu39-123ee66c897a454380a742f46b7ecc1c.json) | passed | 6.00 | 0.000000 |
| PU01-audit | [20261227T130040Z-gpu39-9d6af4c19bc549428d41dd05229efa45](../runs/20261227T130040Z-gpu39-9d6af4c19bc549428d41dd05229efa45.json) | passed | 6.03 | 0.000000 |
| PU01-kernels | [20261227T125936Z-gpu39-489bccd610e846eda6809992a83276ce](../runs/20261227T125936Z-gpu39-489bccd610e846eda6809992a83276ce.json) | passed | 61.41 | 0.017058 |
| PU01-time | [20261227T125625Z-gpu39-e0174d2dd2a74e3d8bb6e1959c5f3c4d](../runs/20261227T125625Z-gpu39-e0174d2dd2a74e3d8bb6e1959c5f3c4d.json) | passed | 189.56 | 0.052656 |
| PU02-grade | [20261227T130218Z-gpu39-9246d4a18f8f430ab41774133ef5e1a7](../runs/20261227T130218Z-gpu39-9246d4a18f8f430ab41774133ef5e1a7.json) | passed | 5.65 | 0.000000 |
| PU02-opening | [20261227T130039Z-gpu39-47e287050592452183fbeb64cf0f83b1](../runs/20261227T130039Z-gpu39-47e287050592452183fbeb64cf0f83b1.json) | passed | 98.37 | 0.027324 |
| PU03-audit | [20261227T130919Z-gpu39-2a889b1402c1485caf44db28171e16af](../runs/20261227T130919Z-gpu39-2a889b1402c1485caf44db28171e16af.json) | passed | 5.98 | 0.000000 |
| PU03-check | [20261227T130319Z-gpu39-9b1a5a7d08174d8dba80602bee1edb4e](../runs/20261227T130319Z-gpu39-9b1a5a7d08174d8dba80602bee1edb4e.json) | passed | 100.27 | 0.027853 |
| PU03-kernels | [20261227T130848Z-gpu39-1240164cb40c42d288ae13fb2df0ec41](../runs/20261227T130848Z-gpu39-1240164cb40c42d288ae13fb2df0ec41.json) | passed | 29.73 | 0.008260 |
| PU03-time | [20261227T130501Z-gpu39-b6341a40012c4b399a95d731bf6aa380](../runs/20261227T130501Z-gpu39-b6341a40012c4b399a95d731bf6aa380.json) | passed | 225.59 | 0.062664 |

合计 0.22132 GPU·h。逐文件回读核对原件大小、摘要与轻量表。质量、计时、准备、内核及配对表来自 PU01-audit。opening 开头的两张表来自 PU02-grade，与 PU03-audit 中的副本逐字节一致。array 开头的表为 PU03-audit 同一回答约束下的核时。
