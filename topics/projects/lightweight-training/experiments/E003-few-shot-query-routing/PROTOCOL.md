# E003 · 数据、训练与验收

[主计划](PLAN.md) · [方法定义](METHODS.md) · [公平评测](../../../../../protocols/benchmark-evaluation.md) · [测速](../../../../../protocols/latency-measurement.md) · [复现](../../../../../protocols/reproducibility.md)

以下为 E003 的预设协议。GPU41 的实际命令与复核入口见 [RUNBOOK](RUNBOOK.md)，增补对照见[决策记录](records/DECISIONS.md)。

## 1　先锁输入

| 项目 | 首轮约定 |
|---|---|
| 模型 | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)，`cc594898137f460bfe9f0759e9844b3ce807cfb5`，BF16、SDPA，完整冻结，FP32 打分及训练头。图像 RGB、PIL bicubic 到 448²，视觉编码 B1 |
| 数据 | Real-IAD 修订 `6713deac4c5fb286c2139b2d674258a25af5ddde`，[版本锁][locks]。沿用 E001 自定义有监督协议，含官方数据重划分。结果限于已见产品的开发实验 |
| 训练 | [分层扩展][panel] `a2_stratified_3072`，同一批 3,072 件，先核对[父训练的解析清单][parent]，锁全量 SHA-256、顺序、支持、题目。不得拿未分层草稿代替 |
| 开发 | [原始清单][data] dev1、dev2 各 192 件，分别为可见缺陷 96、正常 48、异常件当前视角不可见 48。dev1 探索，锁定候选和超参后在 dev2 复查，两者都已被 E001 使用。禁止当新测试集 |
| 输入 | 原始 `vis/type/loc` 三个单轮问题，沿用 [render/questions][make] 和 [Text.encode][host]。对每张图每个方法只选一次，三问共享选格。每个请求一个正常槽 A 和一个待检槽。A 固定 4×4 均值池化，16 token。待检 K=16、64，Full=256。进入 LLM 的视觉总数对应 32、80、272，无附加 token |
| 打分 | [worker][worker] 的候选内 CE 用来训练。[score][score] 的首个全词表贪心 token 用来主评，生成长度 1，禁采样、禁跨请求 KV。非法答案计错且单列。候选约束读数只作辅助 |

dev1 SHA-256 为 `688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc`，dev2 为 `b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6`。若执行端有多版，回到上述题单核实工件与角色，记录派生版本和差异后再跑。

**隔离单位是工件。** 五视角、原图与改题同组。训练参考仅取 train 里单独留出的正常工件，开发参考仅取 bank。先排查询工件、异常件不可见视角、已有训练曝光冲突和文件、RGB 重复，按 [E001 近重审计][panel] 复查疑似重复。核验 E002 发现池交集，记录历史探索曝光。后续封存、整类留出、dev3b、MMAD 及其他项目受保护样本均不打开作筛选、建库或调参。

### 参考图的数量与作用

- 使用 E001 锁定的同产品、同机位正常工件，按 `SHA256(seed/category/group_id)` 排序。seed 42 取 A、B，沿用 [E001 的第二套参考][ref] seed 2027 复查。先锁工件再按机位取图；每机位 2-shot 可在五个机位合计使用 10 张照片。答题和选项 seed 仍为 42。另列两套支持真正不重复的样本。
- 同一套支持内，LLM 始终读 A。Router 分别查 A、B、A+B。只搜 B 时整条路径仍为 2-shot。换第二套参考时整组重做对照，按组内差值复核，禁止跨种子挑图。A+A 和 B+A 仅作恒等审计。
- 4-shot 是扩展。先查 bank 是否有四件可用且独立的正常工件。锁定前三、四张时继承 A、B。只让 Router 多读两张，第一轮沿用 2-shot 权重，不为扩容重划训练池。按同一交集重报 1、2、4-shot 和被排除的产品。样本不足则该组缺测。
- **代码接入点**。[E001 制题][make] 会截到两张，`Host.images`、[Routes][routes] 限两张，`make_slots` 会把读到的每张图都变成 LLM 槽。[评分校验][io]也将支持数与槽数绑定。E003 单独保存 `router_support_ids` 和 `llm_support_ids`。主清单保留 A，按工件 ID 关联独立检索清单。先产生待检索引，再显式组装 A 和待检两个槽。校验路由身份、实际槽数、图像标记、提示摘要及坐标，不能仅把旧入口改成双图。

## 2　训练是主基线的一部分

| 路径 | 初始化与更新 | 可回答的问题 |
|---|---|---|
| T0 原生 | 不训练。Full、Wide(A)、Wide(A+B) 作诊断 | 原模型起点 |
| T1 共享 | 复用或重训 [A2-full][a2]，在待检 256 格上训练 m512。随后锁权重跨选格、预算和固定位置规则评测 | 同一个已训练模型换路由的净变化 |
| T2 仅位置 | 冻结 T1，P2、P3、P4 各自从零输出开始，仅训练位置头。每个 K 在 Wide(A+B) 上单独拟合，固定头后转用 R2 | 学习位置本身是否足够，能否换选格复用 |
| T3 同量适配 | 每个 K 从同一 T1 分叉，重置优化器。Wide 与 R2 各在 P0 续训 m512、在 P2 续训 m512 加新头。P1 复核只续训 m512。新增头另有等参常量或错排输入对照 | 选格、位置和继续训练的贡献，以及交互 |
| T4 专项强对照 | 从相同随机初始化，分别按 Wide(A+B) 和入围方法本身的部署预算训练一轮。至少保留 Wide(A) 的同预算对照 | 相同曝光下的最终系统差异 |

**统一配方。** m512 为 3584→512→3584 残差 MLP，GELU，输出层初始化为零。每个工件三问等权，每步平均 8 件，AdamW，恒定学习率 0.0001，weight decay 0。T1、T4 各 3,072 件一轮 384 步。T2、T3 各用同一分层训练序列的前 768 件续训 96 步，原有数据重复曝光单列。报告固定末步，留存中间快照，不能按 dev2 挑步。主训练 seed 42，入围与对应基线增加 seed 43、44，保持清单、顺序和支持不动，独立初始化需重建相应 T1。报告每个种子、均值及范围。不同训练路径的总曝光不同，分表比较。

R3 先独立学习权重头，按 [R3](METHODS.md) 的有效图在训练序列中走一轮，AdamW 0.001、weight decay 0，8 件一步，尾批按实数平均。冻结该头后在 T1 筛查，进专项时按 T3 同步做 Wide 和掩码对照。掩码额外监督、训练参数、GPU 时长、峰值与开发问答分开记账。任何训练都不回传到主干。

**重放要求。** [交叉审计][cross]含 A2-full 中断续跑和 16、64 档历史评测 ID。读取旧权重前检查两段父记录、清单、初始化、权重摘要和环境。按原 B4 条件重放 Wide(A) 的输入摘要、首选和候选分差。Wide64 的历史锚点是可见三问全对 47/192。若权重缺失，同配方重训并重跑本轮全部可比臂，标记新基线；不得以凑到历史件数作为通过条件。

## 3　小试与质量核验

小试用于检查正确性、训练是否生效和耗时，不能据此挑优。固定从 dev1 各可见性层按 `SHA256(42/group_id)` 取前 24、12、12 件。训练只用分层训练前 64 件。先核对小试 ID 后冻结清单。

1. **静态和形状**。对小张量穷举分图与混库，检查零权重、单参考、重复参考、换序、近邻并列、边角、原序、原坐标。全图 K=256 选格须还原所有向量。按路由单独核验 H16、merger、Adapter 和 LLM 首层输入。跨臂不得污染缓存。
2. **一次贯通**。两档 K 跑 Wide(A)、Wide(A+B)、混库、R2 关系式双参考、锁定 Wide(A+B) 的 P1 后缀平移与尺度、P2 零头和短训头。T1 可用则重放小试，否则用同构 8 步临时 Adapter 标作 smoke。P2 和继续训练对照各 8 步。验证非零更新、选格一致、首词与独立评分一致、真实支持数量。正式训练从未受小试污染的起点开始。
3. **验收**。ID 唯一、分片齐全、语义标签及候选顺序相同，零头前向与 P0 输入一致。对等价路径记录最大 logit 差、首选翻转和原始摘要。存在差异先复查批量、精度和后端，保留原记录。P4 和改动模型类的路径在独立进程先通过各自单测。小试报告列建库、每步、每件、每题时间及显存，不用预估时长代替实测。

## 4　如何判定进展

- **主读数**。K16 可见工件三问首选全对，配套看正常件和不可见视角各自的可见性误报。K64 独立报告。同步列可见召回、实际类型和定位、移除无缺陷项后的类型与象限、非法回答。去空读数分母始终是全部可见件。
- **控制报警倾向**。另以可见性题 `Yes−No` 分差，在 dev1 的正常件上给各臂锁同一 10% 目标误报率的经验阈值，选能满足上限且放行最多报警的分界，并列整组处理。原封应用于 dev2，报告实际两类误报与检出。另列可见对正常的 AUROC。阈值诊断不替换原始三问成绩。
- **逐件证据**。对每项预定差值记录救回、丢失、原对保留及分母。按产品整组配对重抽 2,000 次，seed 42，给出 95% 区间。分 dev、品类、机位、微小缺陷（掩码占比 <0.25%）和选区变化。选项换序另作一致性复核，重复题和种子不重复算样本。
- **推进标准**。dev1 中三问净增且两种误报均不增加的路线优先。存在取舍则保留在三项上未被其他同预算方案同时压过的路线，列明代价。锁定后 dev2 同向、第二套支持及多种子复核仍有净收益才推荐扩大。区间跨零或实际误报不匹配时标为待复核。只见去空象限或覆盖改善的路线保留机制发现。计划中的独立位置实验和预定交叉不受筛选结果影响。

## 5　计时和证据

目标配置为单张独占 RTX 3090、B1、模型常驻、同卡同后端。正式测 dev1 全 192 件每件一道题，按可见性分层、组内哈希顺序轮换三题。另用 16 个训练工件预热，三轮交错轮转各臂，主机计时前后同步。输入从已解码 RGB 到首个 token ID 返回主机，记录 P50、P95、同件差与峰值显存。独立进程分段记录预处理、视觉、参考读取、匹配与选点、Adapter、位置、打包、prefill 和输出头。无后续解码，不以此宣称完整服务延迟。

同 K 比 Wide 与新方法，另比 Full，锁定参考 A 的语言输入及缓存策略。待检图必须在线编码。主测正常库预建常驻显卡，另测按需上传和冷建库，分别记录每张正常图特征、额外关系缓存的字节及建库时间。视觉塔仍完整执行，节省来自缩短 LLM 输入，检索与位置头算入开销。测量前记录 UUID、同卡进程、精度、环境及实际长度。OOM 保存失败与峰值，正式测速不降配混报。

按仓库 Run 规范保存父项、提交与差异、解析配置、命令、环境、清单及摘要、权重、选区、位置、逐题输出、耗时、资源账与失败原因。建议执行端根目录 `~/vtc-runs/lightweight-training/E003-few-shot-query-routing/`。仓库回收轻量表、对照说明、关键例子和证据定位。Tier 3 派发前核对授权、可用资源和停止条件。

[locks]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/lt/locks.py
[panel]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/records/TRAIN-EXTENSION.md
[parent]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/results/runs/20261228T004326Z-gpu41-234614e2c32f4868ac587ddb1e8ef0fb.json
[data]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/records/DATA.md
[make]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/lt/data_build.py
[host]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/lt/host.py
[worker]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/lt/worker.py
[score]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/lt/score.py
[io]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/lt/score_io.py
[ref]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/records/REFERENCE.md
[routes]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/lt/routes.py
[a2]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/configs/a2-controls.json
[cross]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/lt/adaptation_factor.py
