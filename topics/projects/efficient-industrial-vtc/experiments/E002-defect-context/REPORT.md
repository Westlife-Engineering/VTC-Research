# E002 · 保留缺陷格，模型就能答对吗

2026-12-21（UTC+8）· Tier 3 · gpu41 · `local-measurement` · [计划](PLAN.md) · [数据与题单](QUESTIONS.md) · [初始选格和答题计数](SELECTION.md)

**先导四张可见图上，逐格 S0 在 192 行时保留了全部 29 个缺陷格，四道类型题仍全部答错。** Full 也没有答对这四题。两者定位均答对一题，共同阈值下检出分别为三张和一张。这个小样本展示了格级覆盖和答题可能分离。选择器和干预效果须在完整的配对样本上另算。

![同一张图的三个起点，在两个压缩预算下保留哪些视觉格。](results/quick-geometry/selected-grids.png)

三起点先导的 8 张图是设计组的子集。已核对 24 题上的 [7B 读出](GRAPH.md)与[原始选择](SELECTION.md#可复算凭据)。完整设计组按[预定干预](EDITS.md)推进。只对缺陷类型、绝对象限、二元生成和报警诊断计分。没有人工标注的结构与关系真值，不能据自动题确认结构保持或背景干扰。

## 历史实现核验

以下记录对应 Real-IAD 补齐前的状态，当前样本与执行进度见[项目状态](../../STATUS.md)。

2026-12-20（UTC+8）· Tier 3 已授权工程范围 · gpu41。按本轮决定搁置 Real-IAD 获取。E002 真实数据资源为 `blocked`，执行里程碑为 `not-run`，最近实验运行结果为 `n/a`。CPU 合成夹具检验为 `passed`（`local-measurement`）。设计组、精标组、封存复核组，及 Uniform、VisionSelector、S0 上的真实干预均未运行。没有使用 MMAD、母库或历史测试图充当开发集。报告无答题质量、干预效应、模型鲁棒性与时延结论。参见 [E002 计划](PLAN.md)、[共同问答评测](../MLLM-EVALUATION.md)和 [Real-IAD 访问记录](../../assets/REAL-IAD.md)。

## 算子预设

下表为可审阅的实现预设（`workspace-inference`）。在真实样本揭封前核对标注可用率、注册几何、匹配覆盖和预设，并冻结实际清单、题单、方法及配置。

| 操作 | 实现和比较边界 |
|---|---|
| D、C、R | 原图掩码须为注册的布尔阵列。按原图到最终处理尺寸的全幅缩放几何，用源像素面积与 28 像素 merger 格的精确相交计算覆盖。D 取正面积，保存每格占比。此算法避免细小正像素在下采样中消失，边界像素可能计入多个相邻格。像素归属随几何变换，RGB 保持 E001 的预处理。C 由距 D 的切比雪夫距离 1、2 分环及经核实的远部件组成。精标须明确远部件清单，可为空，且远部件与 D、两环互斥。保护集 R 为已冻结结构与关系题的相关区域并集，原已选和未选状态均保持。保存按题 ID 的保护区和交叠记录。自动组要求显式空精标题清单，R 保护能力限精标组。 |
| 定义 B | 在 D、C、R 外的可用行中，以每行与所有 D 行的余弦均值排序。最高四分位向上取整，分数相同按原索引决定候选资格。每对必须有严格为正的余弦差并留原值。无分离则记缺测。精标候选只用独立核实为正常的格。缺正常区标注时精标 B 比较缺测。自动组仅基于零缺陷覆盖，得到疑似干扰代理。目标行范数为零时该图 B 缺测，候选范数为零的行不入 B 池。普通格的定义由结果无关规则产生，并排除已经识别的 B。 |
| 匹配 | D 加删、C 剂量和四臂使用同粗方位象限与同边缘层（距边界 0、1、≥2 格）。普通格可与参照格的距离不同，记录实际差。局部环对照检验预定义参照区域相对普通背景的增益。B 的对照来自候选四分位之外，按相同边缘层、距 D 层（≤4、5–8、≥9 格）及特征范数四分位精确分层。相同范数共享分层。边界并列的普通格优先配给更高分 B，保留低分对照供边界并列的 B 使用。每对记录纵横坐标、边缘距离、D 距离和范数差，B 对照另存余弦差。三组随机控制种子固定为 42、43、44，候选不足时缩量或缺测，匹配规则保持固定。 |
| 缺陷格加删 | 遗漏 D 按覆盖率优先补入，最多 4 格，对照补同位置层的普通格，两边移出相同普通行。主动删除可删的已选 D，无 4 格上限。对照移除同位置层普通行，两边补入同一批此前未选普通行。实删比例以原短集的全部已选 D 为分母，受保护及未匹配 D 留在输入，逐图核对。 |
| C 剂量 | 分别对第一圈、第二圈、远部件排程。用相同底集，保持所有 D、R 与另外两类 C。每一对位置在 C 与未选匹配普通格之间取值，优先预留已选 C，再用选中普通格补交换位置。以匹配及可编辑位置共同确定有效 M，比较去重后的 0、1、ceil(M/2)、M，同对嵌套。0 表示该池新增量为零。底集留存的未匹配 C 仍计入实到剂量。记录 M、各层实际 C 数、K 及对应比较的同一分母。按 M 和各臂实际 C 行数分层。缺环图记录缺测。 |
| 四臂 | 每次只改变 D 和一类 C，其他两类 C 保持原样。每因子预留原短集已选的该因子行，若原来未选则预留一个可匹配位置。每因子上限 4，要求 `neither` 的底集缺两个目标因子。该缺席条件与已选 R 冲突、留不出共享底集或没有互斥普通对照时缺测。保留四臂原值，按 `(both − d) − (c − neither)` 计算。 |
| 背景交换、反向与自然长度 | 等 K 主动删除从已选 B 和已选匹配普通行各移同量，补入同一未选普通集合。反向沿用主动删除的 B 集合，以原短集去掉该组 B 为共同底集。比较恢复同一组 B（得到原短集）与补入原本未选的匹配普通行，整组无法配对时缺测。另有从 Full 各删同量的 N−m，以及从相同原短集直接添加的 K+m。四个比较最多 4 格，分长度报告。反向与主动删除共享 B，仍须说明共同底集和普通填充的差异。 |
| 正常假干预 | 正常件须通过视角核查并提供与原图同域的零掩码。配对方式要求另一件、同品类同视角同拆分同修订的可见缺陷图，以及正常图上经核对的对应区域。无配对时需提供预先冻结的位置规则、索引和定位。正常对应区域作假目标，保留正常真值和零缺陷覆盖。另记采用配对还是几何规则。真正常件与异常件的不可见视角分开。后者不走正常假干预。 |
| 输入与证据 | 缺掩码、视角资格定位、已登记结构或关系题的保护区、精标远部件清单时终止对应构造。缺匹配或共享换入集合时记录原因。每图各比较保存原选集和实际编辑锚、目标与普通格对、增删、保护区、池大小、实际长度及种子。`host_keep` 核查单图、网格与原顺序，输出 `Host.answer` 使用的同设备 `torch.long` 原行索引。Full 使用 `None`。CPU 校验覆盖该索引接口和下文的宿主记录封装。 |

算子入口是 [geometry.py](diagnostics/geometry.py) 的 `defect_regions`、`normal_regions`，以及 [operators.py](diagnostics/operators.py) 的 `Editor.comparisons`、`Editor.trace` 和 `host_keep`。构造选集需提供已冻结的选择器名与预算档，以及同图的完整、原序 merger 特征。BF16 宿主特征先转 CPU FP32，再计算匹配量。同图同起点同 K 的选集供所有题复用。未来推理每题独立执行 E001 `Host.prepare`，随后把选集传入 `Host.answer`。冻结同图的模型和图像变换后核查特征索引与张量哈希，真实答案沿用原题、原选项和原生成规则。完整视觉塔已跨格混合，删除一行检验的是该 merger 输入行在下游的贡献。

## 读出、配对和重放

- 统计入口为 [analysis.py](diagnostics/analysis.py)。`inventory` 要求各选择器、种子和图的资格记录完整，列可干预比例、缺测原因和选择器共同合格子集，并分别报告相同长度与相同剂量分层下的交集。每行和冻结的视角、实物、选择器、种子及预算对账，真假干预、数据修订、注释层、拆分和几何对应方式均分开。未匹配图仍计入可用率分母，机制效应使用共同合格图。若另做全组行动效应，冻结遇到不合格时保持原短集的规则，并单列。
- `score` 读取单字母与 Yes/No 的真实生成，核对记录所绑定的请求和臂、已登记结构或关系题的保护区、宿主单图网格、原始行数和实际选中原行。空串、非法或超长作答计错。真实执行需从冻结图像和题单载入请求，并证明保护区清单覆盖其中全部适用结构与关系题。整行缺失需对账后再汇总。记录首位各选项 logits、正确选项对最强错误选项的间隔、最高选项并列。二元记录 FP32 log-softmax 的 Yes/No 值、未舍入 s、s−τ、严格 s>τ、零阈值及两处阈值恰等。二元原生生成、按真值计算的阈值正确转移、正常误报与异常召回分别统计。异常和正常的 s 漂移方向分别报告。宿主提供 `Host.options` 的单 ID 检查。非单 ID 条件似然的取证路径仍待真实题单核查。
- `Paired` 对冻结的题、臂和种子逐项对齐，整表仅使用一个二元 τ。选集按图和种子一致，组内固定选择器、N、K、实际臂长度、剂量 M 和各臂实际 C 数。先在题内平均种子，再按类别分层、实物整簇重抽 2,000 次。报告成对错转对、对转错、净差、原对保留率，及每图预指定缺陷题与结构题的四格和同时答对率。四臂用相同键计算差中差，保留各臂原值。资格判定早于模型生成。按题型、面积、类别、真正常件／不可见视角分表，由真实清单锁定样本与共同分母。
- 用校准组已核实真正常件的 Full 正常分第 ceil(0.95n) 小值固定 τ。临界带用校准组 Full 每视角三次读数的极差第 ceil(0.95n) 小值。函数核对同数据修订、冻结视角请求与单图 Full 记录，每件一个冻结校准视角，校准件和视角均与干预清单隔离。任何臂落在固定或零阈值临界带、选项并列、臂间生成选项或报警翻转时，同题同种子的相关臂各原设置重放三次。首次结果保留。列全部重放、跨阈值和变化。敏感性按整题排除，保留其余题原来的三种子。校准清单与干预组按实物隔离。

## E001 宿主的请求记录

[host_records.py](diagnostics/host_records.py) 先按冻结清单核对图像 ID、题 ID、源图尺寸、解码 RGB 与原提示词字节指纹，再调用 `Host.prepare`。每个可用臂经 `host_keep` 送入 `Host.answer`，并以 `Host.result(..., detail=True)` 留原始记录、输入和视觉张量指纹、原位置指纹。JSON 保存时将请求、臂与原始结果合并计算 SHA-256，重载先校验。即使两个请求的网格和选项相同，`score` 也只收匹配该题、图和臂的记录。校准对每个视角单独核验同一绑定，再检查 Full 条件。

以下为已有 E001 `host` 的最小无标签接口示例。图和题标识只标注工程用途。样例选行用于接口检查。真实执行须在调度前按冻结图像与题单保存请求，为每个 case 和题保留可定位的记录与原始来源。

    from PIL import Image
    from diagnostics.host_records import freeze_request, prepare_query
    from diagnostics.operators import budget

    image = Image.new("RGB", (672, 672), (40, 80, 100))
    text = "Describe the input in one word."
    key = freeze_request("engineering-image", "engineering-prompt", image, text)
    prepared = prepare_query(host, key, image, text)
    rows = tuple(range(budget(prepared.grid.n, 8)))
    record = prepared.answer("short", rows, limit=1).to_dict()

CPU 检验以同签名夹具和合成张量覆盖 prepare→answer→result、Full、原序选行、JSON 往返和误配拦截。另做了[真实 7B 宿主的无标签接口冒烟](../E001-lightweight-routing/CHECKS.md#e002-与-e003-的共同接口)。对同张合成噪声图的两种提示，18 组经冻结请求回读的记录与 E003 入口逐项一致，跨题重挂均被拒绝。Real-IAD 清单和带标注的干预执行仍待数据恢复。

## 本轮证据与复核

`local-measurement`。gpu41 已有 Python 3.10 环境，CUDA 设备不可见，0 GPU·h。绑定修订后 31 项 CPU 单测通过，涵盖跨格微小像素、缺掩码、正常样本资格、R 保护、相同填充、不同预算配对的原序与行数、四臂互斥、缺测原因、阈值恰等、共同分母及按实物重抽。测试张量和数值仅为单元夹具。未加载模型、权重或真实图像。E001 静态接口定位为 [ivt/model.py 的 Prompt、Host.compact、Host.answer 和 Host.result](../E001-lightweight-routing/ivt/model.py)，核对文件 SHA-256 为 `ed278adb7737bb2ed18e9a9e3dd04485dff99f16e9c543150fa99dacf23c8449`。本次复查的源工作树 HEAD 为 `0b7fd06b87b8e0012f50263e1d24391fe01c3880`。新增实现处于工作树，精确版本见运行快照及源码哈希。

    cd ~/VTC-Research-efficient-industrial-vtc/topics/projects/efficient-industrial-vtc/experiments/E002-defect-context
    CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      "$HOME/vtc-envs/block-local-official/s2prune/bin/python" -m unittest discover -s tests -v

- 首版 18 项通过的证据保留在 gpu41 的 `~/vtc-runs/efficient-industrial-vtc/E002/20261219T201140Z-gpu41-79c05c01-cf12-40d9-985e-8ad75e8d467e/`。清单 `manifest.json` SHA-256 为 `2e50472560f0bcea95128ffe8d4e66902beb9950c0b55ccda42970b0325680e5`，测试日志 `stdout-stderr.txt` 为 `5075eb9f4e9aa150a8971e7bdf3597c9f3bed2d3ed3845b8fd414c331195bf25`，同时保存命令、源码快照与哈希、工作树状态、`pip freeze`。证据回读限执行端。
- 首轮审查修订的 26 项复跑为 `~/vtc-runs/efficient-industrial-vtc/E002/20261219T231110Z-gpu41-cfca699e-81e3-4680-818e-203d06c397d1/`。清单 SHA-256 为 `bc5e8c15a0b5013112ae15859ef0d550f29c16d7c633823f501640ea26f8694e`，日志为 `cbbe0d3814d757c0c4167c5c476f35327924a13764bf22a2f87ecdb4396ba6ec`。清单保留首版父记录，快照包括修订代码和新增反例。
- 绑定修订复跑为 `~/vtc-runs/efficient-industrial-vtc/E002/20261219T232009Z-gpu41-dd4ca555-1df0-4091-9a4a-ad88b93ad303/`。清单 SHA-256 为 `f31bb49e83145c38b7677ce19553b936555718440be2fb333bab8ac1b946b5b0`，日志为 `7d5a503f1b7f3c8f843e96d141d87355d5e39b062089e9101f4a52edf53a623b`。清单关联上次修订记录。
- 实质自审（非独立）`verified`，限 CPU 算子。严格四臂遇 D 与已选 R 重叠时原可形成不可解释的缺席条件，现判缺测并覆盖测试。C 环和普通背景的 D 距离不能精确匹配，现保留距离差，解释限配对场景。
- 结构自审（非独立）`verified`，限 CPU 实现与宿主接口核对。首轮完整测试在 Python 3.10 无法解析测试文件里带展开的下标，改为显式元组，已完整重跑通过。真实源图与掩码内容、题单资格和封存、实际宿主运行、标注一致性及可匹配率均 `pending-check`。需满足这些依赖才可排真实复核。本次保留 E003 的 S1–S3 挂起状态。


### 独立审查与更正链

独立审查先复跑首版并重现下表问题，修订后按新增反例重跑。状态 `verified` 限 CPU 夹具。

| 首版反例 | 修订和复验定位 |
|---|---|
| 同一配对表跨题混入两个 τ，导致相同 s 可得相反报警。用视角名作校准键可混进同件视角，且未核校准拆分、真正常或 Full。 | `Paired` 检查整表 τ。校准使用 `CalibrationView` 与实际 Full 读出，检查图、实物、拆分和真值。`test_fixed_threshold_across_questions`、`test_calibration_requires_held_out_physical_pieces_and_true_normal_full`。 |
| 余弦完全并列时，按索引切四分位仍可输出背景比较。旧反向使用与主动删除互斥的候选池。 | 逐对需要正余弦差，无分离缺测。新反向恢复主动删除同一 B 组并核行集。`test_equal_cosines_do_not_define_interference`、`test_background_pairs_use_shared_fillers_and_compare_separate_lengths`。 |
| 资格表可混真假图和预算，配对只按题 ID 和种子对齐。同标签同 M 时，两图仍可能各留 3 行和 1 行 C。 | 绑定图与实物、原序选行、选择器和预算。按实际长度、M 及各臂 C 行数核对齐。`test_inventory_binds_cases_selectors_and_budget`、`test_length_and_dose_strata_stay_separate`、`test_same_dose_labels_can_hide_different_context_counts`。 |
| 一个图可借两个题记成两件。未登记保护区的结构题可进入读出。正常件由不报警变为报警曾被算作正确收益。 | 图到实物映射唯一，结构和关系题须有相应已登记保护区。误报和有真值的转移分开。`test_bootstrap_keeps_views_together_and_rejects_image_aliases`、`test_readout_binds_exact_rows_and_structure_protection`、`test_normal_alarm_increase_is_a_correctness_loss`。 |
| 复审时，可把同网格同选项的原始记录换给另一题，或把干预的同网格 Full 记录交给另一校准视角。 | 调用前核实冻结图像和提示，捕获请求绑定的可回读记录。跨题、跨视角或只调换请求／输出均拒绝。`test_same_grid_and_options_cannot_relabel_a_host_record`、`test_same_grid_calibration_raw_cannot_move_to_another_view`、`test_partial_envelope_transplant_fails_checksum`。 |

## 独立复审

2026-12-20，`verified` 限 CPU 算子、统计和静态证据。另起解释器复跑 31 项，复查新运行的 9 件原始材料、10 件源码及父运行。独立构造同尺寸、同选项的题和视角，正常记录可经 JSON 回读后计分，跨题、跨校准图、拆开原始结果与篡改结果均被拒绝。各阶段更正表中的混阈值、空相似度差、同图跨实物、真假图和剂量混表、同一干扰行恢复等反例均已回查。真实输入清单及保护区仍待数据核对。
