# C11–17 · 成对局部图、同件提议和等面积矩形

[试验进度](../results/semanticpair/TREE.md) · [读出报告](../results/semanticpair/REPORT.md) · [登记与原始命令](../results/semanticpair/runs.md)

从实验根目录按 [PLAN](../PLAN.md) 统一使用 `./run`，每个登记文件均含父本、入口和内容地址。训练正常正控仅用六品的 `extra` 8 参考和 `trainfit` 16 件。模型沿用 [Engine](../engine.py)，不拟合视觉塔、语言模型或探针。CPU 的构造与人工行为测试可执行 `python -m unittest semanticpair.test_cpu`。

|阶段|来源与入口|检查|
|---|---|---|
|C11a/b|[control.py](control.py)、[score.py](score.py) 分别用拼图与 `--two`|[cards.py](cards.py) 生成输入，首 4 件每品，问 red 与 blue。|
|C11b3|[paired.py](paired.py) 读两种 C11b 父本|核对像素哈希，拆出标记和顺序的关联。|
|C11c|[cross.py](cross.py)、[cross_score.py](cross_score.py)|同一批 24 张窗口，枚举 [listing.py](listing.py) 中图前两标签和末句词序，逐答重核重叠项。|
|C11d|[confirm.py](confirm.py)、[cross_score.py](cross_score.py)|核对参考与前 4 件清单、全 24 件的 ID、组与文件哈希互异，在每品后 12 件复验固定的图像与回答条件。|
|导表|依 [index.txt](../results/semanticpair/index.txt) 执行 `python -B -m semanticpair.export`|[export.py](export.py) 校验每次登记、代码副本与产物。导出结果不另算证据。|

[reader.py](reader.py) 逐图按原生模板和处理器构图。拼图宽高比 2:1，双图在 [separate.py](separate.py) 拆成两个独立的方形图像输入。缓存仅复用相同尺寸与提示下的文本嵌入、位置和掩码，同对图像的各问题共享一次视觉输出。每种尺寸和问法在首个实例都需与完整原生前向的最后一个位置全词表 logits 逐值相等，另核对只换目标词时 1 个用户 token 变化、交换两个图前词或列表两选项时 2 个 token 变化且位置不变。`x` 与给定选项的句长及语义不同，不作等长对照。双图 224² 每张 64 个视觉词元，112² 每张 16 个，均以实际格数断言为准。

GPU 原始 `events.jsonl` 中每行定位到一对图像的一种次序。保留两个答案各自的原始 logits、差值、全词表 logsumexp、两个 logprob、前三个 token 的 ID 和值、输入 RGB 哈希、窗口、偏色与顺序。首次原生复核另留文本 ID、位置与首分哈希。逐项 CPU 解码保存在相应 Run 的 `items.csv`。在 `cross.csv` 中 `paired` 为调换图序后的差分正确率，`joint_swap` 要求两次原始回答都对，`free` 用完整词表 top3 的首项。`panel.csv` 的历史字段 `free_signal` 指直接 Left/Right 候选的定向差，未使用全词表首项。指标均为重复测量，统计单位见报告。

## 可见性诊断 C11e

分品用 [visible.py](visible.py) 读 C11d 复验评分、对应产品 G05 交换和 H01 的父本。烟测选择 G05 记录的第一对和最后一对，完整实验证据由每品全量运行生成，瓶盖重复输入逐答和首次核验哈希一起比对。界面固定 [design.py](design.py)，图序由两个匿名 ID 的 SHA-256 排列决定，每张独立放大到 224²，在第一张前写 Left，第二张前写 Right，末尾 Left or Right。只换目标词，或在同一提问下以 2 个 token 对调图前标签。实际送入处理器的图像序列独立于答案标签名称。GPU 路径不读掩码。

[visibility_score.py](visibility_score.py) 另用 CPU 重建 G05 和 H01 的配对、坐标、读出及事后命中，按 [extract.py](extract.py) 解码。只用全量分片作主结果，`--partial` 检查烟测输出。外部 `paired-items.csv` 逐对、逐位置和逐偏色保存。列名为问题或对比、读出及附加字段，含义如下。

- `single` 使用哈希图序，`reverse` 只换图序，`recode` 只换图前词，`both` 两者都换。各自为一次独立读出。`swap` 取前两项解码后的均值，`swap_rev` 取后两项均值，`balanced` 取四项均值。按对齐后的符号，正值指向记录中第一来源 U。异常配对的 U 是 C1 可见方，正常对的 U 是 G05 预先随机指定的一方。
- `defective`、`normal`、`red`、`blue` 的方向均保持原样。`quality` 是两目标 defective 减 normal 后的一半，`colour` 为 red 减 blue 后的一半，两者均需要成对提问。`common` 是相应两差的均值，`joint` 在前问严格选 U 且后问选另一方时为 +1，恰好相反为 −1，其余 0。后缀 `t5/t10/t20` 是温度 .5、1、2 下两问候选条件概率之差。此处 `free` 和 `mass` 仅对单答主方向定义，分别为全词表第一位解码和两选项合计概率。
- `rgb` 不压缩、不加色，`base` 压缩码值但不加色，`plus` 在压缩后 U 加红、另一张加蓝，`minus` 交换。全量检查相对 `base` 的双图码值均差准确改变 ±(60,−12,−60)。`dr`、`db` 是真实输入的 U 减另一方的平均红、蓝通道差，`rb` 为两者之差。天然色差与偏色方向分列。
- `b16.window` 与 `b20.window` 取同一位置四格里各自最高两格均值，`image` 取整张图。直接视觉和整图问答基线固定在未加色原图。区域位置由双方第 16 块共同提议，直接视觉读数包含整图上下文。对称提议、主提示与成对控制均不能直接替代单件上线检测。

## 同件二选一 C12

C12 使用 [C11e](../results/semanticpair/VISIBILITY.md) 原色、主列表和两个图前标签方向，不引入新的提示筛选。首分比较相应两张候选时只由图前词指定图片名称，哈希决定的图序与提议顺序分别保存。

- [choice.py](choice.py) 固定 14×14 网格上的 169 个候选、提议、图序和单窗决策。[choose.py](choose.py) 用六份 H01 输出重建同品八参考坐标，对 506 张开发查询均保留两图序和两图前标签下的 defective、normal 单答值。未读缺陷掩码。文件 `predictions.jsonl` 内 `win` 按一、二提议顺序，`order` 正号表示一号提议先展示，`raw` 以顺序为键保存 C11 式原始词元分数，`obs` 中统一解码为正数投首窗、负数投次窗，`normal` 方向也已调整。首次按尺寸与问法核验原生前向全词表。
- [score_choice.py](score_choice.py) 用 CPU 重读第 16 块和第 20 块地图并核对每个原始窗口与排序。重建选择后才读取 C1 开发正例掩码。外部 `items.csv` 保留选中窗口左上格、改变动作、掩码是否命中和覆盖比例，`other` 是同一坐标对同品其他开发正例逐一错配的命中率。每个窗口占 4 格，左上格加 1、14、15 可恢复其余坐标。
- [time_choice.py](time_choice.py) 另用 [timing.py](../timing.py) 的独占核查执行 B1、RGB 至主机窗口。先核对 H01 两层参考库摘要，再精确重算已归档首分与坐标，每个请求核对所有重复。另存完整计时 `latency.jsonl`、设备占用轮询 `occupancy.json` 与 96 件的次序和初始化成本 `schedule.json`。额外开销指第 16 块地图及两窗口返回主机之后到坐标返回的耗时，含用户态处理。

## 原像素矩形 C13

[box.py](box.py) 中每条矩形边按原图半开区间落在整数坐标，先用 1/14 原像素的整数长度表示与各合并格的交集。热图在每个格内常数，横向与纵向面积权重相乘。对固定长宽，一轴移动时只有框边经过格边才改变局部斜率。两轴分别取与格边重合的原点的下取整、上取整及边界，组合成有限候选，足以求出所有整数原点的最大积分。CPU 人工测试以全整数位置的结果核对三个峰值。跨形状平分时按方、横、竖顺序取首个最大，形状内按栅格序。面积单位的正常数不影响最大位置。

[geometry.py](geometry.py) 输入 C12a 的单答记录和其 H01 父本，仅生成坐标。按产品置换方向或形状的规则见[报告](../results/semanticpair/BOX.md)。[score_box.py](score_box.py) 接入 C11e 配对 ID 与开发掩码，用 1025² 整数积分图得到每件矩形内标注像素数。错配以本件选定的矩形作用于同品其他异常件，除以对方掩码总像素数。条件置换另用 [cross_box.py](cross_box.py) 和 [cross_box_score.py](cross_box_score.py)，真值与错位方向共用中心。完整分品表与外部逐件 CSV 均可追溯至运行登记。

[area.py](area.py) 和 [area_score.py](area_score.py) 保留五个像素预算、栅格首峰、原点峰位重数、近格心选择与近分方向优先次序。整数原点按折点本身和相邻折点间开区间分块，分别以角上全部达到相对容差的情形计入平顶。双线性插值使精确等值的平顶可以按跨度累加。容差用于吸收数值误差，非精确等值下不把仅内部接近最大值的点纳入。人工热图用逐个整数原点的穷举值核对。方向和位置指标仅由评分脚本事后计算。

[offset.py](offset.py) 在已有面积条件中保持框形，按框内相交最高热格移动中心。[offset_score.py](offset_score.py) 单独处理方向置换及掩码几何分解。每次预选后仅以 CPU 评估已落盘坐标，不重新调用模型。针对点状、居中长条、不同位移和整数原点重数的测试可执行 `OPENBLAS_NUM_THREADS=1 python -m unittest semanticpair.test_cpu`。

## DINO 完整距离 C14

[dino_box.py](dino_box.py) 用实际格网边长替换原有 14，按原图 1024² 保持同面积。[full_box.py](full_box.py) 复用 D3s 归档和 H01，逐件核参考、输入、双峰和重叠输出。共同候选读取另外两尺度或另一模型的峰。不把多图联合方案的结果报作可由单一热图得到。[full_score.py](full_score.py) 用掩码积分、错配和同件重抽产出逐件细表与 `items.npz`，其张量轴分别为异常工件、模型、像素边长档、选窗方式。报警阈值按每品固定，覆盖不改变分数。[full_time.py](full_time.py) 从主机内存中的热图计时，保留每次读数和输出回归。[route_box.py](route_box.py) 先存动作用到的低图首读与调用掩码，再读 CPU 评分产物模拟复查。详见[完整距离报告](../results/semanticpair/DINO.md)。

## C15 精确定位

[原理、计时与证据](../results/semanticpair/CERT.md) · [登记](../results/semanticpair/runs.md)

- [cert.py](cert.py) 给定原格距离计算指定目标和离线的精查数，预估数依赖稠密分数。[cert_plan.py](cert_plan.py) 在访问工件掩码前锁定 784² 上六种目标的输出，[cert_score.py](cert_score.py) 做覆盖率和同件比较。
- [cert_runtime.py](cert_runtime.py) 接受 [Bank](../smalltower/search.py) 的 t4 索引与当前图第 12 块的原格特征，`run(bank,x,arm,cut)` 只通过子库界和新精查的行决定是否要继续。臂名如 `exact.median`、`exact.p25` 和 `alarm.p25`。返回主机结果、各次查行数、部分距离和上界。非全查时未查距离为负无穷，只能在相应阈上变换和证明过的峰位上使用。只在 336、784 两种尺寸开发验证。
- [cert_bench.py](cert_bench.py) 计 GPU 驻留特征到主机输出的时间。各次读取仅在计时结束后用稠密距离交叉检查。[cert_audit.py](cert_audit.py) 检查正反、独占记录与成对时延差。[cert_shapes.py](cert_shapes.py) 诊断 336 的 SGEMM 形状，专门使用未经 128 行拆分的版本。
- [cert_rgb.py](cert_rgb.py) 每次从解码后的当前 RGB 上传，使用 [T6](../fastpixels/README.md) 和 [Program](../smalltower/stream.py) 预热 CUDA 图。计到主机判决、两个峰和所需的单窗返回。[cert_rgb_audit.py](cert_rgb_audit.py) 对已落盘请求做位置、动作、覆盖和时延比较。登记表里的 `forward`、`reverse` 是同件的两个方向计时，不能当作双倍样本量。

低图形状复验见 [cert_witness.py](cert_witness.py)。形状诊断继续用 `avoid128=False` 复现旧路径。正式服务使用默认参数，在 336 图需查 128 行时分成两次。当前经验不保证新精度或新服务配置在分批时等值。

[cert_ties.py](cert_ties.py) 在 CPU 取全部精确并列候选，验证三种镜像和方向反选，先行冻结。之后 [cert_tie_score.py](cert_tie_score.py) 才访问掩码，输出偏移、均匀抽取、期望与取值范围。仅讨论 C14 不同形状实际比较的有限原点。

## C16 同面积的升级定位

[结果与分母](../results/semanticpair/REVIEW.md) · [主树](../TREE.md) · [运行命令](../results/semanticpair/runs.md)

1. [review.py](review.py) 算整像素的覆盖、长方形候选与热图下的积分。[review_plan.py](review_plan.py) 读取 DINO26d 原动作及 DINO26b5 双点，核分数、位置和 100² 档与 C14 的相同输出。[review_score.py](review_score.py) 读掩码评分。逐件张量按工件、热图、面积和方式保存，只有报警的微小件填入真实掩码面积和覆盖计数，其他位置保留零命中和占位分母 1。[review_quota.py](review_quota.py) 按品固定调用数做替换与随机基准。
2. [review_mix.py](review_mix.py) 在不同格网间交叉中心，整数对齐，保留原像素排序和去重后的哈希。[review_mix_score.py](review_mix_score.py) 严格比对这些支持集再做逐件覆盖和归因。
3. [review_features.py](review_features.py) 使用 DINO26b5 相同输入，保存按品 `p.npy` 和 `p.json`。沿用 `groups(p)` 的训练正常 16 件、dev、G02 顺序，每件在 280 图的 20² 原格上按栅格顺序排列第 3 块末归一化输出，FP32 L2 归一化后转 FP16，张量形状 [件数,400,384]。[review_local.py](review_local.py) 提取首峰邻格并重做局部 VH 预测，[review_local_score.py](review_local_score.py) 后接掩码。其 `local.npz` 里 `ids` 为 160 件报警微小异常，`stats` 只存其中早停的 108 件。
4. [review_angles.py](review_angles.py) 做同品同远近条件的移动方向置换，保留接收工件自己的特征和坐标。[review_live.py](review_live.py) 继承 [DINO26 的单件服务](../subpatch/service.py)，低图已形成全部距离，缓存当前调用的向量供二次选位。计时服务独立重算每张图，未加载缓存的第三块输出。[review_live_audit.py](review_live_audit.py) 另从已有 D3s、低图第三块缓存和冻结 VH 参数重建每件坐标，核对每次请求，再用 14 个正常件的最大值分布重放。已完成的审计表可在实验目录运行 `python3 -B -m semanticpair.export` 从本机原始痕迹重建。

## C17 固定档同样重选次点

[对照与结论](../results/semanticpair/FAIR.md) · [逐 Run 索引](../results/semanticpair/runs.md)

1. [fair_cache.py](fair_cache.py) 只提取 588 和 784 各自所需的第三块特征。每品每尺寸保存 [开发件,视图,18,384] 的 FP16、对应原格编号与工件序。18 槽包含原两点、相邻一格的八个方向和相邻两格或三格的八个方向。越界以首点填充，选择时排除。每个视图的原两点特征必须与 DINO26b5 一致。280 读取 C16d 旧缓存。
2. [fair_position.py](fair_position.py) 用 C16e 的原 406 维输入公式和冻结 VH 计算原两点与各候选的校正位置。每品归档各视图、规则下全部开发件的坐标、原峰距是否超过 100 与序号。原位置和旧规则跨实现逐件复核。这里持有全图最后层距离，只供离线评分。
3. [fair_score.py](fair_score.py) 在坐标冻结后使用开发掩码。每品 NPZ 存各臂训练门槛与所有 m14 最大值次序统计量下的覆盖比例，维序为门槛、微小工件、面积。tiny 行号从开发件首行 0 算起。最终表中 old 是原位，top 是邻域最高，mix 是远顺近最高，ray 是仅远组顺位移，R 后缀采用匹配原像素步长。all 为所有报警可用，conf 为固定档余量限制，early 为按需只换早停显示。wide 保持原位置，只按距离追加高清。m14 差异另按工件配对的二元最大值联合分布计算。
4. [fair_live.py](fair_live.py) 按已核术语执行 RGB 计时。在固定 588 和 784 已有的报警两处 18 行全库邻域查询以外，每次决定重选时再做 9 行查询，paid 单列。[fair_audit.py](fair_audit.py) 另接原始 DINO26 输出和冻结位置核对，恢复全部计时请求中的实际图算量，再将位置栅格化与 C17c 比较。小规模穷举二元最大值和边缘邻域见 [test_cpu.py](test_cpu.py)。
5. [fair_probability.py](fair_probability.py) 对 C17c 固定的五对策略重用同品同 14 个开发正常的最大值秩，核对边缘分布和分组期望。分别卷积总件数、六品等权比例及共同和单方贡献，运行目录 law.csv 的值为 k/scale。
