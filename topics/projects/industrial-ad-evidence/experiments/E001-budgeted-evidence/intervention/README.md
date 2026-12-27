# DINO35 · 原像素报告的事后归因

[计划](../results/intervention/TREE.md) · [报告](../results/intervention/REPORT.md) · [逐次运行和父依赖](../results/intervention/RUNS.md)

所有样本已经过开发评估。原 RGB 仅在 GPU 任务内存中使用。各品分开执行并核对原图分数与报警，复放时使用登记中的 `./run` 命令。复现模型为固定的 facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056。没有新增训练、校准或外部来源。

## 入口

- [measure.py](measure.py) 依次读取 DINO1 资产、DINO26c-fixed 分数、DOSE8-plan 冻结的调用及显示、DOSE9-mix 像素前缀。附 G02 追溯隐匿配对。逐品重建两座稠密检索库、16 件训练正常标尺、原图和所有改图的图分。先核原始报警和调用，再读标注。正常供体在同产品开发正常中剔除本件，按 `SHA256("D35/"+id+候选ID)` 升序取前两件。
- [audit.py](audit.py) 按产品运行登记合并，核验 237 次报警、52 件补高清后报警微小及原分母。`--pilot` 仅用于首三品流程验证。保存分组计数和同工件方法得失。
- [aligned.py](aligned.py) 复用上述模型，给定初始两点后，从三个候选区域并集以外的 RGB 匹配两件正常及各自整数偏移。只用原报警工件。每件重算随机供体硬交换的四个分数与能量，并与首轮逐项比对。每品的 subjects.csv 记录供体、位移、外围匹配误差。
- [aligned_audit.py](aligned_audit.py) 原位对照、接缝变化与方法共同比较。对比新增报警时，换供体仅按两种供体原先都未报警者统计。按原始 A 工件区分，供体允许复用。

## 原始证据

每品仓外 exchange.csv 的 id 是原件 A，b 和 c 是背景 B 与正常对照 C。字母 ab 表示在 A 的目标位置替换成 B 的像素。ba、bc、cb 依此类推。a、b、c 为未改的原图。x、y 为每品标准化的低、高两分。score 为限幅均分。x1、x2、y1、y2 是各图分实际使用的两个 patch 栅格编号。changed 是至少一个通道改变的像素数，power 是所有通道变化平方和，sig 是目标集合升序索引的小端 int32 字节哈希。before、after 是目标区域内外四邻接边上的平均每通道跳变。每个支路都重算完整两档，分数可还原按需判定，但计数不能作部署时延。

summary.csv 中 n 为原件数，nonempty 为集合非空数，area 为指定像素总量，hit 是落在标注中的像素总量，over 为至少交一像素的工件数。open 指 B 未报警。clear 指 A 报警转 ab 阴性，rescue 为相反转变。add 和 sham 是 B 阴性转 ba 阳性和 bc 阳性的两列次数。plus、minus 为二者仅前者、仅后者。source_clean 表示 B、bc 均阴性。对 A 原阳性且满足 source_clean 的工件，按 ab、ba 两个判决，阴阳为 strict，阳阳为 unilateral，阴阴为 deactivated，阳阴为 resistant。clear_x 和 clear_y 各只改一档分数，另一档固定。fall 为 a−ab，gain 为 ba−b，transfer 为 ba−bc，drop 为 (a−ab)−(c−cb)，均用限幅均分。differential 为后两项平均，仅作描述，不作无偏效应。连续分数按组内工件求均值，未按像素加权。

同名区域的 _shift 表示集合横纵各循环平移 512 像素，_soft 表示集合内沿边界向内渐进。normal 区域指垂直于两中心的错向椭圆，供体是否正常由 donor 字段区分。远近用最终中心距和 DOSE9 的面积 2,048 判据。paired.csv 的 first 减 second 按同一原件计，up 和 down 仅包括两臂互斥变化。换供体时请同时查 common.csv 的 joint_open。
- [budget.py](budget.py) 用大前缀外围另选两件正常，固定整组位置上的 B、C 与偏移。first、second 分别令最优和次优背景承担 B，保留所有六个方向。图外标注不裁补，subjects.csv 记录合法性。[credit.py](credit.py) 核共同事件与报警强度条件比较。[verify.py](verify.py) 核重复与不重复匹配、同一背景的分母、支持相加和 Q5 六例。balanced.csv 里每个连续量列是目标对中真阳性值严格更大对数。controls.csv 相应列先按误报工件求配对胜率再平均。original_low 和 original_high 按干预前门控划分。c-gained_summary.csv 的 touched 始终指原 2,048 圆是否接触原标注。
