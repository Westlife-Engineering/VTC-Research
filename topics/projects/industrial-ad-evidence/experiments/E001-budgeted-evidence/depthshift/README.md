# DINO41 参考与门槛复核

[问题树](../results/depthshift/TREE.md) · [报告](../results/depthshift/REPORT.md) · [运行索引](../results/depthshift/runs.md)

各脚本从 E001 经 `./run` 调用，实际命令、顺序父本、源快照哈希和分区保存在索引所列 JSON。样本只限已使用开发、G02 及训练正常，执行时以 D29b 的 reservoir 清单锁定支持来源。D41a-11 使用 1 卡，其余步骤全是已存开发数据的 CPU 复算。

|节点|执行文件|用途|
|---|---|---|
|D41a-11|[extract.py](extract.py)|784 的第11块逐参考距离。复用同一遍前向的第三块，并且只存需要的峰处特征。|
|D41a-join|[project.py](project.py)|按所有工件键连接 D29 已有位置和 D33 门槛样本。预取 2048 和有序前 512 的覆盖及多处指标。|
|D41a-score、D41b-score|[score.py](score.py)、[policy.py](policy.py)|分别运行 T 与 R30、R30c、R16。按品重算早报条件与预算，对份额匹配的随机分配和共享门槛样本作精确积分。|
|D41b-ranges|[ranges.py](ranges.py)|旧支持与换支持的差值、范围和反向例。|
|D41c-check、D41c-residual|[controls.py](controls.py)、[residual.py](residual.py)|交叉锁形状、候选条件、离线配额和排序。|
|D41c-live|[check.py](check.py)|对照 D39d 实测并集等 7 臂的动作和完整有序区域摘要。|

[export.py](export.py) 核验回执索引、所有原始产物和代码的 SHA，在 E001 根执行 `python -B -m depthshift.export` 可重建表格。仓内数值保留六位小数，完整版和逐品条件表在运行目录。原始距离立方按参考查询 64 件、16 个训练标尺、开发、G02 排行，第二维对应支持索引，末维 56×56 展开行优先。位置数组依次为 mix、shape50、784 末层、784 第11块、588 末层。G02 仅使用判分和动作，未模拟缺陷掩码。

策略字段中 small、mid、late、cache11 分别是固定 588 末层、固定 784 第 11 块、固定 784 末层、固定 784 末层判决后查 11 层位置。mix 为未补看，full11 为全部早报补第 11 块，far11、display11、union11、both11 分别按原峰、显示间隔、并集、交集补。末尾换成 12 时直接报高清原峰。aligned 和 farAligned 使用两图对齐后的峰。固定档 calls 记零，cache11 的额外查库次数单列 extra_position。

[主表](../results/depthshift/summary.csv)中 half 为报警且过半的微小件数，coverage 为微小覆盖比例之和，macro_coverage 才是等品平均值。within5 是每品开发误报率都不超过 5% 的联合概率。G02 的 visible / hidden 是 172 对中两侧各自报警数，visible_only / hidden_only 是只有单侧报警数，visible_win / visible_tie 是不依赖门槛的连续分数比较。随机对照表 obs 是相对不补的净增，random 是同品同量随机的净增，gain、avg 是二者之差。add_display 和 add_far 分别只在另一条件没有触发的组内交换额外名额。

[交叉形状表](../results/depthshift/control-full.csv)中按形状重算的是过半相关字段，coverage_delta 始终记录原始距离选形下的连续覆盖差，不能作为改形后的连续覆盖。改变形状时采用 half 与 vs_random。按四分之一和二分之一配额排序的策略需要先知道每品早报数。选项和适用范围详见[报告](../results/depthshift/REPORT.md)。
