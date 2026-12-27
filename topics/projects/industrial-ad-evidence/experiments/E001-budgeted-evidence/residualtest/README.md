# DINO42 · 临时合并格的残差干预

[分树](../results/residualtest/TREE.md) · [报告](../results/residualtest/REPORT.md) · [登记](../results/residualtest/RUNS.md)

在实验根用 `./run` 按登记的 `command` 重放。固定 DINOv2-S/14，额外八参考、16 trainfit、原六品开发及可见性。首品 20 件探路不计入正式结果。每项时限 1,800 秒。原始热图与逐件数据仅保存在登记的仓外目录。

- [read.py](read.py) 接收 98 或 392，可加 probe。前四个父为小塔资产、D37 B11、D37 B12、D37ef 复核。查询前向与八个参考前向共用同一逻辑，参考 B3 选择显式排除自身。每个工件的不同干预只用一份 B11 紧凑状态。结果以 `<product>.npz` 分品，依次为 16 trainfit、dev、G02。保留格和每个干预的距离图、位置、两点 B3 特征单独保存。
- [swap.py](swap.py) 加入分层的跨格双射。先跑一遍本件当前状态获得 B3 统计，在 CPU 上求匹配，再用相同像素跑第二遍同时产出原样、匹配整包、匹配中心化、随机整包。验证两次的统计和格序相等。每品 `<product>.assignment.npz` 前八行为库，其余顺序同前。
- [measure.py](measure.py) 前两个父给两条端点。逐臂独立重算分数、门槛和定位，先对原始 D37ef 的 2,048 像素结果回归。汇总表中的 fixed 锁定原双峰的物理下标，new 使用该干预自己的双峰。主表的 m14 与 ROC/AUC 是等品平均，其余件数相加。热图误差同时报最坏点和六品平均的平均绝对误差。
- [paths.py](paths.py) 以对应 measure 为父，检查原热图直接置换、反置换和错位后的次峰，并按固定次序分解门槛、邻域、标尺和峰重选。逐件 `events.csv` 含中途有变化但最终抵消的工件。
- [check.py](check.py) 先读 b 再读 a 的 measure。逐件重求匹配、核共同输入及输出，复查一个先前发现的临界次峰。

每个位置都是 56×56 原 patch 栅格下标。fine 是未合并格的全部 patch，undo 存每个旧行在循环干预后的新位置。主热图形如 `12RO.field`，对应第 12 层，查询 R，参考 O。O、R、Z、M、S、C、D、u 的定义见报告。

## 互补布局的压力测试

[stress.py](stress.py) 依次接收 392 和排名奇偶 0 或 1。原位布局由当前件计算的 B3 排名决定，保留每对相邻排名中的一格。要与 D37 的自然布局区分。输出的每品 rank 矩阵前八行是库参考，后续查询和 a、b 顺序相同。统计表使用 parity 字段，不改变 k 的含义。[exposure.py](exposure.py) 以 c 的 measure 和 a 的 392 路径为父，复核同图同排序、奇偶无交集、每套与原 392 交集恰 196 格。同件两套时，仅事后按标注在外区的比例确定高低暴露分组，恰好一半不进入成对差。contrasts 中每项 lo 和 hi 是相应高减低变化总和的分层自助法区间。连续覆盖解释为每件平均时，需再除以实际工件数。

## 格内相对位置复核

[local.py](local.py) 的前六父按 a98、a392、b98、b392、c 偶、c 奇排列。位置与角色先由每件已存的 fine 表和热图还原，真值只参与事后评估。eligibility 逐件列出触及格和有资格的格，cells.csv.gz 逐格保留四位图的占用个数、胜率、等概率命中及正常对照，per_image 按工件汇总。local 与 local_by 的 subset=all 包括所有有资格的格，subset=matched 只留同品同位置同布局同保留状态能匹配开发正常的格。pair_ties 和 top_ties 是平手对与第一名并列格的原始数目，pair_tie 和 top_tie 是先格后件等权的概率。配对格数和对数只描述观察机会。
