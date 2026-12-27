# DINO72c · 数值误差审核入口

[设计登记](../results/keynumeric/TREE.md) · [收据顺序](../results/keynumeric/runs.md) · [分析](../results/keynumeric/REPORT.md)

沿用 E001 的 `./run`，模型、数据、依赖和启动参数按收据逐项复核。输入保持 D72a 的同品参考、相同排序、784 输入与 DINOv2-S/14。没有读取正式校准、测试留出及其他产品。只在已开放的六品训练正常和开发件上查误差，保留上游 G02 顺序，主要端点是开发件。

- [archive.py](archive.py) 读 D72b 和 D72a 的 0–7 折，重算时序差和相同宽度的替换。对每条路径，取每品每库正常 56 件抽 30 件的第二高为阈值。若某个分数严格高于阈值则报警。利用 [D33 共同抽样](../validationcost/law.py) 计算两臂同时报警的概率。按同件跨折平均后使用 D72b 原分层重抽种子，复核 4,096 次区间。
- [paths.py](paths.py) 的 next 是原始半精 log(4) 加权，exact 是保持半精的补偿偏置，clean 是计算参照时直接写入当前精度的 log(4)。raw 表示原物理复制，quad 多一个全零掩码，order 将同一粗格的四份拷贝由相邻改为相隔 196 个位置，pad 为补偿偏置后在序列尾增加 588 个无效键。前景 98 格有 392 个位置，CLS、前景位置和余下 490 个单位置均保持单份。
- [layers.py](layers.py) 以首组支持的六品首训练件、首开发件验真实 B4 和 B8 输入。先核 K/V 线性映射前复制与映射后复制的投影同值，再以相同投影对照三种精度和 SDPA 选择器。多阶段轨迹用 [trace.py](trace.py)，固定半精 B3 折叠的值，单独提升注意力算术或将其后整个后段、归一化提升为单精。权重数值沿用原半精权重。没有重载单精原权重。
- [replay.py](replay.py) 读单个 D72a 折，探针用 `probe`，全量每折单独 Run。实算首段并立即使用当前图的 B3 与排位，支持图排除自身。再执行方案各自的 B4 至 B11、全库密算和 VH。原图顺序和每个样本的 B3 排位逐值核对。首品探针额外测等长补齐和零掩码。全量每品首训练和首开发回归旧输出，其余所有请求只新增补偿和改序。
- [score.py](score.py) 读 D72b、c1、c3 各折。探针只取第一折，其余按 0–7 顺序。用相同选位和 [像素评分](../reexpand/robust.py)，重新计算原臂并核对 c1。仓外 NPZ 保存逐件分数、覆盖与分折时序差，读出级汇总见 numeric_results.csv 和 numeric_flips.csv。
- [单元测试](../tests/test_keynumeric.py) 在冻结副本用 [selfcheck.py](selfcheck.py) 执行，输入只有随机张量和记分数组。包含数学恒等式、掩码索引、同位缩并与重复、轮换顺序、位置与报警变化的对称性。
- [export.py](export.py) 根据 results/keynumeric/index.txt 的 Run 清单复核环境、收据和所有归档 SHA-256，再导出不含逐件身份的汇总。用 `python3 -B -m keynumeric.export` 在 E001 执行。失败项留在索引。

## 读表提示

- contrasts.csv、products.csv、numeric_results.csv 中每行的基本对比为早四块相对晚四块的工件数差。q 为 difference 时再用宽查询减窄查询。content 路径均为真键减对应均值对照。half 为联合过半，strict 指阈值换为 R30 最高分，T_half 指训练 16 件最高分，pure 是无条件定位过半。非零与正向计数使用 1e−9 容差。
- flips.csv 的计数是开发 506 件乘 8 折的合计。numeric_flips.csv 除 max_score 外按每折平均，其中 abs_score 是请求平均绝对分差。peak 为两个峰有至少一处索引不同，center 为 VH 交付中心有至少一个坐标不同。details.csv 和 numeric_details.csv 单列产品与库。早晚时段分别计，尚未作早减晚。
- layers.csv 以 48 组真实层输入分别算张量平均和均方根，再等权平均。maximum 是所有元素中最大。单名与双精干净偏置对比，双名在同精度下互比。backend 只在使用 SDPA 的单名行记录。trace.csv 为每组 12 张图的汇总，层号 4 至 11 取紧凑隐藏状态，read 取展开后逐位置归一化表示。
