# DINO45 · 换光时选择多少，选在哪里

[研究树](../results/shiftlight/TREE.md) · [报告](../results/shiftlight/REPORT.md) · [运行索引](../results/shiftlight/runs.md)

只用 [V03](../results/runs/20261226T205051Z-gpu39-cf54d569ddeb4d1db8e16f979d6d16f1.json) 的四品角色和原有距离锚点。每个实验用 E001 的 `./run` 运行，显式提供 V03 的 a2.jsonl 和 `MVTec-AD-2@P0-13d63d8f+P2b-ea3732f7`，实际命令见各回执。无需开放其他角色。

- [plan.py](plan.py) 描述固定层、压缩档及同场景常规光索引。[extract.py](extract.py) 用原图经 [load_rgb](../roles/data.py) 验证 RGB，再按 V05 双三次缩放到方形。共享第 3 层状态，批量大小为 1，网络内部对 2×2 同位保留格打分，保留区外用相位或均值合并，12 层后展开。对照 [Stage](../reexpand/stage.py) 的原算式。每品 NPZ 留每次查询的 28×28 格内亮度均值、B3 偏离分、每臂全部 patch 距离、原峰序号、原峰 B3 特征和 VH 中心。cells 是 28×28 格号，refs 是参考保留的 56×56 原 patch 号。无掩码输入。
- [verify.py](verify.py) 用 672 旧结果复制到不同档做空对照，核验分组、评分和无放回枚举概率。[geometry.py](geometry.py) 在预测封存后按 [D38](../transfergeometry/area.py) 评分。方向、掩码用哪一光和是否要求报警各自分开。固定常规光保留格的路径仍用当前光的图像做完整编码。帧级位置、原图重合像素数、保留格布尔数组和格内掩码像素数存于运行目录。
- [score.py](score.py) 逐品、逐光评分，按独立场景汇总。[drift.py](drift.py) 将同场景换光前后的亮度、选中格、末层双原峰、目标像素保留率、双报告点位移分别配对。条件统计在运行目录，records.csv 保留逐帧数值，pair.csv 为逐品配对差。
- 在 E001 执行 `python3 -B -m shiftlight.export`，按索引核验原始产物、源快照、dataset、清单及时间上限，导出 6 位小数表。仓内 lights.csv 只含主路径双圆，其余导出表保留完整字段，逐帧和逐光换位大表按运行索引访问。运行目录的 CSV 保留全精度和全部策略。

## 字段

- 588、672 表示末层固定分辨率。b11、b12 表示 784² 全长第 11、12 块。live98、live392 与 mean392 保留当前图同位偏离最高的指定格数。mean392 的外部格取均值。locked98、locked392 沿用同场景常规光的格号，reverse98、reverse392 改留偏离最低格，参考也反向。
- gate 为原在线规则，regGate 固定常规光所选档。hold_gate 和 hold_regGate 还锁定具体格号。reverseGate 由训练分数的低尾触发，reverse_gate 只颠倒保留位置。quarter、bottom 分别按批内最大或最小统计量分配四分之一名额。regQuarter 沿用常规光四分之一名单，regBudget 按各常规光门槛的触发数，在当前光按偏离从大到小重选，sameReverse 按当前光门槛的触发数按小到大选。同分以常规光 ID 经固定哈希排序。所有批内对照都在同一产品、同一光照上实施。
- summary.csv 的 pure 为微小过半数，half 为报警且微小过半数。cover 与 joint 分别是微小平均覆盖、报警后平均覆盖。reference_cover 用同场景常规光标注重算。by.csv 和 lights.csv 的连续覆盖为微小件覆盖率之和，除以各行 tiny 得均值。macro_auc 为品内微小对正常的 AUC 再等权平均。tokens 只计视觉塔图像位置次数，汇总表是每帧，逐品表是合计。adv 为策略减同品同光等额随机，up、down 为相对低档，best 是每个目标各自的事后上限。固定档没有随机换位。
- drift.csv 中 retained 是换光后保留格与常规光的交集占该档格数的比例。hottest 是当前保留格内亮度变化最大的一批格的重合率。peaks 表示是否保留完整 784 末层两个原峰所在格。fine 和 fine_ref 用当前保留格对应当前或常规光掩码，locked_ref 固定常规光保留格和常规光掩码。无掩码正常件的上述覆盖字段为占位零，覆盖解释只取 tiny。travel 是两种报告点一一配对中距离和较小者的均距离，以原图距离乘 1024 / √(HW)。亮度用 784 缩放后的 PIL L 灰度，单位 0 到 255。B3 最大值以各品 16 训练正常标准差为单位，仅用于离线描述。

## D45c · 换位复核

[donor.py](donor.py) 对 98 和 392 分别构造高偏离保留格，保持原 D45a 正常参考、标尺和当前 RGB。按同品常规光 ID 哈希排序确定四个循环错配，其他光使用同一场景顺序。16 个拟合正常只在自身内部换位。保留原位对照做精确回归。每品长表 NPZ 的第 0 维依次为原位和四次错配。donor 给出每次格号来源的行索引，目标图像和掩码始终对应原行。

[swaps.py](swaps.py) 复核 672 锚点以外的两条原位压缩路径，逐品还原每光的报警、几何和不同错误。donor.csv 和 donor_by.csv 的 frozen 代表原最高图分门槛，refit 只用本次换位的拟合分重设该门槛，两者都沿用原 VH 的邻域居中与缩放。每次只提供原图等比例 2048 预算。own_only、donor_only 表示仅原位或仅换位达到该指标的件数。四次换位不是新增工件。仓内 donor.csv 的 cover 和 joint 以全部 35 个微小件为分母，逐品 donor_by.csv 记总和，运行目录的 donor_light.csv 保留逐光分解。

spatial.csv 和 spatial_by.csv 的 four 是四份错配的平均，all_other 是穷举其他场景格号后的精确平均。后者只限 overlap、fine、both 三个字段，分别表示与本图保留格的交集比例、保留的本图掩码像素比例、保留完整 784 末层双峰的比例。正常组无掩码，fine 置零。travel 为当前图与选址换位后两中心距离，使用与 drift.csv 一致的配对和单位。shift 和 abs_shift 以原分在同品同档 16 拟合件上的标准差为单位，changed 是保持原阈值的报警翻转率。
