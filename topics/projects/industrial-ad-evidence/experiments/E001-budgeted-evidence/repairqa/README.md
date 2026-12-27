# NQ01 · 螺丝袋偏差、增减方向与纠正工单

[实验树](../results/repairqa/TREE.md) · [预定条件与结果](../results/repairqa/REPORT.md) · [登记索引](../results/repairqa/runs.md) · [数据与边界](../results/locofields/REPORT.md)

各条登记保存 gpu39 的完整调用和父本。都在 E001 目录运行，通过 `./run` 指定 MMAD 正式清单和模型版本，单次上限 30 分钟。输入只用已公开开发的 MVTec-LOCO screw_bag，起点为 [NO00 名称映射](../results/runs/20261227T083502Z-gpu39-730a793f4f4444fbb87df510e6e5fb1e.json)。本次未把原始题面与选项或正常照片发给模型。

1. [audit.py](audit.py) 取全部单名一件增减的四类螺丝袋，限定逻辑异常。固定前四张 good 核正常数。先看仓外无标签全图等比缩略图，view00 至 view12 各四张，行优先。查询顺序为 ticket 序，另存三列身份 inputs.jsonl，原题与配置字段保存在 context.jsonl。
2. [verify.py](verify.py) 用图像清点的四元组序列摘要，比对从正常数与原掩码名称还原的实物数。依次长螺丝、短螺丝、螺母、垫圈，图内四个十进制数字无空格，48 袋之间各一 ASCII 空格。人工语义核验锁到此次面板，不用于自动打分或跨面板套用。记录 q004 的原标答、附加异议、面板重合与每图组成到仓外 review.jsonl。
3. [design.py](design.py) 固定 11 个各自独立的问句。零件选 A、B、C、D，多寡选 High 或 Low，补取和逆向复现各选 Add 或 Remove。联合题让模型输出动作和字母，中间以空白隔开，另问先字母后动作。按四类各问一位数并独问总数，五项计数不提示标准。去首尾空白，容许末尾一个句点、大小写差异，不从解释中抽字。任何不合法输出记错。
4. [read.py](read.py) 调 [NO01 的独立提问](../fruitqa/read.py)与 [MF 的贪心读取](../multitask/vqa.py)。一次视觉预处理后每问独立预填，彼此不见答案。7B 两卡，最多 10 个新词元。无图只用纯文本模板，每题实答一次。同位置 392² 原生完整、2×2 均值保留原左上坐标和同均值复制回原 196 坐标，另测原生 196²。首图验证模板、视觉张量、位置和三问首步对照。原问和原图像素的源版本由 NO00 固定。
5. [decide.py](decide.py) 的 hard 只接受四次实际生成组成一种合法库存，多项不符或四项全合标准都无法发单。constrained 使用相同四问，最大化四个首位目标数字的 logit 之和。减去四个标准数量的 logit 后，每个候选只剩一项差。比较的是八种合法清单，平局不答，无训练或阈值。这项只需首步分，与实际生成分列。
6. [score.py](score.py) 核对真实查询、模板、行坐标与原生摘要。repair.csv 的 independent 为分问零件及动作都对，from_level、from_total 用分问多寡或总数替代直接动作，未读出 5 或 7 则总数无法派单。flip 计正反两个动作都有效且不同，invert 计二者都对。job 与 backwards 分开，both_jobs 要求两种顺序都对。joint_part、joint_action 分别核合法动作在前工单的两项。all_fields 要求分问零件、方向、动作、逆向四项全对。outside 去掉旧面板查询。cost.csv 为调用此方案所需的读数和未补齐的有效词元，blind 无图以逐图相同问句计等价用量。
7. [测试](../tests/test_repairqa.py) 含标准、八个增减状态、严格解析、非法清单、合法清单评分恒等式和方向平局。执行 [check.py](check.py) 走相同登记。轻表仅由 [export.py](export.py) 在仓外凭据、模型版本和产物摘要通过后生成，运行 `python3 -B -m repairqa.export`，清单见 [index.txt](../results/repairqa/index.txt)。

[rank.csv](../results/repairqa/rank.csv) 的方向分为 High−Low、Remove−Add、逆任务 Add−Remove、动作在前工单 Remove−Add、总数 7−5。每类取多一袋的方向分大于少一袋的比例，6×6=36 个比较，四类合计 144 对。零件则固定增减方向，在两种目标字母中算各图的相对字母分，考察将两图互换时分数能否随真值方向移动。2×6×36=432 对。两类排序均平局半分，图对共用样本。4,096 次按四种部件和两种符号分层重抽图，再构成图对。rankdiff.csv 与 moves.csv 的比较一律是 arm 减 base，使用同一组重抽索引。

首次 score7 已撤回，仅导出 correct7，详见报告。rankdiff.csv 前 21 行在相同问题下比较输入，quantity 给题目。后 15 行在相同输入下比较题目，quantity 给输入。两段均为 arm 减 base。cost.csv 的 generated 保留实际完整计数的生成，即使 constrained 只需要首位置。check.csv 记录原题标准答案可核性，不评分原任务。

## NQ02 正反动作与外部记录

[结果](../results/repairqa/CONTROL.md) · [预记](../results/repairqa/TREE.md) · [登记](../results/repairqa/runs.md) · [完整题面](control.py)

- 输入与 [NQ01](../results/repairqa/REPORT.md) 同一 48 图，完整和均值共用 392² 视觉塔。只给标准 6 和差一件的提示，不在新题中列四类数。修正表示从实拍袋到标准，复现表示从标准到照片，两个动作相反。word 用 Add 和 Remove 表动作，两个次序在选择和答复指令中同时改变顺序。letter 先列 A 后列 B，第二序交换字母指代。动作在第一序为 Add 在前，第二序为 Remove 在前。每张图都给所有题，未依据标签派发。
- [control_read.py](control_read.py) 检查 NQ01 实际像素、完整与均值视觉内容、坐标和原问题模板。原两问加无记录八题组成第一批，其余按外部记录 5 和 7 各八题一批。同批问题独立填写，固定贪心生成上限 10，首图每批首、中、尾三问与单问首步作对照。无图不保留图像占位，纯文字题各答一次。原正反动作题只为回算，桥接结果见 anchor.csv。仓外 control.jsonl 保存视觉输入各题首次分数和生成，blind-control.json 保存无图应答。
- [control_score.py](control_score.py) 恢复原标签，规范化为同一 Add 或 Remove 后再比较。action.csv 用实际计数将每图记录分为无记录 none、数值相符 correct、相反 conflict。valid 的分母为每行四问合计 192，其余为 48 袋。repair 与 copy 的 first、second 为两种次序各自正确，both 为两种次序都正确。stable 为同问两序动作相同。first_add、second_add 按动作计 Add 次数。order_stable 要求修正和复现都不受换序影响，opposite 要求每个次序下两方向动作不同，both_first、both_second 每种次序下正反都答对，four 要求同袋四答全对。actdiff.csv 以同袋同条件下的均值减完整。
- tally.csv 每张图同时比较两条记录，order 为 0 或 1。仅处理两次都合法的答复，follow 表示 5、7 两条下都执行了记录蕴含的动作，oppose 表示总是相反，fixed 表示未切换。首分差面向七件为正。动作修正用 Remove 减 Add，复现取相反数。按顺序把字母映回语义。mean_gap_change 为从记录 5 切到记录 7 的增量，positive 和 tied 为严格正及平局图数。
- actrank.csv 相同题面内，两种顺序先各自将首分差按语义定向，再取均值。比较同一目标零件的七件照片和五件照片。保持外部记录固定（absent、5 或 7），避免把给出的真数直接用于分组。first 和 second 为两种顺序单算。average 为先平均分差再比。actrankdiff.csv 报同组内均值压缩减完整的差。区间沿用 NQ01 图级分层重抽。此时检查覆盖 12 项合并测试，包括只看记录、只选首项和只看照片三种人工响应。

actprompt.csv 固定无记录，保留原题重算。change 为均值减完整。versus_original 再减相同方向下重算原题的 change，diff_lo、diff_hi 使用相同照片索引配对计算。原问明确列出四类标准组成及各自代号，改写并非单一因素干预。

## NQ03 视觉内容、标记、位置及可读范围

[预记](../results/repairqa/TREE.md) · [结果](../results/repairqa/ACCESS.md) · [登记](../results/repairqa/runs.md)

- [isolate.py](isolate.py) 只用 NQ02 动作词问题中给了记录 5 或 7 的八题。提示逐字复用。每种差异取票号最先的一袋，全部真实图均执行所有八题。另从 NQ01 已核对的前四张正常图中取首张。固定条件不重复。读入侧只见三列输入，并用 NQ02 对应摘要核验视觉内容和模板。
- [visibility.py](visibility.py) 的 strip 先断言视觉输入删除视觉块与两标记后的词元与纯文字完全相同，后文原位置三轴相对纯文字均差 16。text 是纯文字无偏移，gap2 与 gap16 对纯文字的图后段整体加 2 或 16。marks2 和 marks16 仅加入视觉起止标记，前者把标记紧排，后者保持图像序列的原位置。每次都用对应的最后文本位置推进生成。
- [isolate_read.py](isolate_read.py) 处理 8 张查询、固定正常袋、恒定灰底。另用全零嵌入替代所有视觉向量但保留其位置。full 是全 196 行，mean 取 49 行均值、保留各方块原左上坐标。native 默认因果掩码，open 用显式四维因果掩码复核，无额外阻断。sealed 从视觉结束标记本身开始，不允许任何后文位置读视觉键。only_end 允许结束标记读，其他后文不读视觉键。skip_end 禁结束标记直接读，普通后文可读。sealed_all 在 sealed 的基础上再禁后文读两标记。逐层作用于预填和每个贪心生成步，切换前后移除钩子。open 与 sealed_all 只在前两张和零向量条件核验。禁止直接读不排除经前序文字间接传递。only_end 专门留下结束标记这一条途径。
- [isolate_score.py](isolate_score.py) 以报告数字决定的目标动作核八题。两方向与两个选项次序共四组，每组记录 5、7 两题。isolate.csv 的 n 为图数，correct 按八题全计，perfect 为八题全对的图数，follow 为两个数字下都执行相应动作的组数。both_orders 按同一方向和同一报告下两种次序都对计。vary 为相同文字下有至少两种动作输出的题数，spans 是 8 题的跨图首分差极差均值。variants 计图的八个完整生成序列有几种。真实图 true_report 和 wrong_report 按记录相符、相反拆出的报告遵从数，true_four 和 wrong_four 为各自四题都执行报告的图数。true_photo 和 wrong_photo 改按实际图中差异计。isotasks.csv 正逆分开，order 为 0 或 1。isocheck.csv 检查原答及预计只差数值误差的干预。

[当前合并检查](../tests/test_repairqa.py)共 16 项，含逐位置掩码、位置移动、固定题目子集和记录与照片判分分离的人工例子。运行时若从历史快照复现，使用该快照对应的检查条数。

isofixed.csv 将每一固定输入的八答与 NQ02 已有 48 袋同宽度原答比较，match 计同一动作的题数，all_match 计八个动作都相同的照片数，absolute 是八题语义首分差绝对偏差在 48 张图上的总平均。此项不把重复使用的固定条件算为新增观测。重试时 verify 另核对首次中断登记、重试的父本次序、输入读取和遮挡脚本的快照摘要。恢复记录无退出码，未计入科学结果。
