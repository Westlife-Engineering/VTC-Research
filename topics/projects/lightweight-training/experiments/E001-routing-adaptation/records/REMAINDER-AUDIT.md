# B5c · 余下 62 个视觉token 如何表达

[作业网格](../configs/b5c.json) · [路由](../lt/routes_remainder.py) · [独立审计](../lt/remainder_audit.py) · [测试](../tests/test_remainder_audit.py) · [B5 上界](ACTION-CEILING.md)

## 能分离的作用

主峰和另一展开单元各有 4 个原始视觉token。另一单元分别固定为邻域或第二峰。在同一动作内保留这 8 个视觉token，其余每个 2×2 单元保留一个视觉token。待检图共 70 个，另用单张正常图 16 个。下表每个未展开单元的偏离值均为组内最大值。m512 不额外接收偏离值，E1-map 接收相同定义的额外标量输入。

| 余下单元的内容 | 首格坐标 | 峰格坐标 |
|---|---|---|
| 四格均值 | base，即 action_near 或 action_second | anchor |
| 峰格原向量 | value | peak |

- `content_first` 是 value − base，`content_moved` 是 peak − anchor。两者各自保持位置、因果顺序、支持和偏离输入不变。只有内容效应在两个坐标条件下都成立，才有跨坐标的内容证据。
- `move_mean` 是 anchor − base，`move_value` 是 peak − value。峰格可能跨图像网格的上下两排，排序后会改变视觉token 的因果先后。此处能估计坐标及次序的合并作用。没有单独打乱顺序或只改旋转位置的臂，无法拆出各自贡献。
- `interaction.csv` 的差值为 (peak − anchor) − (value − base)。`joint` 是 peak − base。若只有 joint 提升，不足以定位为单独的峰格内容收益。
- `drop_grid` 是 sparse − peak。保留 8 个已展开视觉token，在其余区域直接选偏离最高的 62 个原始视觉token，可改变覆盖、内容、标量、位置和顺序。`wide_to_sparse` 用相同实际成本检查强制保留两个展开单元的整体代价。`partition_to_peak` 与每单元至少一个、再取六个次高格的 wide_partition 比较。另报 wide 对 base 和 peak。

## 核验流程

逐个核对八份成功登记的 B5c 作业，自动锁定 [m512](../results/runs/20261227T235458Z-gpu41-9f0f51b9e538457290d6d2257e8deca9.json)、[E1-map](../results/runs/20261227T235519Z-gpu41-7c31e084d9544f0691192c8c84b57af8.json) 两份 B5b 评分及各自两个相关父项。只读 dev1、dev2 及每图首个参考缓存，不读取掩码。旧作业内含其他预算，重放仅比较 wide、action_near、action_second 的同预算实际请求。两次均是 vis、type、loc 三单问同批独立前向，工件与题号相同。不同 Run 编号及布局序号逐份校验，排除在内容比较之外。

1. 核验权重与模型、模板、图像来源、选项、预算，以及三个请求的 M-RoPE 和长度。若输入不一致先终止。重放要求 384 件 × 3 个路由 × 2 份权重 × 3 题，共 6,912 次。`replay.csv` 分列候选 logits、实际首符号、答对状态的变化。分数或首符号有差异时保存 `mismatch.csv` 并以非零状态退出。
2. 从冻结的 BF16 缓存重建参考池化、待检图原特征和单元均值，核对实际张量摘要。两权重间查相同来源和位置。同坐标的两个内容条件须有同一 map 输入摘要，适配后向量可随内容改变。审计不运行模型。
3. 由第 16 块特征在 CPU 重算 wide。对已记录位置与 GPU 分数比对，绝对容差 5×10⁻⁶。保留 GPU 实际分数的稳定排序，对未记录位置核查 CPU 值能否越过选取边界。同分及容差内极近的差距不证明 GPU 外的严格排名。`layout.csv` 含两种展开、缓存摘要、宽路重合数、变动坐标数、改变序号的视觉token 数及成对逆序数。

## 统计与入口

`arm.csv` 给单臂估计。`paired.csv` 按右侧减左侧，`interaction.csv` 按上式。按 dev1、dev2 分列及合并，按工件整组配对重抽，所有比较共用同一抽样索引。区间为 2,000 次重抽的 2.5% 和 97.5% 分位，不含训练及产品迁移波动，也未做多重校正。

- 可见件先看 `singles` 实际三问全对和 `first_both` 实际类型与定位均对。去空后 `forced_both` 按题面顺序解并列，`strict_both` 要求两题真值各自唯一最高，`share_both` 将各题最高并列均分后相乘。`type_margin`、`loc_margin` 用真值减其他具体项最高分。`type_gate`、`loc_gate` 用最强具体项减无缺陷。微小按可见且面积占比严格小于 1/400。
- `alarm` 是实际可见性首符号报 Yes 的比例，正常和不可见组分别为误报。AUROC 用 Yes − No 分差，分别对正常、不可见和两者合并，平分按半胜。AUROC 的 up/down 留空，其他项记录工件读数上升与下降数。二值准确率才可直接解读为救回与丢失。

以下正式命令由执行端运行。RUN_DIRS 是八个已登记绝对目录。正式预测核验状态以输出 `summary.json` 中的运行、代码和文件摘要及 replay_exact 为准。

```bash
source env.sh
OUT="$LT_ROOT/scores/remainder-audit-$(date -u +%Y%m%dT%H%M%SZ)"
timeout 1200 taskset -c 16-18 "$LT_PY" -B -m lt.remainder_audit \
  --runs "${RUN_DIRS[@]}" --out "$OUT" --bootstrap 2000 --seed 20261228
```

**CPU 自检** · local-measurement · gpu41，2026-12-28。5 项通过。合成布局检查八个变体、等分次序、交互、工件重抽和错位拒绝。另取两个历史权重在 dev1 首件的 18 次实际请求，核对缓存重建的索引、来源、特征和实际 M-RoPE。新臂只用 CPU 重建输入。仅为重放程序模拟两端一致和候选扰动，未读取 B5c 正式预测。自检时脚本 SHA-256 为 `864192a70e028e4ae759914245bc3858a96a53c28718fe2e365337924664f17e`，测试为 `902c13116e6b610beab275f542aea3b8dd80ba1b719603d630db736257d669df`。

```bash
source env.sh
timeout 120 taskset -c 16-18 "$LT_PY" -B -m unittest discover -s tests -p test_remainder_audit.py -v
```

## 正式核验

2026-12-28，gpu41，local-measurement。冻结 A1-m512 和 E1-map，B5c 八份输出均已登记。CPU 16–18 以本页命令执行，目录 `$LT_ROOT/scores/remainder-audit-20261228T010844Z-gpu41-d216694e-f4a0-42c0-861d-4a76ead12e6d`。其中 `summary.json` SHA-256 为 `70479f48fc5ee25237d5d1d9adfbcf1ccc759f79b020910c825a8907dfeae892`。先前同输入的 6,912 题按候选分数与实际首符号完全重放。摘要列出父目录、输入文件、执行代码和输出摘要。

[总表](../results/remainder.csv)含原始回答与去空读数。[成对表](../results/remainder_changes.csv) 从 `paired.csv` 保序保列选取正文的内容、移动、联合、稀疏化与回到直接 wide 的对比。SHA-256 为 `789f469f93d2302c90b0da768a2887ecddb1705529309c500ba36dc9becebdb5`。以两个面板合计的 192 个可见件为例，map 邻域首格坐标的均值换峰值，去空联合首选改对 19 件、改错 4 件。要求类型和定位都唯一最高，改对 15 件、改错 4 件，净变化 5.7 个百分点，按工件重抽区间 [1.6,10.4]。并列等分净变化 5.8 个百分点。实际三问全对只改对 6、改错 3，区间 [−1.0,4.2] 个百分点。

对这组比较，192 个可见件的实际报警增加 5 件，96 个正常件增加 1 件，96 个不可见件减少 3 件。换成 m512 同一干预时分别是 −12、−7、−2 件，而去空联合首选仍增加 10 件。可见具体选项的相对变化无法由统一方向的报警变化解释。与 wide 70 直接选点相比，两组适配器都还没有带来三问全对优势。
