# R4 单参考桥接审计

[脚本](../lt/bridge_audit.py) 仅接受 [R4](../configs/r4.json) 的八个已登记成功目录，自动加入历史 R3 的 `R3-m512-fine` 和 `R3-e1_map-fine`，各取 wide 两端。参数 `R4_RUNS` 为这八个绝对目录组成的 Bash 数组。以下是正式核验入口，单测不执行此命令。

```bash
source env.sh
timeout 1200 taskset -c 16-18 "$LT_PY" -B -m lt.bridge_audit \
  --runs "${R4_RUNS[@]}" --bootstrap 2000 --seed 20261228 \
  --out "$LT_ROOT/scores/bridge-audit-$(date -u +%Y%m%dT%H%M%SZ)"
```

## 可核验的边界

逐个核对 dev1、dev2 共 384 件的四题、选项语义、实际首符号、候选分数、题序与 B4 布局。核验登记证据、脚本快照、模板、权重和图像来源。每次见一张参考图，`kr=[16]`。八臂的 `slot_kr=[8,8]` 均指原始两段。以只读视觉缓存重建有序的 16 个参考视觉token 与 wide 的 64 个待检视觉token，检查适配前内容、索引、map 额外输入与输出摘要。干预后再逐题查拼接参考摘要及同权重待检摘要。m512 适配后只核摘要不变，未重算 Adapter。

[运行端](../lt/bridge.py) 从两槽删除文字。审计从单槽重新插入文字，逐题复算完整 M-RoPE、保留长度、视觉区间和相应的双槽删除下标。原生模板与删除记录共同确定保留的文字 ID，运行日志未逐项存储文字向量。`formats.csv` 记录前缀变化。`replay.csv` 按权重和题型核 one/two 对 R3 fine_1/fine_2 的首符号 ID 与全部候选 logits，任一差异输出 `mismatch.csv` 并报错。`summary.json` 含证据定位、哈希与重放状态。

## 解释两组局部交互

下面均为同工件后者减前者。表中坐标是待检图相对 one 的平移，文字增量含控制标记。位置改变和新增文字会共同影响上下文，不能把中间格式当作自然的双图请求。

| 格式 | 坐标 | 新增 token 数 | 与 one 的内容差别 |
|---|---:|---:|---|
| one | 0 | 0 | 单槽模板 |
| headgap | 2 | 0 | 只腾出第一编号的位置 |
| number | 2 | 2 | 第一编号含前导空格 |
| space | 26 | 0 | 再给后半参考及其后序列留出 24 坐标 |
| open | 26 | 2 | 编号和后段位移并存 |
| tags | 26 | 4 | open 加图像结束与开始标记 |
| words | 26 | 8 | open 加换行及第二标题，含编号和标点 |
| two | 26 | 10 | 全部插入 |

`paired.csv` 中 `total` 为 two−one，`coordinates` 为 space−one。逐件验证以下七项之和恰好等于 total。

- `head_gap` 为 headgap−one。以 headgap 为起点，`number` 和 `space` 分别只加编号和后段位移，`number_x_space` 为 (open−space)−(number−headgap)。
- 以 open 为起点，`tags` 和 `words` 分别只加标记和第二标题，`tags_x_words` 为 (two−words)−(tags−open)。另列各自有另一因素时的条件差。两组外的高阶交互无法单独识别。

`vis_alarm` 统计真实首符号报 Yes，负例中是误报。`loc_answer` 统计选具体象限，`loc_wrong_quadrant` 统计其中答错占整个子集的比例。阳性中 `loc_forced` 去掉无缺陷后在四象限选最高分，平分取题面靠前项，`loc_suppressed` 统计强制选对且首符号未答具体象限，含非法回答。`moves.csv` 逐项拆开空答、非法及错象限间的改变。连续分差依次是 Yes 减 No、最高象限减无缺陷、真象限减最高其他象限。

按 dev1、dev2 与合并集分层。微小组沿用 E001 可见且面积严格小于 0.25% 的定义。区间按子集内产品整块配对重抽，工件等权，报 2.5% 与 97.5% 分位。二值直接差的 up/down 是转入与转出件数，交互和连续分差只计差值正负。区间用于开发诊断，未做多重校正。

## CPU 自检

`local-measurement` · gpu41 · [单测](../tests/test_bridge_audit.py) 检查八臂合成输入、篡改拒绝、两组交互、按产品配对和 R3 两权重各一个同件四题样例。4 项通过。原始日志与源码摘要在 `$LT_ROOT/scores/bridge-check-20261227T233720Z-gpu41-46ac3a4b-9bb3-4c1a-8636-d78fb4521910/tests-02.log`。此记录未读取正式 R4 预测。

```bash
source env.sh
timeout 120 taskset -c 16-18 "$LT_PY" -B -m unittest discover -s tests -p 'test_bridge_audit.py' -v
```

## R4 实图复查

GPU41，2026-12-28，local-measurement。按上面入口复验 [R4 八个作业](../configs/r4.json)，[第一组](../results/runs/20261227T234128Z-gpu41-48c53e6ec4b445bda44b7491ee540c1f.json)和[第二组](../results/runs/20261227T234136Z-gpu41-25ea34ac295c406f8795fc9ce2fbff4c.json)均登记了这八个父项。证据为 `$LT_ROOT/scores/bridge-audit-20261227T234144Z-gpu41-192c92f9-af49-43b5-9e4c-2dac6fbc66f0/summary.json`，SHA-256 `e8360893b5beec9872f34bce7315ab4bca1ec3739e552ba2ebc7c44b4e81e227`。两份权重、两种端点格式、384 件四问共 6,144 次重放的首选 ID、候选 logits 全相同。按产品整块配对及逐件转移见同目录 `paired.csv`、`moves.csv`，摘要记录复验命令与各表 SHA-256。

## R6 位置平移复验

[实现](../lt/prefix_distance.py) · [实验配置](../configs/r6.json) · [研究依据](../../../literature/image-position.md)

使用原生单张正常参考及 16 个参考、64 个待检视觉token，保持 B4。压缩后的下标从 0 开始。先核对 tokenizer 的实际控制标记和文字 ID，保持图像向量、全部文字、选项、长度、原始因果次序不动。对指定边界起的后缀，三轴或指定轴的 M-RoPE ID 同时加 2。无改动和全段 +2 为数值对照。后缀依次测试第一个开始标记之后（1）、系统文字前（3）、用户段前（11）、正常图标题前（14）、原编号空位（16）、参考视觉token 前（18）、参考结束标记前（34）、待检视觉token 前（41）、待检结束标记前（105）、问题文字前（107）。在原编号空位另做仅时间轴、仅空间两轴、仅高或宽。时间和空间通道使用不同频带。输出按同件比较原始定位命中、去空首选与分差、可见召回、正常误报和 AUROC。

[测试](../tests/test_bridge.py)先修复新增测试的缩进，随后 3 项通过。证据 `$LT_ROOT/logs/prefix-tests-2.log` 与全套 `$LT_ROOT/logs/all-tests-11.log`。同一组模拟图像输入，实际预处理器和位置函数，确认原始与第 16 个下标加空位的两组输入和 R4 的 one、headgap 全部对应，轴向位移逐项相加等于指定平移。
