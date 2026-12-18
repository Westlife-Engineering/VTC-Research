# P28c 复验入口

[方案](PLAN.md) · [结论](RESULTS.md)。E006 独立工作树中定位到 E006 实验目录，启动 tmux 后执行。原始计算为去掉 `--verify` 的同组命令。单图还原和分档重排都在 CPU 上完成。

```bash
set -e
source runtime.sh
cd "$E6/extension/tail_reassignment"
check_tail() { "$PY" -B -u ../operations/control.py run "$@"; }
"$PY" -B -m unittest test_ta_strata test_ta_match test_ta_interval test_ta_breakdown
check_tail ta_interval.py --verify
check_tail ta_breakdown.py --verify
check_tail ta_match.py --workers 11 --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```

## 输入和输出

沿用 [P28 原生扫描](../concentration/API.md)和重放签收得到的 14 个标记点，以及 [13 个子段内全部状态 · gpu41](results/README.md#f5276)。原分、阈值、分流和分片顺序都与 P28 交叉检查。W 对 G 的改善要求两主库各自微小严格多、误报不增、宏 AUROC 不降，KSDD2 的 AP 严格更高。比较 24 个压缩对照时另报 12 种读数、报警余量、同误报率微小召回和 27 次单产品剔除的完整交集。KSDD2 对照近同分使用原 AP 整数分子。所有图像、产品和列下标从 0 起。

日志和原生分区在 `$R/extension/tail_reassignment`。三个子目录各自 `accepted.json` 的文件 SHA-256 如下。

|分区|摘要|
|---|---|
|interval|`6f2978e3fe564a76d7947c2cf2eb39a5f93870b1ae6a22f2c63b53449140050c`|
|breakdown|`d7ebdf219ce0b404178c17acf21cce89372ff5c4d9cc37336960b7cf4a066437`|
|match|`0bc7e35f2be8bc8e7e163ddde5255f9ffe8299e603483407048fcfee46a0335d`|

### 每状态替换

- [场景](results/interval/scenarios.csv) 的最低四位依次表示校准正常、测试正常、微小、其他异常，1 取 W，0 取 G。各库 639 个状态标签，含额外见证。`results/interval/<库>` 有各场景 13 项读数和原样 W 对 G 的逐产品报警变化。原始分区下 `states.npz` 为各点总判定，`<库>/cohort.npz` 为图序、标签、产品、图组及对照。其余 20 块按每块最多 32 个状态。`library`、`product` 的前两轴是状态和场景。最后一维按清单 `traits` 排列。`test_alarms` 和 H、W 掩码按图低位优先压位。报警进出以场景 0 为准，逐图下标按状态、场景依次展开，用偏移量切片。
- [分解 · gpu41](results/README.md#f5267)的正常、微小及其他贡献之和为 W 减 G。病例 ALL 等权覆盖 638 个不同状态，不含另列的 CQ01855。产品 ALL 表示库级汇总。`all_libraries` 是辅助总表，排序按产品等权，检出与误报相加，micro05 按微小总数归一。产品级 micro05 是插值检出图数。图像级[报警进出 · gpu41](results/README.md#f5262)和[改档 · gpu41](results/README.md#f5263)仅列非零频次。
- [微小路径 · gpu41](results/README.md#f5264)按只换校准、只换微小测试和两者组合分解。报警进出分类互斥，cut_sufficient、test_sufficient 表示仅这一项单独足够，either_sufficient 表示两项中任意一项单独足够，joint_required 表示两者都需要。`breakdown/<库>.npz` 按状态、场景、来源保存单图影响。压缩索引的外轴是状态再按 G、W 两种微小测试分数（换校准）或阈值（换测试）。[单图频次 · gpu41](results/README.md#f5266)中的 micro_scenario 只保留场景第 0、2 位，5 对应原样 W 的微小路径。还原一张改路的 W 校准图会重新计算所属产品的经验分位。

### 匹配风险

- [分档 · gpu41](results/README.md#f5281)中 0 表示相邻配对。产品内以 H 中每个图组的风险 z 最大值排序，等值取其第一次出现的位置。risk_min、risk_max 记录组最大值的范围。每档固定 U 图数，按组大小的组合数计可行后缀，均匀抽取图组子集。可换性用剔除该组后的子集和可达性判定。各位置、库、分区分别用 42 派生随机源，1 档严格复现原随机流，其他档再加档号。每次重排都以其自身校准图重定阈值。
- [四臂配对差 · gpu41](results/README.md#f5279)在 511 个随机分流上按同一配对序号比较，actual 指第 0 个原样。W 为真实端点。Bm 为在 L 回答上按正常均值差平移。G 为固定高风险门。Lambda 使用 `X_RO_2_FO → X_RO_8_FO`。用 U 与 H 内其余图的平均风险差定义 gap。abs_gap_shift 为本次 gap 与原样之差的绝对值。
- [通过计数](results/match/comparisons.csv)的 `*_signed` 是原样，其他为 511 次中通过的次数，joint 按相同抽样序号逐库取交集。`match/<库>/<位置>-L<档号>.npz` 有 252 个文件，原始顺序见 `match/protocol.json`。每个文件第 0 次为原样，其余 511 次为条件随机分流。quality、products、cuts、omissions、flags、minus_G、versus_G 按抽样和 W、Bm、G、Lambda 排列，controls 按原分与所有读法两种对照位图，exact_ap_near 记录近同分。cal、test 分区的 risk 按原图序，U、H、movable 为低位优先的位图，changed 统计与原始分流不同的图数。所有统计均限于这批已见数据。
