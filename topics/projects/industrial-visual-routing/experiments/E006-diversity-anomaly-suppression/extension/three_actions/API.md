# P29 数据结构和复验

[设计](PLAN.md) · [重抽规则](REPLAY.md) · [结果](RESULTS.md)

## 公式与索引

每一步按 $D+\lambda[A-\beta C]_+$ 选择原行，576 中留 192。H 外用 L，H 内指定侧用 U，另一侧用 B。指定侧为 concentrated 时 CP≥u，diffuse 时 CP<u。CP 是正部降序前 k 与前 m 的累计和比。[gates](results/gates.csv)、[signals](results/signals.csv)、[axes](results/axes.csv) 标明 H 风险分与集中度来源，three 为 8/16/24 块组合，H13 恒真。[trials · gpu41](results/README.md#f5581) 的 row 从零起。X 的前两项为 D 和 A，O 为原值，R 为十近邻残差，A 另可取 16 块 M 或 AP 权重。数值为 λ，末两位分别是 Z 关、F 固定 β 0.1、L 线性终点 0.2 以及 O 原 C 或 R 排序 C。control 非空表示混入已有对照。factor 只在纯三值设计内分配。varying 留空也可能是端点超出了交叉格。

[条件总表](results/panorama/summary.csv)、[指派去重](results/panorama/distinct.csv)、[分层 · gpu41](results/README.md#f5528)、[轴 · gpu41](results/README.md#f5521)、[分支](results/panorama/signals.csv)、[逐项](results/panorama/histograms.csv)、[集中 · gpu41](results/README.md#f5532)和[分散 · gpu41](results/README.md#f5533)都覆盖失败。完整通过的 73,133 个最大区间在 `results/panorama/complete/part-001.csv` 至 `part-005.csv`，first、last 均含。real 与 only_three 统计三个不同端点都实际使用。使用同一组图上完全相同的端点指派才合并，指标相同不自动合并。仅依赖 W 的条件可合并，和结构对照比较时保留被比较者。

## 本机完整数据

`$R/control/three-actions-id` 指到 `$R/runs/<编号>`。其 `cells/<Hxx-CPxx>` 包含 `axes.npz` 与按 first 命名的 164 个原生分片和 JSON 签名。原生分片内 n=stop−first，最多 72，前 n 行为集中，后 n 行为分散。联合轴 joint 的 j 指区间 (joint[j−1], joint[j]]，首项左界为负无穷。三库各自轴升序，以 `searchsorted(本库轴, joint, side="left")` 映射。used、inside 是两个方向的 U 张数与 H 内两侧均至少 5% 的标记。首个状态开始或最后一个状态结束时，允许某动作从未被使用。

1. 每库 counts 依次为原微小检出、误报、全部检出、按 `rint(8x)/8` 归并含等号的微小与误报、归并严格的微小与误报。rank 先原分后归并，各有宏 AUROC、宏 AP、等 5% 误报微小召回。先按产品用正常校准集经验 95 分位定阈值。游程 first 是将行与该库状态轴展平后的起点，values 的两大库五列为三种报警和两种 AUROC，KSDD2 两列为 AP。各列 24 个对照位，从低到高见 `protocol.json` 的 design.controls。
2. joint 游程在共享轴上给出 AP192、原 12、全部 24 的 12 位，报警、两大库 AUROC、KSDD2 AP 顺序展开，最后一维最快。报警按原分严格、归并严格、归并含等号，排名按原分、归并。第四列为原分 24 个逐对照位。change 是同位胜 GU、GB、W2 的三列。line、state 对应原分过 24 的每个原生行与联合状态。diagnoses 为下列从 raw 到 spare_iso_omit 的 12 个条件。failure 的低位起依次对应两大库内字典序的产品，1 表示单删失败，retained 计通过数。min 仅为完整通过行，各列是所有单删中最小的微小净增、误报净减、宏 AUROC 净增。
3. `counts`、`runs` 和 `spans` 汇总 37 个条件。spans 四列为局部行、条件、首末状态。control 是每个对照胜次数，histogram 是同时胜 0 至 24 项的次数，failed 是 27 个被删产品的失败次数。`$R/extension/three_actions/panels` 中 cuts 改为全行号 row + 11790 × side，其余顺序相同。strict 在原分通过者中按末 15 条低位先存。条件依次如下。

```text
AP192 previous raw all12 spare iso omit27 adverse all12_iso spare_iso
all12_omit spare_omit all12_iso_omit spare_iso_omit retain26 all12_26
spare_26 spare_iso_26 host21 over_U over_B over_W2
drop_fp drop_both full_U full_B full_W2 full_U_W2 full_all drop_U_W2
drop_all inside inside_drop inside_U_W2 inside_all inside_drop_U_W2 inside_drop_all
```

raw 要求同一配置在两大库分别微小检出严格更多、误报不增且宏 AUROC 不降，KSDD2 则要求 AP 增加。all12 为全部 12 种读法，spare 再要求两大库各至少多检 2 且少报 1。iso 为等 5% 误报微小召回优于所有对照，omit27 在每个主库产品单删后按原分比较。spare_iso_omit 即完整。drop_fp、drop_both 还分别要求每次单删至少少报 1 或同时多检 2。adverse 采用不利读法，host21 去掉 DINO192 和两项 PC_MAP。full_all 要求完整且同位胜 GU、GB、W2，inside 另要求 H 内两侧均占至少 5%。

## 重抽和第四对照

`results/replay/first` 与 `complete` 中 cases 对应 24 和 183 个点，aliases 映射到 columns 中 147 和 1,053 列（含前 24 对照），空位不可评分。GU、GB 各自将 H 内全部设成 U 或 B。W2 把 B 换成 L，W2B 把 U 换成 L，Rev 对调两侧。Bm 是在 L 上按相应端点与低档的正常留一回答均差移分。各库子表报告分数、产品、进出报警及差异区间。overview 中带 best24、AP192、wins 的列为 2,000 次配对重抽中的胜次。`three-{first,complete}-{raw,paired}-<库>` 的运行目录分别保留全体分数和抽样。draws 按微小、误报、总检出、AUROC、AP、等误报率微小召回 × 原样及抽样 × 列。summary 按产品、五个计数（含等误报的微小与总检出）、AUROC、AP、微小/正常/异常总数排列。

`$R/extension/three_actions/replay-<阶段>/paths.npz` 保存分流。`paired-<阶段>` 的 beats 低位在先，第 0 位原样，按 24 对照、W2、W2B、GU、GB、Rev、L、U、B、Bm、best21、best24 排列，valid 指可评分。differences 的尾维为点差、2.5% 和 97.5%、均差、正负次数。[第四对照 · gpu41](results/README.md#f5519)覆盖 2,347 个 full_all 状态，用 joint_id 连到[逐库结果 · gpu41](results/README.md#f5518)。`fourth/accepted.json` 的 axes 列出六个动作、两个比较对象、校准及测试各自替换后的指标、报警位图和产品单删等字段。

## 已有证据的复算入口

在工作树根目录加载本实验 runtime.sh。全量复算占用多核，命令从专用 tmux 会话启动。核验既有签名，无需申请 GPU。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/three_actions"
run_three() { "$PY" -B -u ../operations/control.py run "$@" ; }
run_three tri_run.py check
run_three tri_run.py run --workers 21 --verify
run_three tri_collect.py --workers 8 --verify
for stage in first complete
do
  run_three tri_replay.py "$stage" profile --verify
  run_three tri_replay.py "$stage" recheck
  for ds in VisA MVTec KSDD2
  do
    run_three tri_replay.py "$stage" "$ds" --workers 4 --verify
  done
  run_three tri_stats.py "$stage" --verify
done
run_three tri_fourth.py --verify
run_three tri_publish.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B tri_curves.py --verify
```
