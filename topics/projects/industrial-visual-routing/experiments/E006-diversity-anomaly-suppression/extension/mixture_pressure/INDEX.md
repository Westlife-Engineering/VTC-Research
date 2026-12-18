# P43　位置、逐产品读数与配对重抽接口

P43 读取 P39 的配对签收、原生位置和实际变点，覆盖 136,139 个三库严格过半点。每点保留 P39 原位置及原单删标签。路径身份由动作、高风险位图和集中高风险位图组成。路径之后逐产品按校准及测试原分的 FP64 位模式去重，再为各库建立单角色和 19 角色联合分组。配对重抽沿用 P35 的 2,000 次产品内抽样，每次重算校准阈值。

## 入口

从 gpu41 的 E006 工作树进入。以下是生产入口顺序，长任务放在 tmux 中。重抽和比较支持 1 至 16 个 worker，默认 4。可从单库 8 个 worker 开始，根据共享 CPU 与磁盘占用调整。索引和逐点读数由单进程执行。已有证据使用对应命令加 `--verify` 逐文件复验。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$R/tmp/mixture-pressure"
export TMPDIR="$R/tmp/mixture-pressure"
cd "$E6/extension/mixture_pressure"
run_pressure() { "$PY" -B -u ../operations/control.py run "$@"; }
run_pressure mp_positions.py
run_pressure mp_index.py seal
for dataset in VisA MVTec KSDD2; do
    run_pressure mp_index.py "$dataset"
    run_pressure mp_bootstrap.py "$dataset" --workers 4
    run_pressure mp_outcomes.py "$dataset" --workers 4
    run_pressure mp_points.py "$dataset"
done
run_pressure mp_points.py check-flags
```

登记名依次为 `mixture-pressure-paths`、`mixture-pressure-index-<dataset>`、`mixture-pressure-bootstrap-<dataset>`、`mixture-pressure-outcomes-<dataset>`。位置以外的方案回执以及原读数位于 `$R/extension/mixture_pressure`。各复用 C++ 核的本轮缓存位于 `$R/tmp/mixture-pressure`。

## 只读接口

- [`mp_positions.read(fields)`](mp_positions.py) 返回位置回执和所需 NPY 数组。`loc` 的七列沿用 P35 布局，依次是研究号 0、P39 原位置、P39 风险号、CP31 标签号、P34 零基动作、`drop_fp`、`drop_both`。`cuts` 两列是风险闭上端和 CP31 实际标签。`state` 保留风险状态号，`t_bounds`、`cp_bounds` 均为开下端和闭上端。`rates` 是三库 `best24` 胜次。`p39_slots` 和 `p39_score` 连接 P39 原库内分组和三库联合分组。
- `slot` 把原位置映到路径，`owner` 取每条路径首次出现的 P43 行号。`line`、`mask`、`alternate` 按路径索引。`mask` 依次保存高风险与集中高风险两个大端位图。图像顺序为 VisA、MVTec、KSDD2，每库先正常校准再测试，`ends` 保存各段累计图数。`alternate` 标记原 B 为 5×5 的动作 7。在这些路径上，P35 的 `A5`、`A5m`、`A5_cal`、`A5_test` 都使用 3×3 替代，B 保持 5×5。
- [`mp_index.read_index(dataset, fields=None)`](mp_index.py) 返回索引回执和数组。`index` 每产品先列 24 项参考，再以路径为外轴、19 角色为内轴展开。产品码本按 `code00` 等命名。`score` 是路径 × 角色的库内分数分组，每个角色单独编号。`slots` 映入 19 角色的联合分组，`owners` 反查各联合组的首次出现路径。索引阶段逐产品逐位核对 P39 W 和 24 项参考分数。
- [`mp_bootstrap.boot.read(dataset)`](mp_bootstrap.py) 返回按产品组织的分组重抽表及 ROC 分母。VisA 与 MVTec 存以 `uint32` 打包的微小检出、误报、双倍 AUROC 分子，KSDD2 存 FP64 AP。每行首值对应原样，之后是 2,000 次配对重抽。
- [`mp_outcomes.read(dataset, names=mp_outcomes.NAMES)`](mp_outcomes.py) 验证分块后回映到路径。`observ`、`average` 最后一维顺序为微小检出、误报和 AUROC，KSDD2 使用最后一列 AP。`vs24`、`over`、`under` 是路径 × 角色 × 250 字节的重抽大端位图，依次表示角色同时胜 24 项、W 胜当前角色、当前角色胜 W。`facets` 是通过检出、误报、AUROC 和只失在误报的次数。读取后可对同一库位图逐位求交，例如 `vs24[:, 0] & over[:, 9] & over[:, 10] & over[:, 11]` 对应 W 同抽胜 24 项与 L/U/B。
- [`mp_points.read(dataset, fields=mp_points.NUMBERS)`](mp_points.py) 返回 P35 同口径的逐路径原样和单删数组。`observed` 的 13 项顺序见 `METRICS`。`productXX` 额外保存产品校准阈值。`against` 与 `against_delete` 的 +1 和 −1 分别代表 W 和当前角色严格胜出，0 表示平局或冲突。`single_delete` 和 `anchor_delete` 保存最差余量。新增 `drop_fp` 是每库单删后仍通过且少报至少 1 次，`strong` 再要求至少多检 2 次。`check_flags()` 读取两主库且回映到每个原位置，逐点核对 P39 两种全局标签。KSDD2 只参与 AP 比较。

## 小试

开发小试最多使用四核，真实证据小试放在 tmux 中。

```bash
"$PY" -B -m unittest -v test_mp_positions test_mp_index test_mp_paired
"$PY" -B -u test_mp_paired.py --prior
```

真实小试选择每种动作在过半集合中首尾各一例。它按每个产品核对 P39 W 及参考的 FP64 原分、产品校准阈值、13 项原读数、抽样 ROC 分母及全部 2,001 个抽样向量值。三库进一步核对 P39 W 的 24 个单项计数、八个联合字段及 2,000 位胜出掩码。全部 19 角色的大端掩码另用独立 NumPy 计算复核。小试中含两例 5×5 原路径，证据位于 `$R/tmp/mixture-pressure/prior-smoke.log`。

六点三库暂存链另验证各阶段写入、按路径读取及逐文件 `--verify`。复验日志位于 `$R/tmp/mixture-pressure/pipeline-smoke.log`。
