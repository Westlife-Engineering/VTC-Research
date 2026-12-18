# P26c　签收与配对重放

从 E006 目录加载 runtime.sh，在 extension/paired_replay 执行，长任务在 tmux 内运行。首次在签收完整后执行 `pr_run.py smoke` 及 `pr_run.py seal`，生成阶段去掉 `--verify`。已有证据复算如下。

```bash
replay_paired_cases() { "$PY" -B -u ../operations/control.py run "$@"; }
replay_paired_cases pr_run.py check
for dataset in VisA MVTec KSDD2; do
    replay_paired_cases pr_run.py "$dataset" --workers 8 --verify
    replay_paired_cases pr_stats.py "$dataset" --verify
done
replay_paired_cases pr_report.py --verify
export PYTHONPATH="$R/expert/isolated:$PYTHONPATH"
"$PY" -B charts.py --verify
```

计算签名见 `$R/extension/paired_replay/protocol.json`。原始矩阵和重抽分别由 `$R/control/paired-replay-raw-<库>-id`、`paired-replay-draw-<库>-id` 指向 `$R/runs/<run>`，独立复核中分别为 detail 下 raw 与 draw 各库。按 results/cases.csv 逐行对照原样位置。122 个端点中前 24 个为固定压缩对照，随后为 1,506 个 HP 行、1,488 个对应 BM 行。BM 编号和 HP 相同，涉及 I_12 的 18 个点空缺。原始位置和产品顺序均与父回放逐项核对。

- 原始目录 `answers.npz` 的 cal 和 test 按原始图序 × 3116 列，cuts 为产品 × 3116 列。accepted.json 含 ID 顺序摘要和列、产品顺序。重抽目录的 `batches/<起列>/draws.npy` 为 6 指标 × 2001 行 × 至多 192 列，每片 0 行均为原样，1 至 2000 为配对重抽。顺序为微小检出、误报、全体检出、宏 AUROC、宏 AP、同 5% 误报率的微小召回。summary.npy 为产品 × 10 指标 × 分片内列，只记录原样，含产品内 5% 插值计数。指标顺序见 panels 同名 json 的 spec.per_product。两种文件都按起列拼接。各库不可按抽样行号联合。
- `$R/extension/paired_replay/panels/<库>.npz` 的 values 为全部 3116 评分列 × 6 指标，products 为产品 × 3116 评分列 × 10 指标。positions 给 1506 行 W 在上面的列号。opponents 每行依次列出 24 个固定对照及 L、U、Bm 的列号，缺少 Bm 时填 −1。eligible 列出有 Bm 的 1488 个 HP 行号。全为零基。
- `estimate` 为 1506 × 28 × 6 × 5。第 28 比较对象 best24 为每次每指标重新取得的最严值，前 27 项顺序见 opponents。末轴为 W 减参照的原样差、配对差的分位数区间下上界、严格有利的抽样比例、绝对差至多 1e−14 的比例。误报取负差为有利。缺失对照为 NaN。`wins` 为 1506 × 28 × 3 的分库联合通过次数，末轴为原判据、排序差严格超过 1e−14、排序差至少 −1e−14。缺失填 −1。前两库的排序指 AUROC，KSDD2 指 AP。`transitions` 为产品 × 1506 × 前 27 个对照 × 真值（正常、微小、其余异常）× 报警（都不报、仅 W 报、仅对照报、都报），缺失为 −1。
- `band` 为 6 指标 × 3 族 × 2 列。各族为全部对 24、全部对对应的 L 与 U、可用的全部对 Bm。双侧 95% 共同半宽与有利方向的一侧 1−0.05/7 界。`common` 为 1506 × 28 × 6 × 3，含对应半宽、单侧界、转为较大有利的原差减单侧界。仅原判据的七项用来讨论这组单侧界，其他列随附以便复算。
- 控制顺序与每项的保持率见各库 retention.csv。原始分、差值与区间、报警相对变化和共同带见各库 quality、pair_*、alarms、bands。group 按原样分组，stable 为 12 种读法全过，spare 还在两库各留一检一报余量，stable26 为 stable 且至少过 26 次产品删除，deletion27 为 27 次均过。witness 保留预列五项、误报率诊断三个见证和按结果补充的各库最高、最小分库保持率最高的点。多个角色可在同一行重合。interval_counts 的 positive 表示有利方向区间下界为正，meets_rule 对 FP 和 AUROC 也接受零。
