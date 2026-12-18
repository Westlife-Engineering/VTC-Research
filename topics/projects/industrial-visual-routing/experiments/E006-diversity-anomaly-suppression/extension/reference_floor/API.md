# P27b 文件与复验

[设计](PLAN.md) · [解释](RESULTS.md) · [上轮重放](../risk_panorama/API.md)

## 定义

沿用 P27 的 12 个完整段中点。WP 是当前端点切换，BP 是同编号 WP 的正常均差变换。先取该图低档回答分，在视觉信号触发时加本产品正常参考留一图的高档与低档平均分差。具体信号、阈值和两端在签名设计的 `cases`。每库前 24 列是对照，依次还有 9 个静态端点、12 个 WP 和 12 个 BP。指标顺序为微小检出、误报、全异常检出、宏 AUROC、宏 AP、同 5% 误报率的微小召回。VisA、MVTec 的当臂微小检出须更多，误报不多、宏 AUROC 不低（差容忍 10⁻¹⁴）。KSDD2 以宏 AP 严格增加判定。保留 P27 的 2,000 次成对重抽读法。

1. [summary](results/summary.csv) 对 12 个 WP 等权。每库每种模式 24,000 个相关点次，固定模式重复原样。`pass24` 用当次每项最优对照，`fp_identity` 只固定原样误报最优者的身份，其余仍按当次最优。`original_identity` 固定每个指标的原样最优者。对原样并列者仍取当次最优。最小、中位、最大都是各个 WP 在 2,000 次中的次数。
2. [passes · gpu41](results/README.md#f3997) 保留每个臂，`fail_b` 是失败原因的互斥编码。1 为微小未多检，2 为误报过多，4 为 AUROC 低，多项相加。`fp_recovered` 仅统计更换误报对手后拿回的次数。`*_margin` 为分量领先幅度的均值，含误报方向反转。严格和同值次数按数值统计，单项与三项联合过线的严格性可能不同。[pair · gpu41](results/README.md#f3996) 比较 12 个 WP 与全部对照及对应 BP，逐项差均为当臂减比较对象。
3. [reference](results/reference.csv) 和 [leaders · gpu41](results/README.md#f3995) 给出各指标原样最优者是否仍在当次最优组。`price` 是固定原样对手与允许当次更换对手的平均差，按更难的方向记正。`credit` 把同次并列均分。
4. [cutoffs · gpu41](results/README.md#f3993) 用校准重抽、测试固定。阈值方向按 FP64 精确比较，各档微小和误报变化为相对原样的平均图数。`added`、`removed` 均取正。`net` 是前者减后者。
5. [attribution · gpu41](results/README.md#f3992) 对联合误报差进行分解。`all` 包含全部重抽，`only_fp` 仅误报落后，`recovered` 固定原误报对手后拿回。产品贡献使用整库当次误报最少的对手，并列均分。行 `ALL` 为全库和。令 $e_{ct}$ 为当臂相对原最优误报者的误报差，$c,t\in\{0,1\}$ 代表是否重抽校准、测试。前四项为 $e_{00}$、$e_{10}-e_{00}$、$e_{01}-e_{00}$、$e_{11}-e_{10}-e_{01}+e_{00}$。最后一项为联合重抽下原最优对手的误报减当次最少误报。正值增加过线难度。

## 证据

`$R/extension/reference_floor/protocol.json` 的设计签名为 `a22f3e983007ecbbe32e86f175131d3ae7048f213f0cecfce46076155a539690`。原始每库由 `$R/control/floor-<库>-id` 定位到 `$R/runs/<运行号>`。`accepted.json` 给出产品、列和 WP 顺序。`panel.npz` 含四个数组。`estimates` 为模式 × 六指标 × 抽样 × 列，`products` 为产品 × 模式 × 前三指标 × 抽样 × 列。模式顺序依次为固定、只校准、只测试、联合。抽样从 0 到 2,000，0 为原样。`cuts` 为产品 × 抽样 × 列，`gate` 为产品 × 微小或误报 × 低或高 × 抽样 × WP，后两者来自只重抽校准。每组 WP 高低档之和已同完整测试图重计互证。KSDD2 阈值和计数保留逐值档案，公开表中不作误报分解。

## 命令

在 E006 工作树中载入环境。长计算用 tmux 运行。原始登记先执行一次 `rf_run.py seal`，再按以下顺序去掉 `--verify`，记录见 `$XR/reference_floor`。两次校验使用同一份封存证据。

```bash
set -e
source runtime.sh
cd "$E6/extension/reference_floor"
run_rf() { "$PY" -B -u ../operations/control.py run "$@"; }
"$PY" -B -m unittest test_rf_attribution
run_rf rf_run.py check
for library in VisA MVTec KSDD2
do
  run_rf rf_run.py "$library" --verify
done
run_rf rf_report.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```
