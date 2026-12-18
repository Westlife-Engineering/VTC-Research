# P25 有向切换的统计口径

仅执行 [P25 原计划](PLAN.md) 第 3 项，用原有回答复算 [P23](../gate_limits/PLAN.md) 的五个信号。此次收尾没有追加信号、λ、模型调用或新的分支。对角线 86 项在静态表逐项报告。有向对按低风险端、再按高风险端遍历，去掉同名。λ=0 仅有 ZO。低高端同属同一抑制和覆盖状态才归入单改 λ。其余分同 λ 改状态、两者同时变化。旧端点为 λ=2、4、8。超出原区间指小于 2 或大于 8，另有在区间内补测的 λ。

每条线按 P23 的 P4、MS0740、MS0165、MS0924、mean4 之一，取全部 16,399 张校准和测试图的 FP64 风险并集，尾部加正无穷。阈值 t 满足风险 ≥ t 时用高端。用原 [P26 原生阶梯及联合判据](../host_frontier/API.md) 读回全部 7,310 × 5 × 16,400 个位置，原生两端逐列核回静态。每库按产品重校准，KSDD2 近同分用整数 AP，判据与容差沿用 P23。对原分通过 24 项的位置逐一对称删除两主库中任一产品。对照和候选都删除同一个产品，余下的产品重算各自汇总。启用既有重读、两检一报余量、等误报插值的诊断输出，保留分别及同时通过的分母。旧端点的 210 个异名有向对按五个信号逐项核回历史对照胜次数、通过状态、区间计数、全部胜出位置的指标、读法及删除余量。

代表点按**每信号**分别取原分、27 次删除全过、各自限仅切 λ、原分且两个 λ 都超出旧区间、以及读法余量与同误报及 27 次删除全过的最长有限区间中点。每类至多一个，按方向号再按左端排序破同分。重合位置合并并注明入选条件。最多 30 处，使用既有 2,000 次配对重校准。未通过的方向及区间均可查，切换候选未与不同协议的三动作方案合并排名。

## 读回

在 E006 实验目录载入 `runtime.sh` 后，进入 `extension/residual_scale`。全部使用 CPU。复算命令如下，初次生成在 check 后用 `rs_switch.py seal` 固定统计程序，并对 score 和 report 去掉 `--verify`。

~~~bash
"$PY" -B -u ../operations/control.py run test_rs_switch.py
"$PY" -B -u ../operations/control.py run rs_switch.py check
"$PY" -B -u ../operations/control.py run rs_switch.py score --workers 10 --verify
"$PY" -B -u ../operations/control.py run rs_switch.py report --verify
~~~

- [方向 · gpu41](results/README.md#f4074)、[总表](results/switch/totals.csv)、[分组 · gpu41](results/README.md#f4085)、[按产品剔除](results/switch/products.csv)和[代表点](results/switch/representatives.csv)。`lines_*.csv` 逐条列出通过数、区间数、最宽段、反向及单对照胜次。`intervals_*.csv` 给出全 24 项过线和各加严条件的全部连续区间。表中 `previous` 为原 12 个对照，`all12` 为全部 12 种读法。`old` 为 P26 方向号，未出现时用 −1。`value` 中的剂量对按低端、高端排序。阈值左开右闭。无通过区间时宽度为 0。
- 原始证据保存在 `$R/extension/residual_scale/switch/`。`spec.json` 绑定程序，`accepted.json` 绑定六份原分和每个分片，`summary.json` 绑定上述表。`axes.npz` 中信号名对应联合轴，信号名后加下划线和库名为原生轴，库名加 `_static` 为按 86 个端点和 24 个对照排列的静态读数。每个信号 77 个压缩分片，行顺序见 `directions.csv`。分片文件名为首行的零起始编号。`native_<库>_counts/rank` 与 P26 的原生计数和排序字段一致，库级与联合游程 `_first/_values` 亦同。其余采用 P26 的 panels 格式，`segments` 与 `line` 用方向表全局编号。面板次序在 `spec.json`。命令会重新打开原始分数、阈值、图序与旧来源，复验时逐分片逐字节比较。
