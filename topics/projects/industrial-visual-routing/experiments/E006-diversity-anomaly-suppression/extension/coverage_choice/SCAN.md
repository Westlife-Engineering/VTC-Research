# P52 固定阈值和按图选择

从 P47 签收表读取 CP31 和风险。将逐图 z 映到 43 个实测门确定的区间左端点。第一段以 −10⁹ 表示，低于每个原始 z。另置 +∞ 包含始终低档的对照。所有 45 个门都与原始 FP64 分数逐图比较分支。每个有限阈值单独解读。两个保留状态之间没有扫全断点。窄档不提供连续性证据。

根据 [特征](FEATURES.md) 完成 P16 正常图 876 行整体分位和选择。对每张校准和测试图计算特征与阈值关系，生成 126 个 U 的列，逐列只用一个原始 FP64 分数。两个固定端点对照保持 P47 源列。原样检出、误报和秩以每一个低档、集中、分散三元组重做正常校准，归并、等误报和产品删除沿用 P34。逐项核回 P47 两个低档 × 两个固定 U × 8 个 CP31 门 × 13 个风险 × 45 个门的 18,720 个对应位置。核回原生决策、十位条件、完整位置和每条完整原分读数。每份 P47 来源按风险实测轴直接查找。

在独立工作树执行。长任务使用 tmux。特征提取的同名复验先完成。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/coverage_choice"
control=../operations/control.py
"$PY" -B -u "$control" run test_cc.py
"$PY" -B -u "$control" run test_cc.py --example
"$PY" -B -u "$control" run cc_run.py seal
"$PY" -B -u "$control" run cc_run.py run --workers 10
"$PY" -B -u "$control" run cc_run.py run --workers 10 --verify
~~~

`$R/control/coverage-choice-id` 指向 `$R/runs/` 内的原始扫描，`$R/extension/coverage_choice` 有特征、协议、汇总和日志。CPU 扫描调用 P47 的参数独立副本，所以过程日志中仍有 P47 前缀。以运行标识、完整签名和 45 个门为准。`cc_run.open_grid()` 返回运行目录、签收和映射表。`cc_run.read(grid, (key, 0, 8))` 读取一条风险的 8×256×45 个位置。`change` 为分段起点，平铺次序 (u × 256 + line) × 45 + state。`decisions` 低 24 位为原判据，`conditions` 低十位与轻表 all12 到 drop_both 对应。`u/line/state` 列给出完整位置。动作序号 255 合法。风险门为全体共用，笛卡尔积不剔除重复分位。
