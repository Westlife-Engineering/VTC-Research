# 六组训练扩充实验的独立复核

2026-12-28 · gpu41 · Tier 3 内的只读 CPU 复算 · 基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加本次工作树增量。[主协议](../PLAN.md) · [端点表](../results/scale_endpoints.csv) · [实测报告](../REPORT.md)。计数与配对结果为 local-measurement，解释与外推边界为 workspace-inference。

**结论 · verified**　六组账本重新导出的 172 行与发布表逐字节相同。独立读取 138 个候选的固定训练题与选步预测、85 个主协议复查及 8 个补充复查的预测，未发现选步、对照、分母或配对错接。旧题损失降低的 29 条路径中，18 条复查损失上升。下列有关 576 步产品构成、选步回退及轮换效果的解释经修订后已回查。

## 统计与复用

[六组账本、选步及复查摘要](SCALE-ENDPOINTS.md#六组正式端点联合验收)按研究、网络、后缀、步数连接。每条路径复核选步组三问 CE 最低点，同分取早。首固定步指原协议预定的首个固定复查步，始终与本路径父项相比。表中 CE 降低均指严格下降。

|研究|父项 → 首固定步|路径数|选父项 / 末点|训练 CE 降低|其中复查 CE 上升|全部路径中复查 CE 降低|
|---|---:|---:|---:|---:|---:|---:|
|DScale3|384 → 576|6|3 / 3|2|2|0|
|DScale4|384 → 576|8|3 / 5|5|5|0|
|DScale5|672 → 1,056|6|0 / 2|6|0|6|
|DScale7|384 → 576|8|3 / 4|8|6|2|
|DScale8|384 → 576|8|5 / 3|4|4|0|
|DScale9|384 → 672|4|0 / 0|4|1|3|
|合计| |40|14 / 17|29|18|11|

- 40 个父项位置、68 个固定步、11 个仅因入选而复查的位置，另 53 个位置复查为空。按各组内文件摘要分别去重后相加为 146 个候选和 93 个复查，跨组再去重为 **138、85**，用 Run ID 去重结果相同。DScale5 的父项复用 DScale3 新件的 672 步。DScale4、7、9 与 DScale3 复用两网的 384 步父项。六组后缀训练合计 9.37901 GPU·h，未含父项与回放成本。
- 余下 9 条选中间步。复查 CE 降低的 11 条中 8 条可见召回下降。固定训练面板只有 192 件旧题，路径共享父项与工件，不能据这些频数估算独立试验的过拟合概率。DScale5c 的两次 960 步重放补测与 DScale5e 的六次权重平均单列，未加入 85 个主协议复查。

## 实质复核与修订

- **配对条件 · verified**　[DScale11 的旧解释](EXPANSION-CONTRAST.md#配对条件更正)和 [DScale8](RATE-SCALE-RESULTS.md)曾把末段产品构成差异提前到 576 步。逐位核对 [new 与 replay 清单](SCALE-FORK.md)。前 1,536 个位置的产品、可见性和三题题面、选项相同，机位改变 160 处，类型和方位语义真值分别改变 142、303 处。最后 768 个位置才有 299 处产品不同。576 步的差不能归因于产品可见率配比改变。
- **学习率 · verified**　[DScale8c 的 294 行](../results/rate_scale_interaction_comparisons.csv)及 [DScale8 的 756 行](../results/rate_scale_recheck_comparisons.csv)复算一致。576 步的 CE 先算新件减重放，再算高率减原率。MLP-512 为 +.0537 [−.0037,.1141]，Transformer-320 为 −.0317 [−.0863,.0282]，后者减前者为 −.0854 [−.1562,−.0139]。学习率覆盖前缀和后缀，两网单独的交互区间均含零。高率下新件相对重放的可见三问全对少 33、16 件是固定 576 步结果，原文紧接各选结果容易混读。按各自选步则少 12、0 件，Transformer 两臂共用同一 384 步父项。已核对修订后的步数标识。
- **同时带 · verified**　[DScale11 主表](../results/expansion_primary.csv)和[辅助表](../results/expansion_exploratory.csv)共 20 + 520 行。按每次重抽中 20 个主差值相对各自点估计的最大绝对偏差，取 95% 分位，共同半宽 .0834428694。仅 MLP-512 的新件减重放全带在零以上，+.09898 [.01554,.18242]。无一全带在零以下。只覆盖 576 步这 20 个 CE 比较，不能推断所有扩充都无效。
- **同图轮换 · verified**　[主表 1,755 行](../results/view_recheck_comparisons.csv)及[步数差](ROTATION-TIME.md)的可见三问与去空双属性交互已核对。原报告的“结构排名反转”容易被理解为绝对成绩反转。三问全对率的正反轮换均值上，Transformer 减 MLP 在 576、672 步分别为 −.17、−2.08 个百分点。先扣除各自重放，差才从 +4.34 变为 −2.43，变化 −6.77 [−10.94,−2.95] 个百分点。已回查改为相对增量变号的表述。此为事后分析。
- **长轨迹 · verified**　[DScale5](LARGE-RESULTS.md)的[主复查](../results/large_recheck_comparisons.csv)、[共同 960 步](../results/large_horizon_comparisons.csv)、[末三次平均](../results/large_average_comparisons.csv)分别核对 1,071、54、144 行。1,056 步的两种换机位路径各有 8,448 张待检图，逐位核对只有 768 个正常位置换新工件。新正常件减换机位的复查 CE 为 −.0189、−.0076，区间均含零，可见三问全对分别改对 / 改错 5 / 8、10 / 16。960 步共同对照来自选步曲线。权重平均相对末点的六组 CE 均降，四个区间不含零，换为各选对照则只有 MLP-512 重放的区间不含零。另验 [DScale5f](LATE-PREDICTIONS.md) 六组候选概率半数收益余量均为正，以及 [DScale5g](NORMAL-TRANSFER.md) 的 108 件共同漏报对 MLP 可见性题 CE 改善贡献 .0569，总改善 .0565，实际召回从 173 降到 169 件。

## 结构核验及复算范围

- [A6 选步与复查](SELECTION-DATA.md)各 576 件，合并 1,152 个互异工件和 RGB 摘要。两组待检工件未进入所查的原序前缀、三份 scale、三份 large 和两份 balance 训练清单的查询或支持。固定 192 件与原序前 192 件一致。每题待检 64、参考 16 个视觉token，使用已见产品与训练域题面。复查可见 288 件、正常与当前视角不可见各 144 件。
- 由六组 `sources.csv` 定位 [Run 登记](../results/runs.jsonl)和 `$LT_ROOT/runs/<run>/`。核对配置、来源、证据、预测、布局文件摘要与结果中的权重摘要，模型和数据修订同 [PLAN](../PLAN.md)。独立脚本按工件、视角、支持、路由、题号、提示摘要、菜单及真值对齐 `pred.jsonl`。由候选 logits 重算自然对数 CE，按保存的首符号计算实际答对与报警。未加载权重、重跑模型或重新解码词表。
- 按产品名排序，以 NumPy `default_rng(20261228)` 对 24 种产品做 2,000 次等概率多项式重抽。按产品累积同件差与子集分母，逐次相除，取 2.5% 与 97.5% 分位。AUROC 按重抽后正负例频数计胜，平局半胜。数值绝对差小于 10⁻¹²，计数完全相符。除明确标出的同时带外均为逐项区间。旧预案的 `unverified` 反映当时状态，实际验收以对应结果页和摘要为准。

[六组导出命令](SCALE-ENDPOINTS.md#六组正式端点联合验收)在本次核验中使用 CPU 54–55、单次外层超时 525 秒，输出至隔离临时目录。端点表 SHA-256 为 `c680194ca0df1bc6b2824513759309a931b5c57a6ca416b7f5205397e7f9d0c0`，双率交互表为 `274c1db89c49faafb70262ebf78ebcb7ce2595ab8baeca49c3866402abe798e9`。下列两组清单摘要分别锁定原始评分目录及本机临时复算脚本和日志。临时文件随清理失效，正式证据保留在各组结果页。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$LT_ROOT/tmp/scale-release-independent-1312"
(cd "$LT_ROOT/scores" && sha256sum dscale{3,4,5,7,8,9}-{select,recheck}-20*/summary.json dscale{8c,11,5c,5e,5f}-20*/summary.json rotation-time-20*/summary.json) | sha256sum
# 46badfff5c2d983da78888e3c4993acb1f092d886c635cc2edf8557361965b7f
(cd "$TMPDIR" && sha256sum audit.py check_selection.py raw.py recheck.py check_selection.log recheck.log) | sha256sum
# 23c40dae794288a1418dab8612efc2632c7ef0e39bf9d4dbcf64f6e37357a821
timeout 525s taskset -c 54-55 "$LT_PY" -B "$TMPDIR/check_selection.py"
timeout 525s taskset -c 54-55 "$LT_PY" -B "$TMPDIR/recheck.py"
```
