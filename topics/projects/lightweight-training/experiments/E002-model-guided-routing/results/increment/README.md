# E002 增量证据

[研究判断](../../REPORT-INCREMENT.md) · [按问题找代码](../../INDEX-INCREMENT.md) · [开跑前的判据、失败与更正](../../INCREMENT.md) · [核验命令](../../RUNBOOK-INCREMENT.md)

[逐件查看外围证据、双参变化和 12 格](windows.html) · [查看原生报警和早退](compare.html)

## 先复核一个结果

1. 打开[可切换支持的差例页](compare.html)。不需要联网。两次只给一张正常图，R1、R2 是在相同待检工件上替换的两张参照。每次支持内，按对照查看救回、丢失、正常误报和有相反表现的产品。
2. 用 [W 的原始作答及分批门](w-native.csv) 找 `q16.pool` 和 `late24.avg64`，后缀 `.r2` 代表第二张正常支持。两者送入语言模型的视觉行均为88。先对比 `hits` 和 `fp`，再对比 `batch_hit10` 和 `batch_fp10`，最后看 [同题变化](w-answers.csv) 与 [主门变化](w-changes.csv)。同样的预算也可能让告警和位置朝相反方向变。
3. 要看最简候选，另读 [36份门参数](candidate-folds.csv)、[W 的代表件与全部早退差例](candidate-examples.csv) 和 [单图调用重放](candidate-traces.csv)。`audit_m` 来自另一份完整运行，早退时不会计算它。[候选程序](../../e002/inc_candidate.py) 有只用 Python 标准库的复核入口。报警分采用冻结的标准化参数和门，与上一步的原生分数分批标定分开。

## 按问题找表

| 问题 | 先看 | 配套检查 |
|---|---|---|
| 父实验的归因是否站得住 | [复算主表](history.csv)、[49件共同漏检和5件反向](disagreements.csv) | [张量差异](checkpoint.csv)、[更换16行](representatives.csv)、[残差](residual.csv)、[格内剂量](amplify-geometry.csv) |
| AD 删除比较行以后 | [比较入口与删行](ad.csv)、[保留一个块](slots.csv) | [支持与待检倒置](slot-order-main.csv)、[数值敏感性](ad-scoring.csv) |
| 谁在读哪一类参照 | [分读者](readers.csv)、[按需读取完整正常库](few.csv)、[换机位](camera-effects.csv) | [匹配窗口](window-qwen.csv)、[正常库来源](bank-source-effects.csv)、[换支持的四个因素](w-switch-effects.csv) |
| 外围携带了什么 | [固定 U 看传播](isolated-main.csv) · [恢复直接读取](restore-main.csv) · [转动方向](recipient-main.csv) | [报警门和胜率](calibration-main.csv) · [两条支持路径](path-main.csv) · [实答更改](path-changes.csv) |
| 把方向转给第三件正常件 | [来源差与对照](cast-main.csv) · [实际改答](cast-changes.csv) | [盲方向与几何](cast-geometry.csv) · [逐件反向](cast-examples.csv) |
| 原生能把外围变化写回 12 格吗 | [正反向判据](steer-decision.csv) · [同预算基准](steer-arms.csv) | [实答和报警变化](steer-changes.csv) · [干预强度](steer-geometry.csv) |
| 相同读取量下改变参照对应 | [来源变化](marginal-main.csv) · [判据](marginal-decision.csv) | [逐层核对](marginal-geometry.csv) |
| 隐藏两块以后还能分清吗 | [给定候选辨认来源](hidden-main.csv) · [逐件对照](hidden-examples.csv) | [只有几何意见不同才重判](two-gate-main.csv) · [反向变化](two-gate-changes.csv) |
| 外围信号可以在原生算出吗 | [传播强度](response-main.csv) · [谁影响其他窗口](influence-main.csv) | [共同变化](codrift-main.csv) · [子行互异](distinct-main.csv) · [逐件改变的坐标](distinct-examples.csv) |
| 原生能否保留同一关系 | [X](x-native.csv)、[Y](y-native.csv)、[W](w-native.csv)、[配对区间](paired.csv) | [盲坐标](x-blind.csv)、[全图搜索](x-search.csv)、[固定核心改外围](surround-effects.csv)、[外围影响方向](carrier-effects.csv) |
| 欠缺哪些具体类型信息 | [两菜单](label-rates.csv)、[反向件](label-disagreements.csv)、[组内差异](group-effects.csv) | [类间次序](ordinal.csv)、[文字分段](text-effects.csv)、[类名](wordswap-effects.csv)、[格间传递](intercell-effects.csv) |
| 外部几何和实答各贡献什么 | [组合分](w-geometry.csv)、[几何定位和两题](w-diagnosis.csv) | [几何单独使用](y-single-geometry.csv)、[同题定位变化](w-votes.csv)、[仅一次问答](w-one-screen.csv) |
| 到底省下多少 | [真实早退](w-cascade-screen.csv)、[完整延迟](latency-main.csv)、[配对区间](latency-ci.csv) | [76行回放](w-76-main.csv)、[条件路径](latency-paths.csv)、[支持建库](latency-hardware.csv) |
| 裁去视觉塔外窗 | [变长误差](crop-width.csv)、[定长补窗](x-pad-decision.csv) | [逐件变化](x-pad-flips.csv)、[微小件](x-pad-tiny.csv) |
| 采集混杂能否影响报警 | [可观察日期交叉](days-coverage.csv)、[远离标注的四角](outside-main.csv) | [对比度改动](gain-main.csv)、[同机位换角](corner-main.csv)、[支持平移](shift-decision.csv)、[触标窗与匹配窗](isolated-main.csv) |
| 异常第一图的响应来自哪里 | [普通行与比较入口](charge-main.csv) · [方向判据](charge-decision.csv) | [同类交叉](charge-blocks.csv) · [供受条件](charge-design-main.csv) |
| 视觉块和行内的细节 | [子块共享更新](bypass-decision.csv)、[视觉 MLP](mlp-decision.csv) | [正常子空间](subspace-design-decision.csv)、[保留行间关系](gram-input-decision.csv) |
| 同件不同问法能否共用修正 | [双向迁移](shared-primary.csv)、[折中方案](shared-mixture.csv) | [单项变化](shared-effects.csv)、[改量](shared-dose.csv)、[同题前向](shared-proposals.csv) |

## 分母、分数与可追溯性

- [工件池](populations.csv)按清单核验。P 在旧运行，R 在 P 上补实验。X、Y、W 分别含两、四、六批新工件。四组使用相同18个训练品类。每批每品10对。所有观察均属发现阶段。同一工件的两个支持结果不可当成独立工件。位置缺题和类型冲突适用各自分母。
- 原生表中 `n` 按工件对数，异常、正常各有 n 件。V 为异常侧，N 为正常侧。二元实答取首 token，选择题看严格单字母。末尾为 `-scoring` 的伴表保留无效、并列及解析敏感性。组合分和四票只改变外部决定。定位的四票只投具体象限。`both` 之类的字段应按所在表读作两问、两份菜单或两套支持，见[各段定义](../../REPORT-INCREMENT.md)。
- `m` 是 Yes 与 No 的对数概率之差。D 取同对 V 减 N，C 取两者均值。[逐品校正审计](products-audit.csv)保留曾误用总和的历史字段定位，引用[复算的逐品值](products.csv)。误报目标10%为主、5%为辅。分批门、合批门和冻结门分列，实得误报数需同时读。干预、事后挑选和反放错参只解释响应，不能当作候选的任务表现。
- [来源清单](manifest.json)以 `roots` 指定 gpu41 四个目录，`inputs` 储存上游表与校验记录的 SHA-256。`outputs` 以去掉扩展名的表名为键，附行数、摘要、关联运行。直接提取的表还标出 `source`。由多表推导的表按[导出函数](../../e002/inc_release.py)核对。图页由相同 CSV 生成。原预测、逐层证据和完整日志留在执行机各 Run。各运行记录的 `evidence` 指向文件清单与快照。
- [计时汇总](cost.csv)和[逐批派发](waves.csv)统计含失败尝试的 GPU 工人时间。单图延迟另在专门的热支持计时中测量，不能由总算时反推。
