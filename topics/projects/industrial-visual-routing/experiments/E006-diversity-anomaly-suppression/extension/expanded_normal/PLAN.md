# P16　补齐同产品整图留一的正常参考读出

2026-12-17 北京时间，Tier 3。沿用 E006 锁定的 Qwen 2.5-VL 7B、672² 预处理、位置、BF16 SDPA、FP32 选格与首回答位 log-softmax。每个有效新增端点各自作一次 192 行 B1 prefill 和 decode，保留选格次序、升序入模位置、生成 token、yes/no 与 Python 浮点数差。相同选中集合逐回答核对，保留独立实测。

## 数据与分支

- 28 个产品，原冻结正常库共 876 张。查询图的 576 merger 行及各层 2,304 patch 行从同产品库全部移除，首模板为余库第一图。无跨产品取邻居。固定训练来源的正常参考，与开发、正式校准和测试的查询图、组、原文件及像素内容按冻结记录查交集。
- 原矩阵除完整输入 D 的 58 项，加追加网格 155 项。P1 的 22 项原始回答按选格轨迹和四张原始图核对后复用。其余 191 项各自实测。P5 已签收的 12 项附到相同图键，核对父回执、输入、余库和得分。总列数 225。
- A4 从余库单位 merger 行以归档的 CPU FP32 PCA 重拟均值及前 256 个方向。先验最小余库为 6,336 行，维度为 3,584；现场核对实际谱、正交性及五档残差。A5 对每张余库成员在该余库再次整图留一，依原窗口均值、总体标准差和方差地板计算；最短内层邻居池为 5,760 行。保存 PCA、内层留一、窗口统计、近邻行序、距离及准备输入的校验。
- MVTec toothbrush 外层整图留出后仅余 11 张，I_12 需 12 张不同正常图。该列有 12 张明确缺失，保留实际未缺的其他列。合并 FP64 回答得分的缺失值仅在这 12 格为 NaN，原始索引附原因。
- 首个小试分片用 toothbrush 库序前两张。首图验证模板替换并以全新输入倒序独立复跑 190 个新端点，第二张验证保留原首模板。小试签收后才登记剩余 874 张。每个产品库序首张都隔离重建输入、特征与选格后倒序重跑。完整计划共 167,304 个有效新增读出和 5,347 个额外倒序读出。两张小试记录在完整签收中引用原始回执。

## D1 数值差异

[正常库几何复核](../scales/d1_check/FINDINGS.md)提示，个别图的近邻和残差排序对矩阵计算敏感。876 张均在正常留一流程获取实际 FP32 Gram、1024 近邻中前 20 行及其距离、同设备同顺序重算的 k=5、10 残差距离。`evidence.d1` 按小端打包，行号为去掉完整查询图后的零基余库索引。每个矩阵保留 SHA-256 和可还原的数值。签收时核对 Gram 哈希、距离首列、并列次序、取值与余库范围，在 CPU 上从这些数组及原始 A⁰ 复原 ST 与两条 D1 的全部 192 个选择及残差回退计数。独立测量中再对照匹配图对。附加诊断不改变推理输入。

## 当前主机复验

在 gpu41 的 `~/VTC-Research-routing-E006` 执行。静态复验仅使用 CPU，读取历史归档和已签回执。实际运行记录由注册器写入 `.tmp/e006/runs`，P16 队列和运行附件在 `.tmp/e006/extension/expanded_normal`。活动队列交给当前控制器，失去心跳时终止该队列绑定的进程。重试沿用原任务指纹和逐图回执，保留失败记录。已完成的键不会再次入队。

```bash
cd ~/VTC-Research-routing-E006
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension"
"$PY" -B operations/control.py run expanded_normal/en_plan.py static
"$PY" -B operations/control.py run expanded_normal/en_process.py parents
"$PY" -B -m unittest discover -s expanded_normal -p 'test_*.py' -v
```

以下是待审查执行的命令。P10 的 `wide-smoke` 和 `wide-dev` 签收，所有 P10 进程退出、待办清空且失败已解决后才允许封存及登记。历史非零退出逐个追溯任务、失败记录、相同任务指纹及已签收替代分片。长命令各自使用 tmux 会话，日志留在 P16 附件目录。先完成 pilot 的签收再进入 full。

```bash
"$PY" -B operations/control.py run expanded_normal/en_plan.py seal
"$PY" -B operations/control.py watch expanded_normal
"$PY" -B operations/control.py run expanded_normal/en_process.py submit pilot
"$PY" -B operations/control.py run expanded_normal/en_process.py accept pilot
"$PY" -B operations/control.py run expanded_normal/en_process.py submit full
"$PY" -B operations/control.py run expanded_normal/en_process.py accept full
"$PY" -B operations/control.py run expanded_normal/en_process.py finish
"$PY" -B operations/control.py run expanded_normal/en_process.py verify pilot
"$PY" -B operations/control.py run expanded_normal/en_process.py verify full
```

状态检查用当前控制器的 `check expanded_normal`。已读档的失败可经 `operations/control.py run expanded_normal/en_process.py retry JOB.json` 按同一配置恢复。正常参考读出属于开发证据。后续可统一分析逐产品偏移与覆盖，本轮签收直接记录全部逐图回答和缺失位置。

## 封存前复核草案

- 证据与可比性。已用原归档校验器复验原始实验、追加网格、P1 与 P5。CPU 逐条校验 29,784 条复用回答的签收索引与 FP64 表；跨复用集合有 93 条额外同选集回答，完整回答和入模轨迹字段逐项一致。
- 数据与数值。对真实 toothbrush 首图的 6,336 × 3,584 余库做 CPU A4、A5 数值检查，五个 PCA 残差档与三种内层窗口均产出，PCA 正交误差约为 1.79 × 10⁻⁶。日志位于 `.tmp/e006/extension/expanded_normal/cpu-short-bank.log`。这是 CPU 特征验证，P16 的 192 行语言读出仍待小试。
- 结构。通过 9 项 CPU 测试，检查 11 和 31 张余库的 213 列注册与原轨迹、实际缺失、签收拒绝错误排除和倒序回执、失败后原指纹和正常任务重放去重，以及 P10 历史失败的精确替代签收。当前复核为实现者自查，封存待研究负责人复核。
