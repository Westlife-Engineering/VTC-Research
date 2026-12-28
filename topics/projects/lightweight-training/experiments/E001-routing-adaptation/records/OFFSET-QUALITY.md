# A6d · 哪个分量在帮助回答

2026-12-28 · gpu41 · [偏移和输入核验](FIT-OFFSET.md) · [实现](../lt/offset_intervention.py) · [16 个待检视觉token](../configs/a6d-16.json) · [64 个待检视觉token](../configs/a6d-64.json)。沿用 A1 的四个 96 步端点，不参考选步集。主张范围为已反复使用的两个开发组、首参考、原序 B4、单种子。以下为模型答题前约定。

## 对照

在 8 格中比较共享、图像特有均值、同图空间变化三个分量。每个分量在另外两个分量都关闭时单独加入、都打开时单独移除，再算另外两项四种开关下的平均增量。用三因素 Shapley 值分摊完整更新相对关闭的总变化，三项之和必须恢复实际总差。这个分摊对插入次序取平均，不能识别训练时的因果中介。弱分量也可能通过交互决定回答。

1. 主读 64 档 wide，Transformer 相对参数相近的 MLP-512。先比完整减去掉共享，再比仅共享减关闭。主要结果为全体工件三项菜单 CE 和可见三问全对，逐题保留同一件改对、改错。**workspace-inference**　若 Transformer 确实更多依赖共享偏移，它对前一项干预的质量变化应更大。若只在与空间变化共同出现时有效，单一偏移未必能复现。
2. 对三问、可见性排序、正常和不可见误报、实际定位与类型、去空双属性唯一等逐项解释。去空并列计错。比较同图空间变化对双属性是否有帮助。复查 16 档、DIV 和另外两级宽度。每项都在相同视觉token 预算上成对，不能从跨预算终点差推算加速。
3. 按产品重抽 2,000 次，每次保留同一批工件的所有开关状态和网络。固定种子 20261228。若排序分数的重抽成本高，另报组内点估计并保持独立分母。同件计数、主交互与重复开发题的限制并列，各次不视为独立确证。先核对完整与关闭臂能否精确恢复 VS1、VS3 的原始答案和选项分数，再解释干预。
4. 模板固定在预热混合路由。换预算与部署路由后，图像特有均值还可能包含路由带来的整体偏移。同图空间变化也含内容和尺度，不能当成纯粹的位置编码。若支持共享效应，下一步用不同训练端点间的交换区分通用校准和网络特有偏移。

## CPU 预检

实验目录执行 `source env.sh` 后运行 `A6D_CPU=1 timeout 290 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p test_offset_intervention.py -v`。三项通过，包括实际 16 份配置及模板、原始权重重载、合成 FP32/BF16 八格和恒等检查。真实视觉输入的独立复查见[模板记录](FIT-OFFSET.md)。

### 评分实现与历史端点预验

[质量复算](../lt/offset_quality.py)在[输入审计](../lt/fit_offset.py)后，另查逐题预测文件摘要、首符号解码和菜单、位置与各视觉token 数。要求 A6d 的 none、native 两臂与 VS1、VS3 对应臂的首符号 ID、答案、输入长度、菜单顺序和所有分数逐题相同。四问全部校验，前三问用于结果。invalid 为三问中非法答案总数及其每件均值。可见性 AUROC 一并按产品重抽。

表内 shared、object、spatial 的掩码权重依次为 1、2、4，add_N 是在已有掩码 N 上打开该分量，full 是完整减关闭。mean 是四种背景下的增量等权平均，shapley 对空与另外两项全有的背景各给 1/3，两种单项背景各给 1/6。主对照 shared 的 add_6 与 add_0。交互一律减去 m512 的同一配对增量。回答分数越大越好，CE 与阴性报警则越小越好。

**local-measurement**　执行 `taskset -c 12-15 timeout 225 "$LT_PY" -B -m unittest discover -s tests -p test_offset_quality.py -v`，三项合成测试通过，包含三阶交互的分摊、历史分数偏移的拒绝和全部表项配对核对。历史预验用 `taskset -c 12-15 timeout 1400 "$LT_PY" -B -m lt.offset_quality --audit "$LT_ROOT/scores/a6-fit-offset-preflight/summary.json" --out "$OUT" --preflight`，通过 10 份历史作业及两组清单。OUT 为 `$LT_ROOT/scores/offset-quality-pre-20261228T063640Z-gpu41-2d016933-d1b5-41e1-b164-e47c6da9f243`，summary.json SHA-256 为 `33c371253184c4019b5da573454de1d74f0703802e1da2db68107a3b48b64039`。
