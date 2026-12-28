# N3 · 分开训练图像级报警和局部方位

2026-12-28 · gpu41 · Tier 3 · 训练前设计，workspace-inference。[N2](VISIBILITY-READOUT.md) · [X6](RANK-TRANSPORT.md) · [W1](SPATIAL-READOUT.md) · [配置](../configs/n3-64.json) · [实现](../lt/signal_split.py) · [测试](../tests/test_signal_split.py)

## 动机

只把原有相对偏离分数换到另一个位置，对实际回答的影响有限。改变全图中位数和尺度却同时改变定位回答和报警。W1 的四象限偏好去掉了共同偏移，但仅在有视觉token 的象限写入对应分量。各象限入选数量、非线性和投影会使整图更新有非零均值。假设把局部写入后的平均向量移除，可以保留选区差异而减少对报警尺度的干扰。即使均值确实为零，文字端对不同位置的权重仍不相等，必须用真实答题检验。

## 两种输入

所有实验从 A2-original 第 192 步的同一 MLP 起步，保持其冻结，只使用 W1 相同的两个新分支。每件按原位置读取 wide 64 个待检视觉token 和正常参考 16 个视觉token。仅读一张正常参考。统一使用 tune 384 件、原序三单问、8 件一步、学习率 .001、48 步，48 步权重测 dev1/dev2 B4 四题。输入投影和初始化一致。被遮蔽的输入没有有效标签通路，不能声称实际自由度完全相同。报警读出额外用 route 的可见性监督，方向读出用 route 可见件象限，记录两者的标签成本。

- 图级项为 8 维，经 128 隐层产生 3584 维更新。constant 将 8 项都定为零，仍留可训练偏置。peak 用 [N2](VISIBILITY-READOUT.md) 的单变量逻辑回归概率 p，将 2p−1 同值广播。shape 用同协议十维读出替代 peak。level 对原 map 的 8 项分别求所选位置均值，map 保持原位分数，只对这一个对照允许位置依赖。
- 方向项用 W1 的 shape_q、固定四维偏好和局部写入，4→64→3584。off 遮蔽全部方向输入和输出。local 保持原始 W1。center 在 FP32 输出投影后、与图级项相加及取 BF16 前，减去 64 个待检视觉token 更新的未加权平均。通过绑定本次模型实例的钩子实现，训练及推理一致，保存的架构名包含具体方案。中心化不改变任意两位置的方向残差之差，且不改变冻结主干。原始输入、视觉塔、选点、题面均不读门控输出。

## 决定依据和反证

主四臂 constant_off、constant_center、peak_off、peak_center。固定一项改变另一项，分别看原始定位、去空定位、三问全对、可见检测分差和两组阴性报警。两项交互按各自变化之差记录。原激活 peak_local 对照中心化，level_center 与 map_center 对照分数空间安排，shape_center 对照 peak_center 用更复杂读出。W2-unit 仅作已完成的同配置辅助端点，需复验共同权重和输入。禁止把图级峰值称作新信息，原 map 已含峰值。比较的是传递方式及可见性标注的影响。

有明确反应时固定权重做 off 和轴交换，核验原方向偏好与被换方向。如果只能提高报警，转入 B1、480 正常件校准及同题异图图对验证。如果类型是剩余瓶颈，再测试与经控制的 B6p 输入联合。小预算及新产品迁移保持未测。

## CPU 复验

local-measurement。实验目录 `source env.sh`，`N3_CACHE_TEST=1 timeout 300 taskset -c 20-23 "$LT_PY" -B -m unittest discover -s tests -p test_signal_split.py -v`。5 项通过，含 4 件真实 tune 缓存、八种输入的零更新恒等、非零梯度、随机非零投影重载、方向均值、无效组合拒绝。日志 `$LT_ROOT/logs/n3-tests1.log`。
