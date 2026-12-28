# A3 · 同预算下，专训 wide 能否超过共享训练

2026-12-28 · gpu41 · Tier 3 CPU。[预设](MATCHED-SPECIALIZATION.md) · [训练配置](../configs/a3.json) · [核验](../lt/specialization.py) · [测试](../tests/test_specialization.py)。新增 A3 训练与部署尚未核验。

## 优先读数

**workspace-inference**　逐一看待检视觉token 16、64 的训练部署同预算格子，正常参考固定 16。每档先筛 effects.csv 的 `kind=specialize, route=wide`，按 `panel=dev1,dev2` 分读再查 `pooled`。差值都按字段中前者减后者。

1. `wide-mixed` 比较仅训 wide 与 Global、DIV、均值轮换。`wide-wideMix` 的共享组用 wide 替换 Global，DIV 和均值的工件分配不变。若仅第一项有优势，`kind=swap_global` 的 wideMix−mixed 可检查共享训练加入 wide 后补回多少。仍有不同路由曝光次数和被替换的训练内容两种影响。
2. `kind=route_interaction` 的 `route=wide-div` 是前述训练差在 wide 部署减去在 DIV 部署的差。同看 `train=wide-div` 双专项的交互，并到 `other_specialist` 查 DIV、均值、Global 自己部署的专训结果。专训若只是普遍改善两路，对角优势不足以支持各自保留权重。
3. `train_budget` 在固定部署下比较 16 训减 64 训，`deploy_budget` 在固定权重下比较 16 部署减 64 部署。`budget_interaction` 是前一差值在 16 部署减去在 64 部署的差。正值支持训练预算与部署预算匹配的相对优势，仍需检查两档各自的绝对差。

优先看可见组真实首符号三问全对 `singles` 与去空唯一属性联合 `joint_strict`。前者要求可见性、类型与位置均答对。后者在所有可见件分别屏蔽无缺陷后要求真类型与真位置都唯一最高，另列菜单顺序解并列 `joint_concrete` 和两题并列均分乘积 `joint_fractional`。同时看真值对最强其他具体项的 `type_margin, loc_margin`、最强具体项对空项的 `type_score, loc_score`，以及实际点名率。可见、正常与不可见三组分开列报警和 Yes−No 分差。可见性 AUROC 对正常、不可见、合并阴性分别重算，同分计半。

singles.csv 按每对设置报告三问救丢。若两臂都已唯一辨对具体类型和位置，`both_unique` 统计此类救丢。仅三问获胜方唯一双对的归入 `unique_switch`。余下可能涉及并列或另一方独有的具体偏好。`only_vis` 统计两臂实际属性题都已答对的救丢，和前面两类有重叠。误报代价、双序与同菜单换图仍需独立检验。

## 证据范围

以 5 份 A2 训练和 7 份 A3 训练构成 12 个权重。读取已登记的 9 份 A2 评估及新增 15 份。每份训练核对同一初始 m512 张量、AdamW 参数、末步张量、3,072 件分层序列、每步 8 件、384 步、单支持、三问与逐件序号、打包长度和每步 CE。相同工件同路同预算核选点与向量摘要。训练日志未存逐题 M-RoPE，部署逐题重建。单路每路 3,072 件，轮换每路 1,024 件。训练时长记录在 summary.json，包含训练实现的开销，未作独立计时。

部署 dev1/dev2 原序 B4。核对权重、题面与选项、首符号、位置、参考图、视觉token 个数、来源和内容。均值路由逐格验证完整分箱。A2 原预测中的 Full 256 仅核对完整性。levels.csv 收录每个部署预算下的四路读数，共 96 格。effects.csv 给同图配对差，`up,down` 对二元直接对照为进入与退出数，对连续量和交互表示逐件差值正负数。产品整块重抽，保留各产品全部入组工件，每次重算 AUROC 和对比，取 95% 百分位区间。已看过的两组开发工件、单种子、多项相关比较，区间不含跨训练随机性。跨零不足以宣称等价。

## 已有 A2 对照

**local-measurement**　核对 [A2 常规](../results/exposure_cross.csv) 与 [低预算](../results/exposure_low.csv) 的 9 份登记评估、5 份训练。36 个部署格在两组的 720 个汇总值一致。以 [wide](../results/runs/20261228T005111Z-gpu41-f39fd0feb4e649469da6096d5e070410.json) 减 [mixed](../results/runs/20261228T005111Z-gpu41-7412045ef7f14a33941499020e7843fa.json) 为例，均训练 64，部署 wide 64。原证据在 `$LT_ROOT/runs/<登记 ID>/`，配置见 [A2 训练](../configs/a2-controls.json) 和 [评估](../configs/a2-cross.json)。按产品重抽 2,000 次，种子 20261228。

- dev1 可见件三问救 5 丢 5，dev2 救 2 丢 1。合并 192 件净增 .52 个百分点 [−3.65,4.17]，其中两臂去空后都唯一双对的工件仍有救 3 丢 4。去空唯一双对本身救 7 丢 6，差 .52 个百分点 [−3.13,3.65]。
- 正常与不可见各 96 件，均少报 3 件。可见对合并阴性 AUROC 改变 +.02753 [.01017,.04590]。同一训练差在 wide 部署相对 DIV 部署仅多 +.00846 [−.00753,.02590]。当前观察支持排序改善，尚难把它归于部署匹配。mixed 未见 wide，需等 wideMix 才能补上共享组见过 wide 的对照。

## 命令

CPU 的 6 项测试通过，脚本 SHA-256 `eca0a0276f9f68be89c59c660156e186329f3a254329f8d6b0e00490e446342d`。A3DEV 为新增 15 个登记评估目录的绝对路径，顺序任意。OUT 为 `$LT_ROOT/scores` 直属新目录。最后一条命令 unverified。

```bash
source env.sh
A2_SPECIALIZATION_TEST=1 timeout 900 taskset -c 24-27 "$LT_PY" -B -m unittest discover -s tests -p test_specialization.py -v
timeout 1450 taskset -c 24-27 "$LT_PY" -B -m lt.specialization \
  --runs "${A3DEV[@]}" --out "$OUT" --bootstrap 2000 --seed 20261228
```
