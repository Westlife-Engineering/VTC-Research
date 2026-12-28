# K6　物理 16 个待检视觉token 的独立审计

2026-12-28 · gpu41 · Tier 3 CPU。[假设与控制](CORE-CONTEXT.md) · [五组同起点训练](../configs/k6-train.json) · [核验脚本](../lt/core_context_audit.py) · [测试](../tests/test_core_context_audit.py) · [K2 漂移边界](KEY-GAIN.md)。本记录预先给出比较和否决条件。预检仅重放已登记的 A2 和 K2，未读取 K6 实测结果。

## 先读哪些差值

**workspace-inference**　固定第 16 块 wide 选出的 16 个待检视觉token 和首张正常参考的 16 个视觉token，单次部署。比较不同方向的额外图内信息与只有核心的等参数控制。五组均从同一个 A2-wide 第 384 步 m512 出发，固定其权重，每组在 tune 384 件上训练 48 步，仅部署时切换文字读取的倍率。原序 B4 逐题独立实际作答，dev1、dev2 各有可见件 96、正常 48、不可见 48，合并分母翻倍。

1. **主表只留原生四个差值。** `primary.csv` 为 cross 减 both、future、self、project，各列实际定位 `loc_hit` 与去空后类型和定位各自真值唯一最高 `joint_strict`。两组及合并分列，共 24 个估计。先看 cross 能否稳定超过双向、后继，再看是否超过两种不读取额外位置的控制。可读数量、位置和距离分布仍有差异。若只超过 self 或 project，不足以支持前驱约束。
2. **否决条件。** 每项在 `effects.csv` 对照 `singles`、`loc_strict`、`type_strict`、两项具体真值领先分差、正常和不可见误报及可见性 AUROC。实际三问全对要求可见性、类型和定位的原始首符号各自正确。无效回答计错，报警依据实际 Yes 或实际答具体选项。去空真值并列计错。只靠更容易报警提高实际命中时，不归因为属性辨别改善。两组不一致或区间宽时保持待定。三种 AUROC 均按 Yes 减 No 排序，平分计半，阴性取合并、正常、不可见。未做同误报校准或独立留出验证。
3. **拆开方向干预与独立训练。** A 为 cross 训练后原生部署，B 为同权重临时反向，C 为 future 训练并读后继。`cross_reverse` 是 B−A，`future_retrain` 是 C−B，`future_total` 是 C−A，方向与主表 `cross_minus_future` 相反。若 B 降而 C 恢复，临时倒置造成的变化不足以证明前驱更好。另有 cross 的 shuffle、position、off 各减 aligned，后两档历史锚点 `cross_minus_16` 与 `cross_minus_64` 同时改变训练曝光，不能独立识别额外信息的作用。
4. **增益作次要诊断。** `<mode>_gain` 为同权重、同显式掩码实现下仅后缀乘四减显式零偏置。`gain_interaction_<mode>` 为 cross 相对该模式的差在四倍时减显式零时，`base` 取既有 K2 的真实 16。禁止直接将原生无掩码当作显式零。主表结论不依赖增益方案筛选。

`counts.csv` 共 33 臂 × 3 面板，含 28 个 K6 条件和 5 个历史端点。命中与报警为工件计数，分差及排序为均值或概率。`effects.csv` 的 before、after、delta 取前值、后值和后减前，报警增加为正。直接二元差的 up/down 为从零变一及从一变零的件数，交互项只表示逐件差值变大或变小。报告原始尺度，乘 100 才是百分点。每次全部条件共用同一重抽权重，lo/hi 按产品整体有放回重抽，item_lo/item_hi 按工件有放回重抽，均为 2.5% 与 97.5% 分位。合并时同产品在两组共同重抽，AUROC 重算并允许跨组异类配对。保留有效重抽次数。区间不覆盖训练随机性、多重选择、开发复用或未知产品。

## 输入和端点

- 只接受已登记 passed 的 10 份原始推理作业。验证证据索引、请求、退出、实验快照与冻结的 `core-context-v2`、倍率代码。追溯各自训练父项与同一 A2-wide 起点，读取 0、24、48 步检查点，在 CPU 核验模块身份、完整权重摘要、共同初值、458,752 个可训练参数、冻结基座和 AdamW 步数。逐件检查训练流、三问题号、支持、首批零残差、真实输入摘要和损失对更新记录的复算。训练日志只给题号与长度，不能恢复训练时独立的位置张量。
- 复用 `$LT_ROOT/scores/key-gain-audit-20261228T031627Z-gpu41-ec09b7d0-bb03-4d5b-ae04-74a359e12fdf/summary.json` 确定 A2-low-wide-384、A2-dev-wide-384、K2-wide-wide-16。核对原生 16 与 64 的布局、问题与 M-RoPE。K6 必须逐件匹配原生 16 的核心、参考和位置，额外供体恰为 64 去掉 16，self 与 project 为核心复用三次。用冻结视觉缓存对训练和开发分别复验参考、核心和供体向量摘要。CPU 和 GPU 独立复算 wide 若只在近并列截点不同，将逆序最大分差记入 `rank_drift` 和 `max_inversion`，超过 10⁻⁵ 拒绝。跨作业和历史端点要求核心与供体严格相同。
- `summary.json` 记录来源、父项、配置、检查点、实际输出摘要、配对方向与漂移。activation 按图报告注意力摘要、写回残差、BF16 最终向量的变化件数。aligned 与 off 比，cross 的临时干预与其 aligned 比。检查五臂关闭写入的 FP32 更新和权重为零且适配后摘要一致。同权重 aligned、native、zero、tail4 的增益前输入和写回摘要须一致。实际 SDPA 内的概率和逐层掩码没有单独日志，这里核查的是源码、部署元数据和响应，未重算 GPU 模型。
- `endpoints.csv` 按题型列出候选分数的最大与平均绝对差、首符号漂移、左端并列时首符号改变的次数、改对与改错。`boundary=replay` 比 K2 native 和五份 off 对 A2 原生 16、五份 gain-native 对各自 aligned。`boundary=mask` 比显式零对同权重原生。输入不匹配时拒绝，回答漂移原样报告。即使候选分差很小也可能改变并列附近的首符号。若重放漂移与观测效应相近，应先排查计算路径。

## CPU 预检与复核命令

在 E001 目录执行。测试不读取 K6 正式作业。正式命令待十份登记后验证（unverified）。`RUNS` 为五份 `K6-dev-{cross,both,future,self,project}` 和五份 `K6-gain-*` 对应的绝对目录，顺序任意。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
K6_AUDIT_HISTORY=1 timeout 1450 taskset -c 24-27 "$LT_PY" -B -m unittest discover -s tests -p test_core_context_audit.py -v
out="$LT_ROOT/scores/core-context-audit-$(cat /proc/sys/kernel/random/uuid)"
timeout 1450 taskset -c 24-27 "$LT_PY" -B -m lt.core_context_audit \
  --runs "${RUNS[@]}" --out "$out" --bootstrap 2000 --seed 20261228
```


**local-measurement**　2026-12-28 预检 8 项通过，含 7 项合成检查及 1 项已登记历史重放。初版合成区间用 128 次重抽，两个上端点恰好相等，改按预定的 2,000 次设置复测通过。已登记 A2 开发 384 件的 16 与 64 两档 CPU 选点均无偏差。缓存合并摘要 `7a2d6b2fe689f689fe61079465eb89ab0b8bf56640637fd4eca08aced64fb08f`，布局合并摘要 `8cc86bba0d418a46f7362dc5ce76f9d3bb004d8fa164ef5e6d9fcf4b794b80cf`。将历史预测填入模拟 K6 各臂，[K2 表](../results/key_gain_effects.csv) 的 12 个可对照点差与产品区间均复现至小数后十位。K2-wide-wide-16 显式零偏置对原生的 1,536 个回答中，14 个首符号、1,252 题的候选分数发生变化，最大绝对差 0.375。重复使用同份历史预测不增加样本，不能视为 K6 实测。预检只向终端输出，未登记正式结果。

- 脚本 SHA-256 `7c0575eda77104cd611ea661fc8667846fa20177e1873256ecaf7f2fd3ff89dc`
- 测试 SHA-256 `4c54bec4eb3a49587b56e45536b939bcd5144f56d2e7ffa2ecfbc18f40ee5a06`

## 正式复查

2026-12-28 · gpu41 · local-measurement。上述 10 个评估作业已登记验收。CPU 24–27，时限 1,480 秒。完整分层、漂移、激活与父证据在 `$LT_ROOT/scores/core-context-audit-20261228T055828Z-gpu41-6b5c0703-7eb1-432e-8a35-ee08d737843c`，summary.json SHA-256 `b54ce60965dcf411128309da6eb89e3a042fe71c06b2739ce8ffd5c84edb6892`。主结果见[同件配对](../results/core_context_primary.csv)与[全部计数](../results/core_context_counts.csv)，区间按 24 个产品重抽，单种子，原序 B4。

|部署|可见定位|去空定位唯一|去空双属性唯一|三问全对|正常误报|不可见误报|
|---|---:|---:|---:|---:|---:|---:|
|关闭写入，同 A2 16|76|115|64|50|31|32|
|cross 前驱|68|118|67|46|18|19|
|both 双向|68|120|65|45|21|26|
|future 后继|67|119|63|44|19|25|
|self 仅核心|62|117|64|41|21|23|
|project 逐个变换|65|119|65|43|21|20|
|cross 临时反向|64|119|68|45|16|19|
|cross 显式零|66|118|66|45|16|20|
|cross 后缀四倍|77|112|64|50|22|23|

1. 主比较中 cross 对 both 实际定位改对与改错各 3 件，对 future 为 5 与 4，对 self 为 7 与 1（净 +3.13 点，产品区间 +1.04 至 +5.73），对 project 为 5 与 2。去空双属性唯一分别净增 2、4、3、2 件，区间均触及或跨过零。相对 self 有局部信号，但前驱特异性不足。对关闭写入，实际定位改对 5、改错 13 件，两类误报各少 13。
2. 对齐到打乱供体、打乱位置、倒转方向三次干预在两组共 384 件均改变实际写入。打乱供体后定位和三问没有一例翻转，去空双属性唯一改对、改错各一。临时倒转定位少 4 件，按后继重训后与原前驱相差 1 件。因此没有证据表明原顺序是必要条件。
3. 16,896 问精确重放。显式零掩码与无掩码有 106/9,216 次首符号改变，最大候选差 .375。后缀乘四相对显式零的实际定位改对 16、改错 5 件，产品区间 +1.04 至 +10.94 点，双属性唯一少 2 件，正常误报多 6 件。与相同四倍的 K2 对比，实际定位只多 4 件（改对 11、改错 7），双属性唯一少 3 件。继续以 [K8](HIDDEN-DELTA.md) 检验直接改变额外信息的学习目标能否改变这项结果。
