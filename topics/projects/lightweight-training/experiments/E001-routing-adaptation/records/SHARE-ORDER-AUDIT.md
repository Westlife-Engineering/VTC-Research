# K5 · 同图双序、同题换图与后缀读取核验

2026-12-28 · gpu41 · Tier 3 CPU。[预设](SHARE-ORDER.md) · [正式配置](../configs/k5.json) · [脚本](../lt/share_order_audit.py) · [测试](../tests/test_share_order_audit.py) · [K3 对照](KEY-SHARE-AUDIT.md)。正式八作业结果未在本次预检中读取。

## 先读什么

**workspace-inference**　按 A2 第 384 步 wide、Full 两份权重分别看 wide 和 DIV 选点。所有条件使用 16 个参考、64 个待检视觉token，图内注意力保持完整，单题 B1 可见性。CL 与 C4 在文字后缀只从核心 16 个视觉token 读取值。CL 的总份额仍受另外 48 个键影响，前序图像处理也能传递信息。实现保留稠密计算，不代表真实删除 48 个视觉token 的成本。

- 先读 effects.csv 的 `CL-DD`、`CL-CC`、`CL-C4`。第一项检验在当前查询下集中内容的影响，第二项检验集中后恢复总量，第三项比较当前查询动态总量与常量倍率。查 `CD-CL` 看借用 DD 轨迹的结果能否迁移到单次前向。比较方向均为前者减后者。另按 K3 定义保留 `content`、`share` 及 `interaction`。wide_minus_div 是同一次产品重抽中的路线差。
- 先看 `pooled / both` 中 `auc` 与 `pair_auc` 是否同向，再看两图两序真实首符号全对 `hit_four`。两序均分为逐图 Yes−No 的平均，AUROC 并列计半。配对的 `wins_both` 要求可见图两序分差都严格高于阴性图。`opposite` 只计两序排序严格反向。分清正常、不可见两个阴性层。各组 `yes_f,yes_r` 为正反序实际报警，`yes_avg` 是两次报警指示的平均，`yes_both,yes_any` 是两次均报与至少一次报警。未按校准阈值对齐工作点。
- O5 固定相同产品、机位、首张正常参考和完整菜单。dev1、dev2、dev3a 各 69、73、149 对。前两组合并 old 有 296 对，三组 pooled 有 775 对，其中跨组 484 对，涉及 540 个工件，最多一件参与 8 对。每对等权。配对项 `n` 为对数，`groups` 为参与工件数。按产品整块重抽，保留工件复用与两个顺序，2,000 次百分位区间。开发面板与对照曾使用，未校正多重比较。
- `old / K3_both` 仅取 K3 当时就已同题的 146 对，含正常 69 对、不可见 77 对。核对 `pair_auc_original`、`pair_auc_flipped`、`pair_auc` 与两件都对的 `hit_pair_original,hit_pair_flipped`。这里均取 K5 的 B1 回答，K3 只提供原序标识。drift.csv 另对旧开发工件逐题按原问题 ID 找到同模板、同菜单、同参考的 K3 B4 结果，仅描述分差与首选漂移。

## 证据链

校验登记、清单、来源与 A2 权重哈希、选项语义、首符号、支持、原特征、布局、逐题 M-RoPE 和实际长度。每图跨顺序、权重和臂共用同一路的 64 个位置与核心 16 个，按原位置重建 OD 的成员循环移位。dev1、dev2 另对照 K3 索引，dev3a 依赖本次实际子集检查与跨臂一致性。没有在 CPU 重编码图像。

CD、OD 的实际份额摘要必须逐图等于 DD，DC 等于 CC。CL 首层实际份额统计与 DD 一致，所有层均不低于本臂核心自然份额。C4 把各位置与头的核心份额 p 变为 4p/(1+3p)。单调性使最小和最大值可直接复核，凹性给出均值和最后位置头均值的上界。layers.csv 按两序、图像平均列出各层统计。检查使用落盘值、有效位置哈希、选点与冻结实现。逐头权重未落盘，层统计的必要条件无法识别所有内部误差。

## 小试与复核

**local-measurement**　[wide 登记](../results/runs/20261228T040029Z-gpu41-edc769aa89d24b21a02cc397d65c7cae.json) 和 [DIV 登记](../results/runs/20261228T040029Z-gpu41-7b5b0a21597d49d8bf5d6c2c994ce04e.json) 使用[小试配置](../configs/k5-smoke.json)。两路均为 wide 权重，同 8 件正序，各 9 臂。32 次 DD、CC 自重放的全词表摘要、候选与首符号一致，最大归一化或份额误差 4.77×10⁻⁷，未出现无效回答。同图同菜单可与 K3 比较的每路 4 件、5 臂，40 次首选无改变，23 次候选分数有差异，最大绝对差 .25。小试只验实现。

原始证据 `$LT_ROOT/runs/<登记 ID>/` 下的 shares.jsonl、pred.jsonl 和 layouts.jsonl.gz。两份 shares.jsonl 的 SHA-256 依次为 `34d9778a21c6fa9509a72f75f5d47178abbb094eb18d6f3a5170494398c8b825`、`d1470a35c8a611acc2d2901197dffc6a658f4f09938e5eaadcb8501b69173a8d`。脚本 SHA-256 `8ed1f01ac451760793da80081ec94e2c82276d6fb61544ed111329e852ba45e2`。6 项测试通过，含完整面板上的合成同分对照。末条正式命令 unverified，K5 为八份登记目录的绝对路径数组，OUT 为 `$LT_ROOT/scores` 下的新目录。

```bash
source env.sh
K5_SMOKE_TEST=1 timeout 300 taskset -c 24-27 "$LT_PY" -B -m unittest discover -s tests -p test_share_order_audit.py -v
timeout 300 taskset -c 24-27 "$LT_PY" -B -m lt.share_order_audit --smoke
timeout 1450 taskset -c 24-27 "$LT_PY" -B -m lt.share_order_audit \
  --runs "${K5[@]}" --out "$OUT" --bootstrap 2000 --seed 20261228
```

## K5 正式结果

**local-measurement**　2026-12-28 · gpu41。[八份配置](../configs/k5.json)全部通过。dev1、dev2、dev3a 共 581 件，完整笛卡尔积的 AUROC 与 775 对固定产品、机位、参考和题面的排序分别计算。两题序先按可见性取分差均值。四答全对使用两个真实输出顺序同时判定，分母 775 对，每对等权。表中差值为 CL 减 DD，区间按产品整块配对重抽。

|训练 / 选点|全体 AUROC 差|同题对排序差|四答 DD → CL|救 / 丢|四答 CC / C4|
|---|---|---|---|---|---|
|wide / wide|+.017 [.001,.034]|−.014 [−.035,.006]|345 → 375|88 / 58|338 / 392|
|Full / wide|+.021 [.005,.041]|−.002 [−.030,.028]|316 → 318|64 / 62|255 / 320|
|wide / DIV|−.052 [−.078,−.030]|−.055 [−.094,−.024]|331 → 301|72 / 102|259 / 296|
|Full / DIV|−.053 [−.080,−.028]|−.057 [−.100,−.018]|318 → 264|46 / 100|181 / 272|

- 同题排序的选点交互（wide 减 DIV）为 +.041 [.004,.086]、+.055 [.009,.112]。在 wide 上，CL 相对 DD 的四答差 +.039、+.003，两个区间均跨零。两套网络、两条路由都在相同图片上，不能作独立复现计数。
- wide 的全体 AUROC 增加主要见于 dev1+2，两份权重分别 +.028、+.034。dev3a 都约 −.005，区间跨零。不能把汇总增益推广到所有子组。以 K3 的 B4 原序核对 K5 的 B1 对应顺序，20 个比较共 7,680 道可见性回答中有 88 个首符号改变。
- wide 的 CL 相对只保留自然核心份额的 CC，四答多 37、63 对，配对排序差仅 −.002、+.002。相对倍率固定的 C4，CL 少 17、2 对，排序差 −.010、+.005。CD 借用全量轨迹相比单次前向 CL，四答少 6、多 5 对，排序差 0、−.002。从总量干预到实际双序答案存在变化，未见动态估计稳定优于简单固定倍率。

**workspace-inference**　DIV 对图内额外特征和文字读取的反应不同。沿用 64 个视觉token 时，限制后缀内容让 DIV 更难区分可见与阴性。wide 的整体 AUROC 改善不能直接解读成更好识别同机位的异常。下一步 K5b 把跨产品、同产品异机位和同机位对拆开核算。

[比较摘录](../results/share_order_effects.csv)。完整命令、分层、层级统计与历史问答核对在 `$LT_ROOT/scores/share-order-audit-20261228T051229Z-gpu41-62622f01-4bbc-4578-95a6-e999014d53f9`。summary.json SHA-256 `2422f852737202731a6445201af61dc8bd5410b6dd72bc2219665726f6a6f3fc`。
