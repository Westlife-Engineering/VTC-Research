# K3 · 待检组读取内容与注意力份额的回答审计

2026-12-28 · gpu41 · Tier 3。依据 [K3 运行前假设](KEY-SHARE.md)、[K1 端点](KEY-ACCESS-AUDIT.md)、[K2 同题配对](KEY-GAIN.md)。[审计程序](../lt/key_share_audit.py)和[单测](../tests/test_key_share_audit.py)仅在 CPU 验证。正式 K3 四作业未在本次预检中读取。

## 先核几何和端点

固定 dev1、dev2 每组 192 件、原序 B4 四问，A2 wide、Full 第 384 步 MLP 各评 wide 和 DIV。每臂使用首张同机位正常参考 16 个视觉token，待检 64 个视觉token。四个已登记作业各有 DD、CC、CD、DC、OD 五臂，合计 7,680 个布局和 30,720 个回答。OD 指 K1 的 offset 集合使用 DD 的份额，O 在这个臂名中指错位。

1. 正式入口要求四个完整登记和退出成功的作业，各自含同组合两份 K1 父级及原始训练权重。通过 K2 的父级检查复验已登记 K1 与其原生 16、64 锚点，核对清单、题序、提示、答案、候选、首符号、权重、模型、批次、证据摘要及源码快照。四个 K3 的关键模块哈希必须相同。运行版本固定为 `share-v1`。
2. 对各图与各臂重建原图索引。D 用 64 个，C 用原生 16 个，OD 将原序 64 个位置的成员标志循环移 32 位。检查 `source`、`scope`、参考、待检特征哈希、全局坐标与完整位置哈希等于预期。`policies.csv` 合并两训练权重前要求布局完全一致，给出各组可读键数和与核心重叠数。审计不读 `shares.jsonl`，份额、层内因果范围和自回放仍须单独验收。
3. `endpoints.csv` 逐组逐题比较 K1 dense→DD、tail→CC 的实际首符号、原左端最高并列、选项差、分差、无效回答和救丢。两个端点共 12,288 次配对。优先检查 `effects.csv` 的 `DD_vs_dense`、`CC_vs_tail` 与 `drift`。若计算路径变化足以解释观察值，不归因于读取内容或份额。

## 读表规则

`effects.csv` 每行给出 `before`、`after` 和后者减前者的 `delta`，按产品整体有放回重抽 2,000 次，2.5% 和 97.5% 分位区间不校正多重比较。首看 `panel=pooled, subset=visible_vs_both, metric=AUROC`，以可见 192 件对正常 96 和不可见 96 件的 Yes−No 排序，并列计半。对照 dev1、dev2 和拆分阴性的结果。`route=wide_minus_div` 为同次抽样中 wide 减 DIV，不能把两路线的边际区间相减当作差值区间。

|效应|方向|
|---|---|
|`total`、`K1_span`、`drift`|CC−DD、tail−dense、前者减后者。与 K1 开放额外后缀键的方向相反|
|`content_at_D`、`content_at_C`、`content`|CD−DD、CC−DC、两者平均|
|`share_at_D`、`share_at_C`、`share`|DC−DD、CC−CD、两者平均|
|`interaction`、`content_minus_share`|CC−DC−CD+DD、CD−DC|
|`OD_vs_CD`、`OD_vs_DD`|OD−CD、OD−DD。第一项固定同 16 个可读键的数量和份额来源，第二项同时改变数量|

内容和份额的平均贡献相加等于总效应。交互较大时须列条件效应。保留 `visible`、`normal`、`invisible` 的实际报警、分差、四题各自命中、三单问全对、四问全对与可见件去空读数。微小沿用 K1。`up/down` 表示工件或配对的正负变化次数，仅对直接比较的二值命中可作救丢，AUROC 及跨路由差值不记。阴性报警增加是代价。

同题反证只用可见性题。两图的产品、机位、首张正常参考、完整题面及选项顺序必须相同，所有异真值配对保留一次。`matched_*` 同时报告按对平均的排序 `pair_auc`、并列率、可见减阴性分差、报警差和两图实际均对 `both_hit`。`n` 是参与的独立件数，`pairs` 是配对数。跨组配对只在 pooled 计入。每对权重相同，产品整块重抽会共同保留同件参与的多对。此子集可以检验固定题面下的图间区分，无法替代两序或异图轨迹置换。

## CPU 预检

**local-measurement**　用已登记 K1 和合成臂，令 DD=DC=dense，CC=CD=tail，OD=offset。五项测试通过，内容效应在两训练权重和两路线的 AUROC 点估计及区间复现 K1 反向读数，份额、交互、漂移及区间全为零。仅是算术验收。首次加入作业父级测试时，K2 适配器名包含预算后缀，误解析导致找不到训练标签。改从作业标签提取并通过全套复测。证据 `$LT_ROOT/scores/key-share-preflight-b91baf01-c7ba-4441-a1b8-8fb5d147397c`，保留 `tests.log`、`tests-final.log`、`checksums.txt` 和 `synthetic-final/summary.json`，后者 SHA-256 为 `ece4dd1959047ec4d7adf5470d8c7dc68b1fcab8633660e4c7712c734a266d7d`。

|开发组|同题正常对|同题不可见对|合计对数|独立件数|产品数|单件最多配对|
|---|---:|---:|---:|---:|---:|---:|
|dev1|16|14|30|53|17|2|
|dev2|19|18|37|63|21|3|
|pooled|69|77|146|212|24|5|

在 E001 目录复测。下例使用新的证据目录。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/scores/key-share-preflight-$(cat /proc/sys/kernel/random/uuid)"
mkdir "$TMPDIR"
export K3_PARENT_AUDIT=1 K3_SYNTHETIC_OUT="$TMPDIR/synthetic-final"
timeout 1500 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p test_key_share_audit.py -v 2>&1 | tee "$TMPDIR/tests-final.log"
sha256sum lt/key_share_audit.py tests/test_key_share_audit.py "$TMPDIR"/{tests-final.log,synthetic-final/summary.json} | tee "$TMPDIR/checksums.txt"
```

正式调用未验证（unverified）。`jobs` 为四个已登记完整 K3 目录的 Bash 数组，顺序任意，输出必须是全新目录。

```bash
source env.sh
out="$LT_ROOT/scores/key-share-audit-$(cat /proc/sys/kernel/random/uuid)"
timeout 1500 taskset -c 8-11 "$LT_PY" -B -m lt.key_share_audit \
  --runs "${jobs[@]}" --out "$out" --bootstrap 2000 --seed 20261228
```

## K3 正式开发结果

2026-12-28 · gpu41 · local-measurement。四个 [K3](../configs/k3.json) 作业通过。[五臂结果](../results/key_share.csv) · [层级轨迹](../results/key_share_trace.csv) · [配对效应](../results/key_share_effects.csv)。完整审计 `$LT_ROOT/scores/key-share-audit-20261228T034956Z-gpu41-6402f9b8-6549-49d2-840b-dfba72e03d99`，summary.json SHA256 `ceb63ce382af35f281d00e1274a000281878ee11e482bde68ccc875f6e63c90b`。命令按前文，作业目录由注册标签 K3-{wide,full}-{wide,div} 唯一确定，CPU 8–11。另运行 `"$LT_PY" -B -m lt.share_trace`。份额与归一化约束最大误差 5.97×10⁻⁷ 以内。DD、CC 对 K1 的 12,288 个端点有 145 次首符号改答，9,980 次候选分有非零差，最大 0.375。保留同一 K3 算法内比较。

固定待检 64 个视觉token 与参考 16 个。四问原序同批。表中总差是 CC 减 DD，后缀从可读全部改为可读核心 16 个。按产品配对重抽，AUROC 为 192 可见对 192 阴性。匹配排序在两开发组合并后按相同产品、机位、正常参考和可见性问题组成 146 对，涉及 212 个不同工件、24 个产品，并列计半。定位为全部可见件实际答对比例的变化，单位为百分点。

|训练 / 选点|AUROC 总差|内容主效应|份额主效应|匹配排序总差 [95% 区间]|定位总差|定位份额主效应|
|---|---:|---:|---:|---:|---:|---:|
|wide / wide|+.028|+.020|+.008|−.003 [−.055,.047]|+1.0|−1.6|
|Full / wide|+.042|+.033|+.010|+.027 [−.010,.070]|−6.8|−5.2|
|wide / DIV|−.086|−.057|−.029|−.072 [−.173,.027]|−9.9|−9.6|
|Full / DIV|−.084|−.059|−.026|−.038 [−.143,.065]|−11.5|−10.4|

- 对 wide 减 DIV 的总体排序变化，两份权重下的内容主效应差为 +.077 [.047,.110]、+.091 [.056,.130]，份额主效应差为 +.037 [.023,.051]、+.035 [.020,.050]。两项对差距都有贡献，内容部分更大。这里只分解已实现的两条轨迹，份额来自整条前向并随图和层变化，不代表自然系统的独立因果比例。
- DIV 的实际定位对份额影响尤大，内容与份额交互为 +9.9、+14.6 个百分点。去空唯一定位的内容主效应为 −9.4、−7.0。仅以实际回答推断内容无关会遗漏该现象。
- OD 对 CD，固定 16 个可读视觉token 与每头 DD 份额，按顺序循环错开 32 位。与核心重合数均在 0 至 10 之间，wide、DIV 平均分别 3.17、3.90。wide 两份权重下定位降 26.6、20.8 个百分点，排序降 .125、.141。未匹配局部纹理或空间分布，回答变化可包括位置先验和可读内容改变。
- 工作假设是 wide 的高位证据对文字有价值，整体排序的改善可能依赖产品与题面。匹配排序区间仍宽。在相同字母、同一问法和两序下复查，再评是否可以外推到真实短输入。
