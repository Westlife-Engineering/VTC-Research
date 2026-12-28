# Z7 · 跨产品正常图上下文差的稳定性

2026-12-28，gpu41，Tier 3 CPU。读数前锁定以下方法和判据。动机来自 [Z6](CONTEXT-PROBE.md) 中同格的正常参考差提高网格位置读出，同时使编辑后的表示明显靠近本张正常参考。这里检验排除待检产品后，训练区正常图片的平均差能否保留稳定的空间方向，减轻向本图正常参考靠拢的现象。

1. 仅由 [tune_plus_1536](TUNE-EXTENSION.md) 的全部 1,536 个原始训练工件取得首个训练支持，使用每个产品与机位首次出现的完整原记录，按产品、机位字典序输出。需要 24 产品 × 五机位，120 张真实支持来自 24 个正常工件。每产品每机位等权，与训练查询次数无关。要求角色、题单和支持顺序、身份、URI、哈希与对应缓存键一致，全图与四块视图共享原始 448² RGB。其他训练查询、第二张参考、开发参考、任何开发特征和标签均不用于拟合。
2. 训练支持在每个 16×16 原位置计算整图 merger.z 单位向量减四块 merger.z 单位向量。两个输入均由 BF16 转 FP64，逐位置归一。为产品 p 的模板只用其余 23 产品的 115 张图，先按每产品五机位累加，再按剩余产品字典序的偶数、奇数下标分为 12 和 11 产品，分别计算 60 和 55 张均值。总平均按张数加权并转 FP32，不再单位化。仅保存 24 个模板、输入与方法摘要、汇总统计。
3. 对每个 p 比较两个半集的 256 个同位置方向余弦均值，并与异块同局部位置（索引 XOR 136）和同块异局部位置（XOR 68）比较。各模板去空间均值后重复，防止统一偏移掩盖位置失配。还以被排除产品本身五机位的平均差做迁移诊断。两类同格均优于两种错位且同格为正的产品数用于检验空间稳定性。保留失败产品，绝不据此删改权重或阈值。24 组共用大量训练图，不能当作独立重复试验。
4. 模板封存后才复用实际 BF16 编辑和 Z6 的开发诊断。重放 TW 的 64 个视觉token 及同一侧分数，整图待检只作为相似性和坐标读出目标。主指标为留产品线性头的 G 与 L 象限、读出相对整图误差、整图待检同格余弦与其相对正常参考的余弦优势，和 Z6 同件直接比较，按产品配对重抽 2,000 次。全网格与全量线性头作敏感性分析。跨产品模板查表需要产品身份，不等同于图像无条件、无训练数据的方法。

## CPU 预验

**local-measurement**　[训练支持和聚合](../lt/context_field.py)、[探针](../lt/context_field_probe.py)、[训练锁测试](../tests/test_context_field.py)和[探针测试](../tests/test_context_field_probe.py)。承接 [TUNE-EXTENSION](TUNE-EXTENSION.md) 对首张训练支持及五机位正常身份的核查。仅用原清单，不重新划分。原始 1,536 个查询来自每产品 52 至 68 件。初查将每产品均为 64 件误作条件，已改为核对全部 24×5 个产品机位组合及完整清单摘要。每个产品首张正常支持是同一工件的五个机位。两张候选支持合计 48 个工件、240 个视图，与 1,536 个查询的工件、视图、原图摘要及路径均互斥。

- `support_rows(rows)` 要求未切片、未重排、未重新排序字典键的原始列表，核对原始序列化摘要 `237ee73f324d345222e72e541992e0499e4cc98e6ad5c7c4d21d40b04875c281`。返回的 120 项均为原对象，含完整字段。按同格式计算 SHA-256 为 `3d561d3b9ca16c0d40cf57230d78e3af681929fc3c302a7912b9a1d05d5f3de6`。
- 每个入选首支持的 JPEG 成员、RGB 尺寸、缩放图像唯一性以及整图缓存键、BF16 形状、有限性和 z 摘要均已核实。这 120 条输入标识合并摘要为 `08a452b85b4e9f54bbeb9cdca7003ff1ecfefae65dbee061ae51746e44a4e142`，正式聚合会再次核查。预检目录 `$LT_ROOT/scores/context-field-16273cc0-5951-4d76-ace8-e19d54733487`，`summary.json` SHA-256 `055a3de602e813985a29961d467f9f27acc6b8f2c1ac74ed97b0392af772a829`。未构造开发均值或新缓存。
- `$LT_ROOT/scores/context-field-7f3d091f-0830-4063-9bae-b2fb3ba67f00` 的 `plan.md` 保留事前方案，SHA-256 `744949e9e26a1c8fb68571e6a9b3459391b977ff4f9aa9563c0299f34eaec035`。`tests-final.log` 记录七项通过，含被排除产品置 NaN、对照逐张求均值、错位方向恢复、实际原对象及模板编辑不受目标和支持影响的合成测试。`preflight-final.log` 与 `checksums.txt` 对应上方训练预检。以下命令从实验目录复验。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$LT_ROOT/scores/context-field-$(cat /proc/sys/kernel/random/uuid)"
mkdir "$TMPDIR"
Z7_TRAIN_AUDIT=1 timeout 90 taskset -c 12-15 "$LT_PY" -B -m unittest discover -s tests -p 'test_context_field*.py' -v 2>&1 | tee "$TMPDIR/tests-final.log"
out="$LT_ROOT/scores/context-field-$(cat /proc/sys/kernel/random/uuid)"
timeout 200 taskset -c 12-15 "$LT_PY" -B -m lt.context_field --preflight --out "$out" 2>&1 | tee "$TMPDIR/preflight-final.log"
```

## 正式入口

训练聚合与 CPU 探针已通过。[Z7-cache](../configs/z7-cache.json) 登记见下文。`cache_run` 为已登记的 Z7-cache 目录，`operator_sha` 为预先核实的 `lt/context_template.py` 摘要。先核验 WT 预处理、记录身份、缓存和输入摘要，再生成 `x.pt`。加载时使用 `torch.load(path,map_location="cpu",weights_only=True)["template"][product]`。模板估计本身不调用坐标头，不读取开发清单。后续探针会先核模板封存，待检整图和开发正常参考只用于评价或读取既有 TW 布局。Z6 和 Z7 的编辑角度各自匹配本轮 aligned，跨轮差异包含剂量变化。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
pack="$LT_ROOT/scores/context-field-$(cat /proc/sys/kernel/random/uuid)"
timeout 1500 taskset -c 12-15 "$LT_PY" -B -m lt.context_field --run "$cache_run" --out "$pack"
field_sha=$(sha256sum "$pack/x.pt" | cut -d' ' -f1)
out="$LT_ROOT/scores/context-field-$(cat /proc/sys/kernel/random/uuid)"
timeout 1500 taskset -c 12-15 "$LT_PY" -B -m lt.context_field_probe --file "$pack/x.pt" --sha256 "$field_sha" --operator "$operator_sha" --out "$out" --bootstrap 2000 --seed 20261228
```

## 训练区锁包与独立重算

**local-measurement**。已登记的 [Z7-cache](../results/runs/20261228T034217Z-gpu41-b7ac86abb0424049878d745da2b3757e.json) 对应上方 `cache_run`。先聚合、封存模板，再启动开发诊断。正式输入为 120 张训练角色首参考，逐产品排除本产品五张。两半分组为 60 与 55 张。下表是 24 个目标产品各自逐位置余弦均值的等权平均。末列是同格余弦为正且大于两种错位的产品数。

|比较|扣除空间均值|同格|异块同局部位置|同块异局部位置|通过|
|---|---|---:|---:|---:|---:|
|两半训练支持|否|.83385|.36555|.53219|24/24|
|两半训练支持|是|.75313|−.08193|.22029|24/24|
|其余产品模板与排除产品均值|否|.54319|.23343|.34355|24/24|
|其余产品模板与排除产品均值|是|.44963|−.04422|.12992|24/24|

[独立复算](../lt/context_template_audit.py) 从训练支持和原始 WT 摘要重新建立按产品的 FP64 累加结果。对每个模板跳过目标产品，按另一求和顺序逐产品累加再除 115，较 FP32 文件的最大元素误差 1.452×10⁻⁸ 以内。按原半集算法重建时各产品逐位一致。没有将目标产品的差加入自身模板再减回。独立核对全部 24 个产品、120 个输入和 96 项稳定性记录。

## 固定模板后的开发诊断

**local-measurement**。沿用 [Z6](CONTEXT-PROBE.md) 的 384 件原 TW 选点，按工件先平均 64 个视觉token 的读数，按产品配对重抽 2,000 次。G 为原图全局位置，L 为折回块内的位置，象限命中要求横纵符号均正确。以下使用训练区留产品线性头。整图待检只作为离线诊断目标。

|处理|G 象限|L 象限|与整图读出均方差|与整图同格余弦|待检相对参考余弦优势|
|---|---:|---:|---:|---:|---:|
|TW 原始|.09969|.69385|.28734|.58151|.14664|
|Z7 同格模板|.63920|.20496|.09246|.61624|.14372|
|Z7 仅全图均值|.09334|.71651|.29024|.59365|.14296|
|Z7 扣除均值|.81161|.11955|.11871|.59366|.14151|
|Z6 同张正常参考|.54968|.22644|.09823|.59572|−.09836|
|同位置整图待检|.65120|.18400|0|1|.40865|

- Z7 同格模板相对原始，G 增加 .53951 [.51983, .56032]，L 减少 .48889 [.47027, .50790]。384 件的 G 都升高。可见、正常、不可见分别达到 .64771、.62126、.64014。全网格 256 个视觉token 的 G 从 .25052 升到 .74450；用全部训练产品拟合的头在 TW64 上从 .10038 升到 .65796。
- 同格相对异块错位、块内错位、随机方向的 G 差分别为 +.63241、+.34904、+.54077。同格编辑的待检整图同格余弦升高 .03473 [.02932, .03977]，其中 379 件升高，5 件降低。待检相对参考的余弦优势仍轻微降低 .00292 [.00149, .00441]。
- Z7 同格相对 Z6 同格，G 高 .08952 [.06218, .11845]，整图同格余弦高 .02052 [.00022, .03996]，待检相对参考优势高 .24208 [.22744, .25625]，最后一项在 384 件上均升高。两轮的平均编辑角度分别为 18.74° 与 45.02°，不能单独归因于跨产品平均或移除了本张参考信息。
- **反例**。扣除均值后，G 比同格高 .17240 [.15989, .18622]，384 件均更高，也超过直接使用整图待检；与整图的读出均方差却更大，同格余弦也更低。象限符号正确无法替代还原真实特征。以上是位置可解码性的证据，尚未核验正式模型回答。

## 证据与回答审计

以下目录均在 `$LT_ROOT/scores/`。正式训练模板与 CPU 探针用上方命令，`operator_sha` 为 `711181de9b33c87425155707fb0c7c5f5eebe42666cc2418d9a3b7678b09e754`。原始日志在 `context-field-1f15b994-2a70-459c-a78f-54e29bebe3d9` 的 `package.log`、`probe.log`、`audit1.log`，开启训练实物核验的七项测试与配置载入 24 个产品模板的记录见 `confirmed-tests.log` 和 `config-check.log`。表格摘要复查与分层汇总在 `confirm.log`、`subsets.log`、`stability.log` 和 `compare.log`。

|目录|证据|SHA256|
|---|---|---|
|context-field-fc6767f2-a311-486d-ad20-649ad2c7cfd1|x.pt|1fde69ed17a5cc3d6367dd5bb0f6d7caa1ee910ea02ccd27c12f3fc75f2ab467|
|同上|summary.json|7f1ea508063124943162e86b87089a582cacf4d2ab1d49c6172bc0271e2bfb25|
|context-field-5cb662e6-ca3c-43bb-96cd-7b0c3f7272bf|summary.json|d2f48ff57a1090f014237802a64b26a8bec8564e886a3b29b91d2026e55c04f0|
|context-template-audit-5ac4c7c1-c4b7-4917-a8f2-1b6a52608a99|summary.json|107e9ecd4484b33091d77e4feb49fa3dad894e19c97828435b58c278226e77c6|

[Z7 配置](../configs/z7.json) 和 [CPU 回答审计](../lt/context_template_audit.py) 的 SHA256 分别为 `77ef72e808c3f9c802e7ce74bfe7b8a2ce7c91ac81aa21b300f5051a74851d5b` 和 `e967b0c7eea574aa40f1e5b59e9fb1fd61a7716420db88c270b0657375b978d8`。CPU 预检以独立网格循环平移重算 3,072 组输入，全部 BF16 摘要吻合，最大相对范数误差 .001349 以内，主动对照与同格组逐位置余弦的最大差 .000472 以内。以相同 TW 回答代入各臂的统计自检差值均为零。正式核验沿用 [Z6 回答口径](CONTEXT-AUDIT.md)，还要求逐件命中应排除的产品及模板摘要，参考、选点、M-RoPE 和 map 侧信号保持，原样完整重放 Z2 TW 的 1,536 个问题及候选分。对两个适配器分别核对。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
audit="$LT_ROOT/scores/context-template-audit-$(cat /proc/sys/kernel/random/uuid)"
timeout 1500 taskset -c 12-15 "$LT_PY" -B -m lt.context_template_audit --preflight --out "$audit" --bootstrap 2000 --seed 20261228
```

正式命令未验证（unverified）。`z7` 为八个已登记通过的 Z7 目录组成的 Bash 数组。可另加 `--z6-runs "${z6[@]}"`，提供八个已登记通过的 Z6 目录，复验同图输入并计算 Z7 aligned 减 Z6 aligned 的回答差及产品配对区间。跨轮仍有角度差异。

```bash
audit="$LT_ROOT/scores/context-template-audit-$(cat /proc/sys/kernel/random/uuid)"
timeout 1500 taskset -c 12-15 "$LT_PY" -B -m lt.context_template_audit --runs "${z7[@]}" --out "$audit" --bootstrap 2000 --seed 20261228
```

## Z7 实际答题与负对照

2026-12-28 · local-measurement。正式命令已验证，启用上文 `--z6-runs`，GPU41 上八个 Z7、八个 Z6 目录均登记通过。[重建与摘要](../lt/context_template_audit.py)按 24 个产品复验模板，两套权重各配对 1,536 题，编辑记录最大误差 2.84×10⁻⁷ 以内。[回答](../results/context_template.csv)、[并列](../results/context_template_ties.csv)、[配对效果](../results/context_template_effects.csv)和[与 Z6 比较](../results/context_template_comparison.csv)。完整记录 `$LT_ROOT/scores/context-template-audit-20261228T052455Z-gpu41-5d55eb05-600e-4c39-b523-b6c03b274c22`，summary.json SHA-256 `3893761a761d07feb942bc34fe2dea5eb8ebdba210970cf921088bda82635fec`。对应算子 `711181de9b33c87425155707fb0c7c5f5eebe42666cc2418d9a3b7678b09e754`。两组共 192 个可见件，以下各单元为 m512 / e1_map。各主动编辑平均角度在 18.735° 附近，排除原图和不编辑对照。

|编辑|实际定位|具体定位严格首选|具体类型严格首选|三问全对|可见报警|正常误报 /96|不可见误报 /96|
|---|---|---|---|---|---|---|---|
|分块原样|5 / 6|32 / 29|54 / 54|1 / 2|186 / 167|83 / 60|76 / 67|
|同格模板|24 / 23|68 / 70|59 / 57|8 / 7|177 / 151|76 / 47|73 / 45|
|跨块错位|6 / 5|26 / 25|54 / 60|2 / 2|182 / 162|81 / 52|77 / 49|
|块内错位|7 / 6|40 / 40|55 / 54|2 / 1|179 / 150|71 / 47|74 / 51|
|全图均值|7 / 5|33 / 35|61 / 59|2 / 1|176 / 146|72 / 44|74 / 42|
|去全图均值|29 / 29|84 / 88|51 / 54|9 / 9|183 / 167|78 / 56|82 / 54|
|整图同位置内容|43 / 47|106 / 111|69 / 73|21 / 23|155 / 124|50 / 18|53 / 26|
|整图原生 WW|48 / 53|104 / 114|74 / 77|25 / 25|153 / 128|48 / 19|52 / 29|

- 同格比不编辑纠正 21、19 件，同时失去 2、2 件。位置错移显著削弱提升，块内错位对照的净差均为 +8.85 个百分点，按产品配对区间均为 [+4.69, +13.02]。较 Z6 同格只净多 1、3 件，两个区间均跨零。不能凭几何诊断声称跨产品模板答题优于本图参考。
- 去均值相对同格的严格定位净增 16、18 件，分别是得 18 失 2、得 19 失 1。实际定位得 7 失 2、得 6 失 0，首套区间跨零。严格类型分别少 8、3 件，可见报警与两类误报均变多。若只看三问全对，去均值还有明显缺口。位置可读性、具体定位首选、最终回答必须分开。
- **workspace-inference**　无需本产品的参考差也存在可迁移的空间方向，但当前剂量下空间校正不够。后继 Z11 只用训练区正常参考预测模板剩余差。留产品和留机位分开，先比较简单收缩以及按内容变化的方向。
