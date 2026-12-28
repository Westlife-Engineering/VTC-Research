# 同一正常误报目标下，报警能否带来正确定位

2026-12-28，gpu41，Tier 3 CPU 预检。[清单锁](DATA-CONTROLS.md) · [可见性评分](CONTROL-SCORE.md) · [增量联评](../lt/alarm_decision.py) · [单测](../tests/test_alarm_decision.py)

## 要检验的差别

**workspace-inference**　主读数固定为双序平均可见性分差、独立正常校准目标 10%，5% 为敏感性。先看可见工件中有多少报警且实际定位正确、有多少报警且实际类型和定位都对，随后查原三问全对、报警率、正常和不可见误报。两臂校准目标相同仍可能有不同的实际正常误报率。另做开发组内等误报率的描述性比较，二者分别报告。

现有证据（local-measurement）提示两类混淆。[O1](../REPORT.md#o1--调整到相同的误报目标后) 共享 Global 在同一 10% 目标下，开发两组正常误报为 1/48、7/48。[O3](../results/pair_point.csv) 二类 Task 相对 P1 Task 的变化件四答全对，首选多 12/72，5% 校准后少 4/72。O3 是同件两图，不能直接与这里的单图三问合并。[O1 数值核查](CONTROL-SCORE.md#o1-实测复核local-measurement) 有 43/2304 个跨运行首符号差异。原 K2、W2 的四题微批和 C5r 的三题微批均须另列。

## 最小推理配置（unverified）

每个冻结配置拆成两个评估 Run，两个 Run 的 adapter 和 route 名保持一致。同一 adapter 名只绑定一套权重，同一 adapter/route 只对应一个预算。两端使用同一份代码和相同的推理参数，包括 init、feature、w2、readout、mass_base 等。全图 448，taps=[16]，slots=[0]，ref_k=[16]，require_cache=true，deterministic=true，micro_eval=1，每题独立。

|评估|panels|fields|每臂问题数|
|---|---|---|---:|
|开发|dev1、dev1_rev、dev2、dev2_rev|vis、type、loc|2,304|
|正常校准|cal、cal_rev|vis|960|

每臂合计 3,264 个问题，开发可另含 binding，但联评只计前三题。校准只含 vis。[worker](../lt/worker.py) 对含校准的作业要求 fields 只有 vis。无需重测同题换图，[control_score](../lt/control_score.py) 可复用同图同题的 vis。双序平均报警加原序属性需四次独立请求，双序三问稳定性需六次，不能把计算开销按一次报警计。

- **K2**　先取 [A2-wide-384 的 wide](../configs/k2.json)，待检 16、64 个视觉token，每档 `wide__zero` 与 `wide__tail4`，mass_base=wide。比较每档同一显式掩码路径，允许同预算两条路线在一份作业中。若保留 native，单列 native→zero 数值差。K1 当前 [validate](../lt/key_access.py) 限原序四问，compensate 未在这里重测。
- **C5r**　[专项 wide](../configs/c5-dev.json) 对 [专项 rest_second_value](../configs/c5r-dev.json)，均用相应权重和同名部署，待检 70 个视觉token，MLP 与 map 各成一对，保留反向结果。比较的是整套训练与部署。若要归因内容，另做同一权重只换部署的配对。[分支读数](REMAINDER-TRAIN.md#正式交叉结果) 已知，属于开发后的针对性检查。
- **W2**　每个预算在同一 wide 下固定 [unit、gap、permuted_gap](../configs/w2.json) 的对应训练末步，gap 分别减另两臂。permuted_gap 只在训练时错配，部署使用自身 gap。两种预算各自报告。三个系列不在同一预算与训练协议下，不作跨系列排名。

## 同件双序与两种误报口径

1. **独立校准。** `cal` 和 `cal_rev` 一一对应同一批 480 件正常工件，每件一张图，共 24 产品 × 5 机位 × 4 件。与 384 件开发查询按工件分离，正常参考沿用同机位首张。按每题真实菜单取 Yes−No，逐件算两序分差均值，再在每臂 480 个均值中取第 432 小值。严格大于才报，最多 48 件误报。5% 取第 456 小值，最多 24 件。分差并列不拆，报告实际报警与阈值并列数。原序与换序分别配自己校准的同序阈值。两个开发组共用一条已冻报警线。`thresholds.csv` 按开发组重复列示同一批校准读数，不累计分母。零阈值与真实首符号分开看。
2. **开发等代价，仅作反证。** `roc.csv` 只取两序平均。对每臂在当前开发组正常件上按分差降序，找到第一个把正常误报推过目标的整档分数。设整档前有 u 件误报，该档正常件 m 件，目标为 nα 件。将纳入整档前后的两套统计按 (nα−u)/m 线性插值。此比例作用于该分数的所有状态，含可见和不可见。合并组正常 96 件，10% 与 5% 对应期望 9.6 与 4.8 件。不给任何工件重新判答，不输出用于部署的门限。该表的 `count` 是期望件数，配对栏为右减左的期望增量；无逐件救丢。单组仅 48 个正常件，局部曲线不稳定。开发真值参与了横坐标对齐，此表不估计独立部署表现。

## 保留原问题的真实答案

`arm.csv` 为每臂，`paired.csv` 按指定两臂输出右减左。先读 `panel=pooled,mode=mean,target=10%`，另列两开发组。正例分母始终是全部可见件（合并 192 件）或预先定义的微小件，漏报计失败。不可见与正常各 96 件，分别记误报。校准门只控制是否发出报警，不改任何属性回答。无效首符号计错。

|metric|raw 原始答题|zero、5%、10% 的工作点读数|
|---|---|---|
|alarm|vis 实际答 Yes|可见性分差过门|
|loc、type|定位、类型实际首符号各自答对|过门且该题实际答对|
|attrs|定位与类型都实际答对|过门且两属性实际都对，门决定替代可见性题|
|three|原 vis、type、loc 三问实际全对|过门且原三问仍实际全对|
|unique_attrs|去掉无缺陷后两题真值各自唯一最高|过门且满足该诊断，不能计作真实答题|
|loc_specific、type_specific|阴性件答具体属性|阴性件过门且答具体属性|

`mode=mean` 只平均报警分差，实际答题均取原序，对应未门控基线为 `mode=original,target=raw`。原序与换序单列各自真实首符号。带 `_both` 的子项要求表中对应答题条件在两序都满足，仍只用当前模式的一次报警决定。`up/down` 是从 0 到 1 和从 1 到 0 的工件数。门控指标的 `new_alarm_up`、`removed_alarm_down` 数出其中同时改变报警状态的工件，剩余变化来自双方均报警的工件。误报的 up 表示风险增加。校准两臂差分别减同模式零阈值差和对应未门控差，见 `minus_zero`、`minus_raw` 及联合重抽区间。其变化说明读数依赖工作点，不能当作因果贡献率。

**不确定性与选择偏差。** 24 个产品有放回整块抽 2,000 次。每次所有臂、两序、两开发组及校准使用相同产品权重，重算各臂分位点及描述性插值。给出 2.5%、97.5% 分位。覆盖产品构成变化及随之发生的阈值变化，不覆盖固定产品内重新采集校准工件的全部波动、训练随机性或开发选型。开发组早已用于选分支，校准数据也在前期检验中重复使用。不得据校准或插值结果挑门限、权重或路由。仅在实际正常误报和不可见风险一并说明后解释属性收益。若收益只存在于未校准首选或主要来自新增报警，缺乏具体辨认改善的证据。

## 命令

以下为正式入口（unverified）。`jobs` 含所有已登记的开发与校准目录。示例为 [AC5 开发](../configs/ac5-dev.json) 和 [校准](../configs/ac5-cal.json)，共八个目录，其他系列按实际 adapter/route 重复 `--pair`。第一步复用既有评分查首选、AUROC、同题和独立阈值，也可通过 `lt.records --variant control` 分两组登记。第二步直接从相同预测联评，阈值逐项对照 `control_score.threshold_table`，不读取第一步输出。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out="$LT_ROOT/scores/alarm-decision-$(cat /proc/sys/kernel/random/uuid)"
for dev in dev1 dev2; do
  timeout 1500 taskset -c 16-18 "$LT_PY" -B -m lt.control_score \
    --root "$LT_ROOT/manifests" --dev "$dev" --runs "${jobs[@]}" \
    --out "$out-$dev" --shot 1 --bootstrap 2000 --seed 20261228
done
timeout 1500 taskset -c 16-18 "$LT_PY" -B -m lt.alarm_decision \
  --runs "${jobs[@]}" --out "$out" \
  --pair mlp c5_mlp_wide/wide c5r_mlp_rest_second_value/rest_second_value \
  --pair map c5_map_wide/wide c5r_map_rest_second_value/rest_second_value \
  --bootstrap 2000 --seed 20261228
```

## CPU 预检

2026-12-28，gpu41，local-measurement。六份冻结清单及新造分差用于程序核验。原序的校准与开发工件共 864 件，工件 ID、视角 ID、图像摘要各有 864 个唯一值。首轮合成换序题漏给字母语义表，补齐后重测。用两臂统一平移分差、全体校准件并列的极端例子核对量化与插值。严格报警保留所有并列件不报，同一平移能改变零阈值结果，在重新校准后应完全抵消。另测题面同图对齐、属性无效首符号、去空并列、原三问与门控双属性的区别。未使用未登记预测。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ALARM_PANEL_TEST=1 ALARM_DRAWS=2000 timeout 1500 taskset -c 16-18 \
  "$LT_PY" -B -m unittest discover -s tests -p test_alarm_decision.py -v
```

上方命令于 10:31（UTC+8）在 CPU 16–18 执行，6 项通过，含 2,000 次产品配对重抽。联评脚本 SHA-256 为 `3fdb144bc1fc0e27dbfca22441f73efecb122025fe97c537f3a7710fd1d57f33`，测试为 `babe831285fa1fd26029d6d253f5c8e990be20d2166d149846abe738e57a225a`。此预检未涉及正式模型推理或新预测的落盘格式。
