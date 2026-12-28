# P1/P2 · 同件两图的收益有多少能保留到独立报警标准

2026-12-28 · Tier 3 · [双图协议](MULTIVIEW.md) · [校准规则](CONTROL-SCORE.md) · [评分](../lt/pair_calibration.py) · [单测](../tests/test_pair_calibration.py)

## 判读顺序（workspace-inference）

主比较为同一训练目标下 P2 加权减 P1 原权重，保留 binary、panel 各自的 task 和 change 四个配对差。先看 72 件可见性变化工件，每件只有一张可见。要求**可见图两序都报警、不可见图两序都不报警**。同时报告另外 72 件双正常工件四次都不报警的比例。每次推理仅输入一张待检图。两视角的机位、正常参考可能不同。

1. 在 `paired.csv` 取 `family=weight`、`subset=change`、`metric=both_images_two_orders`。先核对 `first/raw` 的真实首符号全对，再看 `ordered/zero`。若两者不同，查并列或无效首符号。再把 `ordered/5%`、`ordered/10%` 与零阈值比较。每一栏 `delta` 是两臂在各自规则下的成功率之差，单位为比例。全对指标的 `up/down` 给出救回与丢失的工件数。
2. 同件可见图的 Yes−No 分差严格高于不可见图，且两序分别成立，计入 `first/raw` 的 `ranked_both_orders`。对于分序阈值，每个确定工作点的全对率加 `ranked_but_failed` 恰好等于这个排序率。后者表示两序内都排对，但固定阈值没有同时把两图分开。若所有分差只发生同一平移，每序内的排序和按独立正常分位数校准后的判断都会保持。零阈值收益明显、排序接近且两个校准点都回落，符合工作点移动的解释。校准后收益仍在、排序也改善，能反驳单纯平移。只出现校准收益时还要检查相对正常分布的位置、各机位偏移和并列。
3. 同看 `subset=stable` 的全对率及 `visible/tiny/invisible/normal` 的 `alarm`。分序口径下每图取两次报警平均。正常开发图和不可见图的实际误报率都可能偏离名义水平。误差区间宽时保留不确定性。独立校准不保证两臂在开发集实际误报相同，无法由差值计算因果贡献比例。不得按这批读数选择阈值、权重或路线。

`family=change` 比较同一加权方案下 change 减 task，`family=baseline` 比较各臂减 m512。e1_map 仅为系统参照。所有比较沿用相同工件。无跨模型挑选、无最优阈值搜索。

## 双序与不确定性

- 直接复用 [pair_score.collect](../lt/pair_score.py) 的严格首符号与排序结果。无效首符号按错计。每次按菜单语义计算候选分差。原序与换序各自包含两种选项排列，同件两图的题面相同。原序不固定为 Yes 在 A。
- [control_score.threshold_table](../lt/control_score.py) 对每臂的同一批 480 个独立正常件，按原序、换序、同图两序算术平均三种分差分别取第 456、432 小值，严格大于阈值才报警。并列不拆分。`thresholds.csv` 保存阈值、校准误报数及开发分组读数。零阈值作为固定对照。
- `ordered` 分序判定四答。`mean` 先合并同图两次分差，再用均值的独立阈值每图判断一次，报告 `both_images_mean` 和对应的 `ranked_mean` 排序参照。两种读数都需每件四次请求。`errors.csv` 每视角保留工件、题号、语义与分差。`arm.csv` 给单臂结果。微小沿用可见且 `mask_pixels * 400 < 1024²`。
- `lo/hi` 固定阈值，在各子组内按工件配对重抽，双正常件的两张图不拆。两种校准方式的双图全对差另给 `joint_lo/hi`，在每次重抽中独立重抽正常校准件并重估阈值，同批索引供所有臂和两序共享。`delta_minus_zero` 为校准后两臂差减同口径零阈值两臂差，`gap_lo/hi` 为该改变量的联合重抽区间。均取 2,000 次重抽的 2.5%、97.5% 分位数。区间未包含重复训练和产品迁移的波动，也未作多重比较校正。

## 输入、登记和检查

从实验目录 `source env.sh` 后可按下列方式调用。2026-12-28 在 GPU41 已完成[正式评分 SO3](../results/runs/20261227T232413Z-gpu41-8c264aa5cdba47c292499635e5b1995b.json)，数值见[报告](../REPORT.md)。`RUN_DIRS` 为八臂各一份双图、一份双序正常校准的 16 个绝对目录，`OUT` 为新目录。登记时汇总全部清单摘要，传递完整父 Run，源码与 pairs 变体相同并加入 `control_score.py`、`pair_calibration.py`。校验 `summary.json` 的 `panel.groups`、`arms[].greedy_conflicts` 和 `outputs`。

```bash
timeout 1200 taskset --cpu-list 16-18 "$LT_PY" -B -m lt.pair_calibration \
  --root "$LT_ROOT/manifests" --runs "${RUN_DIRS[@]}" --out "$OUT" \
  --base-adapter m512 --base-route wide --shot 1 --bootstrap 2000 --seed 20261228
```

每臂须同时通过双图与校准的权重、模板、布局、参考、位置、题号、选项、预算和成功退出核验。固定 wide，待检 64 个视觉token、正常参考 16 个视觉token。双图清单 SHA-256 为 `8ec4e2380bd348fce11e36f89cd14ad683faf211541e9e5f8008444ea340289d`，其余沿用原锁。单独跑双图时使用 `pair_mode=eval` 和 `pair_orders=both`。兼容附带 dev1、dev2 的混合 Run，完整核验四题预测与分清单副本，仅计 pair_dev 的 B1 可见性题。校准只允许 cal、cal_rev 的 B1 可见性题。核验双图与校准查询的工件、视角及图像摘要互斥，允许共用冻结的同机位正常参考。

**CPU 预检（local-measurement）**　gpu41，证据位于 `$LT_ROOT/logs/pair-calibration-check-20261227T223256Z-gpu41-6ebe1c46-131a-458d-8233-20a818f9648b/`。首次开发输入检查遇到 Python 3.10 不支持的下标展开，改用显式元组后复验。最终 `dev-validation-03.log` 覆盖 P1-dev-shared、P1-dev-{task,change}、P2-dev-{binary,panel}-{task,change}，各 576 条双图请求通过身份检查。`tests-02.log` 对应下方五项单测。`simulation-02.log` 用八臂相同的合成回答、冻结题单和 2,000 次重抽，验证全部配对差为零。模拟覆盖计分与表结构，未以正式校准预测评分。

```bash
timeout 120 taskset --cpu-list 16-18 "$LT_PY" -B -m unittest discover -s tests -p 'test_pair_calibration.py' -v
```
