# Q2 · 固定答案字母，换掉干扰项的位置

2026-12-28 · Tier 3 CPU · [配置](../configs/q2.json) · [出题](../lt/distractors.py) · [核验](../lt/distractor_audit.py) · [测试](../tests/test_distractor_audit.py)

## 首个反证（workspace-inference）

主对照看 `training.csv`，`panel=pooled,state=visible,version=concrete`。比较同为 384 步的原序新增工件减原序重复、分层新增工件减分层重复。再看原序 192 减 96、384 减 192 和 384 减 96。前两项固定展示次数，后面同时改变步数与工件数。wide、Full 训练和分层对原序训练作补充比较。八臂都部署同一 wide 路由，首张正常参考 16 个视觉token，待检 64 个视觉token。

- `original` 沿用原题干和菜单。`concrete` 将每个错误具体项换到别的错误具体项位置，保持正确答案和无缺陷项的字母。改题后若原有增量消失，但答案字母和空项均未动，说明收益依赖其余选项的呈现方式。
- 阳性的 `all_wrong` 在 `concrete` 上把无缺陷项与一个已移动的具体项互换，保留正确字母。用 `menu.csv` 中 `source=concrete,version=all_wrong` 单列这一步的变化。阴性两版题面相同，独立题号，须精确复现首符号与候选分数。
- `swap` 从原题只交换正确项和一个错误具体项。阳性保留无缺陷字母，阴性正确项即无缺陷，随交换移动。不同扰动改动的项数与内容不同，不能将两种效应之差全部归于答案字母。
- 题面构造依赖真值，限离线诊断。没有更改选点，也未用实际报警筛选工件。若收益在各版保留，只能说明对本组菜单扰动较稳定，仍可能依赖产品或类别先验。

## 输出与统计

`arm.csv` 的 `actual` 为真实首符号答对，`alarm` 为选择任一具体项，`invalid` 单报无效首符号。`margin` 是真值减最高其余项，`alarm_margin` 是最高具体项减无缺陷。阳性的 `specific` 去掉无缺陷后按字母序解并列，`unique` 要求真值唯一最高，`credit` 对并列均分，`specific_margin` 取真值减最高其他具体项。全菜单及去空并列率为 `all_tie`、`tie`。`type_loc` 要求同件同版两题同时满足，均分积分取乘积。阳性、正常、不可见分开，阴性不报去空正确率。

`menu.csv` 的 `delta` 为同模型改题减原题，`up/down` 计增减件数。`flips.csv` 追踪字母保留与语义首选改变，真实首选限两次都有效。去空翻转另列无并列翻转件数 `unique_flip`，其条件分母为 `both_untied`。阴性去空翻转只描述偏好。

`training.csv` 的 `delta` 为当版 arm 减 base_arm，`interaction` 为此差再减原版 `original_delta`。各率以 0 到 1 为量纲。二值指标保留原版增减件数。对正确率，`original_up` 是原版基准错而目标对的件数，`up_still_right` 计其中改题后目标仍对，`up_still_gain` 还要求改题后基准仍错。报警上升在阴性表示风险增加。对 dev1、dev2 与合并组按产品整组配对重抽 2,000 次，所有版本与模型共用同组抽样，给 95% 百分位区间，未含训练波动或多重比较校正。

## 锁与重放

八份已登记评测作业各读 dev1、dev2 共 384 件，逐图 B1 按版本顺序先 type 后 loc，独立回答八题。核对训练存档、加载权重、题号、干扰项置换、选项与首符号、同图原特征、支持、位置与实际长度。普通 m512 未单独记录适配后向量摘要。历史 A2 四题 B4 的首选与分差可能受批次影响，菜单差及训练增量统一取 Q2 自带的 B1 原题作基准。

gpu41 CPU 预检（local-measurement）。已核对八个训练检查点保存记录，重建两组各 1,536 个题号，模板核验给出含文本和图片的总输入长度 177 与 162。五项核验测试通过。八个相同合成臂的 2,000 次重抽中，训练交互项及区间均为零。以下正式核验命令未运行（unverified）。

```bash
source env.sh
timeout 120 taskset -c 16-18 "$LT_PY" -B -m unittest discover -s tests -p test_distractor_audit.py -v
mapfile -t RUN_DIRS < <("$LT_PY" -B - <<'LOCKED'
from lt.records import labels, read
from pathlib import Path
for job in read(Path("configs/q2.json"))["jobs"]:
    print(labels(job["label"])[0])
LOCKED
)
OUT="$LT_ROOT/scores/distractor-audit-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
timeout 300 taskset -c 16-18 "$LT_PY" -B -m lt.distractor_audit \
  --runs "${RUN_DIRS[@]}" --out "$OUT" --bootstrap 2000 --seed 20261228
```

## 2026-12-28 正式对照

gpu41 · local-measurement。八个检查点各 384 件，每件 2 题 × 4 种菜单，合计 24,576 个独立 B1 请求。全程使用本批原题重测作为基准。以上命令的 CPU 正式调用预留超时 1,200 秒，证据根为 `$LT_ROOT/scores/distractor-audit-20261228T012359Z-gpu41-01aff5c5-abe6-4ad3-aa69-71732bc93dfc`，`summary.json` SHA-256 为 `63960de0dc64bf2bac914b38668342f0e3b19b2ba6cd43370a66fe8f76924161`。输出的 [training 摘录](../results/distractor_training.csv) 保留 visible、type_loc 的 actual、unique、specific、credit，[flips 摘录](../results/distractor_flips.csv) 保留 pooled、visible。保序保列，表中的干预使用真值构造，仅作离线诊断。

- **同 384 步**。192 件可见件中，原序新增相对重复的去空类型和定位都对净增数，原题 +2，只换错误具体项 +0 [−7.8,+8.3] 个百分点。分层对应 +7、+7，后者净增 3.6 个百分点 [−1.0,+8.3]。但原先改对的 13 件换题后只有 8 件仍对，7 件相对重复组仍有增益。要求两题均唯一最高时净增从 +9 变为 +5。按实际回答同时对计，改题后的新增工件相对重复的变化为原序 −8、分层 0。等步扩容没有在这组任务上给出稳健的正增量。
- **同一原序训练路径的 96→192 步**。两题实际同时答对净增在原题、只动错误具体项、移动所有错误项、交换正确字母时分别为 +17、+17、+20、+13 件。只动错误具体项后净增区间 [+4.7,+13.5] 个百分点，原题新增的 21 件中保留 18 件正确，两端仍有差 14 件。去空同时答对只净增 7 件 [−1.0,+8.3] 个百分点。此比较并行改变步数和新工件数。
- 原序权重的具体干扰项换位使类型实际语义回答改变的件数随 96、192、384 步从 45 降至 34、20，定位分别为 20、21、17。回答更稳定也可能源自始终弃答，应与可见报警、正确转移以及同题换图同时读。
