# A6 · 为不同 Adapter 选步和复查预留的工件

2026-12-28 · gpu41 · Tier 3 CPU · [协议](../PLAN.md) · [原数据](DATA.md) · [生成与发布](../lt/selection_data.py) · [测试](../tests/test_selection_data.py)

## 使用边界

两组都取自 Real-IAD 自定义监督划分的 24 个已见产品。**后续训练、监督构造及正常支持候选须排除两组待检工件的所有机位**。二者保留 `role=train` 以调用与 warm 相同的题面和正常参考，接入时按清单名和摘要限制用途。新抽训练件时还须按两组 `group_id` 排除，同一工件只换机位仍属重复曝光。

- `a6_select` 只用于比较预先指定的候选步数。每个 Adapter 独立选择，记录各自所选步数及其对应训练曝光。
- `a6_recheck` 用于冻结选择后的配对复查，同时保留等步比较。不能再根据复查表现回选。各臂使用同一清单、顺序、题面、支持、视觉token 预算与路由轮转。
- 两组共用 warm 的训练支持，条件是已见产品、已见支持、训练题面和新的待检工件。结果仅适于拟合诊断，不能据此声称外部测试或新品泛化。

## 预留规则

[原始划分核验](../../../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/results/DATA.md)固定 Real-IAD 1024 修订 `6713deac4c5fb286c2139b2d674258a25af5ddde`。使用 [A2 输入过滤器](../lt/train_extension.py)逐行累计 catalog 摘要，仅对角色和产品均命中训练白名单的行解析 JSON。跨角色的工件、文件和像素排重沿用同锁历史核验。此次未打开开发清单、校准、留出、封存或 MMAD。未重筛近似重复及同源重编码。

按 [A2](TRAIN-EXTENSION.md) 的分层采样选可见与不可见，取 1,048 像素为面积分界。可见须有至少 60% 前景位于主象限，不可见须核实同实物可见兄弟的非空 PNG。按状态分开，将同产品按类型、象限、视角稳定哈希排序。不可见按六个位置轮转，依次交错选步与复查。可见按同产品每六件一组，每组枚举 720 种排列，选使六路累计计数平方和增量最小的排序，类型、象限、机位权重依次为 2、1、1。以全正常工件补足每产品配额，优先补当前路由的低频机位。每 12 件内按固定种子哈希生成四种位置的排列，两个位置可见，另两个分别正常与不可见。重复该排列三次，使每个零基 `i % 3` 子序列各有 1、2、1 件。每组独立调用 [warm 制题逻辑](../lt/data_build.py)，保留原四问结构。A6 单问只取 vis、type、loc。只在清单整体均衡正确字母，路由内类型、象限及字母仍可能不均。

## 隔离核验

以下均为 gpu41 CPU 的 local-measurement。按 SHA-256 核查 25 份历史训练清单，含 A2 全部顺序、warm、tune 全部扩展、route、pair_train、J2、J4、IP1、绑定及 smoke。按查询和支持识别母集，合并为 6,144 件、6,912 个查询视角。18,499 件训练池另扣历史 S0 的 4,096 件、冲突 1 件和正常参考 48 件，余 8,210 件。其中正常 5,484 件，有合格可见和不可见视角 1,283 件，仅有合格可见视角 1,443 件。选样跳过主象限不明确的 170 个视角。

在 92,495 条训练视角记录上复核视角 ID、JPEG 摘要及带尺寸 RGB 摘要各自唯一。检查新抽选的查询和支持时重新读取图像并核对文件与像素。两组各 576 件，每件一张待检图。每组各 144 正常、288 可见、144 不可见。每个产品每路 8 件，其中可见恰 4 件。每路 48 正常、96 可见、48 不可见。两组均沿用 warm 每机位固定首支持和第二支持，分别覆盖 120 / 240 张不同参考照片。每组 1,728 道单问，另存 576 道绑定题。

button_battery、end_cap、pcb、sim_card_set、toothbrush、toy、zipper 的剩余工件没有不可见视角。这七类的所有阴性取正常件，其他产品补足不可见总量。产品和可见性边际相同，无法平衡每个产品的两种阴性来源。

## 复核与冻结摘要

首次草稿仅按产品、类型及象限排序后轮转。ZW 在选步三路分别为 16、22、34，在复查为 20、25、37。排序末尾的类型易集中在最后一路。加入上述同产品组内置换后，分别为 25、25、26 和 26、26、26。两次的 1,152 个待检工件并集、576 个可见视角与 288 个不可见视角并集均未变。按路由重新均衡机位使 183 个正常件更换机位。首次草稿未发布，保留在 `$LT_ROOT/scores/selection-data-20261228T060415Z-gpu41-c187572d-07b3-4e69-b7ac-bf6314db53f7/`。没有读取模型输出。

| 清单 | 各机位 C1–C5 | 其中微小可见 | 字节 | SHA-256 |
|---|---|---:|---:|---|
| `a6_select.jsonl` | 115 / 115 / 117 / 114 / 115 | 213 | 2,360,972 | `46df531941b3d9990a877d1cdf3c593f7ed5b05cf24765bb9fad728c8a322f3d` |
| `a6_recheck.jsonl` | 116 / 116 / 114 / 115 / 115 | 217 | 2,361,090 | `6860040c1ed97086cbb070780263b47bc2d4f96f3d8d33daf243eb4d419ec9d2` |

微小指前景面积严格低于整图的 0.25%。稀有类别不可单独判断，如 YW 每路仅 1 至 2 件。正式清单在 gpu41 的 `$LT_ROOT/manifests/`。证据目录 D 为 `$LT_ROOT/scores/selection-data-20261228T061223Z-gpu41-cf7fa0a5-2d0c-4a21-a145-d442511c6efc`。D 内 `summary.json` 锁定输入、源码与各组分布，SHA-256 为 `c123dc3b94d7fbc3dcf80837ba997e19558387a56d21ceb1f24f4124cc9295da`。制题者另写 `check.py`，按 25 份输入逐项对照，见 `check.log`。两版差异在 `change.log`。五项合成单测、生成及发布日志分别为同级 `$D.tests.log`、`$D.build.log`、`$D.release.log`。以上均为制题者自查，未作独立复核。本阶段 GPU 用时为零。

从 E001 目录重放到新目录，保留现有正式清单。发布仅用于首次创建，使用下列末行注释命令，换 Python 哈希种子重新生成并逐字节核对。任一目标已存在即拒绝发布。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp"
D="$LT_ROOT/scores/selection-data-$(date -u +%Y%m%dT%H%M%SZ)-$(hostname)-$(cat /proc/sys/kernel/random/uuid)"
taskset -c 16-19 timeout 1380 "$LT_PY" -B -m unittest discover -s tests -p test_selection_data.py -v
taskset -c 16-19 timeout 1380 "$LT_PY" -B -u -m lt.selection_data "$D"
sha256sum "$D"/{summary.json,a6_select.jsonl,a6_recheck.jsonl}
# PYTHONHASHSEED=20261228 taskset -c 16-19 timeout 1380 "$LT_PY" -B -u -m lt.selection_data "$D" --release c123dc3b94d7fbc3dcf80837ba997e19558387a56d21ceb1f24f4124cc9295da
```
