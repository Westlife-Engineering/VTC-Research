# 单图专项训练的新增工件与重复曝光

2026-12-28，gpu41，Tier 3 CPU。数据和统计为 local-measurement，训练建议为 workspace-inference。[实现](../lt/tune_extension.py)与[测试](../tests/test_tune_extension.py)只准备草稿，未发布面板、建视觉缓存、加载权重或进行训练。适用于 [V1](../configs/v1.json) 和 [E1](../configs/e1-c1.json) 的三道单问。P1 仍用原双视角 `pair_train`，本次没有新增配对件。

## 等步数设计

| 清单 | epochs | 目的 |
|---|---:|---|
| 原 `tune` | 4 | 原序重复 384 件 |
| `tune_plus_1536` | 1 | 原 384 件不变，追加 1,152 件 |
| `tune_random_384` | 4 | 固定随机序重复同一 384 件 |
| `tune_random_1536` | 1 | 逐 384 件换序，首段等于上一清单 |
| `tune_mixed_1536` | 1 | 全池换序，单独诊断先后顺序，只有末步工件集合一致 |

每臂单一路由、固定同一 A1 第 96 步权重、同一特征及可训练模块、学习率、优化器、种子与预算。以 V1 为例，quad、待检 64 个视觉token、同机位首张正常支持 16 个视觉token，三问 `["vis","type","loc"]`，每 8 件更新，依次比较第 48、96、144、192 步。按各自相同前缀做原序与随机序的重复对扩容，先检查首 48 步参数轨迹。不要把已训练 48 步的专项权重再当第零步，也不拼接重复身份的 JSONL。随机序只依赖长度和 Python Random(42)，在窗口内排列完整四件组，再在每组内排列。每次更新保持正常、可见、不可见各 2、4、2 件，随机化会改变小批成员。绑定只留题，不进单问训练。

用 [learn.stream](../lt/learn.py) 在 CPU 构造 quad、wide 两路各五个独立序列。每臂 1,536 次待检曝光、4,608 次单问，重复臂不同单问 1,152，扩容臂 4,608。两对首 384 次曝光完全相同。重复与扩容各用 116、120 张不同首支持照片，差异为 zipper C5、wooden_beads C3、u_block C3、vcpill C2。这四张均在 warm 出现过。扩容量效应仍含机位覆盖、先验及曝光频率变化。

## 隔离与分布

继承[原数据核验](DATA.md)和 [A2](TRAIN-EXTENSION.md) 的 Real-IAD 1024 修订、S0 排除集、seed 42 和 per-camera 正常支持。只解析角色索引中 train 且属于训练白名单的记录。18,499 件扣除 S0 4,096、额外冲突 1、五视角全正常的参考 48、warm/tune/route/pair_train 共 2,688，另扣 A2 在 warm 外的 2,304 件。八份已发布 A2 清单逐一核摘要、前缀和每四件组的原字节多重集。剩余 9,362 件，正常 5,772，兼有可见和不可见 1,804，合格视角仅可见 1,786。抽样按训练产品、状态、机位和 1,048 像素面积分层，跳过主象限前景不足 60% 的 142 个视角。不可见核实同件阳性兄弟。沿用 A2 的历史 Fourier 指纹比对。未读未开放开发清单、校准、封存、整类留出或 MMAD。其身份与跨角色文件及像素隔离依赖同一 catalog 旧锁与原核验，本次没有重筛这些区的近重。

逐图核验已用范围内 7,772 张 JPEG 的文件与 RGB 摘要，无异视角重合。含已打开 dev1/dev2 的 236 张 bank 支持、240 张训练支持。对同产品且至少一端为新增图的 347,630 对，以 Pillow BOX 灰度 96² RMSE 筛查，最低 1.906/255。9 对不高于 3/255，均在训练范围。OpenCV 面积插值最低 1.889/255，最近一对为 terminalblock 的 route 与新增查询，感知哈希距离 2。无人为删对，均未到 1.5/255 合并线。相似背景及其他近重仍可能存在。

每面板含 24 产品。微小按 `0 < mask_pixels × 400 < 1024²`。末列在可见件中依次计产品 × 机位 × 类型单元数、单例数及有多个真实象限的单元数。

| 面板 | 正常 / 可见 / 不可见 | C1 至 C5 件数 | 微小 | 左上 / 右上 / 左下 / 右下 | 单元 / 单例 / 多象限 |
|---|---|---|---:|---|---|
| tune | 96 / 192 / 96 | 76 77 77 77 77 | 144 | 52 / 53 / 42 / 45 | 157 / 127 / 23 |
| 新增 | 288 / 576 / 288 | 229 231 231 230 231 | 430 | 149 / 152 / 133 / 142 | 310 / 150 / 111 |
| 合计 | 384 / 768 / 384 | 305 308 308 307 308 | 574 | 201 / 205 / 175 / 187 | 353 / 128 / 160 |
| dev1 | 48 / 96 / 48 | 38 39 37 39 39 | 68 | 29 / 25 / 16 / 26 | 87 / 79 / 5 |
| dev2 | 48 / 96 / 48 | 38 39 38 38 39 | 73 | 22 / 28 / 24 / 22 | 89 / 82 / 4 |

原、新增、合计每产品的正常与可见分别为 4/8、12/24、16/32。合计 120 个产品机位都有阳性，其中 112 个有多个真实象限。按 AK、BX、CH、HS、PS、QS、YW、ZW 顺序，可见类型从 30/6/15/34/9/41/3/54 增至 118/15/56/154/33/172/7/213。dev1 没有 YW，dev2 只有 3 件。

不可见件原每产品 4 件，新增为 0 至 16 件。button_battery、end_cap、pcb、zipper 的剩余训练池均无不可见视角。建议保留全分母并附报这四个产品在 dev1、dev2 各 9、7 件不可见的误报。每产品、机位、状态、可见类型及象限详见 `generate.json` 的 `distributions`，包括 `visibility_by_product`、`product_camera_visibility`、`product_camera_type_locations` 和 `cells.product_camera_type`。

## 先验能否解释开发答案

复用 [exposure_audit.prior 和 matched](../lt/exposure_audit.py)。下表每格为 dev1 / dev2，各固定 96 件阳性。按同产品机位训练众数猜测，缺单元退回全局，平手按语义排序。联合按具体类型与象限同时命中。末列为连同产品机位的完整联合真值曾在训练出现。

| 暴露集合 | 类型命中 | 位置命中 | 联合命中 | 联合已见 |
|---|---|---|---|---|
| tune | 32 / 26 | 23 / 30 | 7 / 5 | 13 / 10 |
| 仅新增 | 28 / 28 | 37 / 33 | 7 / 9 | 38 / 31 |
| 合计 | 33 / 25 | 35 / 34 | 7 / 7 | 42 / 39 |
| warm + tune | 33 / 29 | 25 / 40 | 8 / 13 | 46 / 34 |
| warm + 合计 | 27 / 26 | 32 / 32 | 11 / 8 | 61 / 57 |

- 表中 warm 加专项按不同工件等权合并，重复 4 遍不产生新身份。该统计不能还原模型对各阶段的权重。固定 warm 加原始与扩容两套单元，均至少有两个阳性且第一名不并列。两次猜同一答案且均错的位置有 37/63、28/65，类型有 34/61、26/44。进一步给真实类型后，位置仍有 17/24、10/18，给真实位置后，类型仍有 8/17、19/26。后一组条件只用于离线诊断，见 `diagnose.json`。这些固定样本适于检验模型是否纠正众数，还需报告原正确转错的数量。
- 同产品机位且同一首支持下，位置不同的可见件有 17 / 16 对，其中同类型 6 / 4 对。类型不同有 18 / 18 对，其中同位置 7 / 6 对。仅位置题 0 / 1 对、类型题 0 / 0 对的完整提示逐字相同。配对可能共享工件，按工件重抽。直接比较两图会掺入选项顺序效应，后续宜统一题面和顺序后固定两图异真值对，比较两题同时答对。这里没有筛选模型预测，亦无实图性能结论。

## 证据与复验

GPU41 的 `$LT_ROOT/scores/tune-extension-20261227T234101Z/`。草稿只在该目录及重放目录，正式接线需另核摘要、发布所需面板并为新增图准备缓存。工作树基线沿用 [A2](TRAIN-EXTENSION.md)，当前文件摘要见 `review.json`。以下为 SHA-256。

| 文件 | SHA-256 |
|---|---|
| draft/tune_plus_1536.jsonl | `237ee73f324d345222e72e541992e0499e4cc98e6ad5c7c4d21d40b04875c281` |
| draft/tune_random_384.jsonl | `b118a785f2bd3fb4e3dddd9a43dd70b303eb07e80e7b767899734ab44d596de1` |
| draft/tune_random_1536.jsonl | `3f907ae9442769783430cf34374d8a6432de4c0bb9e497e8b52d5527a413a1e2` |
| draft/tune_mixed_1536.jsonl | `13dfc93d8a07eeda7d76285c0d97fd91d98ec143daedd37ced633b0ce87fc452` |
| generate.json | `b5873cbc2996d836d838b4420d075855c76b59405a71cbcf884cbd8c2cd4bed3` |
| screen.json | `f4da9e5c2daede1cf496a6657bd72dd225c24f33512fc518c2c97f48a63a4b69` |
| review.json | `8b41a7c4cc34961dd7ac07764849d71a16cef0b5ae081092401272bbd23f47eb` |
| diagnose.json | `8f4819373952f2bf90d435e0ce1ef08b91f66205640b86cd4e0b45bfb9f44102` |

`pilot.log`、`generate.log`、`replay.log` 记录三次生成，逐字节一致，1/2-shot 题单校验通过。初筛由试制件调用 `base.screen`，复核前对正式草稿比对输入摘要。补充 diagnose 后，旁目录 `tune-extension-20261227T234101Z-replay/generate.json` 的 SHA-256 为 `e851b41952ae5f16881fde55d2f8c492ddbe0d0dc1b32d5b9db6c03efecad16f`，仅模块自身源码摘要变化。另见 `invisible.log`、`slots.log`、`stream-input.log`、`stream.log` 及六项单测 `test.log`。表格初稿误记 dev2 C4 为 39，逐格核对后改为 38，见 `record-check-before.log` 与 `record-check.log`。均为制题者 CPU 自查。

从 E001 目录重放至新目录。Python 入口为 `lt.tune_extension.run(action, Path(LT_ROOT), workspace)`。screen 依赖 generate，review 依赖 screen，diagnose 只依赖 generate。

```bash
source env.sh
a="$LT_ROOT/scores/tune-extension-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$a"
export TMPDIR="$a" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for step in generate screen review diagnose; do
    py="$LT_PY"
    if [ "$step" = review ]; then
        py="$HOME/vtc-envs/block-local-official/bifocal/bin/python"
    fi
    timeout 1200 taskset -c 8-11 "$py" -B -u -m lt.tune_extension "$step" \
        --workspace "$a" >"$a/$step.log" 2>&1
done
timeout 120 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests \
    -p test_tune_extension.py -v >"$a/test.log" 2>&1
```

## V2 发布复核

上述 CPU 草稿经 [tune_release](../lt/tune_release.py)核查后，于 2026-12-28 发布到 GPU41 本实验运行目录。核对四份生成和复核报告的摘要、四个面板与原 tune 的逐字节关系、补充已开 dev3a、pair_dev 和 cal 的工件 ID 互斥检查。扩容对照只用 `tune_plus_1536`，另外三份留作随机曝光与顺序复查。以 `"$LT_PY" -B -m lt.tune_release` 复验，现场 `$LT_ROOT/logs/tune-release-1.log`。
