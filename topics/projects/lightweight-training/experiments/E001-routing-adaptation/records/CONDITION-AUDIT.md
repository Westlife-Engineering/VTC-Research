# A4　标记切换与共享训练的独立核验

2026-12-28 · gpu41 · Tier 3 CPU · [预设](ROUTE-CONDITIONING.md) · [配置](../configs/a4.json) · [同件训练损失](MIXED-EXPOSURE.md) · [审计脚本](../lt/condition_audit.py) · [单测](../tests/test_condition_audit.py)

**workspace-inference**　A3 的 wideMix 在 K16 出现两种方向。相对同件单路专训，wide 接收的阴性工件候选 Yes 概率升高，pool 接收的可见工件候选 Yes 概率降低。A4 先检查正确标记能否带来具体属性的辨认改善，再检查是不是标记切换本身、能否排除主要来自报警倾向的改变。本文锁定分析，未读取 A4 训练结果或部署预测，未执行正式评分。

## 接线复核

- [worker 分发](../lt/worker.py#L410) 将普通训练和评测交给 [learn](../lt/learn.py#L19)。初始 m512 建好后再包 [Conditioned](../lt/route_conditioning.py#L96)，复用原投影、GELU 及随机初值。三个零和标记经过 3×1024 调制表，产生 512 维缩放增量和 512 维偏移。关闭标记把这两者同时置零，仍使用本次训练的投影权重。调制表新增 3,072 个标量，合计 3,677,184 个。三标记张成二维，shared 只在一个方向训练，名义参数量相同但有效自由度有别。
- [训练流](../lt/learn.py#L194) 先锁定 wide、div、pool 的轮换和题号，再给每件分配标记。[分配器](../lt/route_conditioning.py#L44) 使用真实路由、按图像 ID 摘要打乱或常量。主配置没有初始权重，A3 父项提供实验追溯。两档各从同一 m512 初始化，单轮 3,072 件，每件三问，8 件一步，384 步，学习率 10⁻⁴，无额外教师。true 的路由和序号余数完全绑定，shuffle 只平衡整个路由内的标记计数，不能保证每批、每产品、每题面都平衡。
- [采样与送入](../lt/learn.py#L335) 使用带本件标记的局部配置副本。只有待检槽接收标记，所有视觉token 使用相同调制。无新增视觉token、文字或图像槽。锁定 448×448、首张正常参考 16 个视觉token、待检 16 或 64 个、原始稠密坐标、BF16 主机与 FP32 适配器。评测按 [decode](../lt/route_conditioning.py#L62) 解析策略，每图原序四问 B4，不按真值选择标记。shared 的 `true` 对三条路线均使用常量 0 号标记，`off` 才是零向量。global 未参与本轮训练，只比较 `wide` 和 `off`，不称为正确标记。
- 预检未发现阻断。正式核验独立重算每件标记、额外输入摘要、问题、批序和部署位置。要求 A4 去掉标记与适配后摘要后，训练记录与同预算 A3-wideMix 逐件相同，部署各路由与 A3 的选点、来源、原始视觉向量和支持完全相同。验证首次更新前各题 CE 完全相同、首批适配后向量恒等、首步调制表梯度为零，随后有非零有限梯度。核验 A4 第 0、96、192、288、384 步检查点、优化器、调制表各标记的缩放与偏移 RMS 和真实部署的父权重。A3 核对初末两步和完整训练流。摘要的 `runs[].changed` 给出同权重下相对关闭标记的 BF16 向量变化件数，另列错标相对正常标记的变化。没有逐层模型重算，摘要变化本身不能证明回答有所改善。

## 如何读估计

**主要终点。** `primary.csv` 仅收合并面板 K16 的 wide 和 pool。对每条路由比较 true 使用正确标记，分别减原 A3、shared 使用常量标记、shuffle 部署名义对应标记。考察可见三问全对、可见去空唯一联合、正常和不可见的实际 Yes，合计 24 个估计。可见三问要求实际首符号在可见性、类型和定位上同时答对。去空唯一联合要求真类型和真象限在各自四选或多选的具体项中分别唯一最高，并列算错。按原始首符号的无效回答计错，不作报警。分组、K64、DIV 和 global 为反查，见 `effects.csv`。正常与不可见的报警增加记为正。

**切换贡献。** 每项指标分别在同工件上计算以下对比，先看 `switch.csv` 的 48 个估计。按 `summary.json` 的 comparisons 复算各臂和方向。百分率或概率乘 100 才是百分点。

| 名称 | 定义 |
| --- | --- |
| `true_total` | true 开启减 A3 |
| `true_trajectory` | true 关闭减 A3，保留整个训练轨迹差 |
| `true_switch` | 同一 true 权重开启减关闭 |
| `true_vs_wrong` | 同一 true 权重，正确减两个错标各自指标的均值 |
| `switch_vs_shared`、`switch_vs_shuffle` | true 的开启减关闭，再扣除对应控制权重的开启减关闭 |
| `match_vs_shuffle` | true 的正确减错标均值，再扣除 shuffle 的同名差值 |

`true_total = true_trajectory + true_switch` 是沿关闭标记这一中间状态的算术分解。关闭点在训练时未直接使用，不能单独识别调制表与基础投影的所有相互作用。若三个正常标记的响应近似但对关闭均有差异，先查共同偏置和非线性。若 true 开启与关闭差很小，但对 A3 总差较大，应优先解释为训练轨迹差异。shuffle 训练时没有“正确”的语义映射，另报 `true_vs_shuffle_avg`，减三个固定标记部署指标的平均。对 AUROC 这表示三个固定策略的均值，不能推作逐图随机标记的 AUROC。

**报警与属性。** 查看 `counts.csv` 中各状态的实际 Yes、类型与定位答具体、三问联合和绑定命中。另报 `vis_mass` 为 Yes 候选概率，属性 `*_mass` 为具体候选合计概率，`*_score` 为最高非空项减空项，`*_margin` 为真值减最强其他具体项，`type_loc_ce` 为两道属性题在屏蔽无缺陷后按具体选项重算的平均 CE。可见性 AUROC 以 Yes 减 No 的分差排序，并列半分。若实际改善伴随报警变化而去空唯一联合、真值分差和条件 CE 无同向变化，应优先保留“空与具体竞争改变”解释。

`flows.csv` 把可见件三问中改对或改错的失败侧分为属性无效、两具体题均正确而只错可见性、至少一题答空、或两题答具体但至少一题错误。另计失败侧去空唯一联合本来已经正确的重叠件数，不能加回总数。主表有利也要复核两个开发组是否同向。三组各使用全体合资格工件，dev1、dev2 各有可见 96 件、正常与不可见各 48 件，合并分母翻倍。同组各臂联合重抽，lo/hi 按产品整块，item_lo/item_hi 按工件，取 2.5% 与 97.5% 分位。合并时同产品跨组共同重抽，AUROC 每次重算。up/down 按逐件估计增加与减少计数。区间不覆盖训练随机性、多重选择或开发复用。

**训练检查。** `training.csv` 用更新前同件 CE 比 A4 与 A3-wideMix，逐题及三题平均，分路由、可见、正常与不可见，附按产品整块配对区间。二选一可见性由 CE 还原训练候选 P(Yes)。不能把这些读数当作部署性能，亦不足以证明梯度冲突。

## CPU 复核

**local-measurement**　2026-12-28，gpu41 CPU。六项合成与一项 A3 训练历史核验均通过。首次历史核验暴露训练分层汇总漏写重抽函数的模块名，修正后全部重跑。A3-wideMix 两档各 3,072 个唯一输入摘要，更新前题均 CE 分别为 1.07917138 与 1.01005387，自身配对点差和区间均为零。A3 快照的 Adapter、Text、模板、pack、logits、优化器及候选 CE 定义与当前版本的语法树逐项一致。原训练路径见 [训练索引](../results/specialization_cost.csv)，仅历史与合成核验，输出至终端。

- [训练配置](../configs/a4.json) SHA-256 `97dc3eaf8c3aef0ad67a3439dc7a3c6bcd900872143a8e6c85cd57fa2dd9fc25`
- [算子](../lt/route_conditioning.py) SHA-256 `34288f923c7c3f536bb0f4593bc87405994e14d08c3f12a9936bc633158bca27`
- [审计脚本](../lt/condition_audit.py) SHA-256 `25e7cfba769505a8d34e8e6de3f275da45122bb5e3e725d68705fc41f93fe4d8`
- [测试](../tests/test_condition_audit.py) SHA-256 `b4f5a94d8e8b1a9f35761ba72fcd402a1f339c4e1ea74cf4956edc3343a3f0b6`

在 E001 目录执行。最后的正式评分命令尚未执行（unverified）。`RUNS` 取已登记通过的六份 `A4-dev-{16,64}-{true,shuffle,shared}`，加 `A3-dev16-16-wideMix` 与 `A3-dev64-64-wideMix` 原始评测目录，顺序任意。自动追溯八份登记通过的训练目录。评测配置须随快照保存在 `configs/a4-dev*.json`。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
A4_AUDIT_HISTORY=1 timeout 1450 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p test_condition_audit.py -v
out="$LT_ROOT/scores/condition-audit-$(cat /proc/sys/kernel/random/uuid)"
timeout 1450 taskset -c 8-11 "$LT_PY" -B -m lt.condition_audit \
  --runs "${RUNS[@]}" --out "$out" --bootstrap 2000 --seed 20261228
```
