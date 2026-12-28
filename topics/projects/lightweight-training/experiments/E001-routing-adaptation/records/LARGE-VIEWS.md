# DScale5 · 同样多的新图，更换正常待检工件

2026-12-28 · gpu41 · Tier 3 CPU。[训练计划](../PLAN.md) · [原始盘点](SCALE-INVENTORY.md) · [父清单](SCALE-PANELS.md) · [构建程序](../lt/large_views.py) · [合成测试](../tests/test_large_views.py)

**首要对比为 newnormal 减 camera。** 两臂均在 5,376 张训练图后接入 3,840 张此前未曝光的图。每个正常待检位置，camera 用前缀工件的另一机位，newnormal 用同产品同机位的全新正常工件。两臂逐位使用相同正常参考、路由、题面和真值。可见与不可见的异常件逐行完全相同。该对比只检验正常待检工件多样性，不能推断新增异常工件或更换正常参考会怎样。以下清单统计为 local-measurement，比较解释为 workspace-inference。训练曝光按计划计，训练及质量结果另查运行记录。

## 接入与隔离

前缀按原序拼接 `a2_original_3072` 与 `scale_new_2304`，共 672 步。每次更新 8 件，2 正常、4 可见、2 不可见。后缀每连续对齐的 24 个位置里，Global、DIV、Pool 各有相同的 2 / 4 / 2 组成。按全局位置轮换三路，三臂每个位置都沿用前缀原行的路由。待检和正常参考分别为 64、16 个视觉token，1-shot 固定读同产品同机位第一支持。绑定题仅保留字段，训练按可见性、类型、象限三问计。

- 沿用 DScale1 的 Real-IAD 1024 监督 train 白名单，核对 25 份旧训练清单及 DScale2 三份清单。S0、冲突、其他训练、48 件正常支持、A6 两组各 576 件及所有同件机位均排除作新件。A6 只核摘要并提取排除身份。父清单用去严格池中的 2,304 件后，剩 4,754 件，其中 4,620 件五机位全正常。未读取开发、封存或任何预测。
- replay 只从前缀抽同件同状态同类型且有另一机位者。camera 另排除 `scale_camera_2304` 里的 2,304 个历史视角。按正常 / 可见 / 不可见计，Global 候选为 465 / 768 / 362，DIV 为 450 / 769 / 337，Pool 为 429 / 768 / 380。三路各取 320 / 640 / 320。不把可配对样本视为前缀的随机代表。
- 先按路由和状态固定配额，以整数最小费用流最小化重放样本的产品计数平方和乘 30 加产品机位计数平方和。先分配全量，再从中分配前 3,072 件。每段按稳定哈希排四件组，四种位置的状态排列重复三遍。固定重放样本后在各产品内给 camera 分配新机位，联合控制早期和全量机位计数的平方和。newnormal 从同产品严格池按稳定哈希不放回抽取，跟随 camera 的机位。

## 累计曝光与匹配偏差

累计 8,448 次曝光对应 1,056 步、25,344 题次，累计 9,216 次对应 1,152 步、27,648 题次。下表各格依次为完整轨迹的不同工件 / 不同待检图 / 不同单问题号。每个待检图只走一条路由，故不同图与路由的组合数等于不同图数。各臂 1-shot 参考均为 24 件、120 张。

|后缀长度|replay|camera|newnormal|
|---:|---:|---:|---:|
|3,072|5,376 / 5,376 / 16,128|5,376 / 8,448 / 25,344|6,144 / 8,448 / 25,344|
|3,840|5,376 / 5,376 / 16,128|5,376 / 9,216 / 27,648|6,336 / 9,216 / 27,648|

三臂的产品、状态、路由、单问题面与选项逐位置一致。replay 和 camera 的可见性及类型答案也相同，换机位后象限真值和对应字母在前段改变 1,105 / 1,536 个可见位置，全量改变 1,390 / 1,920 个。对应的参考照片全部更换，参考工件保持不变。camera 减 replay 同时反映视角、参考照片和象限真值变化。camera 和 newnormal 的全部答案、正确选项和两张参考映射逐位相同。正常位置因换图更新题号，前段 768 个、全量 960 个，其余位置整行保留。

|后缀|每产品|每产品机位格|C1 至 C5|
|---|---:|---:|---|
|前段 replay|128|18–28|616 / 618 / 606 / 613 / 619|
|前段 camera、newnormal|128|25–26|616 / 613 / 612 / 615 / 616|
|全量 replay|149–161|18–36|775 / 774 / 760 / 754 / 777|
|全量 camera、newnormal|149–161|29–33|768 / 766 / 770 / 769 / 767|

全量 switch 149 件，其他产品 160–161 件。按 Global、DIV、Pool 分开，每产品前段各有 24–68、24–65、21–68 件，全量各有 34–75、33–71、31–81 件。newnormal 新正常件每产品前段 7–64 件、全量 16–64 件。不同产品获得的新正常件数量不相等。全量三臂可见性答案 A / B 为 1,885 / 1,955，类型正确字母各有 407–454 次。位置正确字母各有 716–827 次或 721–805 次，分别对应 replay 和两组新图。分路完整分布见 `summary.json` 的 `windows`，累计轨迹见 `trajectories`。

## 数据锁与审计

Real-IAD 1024 修订 `6713deac4c5fb286c2139b2d674258a25af5ddde`。父清单及全部隔离摘要、训练掩码缓存锁见下列摘要的 `train`、`previous`、`reserved`、`identity`、`catalog`、`data_lock`、`mask_facts`。沿用 [DScale2](SCALE-PANELS.md) 的事实缓存筛选机位。重新核验 10,176 张不同待检图和 240 张支持映射的 JPEG 与带尺寸 RGB 摘要，复查所选视角的原始 PNG 前景、主象限至少 60% 和官方类型，不可见图逐件核阳性兄弟。沿用历史跨角色隔离，未重筛近似背景。通过 1-shot、2-shot 结构验收。另从文件回读核验图号、路由、题面和字母还原的语义答案。八项合成测试通过。上述为自查，未经独立审查。

gpu41 工作树基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加摘要所列源码。Python 3.10.18，NetworkX 3.4.2。证据目录 `$LT_ROOT/scores/large-views-f4ad47c0-671e-4410-a74e-19b5c92713b0`，含 `build.log`、`tests.log`、`readback.log`。本程序只生成候选，正式清单另按摘要核对和发布。

|文件|SHA-256|
|---|---|
|summary.json|`2f29f17ea858ddf9d9da55066ca9c74e163487660a1b6f6059fd97dffb10dc16`|
|large_replay_3840.jsonl|`6d532da5e18536667175959ad88f6ff7eb2b3da4bdcdff8473f33eede46cdc70`|
|large_camera_3840.jsonl|`03b7be413f7c700911e67907a13ab27770c8e0021985f977006ba0768824664b`|
|large_newnormal_3840.jsonl|`9603b4dd4b6a7912ff22dda2cd33da0d3b88f5b9ecb80d413831569417ce28b9`|

首次启动的 `$LT_ROOT/scores/large-views-817c294f-4d3e-4900-8061-298f13e86b69/build.log` 记录空目录检查与预建日志冲突。只允许新目录预存 `build.log` 后换目录完成。复查构建命令如下。

```bash
source env.sh
export TMPDIR="$LT_ROOT/tmp" CUDA_VISIBLE_DEVICES=''
run_large_views() { taskset -c 44-47 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 1460 "$LT_PY" -B "$@"; }
D="$LT_ROOT/scores/large-views-$(cat /proc/sys/kernel/random/uuid)"
mkdir "$D"
run_large_views -u -m lt.large_views "$D" 2>&1 | tee "$D/build.log"
run_large_views -m unittest discover -s tests -p test_large_views.py -v 2>&1 | tee "$D/tests.log"
```
