# DScale4 · 同张待检照片还能改变哪些训练输入

2026-12-28 · gpu41 · Tier 3 CPU · [DScale1](SCALE-INVENTORY.md) · [DScale2](SCALE-PANELS.md) · [变换与审计](../lt/view_diversity.py) · [测试](../tests/test_view_diversity.py) · [计划](../PLAN.md)

**同一张照片改压缩方法，2,304 张都得到了三个不同的待检特征序列。** 若改三问的选项顺序，6,912 次监督中有 6,872 次更换正确字母，未增加任何新事实。第二参考的 120 张照片已从首次盘点的零命中补齐至全部命中。[复核](#第二参考复核)发现，切换参考后全部 768 张 Global 图都重新选了点。这里的数量来自训练清单、训练缓存和 CPU 复算（local-measurement）。配对、归因边界和候选方案为 workspace-inference。无训练、质量评测或复查数据读取。这里仅核对训练输入，正式续训情况另查[入口与运行约定](VIEW-FORK.md)及注册记录。

## 同一个原序前缀和后缀

每个架构各用自己的 A2 或 A6 原序第 384 步，复制权重、优化器、调度器和随机状态。固定后缀为 `scale_replay_2304.jsonl` 原序，每步 8 件、每件可见性 / 类型 / 象限三问，新增 288 步，对照累计 480 / 576 / 672 步。不训练绑定题。整条轨迹按计划为 5,376 次曝光、3,072 个独立待检工件和照片、9,216 个独立语义题号。每次各图原生 256 个视觉token，待检压到 64，单张正常参考压到 16。

|arm|路由循环|参考槽（零基）|相对 replay 的变化|
|---|---|---:|---|
|replay|Global → DIV → Pool|0|逐行重放原照片、题面和路由|
|route_plus|DIV → Pool → Global|0|全体改为下一种压缩方法|
|route_minus|Pool → Global → DIV|0|全体改为上一种压缩方法|
|support2|Global → DIV → Pool|1|同产品同机位的另一正常件，同时用于选点和参考输入|
|options|Global → DIV → Pool|0|只重排三问选项，联动更新答案字母和损失目标|

逐行检查过重放行和 3,072 行前缀的原行完全相同、下标模三相等。各臂后缀每路 768 件，每 24 件的每一路都是 2 正常、4 可见、2 不可见。正反轮换都锁定同位置的工件、机位、参考、题面和监督，三臂合起来每张图恰好走遍三路。每条单独的轮换轨迹只给这 2,304 张重放图各补一种新方法。单个 8 件批次内的路由计数可从 3 / 3 / 2 轮换，产品、缺陷类型与路由的联合分布也会改变，不能把结果当作单一路由优劣。

### 真正改变了多少视觉输入

以训练缓存中 448²、BF16 的 merger 输出和第 16 块为输入，用 [Routes.route](../lt/routes.py) 在 CPU 重算，再对 Adapter 前的 64 × 3,584 有序 BF16 特征字节取 SHA-256。核对缓存键、文件摘要、网格、形状、精度和有限性。相同照片三路各自的 2,304 个摘要均互异，replay 与任一轮换合计 4,608 个，三臂合计 6,912 个。Global 与 DIV 的 64 个锚点交集为 8 至 28 个，中位 17 个，均值 17.52 个。Pool 对每个 2×2 区域求均值。此处仅统计后缀，未把重复三问计为三种压缩特征。CPU 与 GPU 的浮点排序可能有差异，正式训练还应核对实际 `slot_info`，不能用这些摘要代替 GPU 运行证据。

第二参考与第一参考分属两组各 24 个正常工件。逐行核对 OK 路径、工件 ID、产品、机位、照片 ID、URI 和 SHA-256。两组 240 张照片的清单摘要互异，均与待检工件分离。按产品 × 机位取首行得到 `support120.jsonl`，每个位置只需一条原行，保留两个原槽。准备缓存用 `slots=[1], ref_k=[16], side=448, taps=[16]`，第二参考固定为 1-shot。未在此次清单审计中解码原始 JPEG。首次复算核过首参考压缩后的 120 个不同摘要。第二参考无缓存时，`visual.jsonl` 里的 `global_second=0` 表示没有观测。

**归因要分两步。** DIV 和 Pool 的待检特征不读参考。Global 的第 16 块偏差分数依赖正常参考，故 `support2` 在 768 个 Global 位置还可能改变待检特征。若拆分，另设只换参考输入的分支。用 `host.images(row,[0,1],must_hit=True)` 读取双参考，以 `Routes(pair.q,pair.refs[:1])` 生成原待检槽，用 `Routes(pair.refs[1],[]).route("pool",16)` 替换参考槽。解码器仍收一张参考，记录选点用槽、解码用槽和每件三次缓存读取，核对原待检槽索引和特征。与 replay 比只换参考输入，再与 support2 比 Global 重选影响。该拆分未接入训练。

## 选项变化与题号

按 [v1 构造规则](../lt/data_build.py) 保留 `SHA256("42/v1/{view_id}/{field}")` 题号。每题原有题干、语义选项集合、正确语义、候选字母集合与作答指令不变。用固定种子 42 的哈希按图和题型打乱位置，分别在每个 96 步段 × 路由内分配尽量均匀的正确字母。再两两交换目标，尽可能避免与原字母相同。其余选项按原题号和语义键的哈希排序。每段及累计各端点，无论总体或分路，每题型各字母计数相差不超过 1。未约束按产品或真实类别的条件分布。该方案会改变原本略有偏差的边际，测到的是这种受约束的重排效果。

|新增步|可见性更换字母|类型更换字母|象限更换字母|
|---:|---:|---:|---:|
|96|753 / 768|768 / 768|768 / 768|
|192|1,510 / 1,536|1,536 / 1,536|1,536 / 1,536|
|288|2,264 / 2,304|2,304 / 2,304|2,304 / 2,304|

后缀可见性 A / B 各 1,152，类型 A 至 I 各 256，象限 A 至 E 为 461 / 461 / 461 / 461 / 460。每段每路可见性各有 256 题，要达到 A / B 各 128，至少要保留原 A 数距 128 的绝对差那么多题。九组下界合计 40，实际达到下界。三题型在新后缀内的不同完整题面数是 2 / 2,293 / 120。更换题面与有效监督字母的次数逐题一致。用 [worker.task_ce](../lt/worker.py) 和按候选索引递增的合成 logits 单独复核了目标变化次数，不能由此推断模型损失或效果。

首次实现只轮换全体字母余数，累计 192 步时部分路由的类型字母没有平衡。改为九个分段路由格分别从预定字母起轮排。20 组分段及累计检查、六项合成测试均通过。该项为自查。

## 训练接入

[原序续训实现](../lt/scale_fork.py) 的锁只认原协议。新 worker 先对完整原行核验身份和前缀匹配，按后缀局部下标使用以下接口，再按步切分。不要把已变换的选项重新传入原行锁。下列为接入示意，未执行训练。

```python
from lt import learn, view_diversity as vd
rows = vd.transform(locked_replay_rows, arm)
suffix_config = dict(c, **vd.settings(arm))
order = learn.stream(rows, suffix_config)
assert order == [vd.presentation(row, i, arm) for i, row in enumerate(rows)]
```

`host.images` 读取同一配置的 slots。每次从变换后的行取题，按 `vd.presentation` 核对实际路由、参考和题号。options 与 replay 的 stream 完全相同。启动和恢复时应额外锁定 `vd.rows_hash(rows)`，再逐题核对候选 token、选项语义次序、target 和 prompt 摘要。options 的变换行摘要为 `976927cb66a3cf275bf9b13cd5b6c8a273f13e03a5efe5550406b3d45d211743`。其余四臂均沿用 replay 摘要。原清单、配置和注册未变更。

## 预算候选

另设待检预算变化，固定原路由、问题、图片和第一参考。每步 5 件给 16 个视觉token，另 3 件给 144 个，合计 512，与固定 64 × 8 相同。每 96 步内，每路 256 件中 96 件取高预算，正常 / 可见 / 不可见为 24 / 48 / 24。可将每个曝光位置作为从步到路由 × 状态的容量 1 边，以工件哈希为代价，整数流分别满足每步 3 条和各组配额。所有边先赋 3/8 即有可行分数流，整数容量保证存在整数解。需另锁调度表，适配按实际 k 核对的审计，Pool 的 12×12 网格在原 16×16 上会出现不等面积分区。视觉token 总数相同仍可能有不同的注意力开销、耗时与上下文长度。未生成或运行此候选。

## 证据与重跑

基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加工作树增量。源文件 `lt/view_diversity.py` SHA-256 为 `9fbcd93a643f175535178f53261a460848f20afbd223368217e7579b79e139f7`。输入来自 gpu41 的 `$LT_ROOT/manifests`，前缀和后缀锁见源码 PREFIX 与 REPLAY。模型和数据修订同 [PLAN](../PLAN.md)。证据均在 `$LT_ROOT/scores`，未发布新清单。

- V 为 `view-diversity-20261228T070425Z-e6d01236-6242-4101-840a-fc49c16cb060`。首次以 Python 入口调用 `paired_train`、`minimal_support`、`visual`，同级 `.visual.log` 记录统计。若第二参考缓存已就绪，重算会增加第二参考字段。
- D 为 `view-diversity-20261228T070555Z-54f18d44-a04b-45d4-818b-5a7a817cae0f`。运行下方模块命令时未指定 `--visual`。同级 `.log`、`.tests.log`、`.check.log` 分别记录清单审计、测试和内存清单验证、合成 CE 复核与锚点交集。首次字母分配检查中止于 `view-diversity-20261228T070524Z-95a1d170-66ff-4abe-9fa7-6e02099b381c`，仅写出同摘要的辅助清单，未产出通过的统计。

|文件|SHA-256|
|---|---|
|V、D 的 support120.jsonl|`e79251e002a5d3b1d61e4a25b754cbb56226bc40f7777033dd87431df3523b88`|
|V/cache.jsonl|`94f14b72cbb0c0ce550216591ea3db8692db289801f3f4811f2a2c7c70e76574`|
|V/views.jsonl|`4102f737cbaadc6ee6549eae5f5a3fea8faa3df298d80eb9f7b5e1633d872082`|
|V/visual.jsonl|`1cf9a6731173ccfee617a0a1888296388ab41d5e6650a06a63827d6acbbd7689`|
|D/arms.jsonl|`d8495e14db9413924e206bd3777aa80121867c72e9073d7e5bed716912dc93ea`|

```bash
source env.sh
export CUDA_VISIBLE_DEVICES=''
D="$LT_ROOT/scores/view-diversity-$(date -u +%Y%m%dT%H%M%SZ)-$(cat /proc/sys/kernel/random/uuid)"
taskset -c 12-15 timeout 1400 "$LT_PY" -B -u -m lt.view_diversity "$D" --visual 2>&1 | tee "$D.log"
taskset -c 12-15 timeout 1400 "$LT_PY" -B -m unittest discover -s tests -p test_view_diversity.py -v 2>&1 | tee "$D.tests.log"
```

## 第二参考复核

2026-12-28 · gpu41 · Tier 3 CPU · local-measurement。[DScale4-cache 的登记记录](../results/runs/20261228T071918Z-gpu41-5184fe1b3d424d83a1081e4ef7c71fcf.json)与[缓存配置](../configs/view-cache.json)记录了 120 行准备作业。训练参考清单现已按原摘要发布为 `view_support120.jsonl`。核对登记记录、证据目录索引和 120 行 `images.jsonl`，全部待检视图 ID、第二参考 ID、待检图的 merger 与第 16 块张量摘要、第二参考 merger 摘要均与当前缓存一致。第二参考压至 16 个视觉token 后，120 个特征摘要互异，且无一与首参考组重合。重放后缀 2,304 个位置全部换了参考特征。

**第二参考会在所有 Global 位置改变待检特征。** 从同一训练缓存按首、次参考各独立重算一次 Global。每张图从同一 16×16 网格选 64 个位置，换入量为第二组中不属于第一组的索引数。分母只取走 Global 的图。768 件的 49,152 个位置合计换入 13,820 个，占 28.12%。每件的选点集合和待检特征摘要同时发生改变。其余 1,536 个 DIV / Pool 位置的选点或分区计算不读取参考。这里的 CPU 重算验证输入变化，未衡量答题收益。

|Global 所见状态|改变件数 / 件数|每件平均换入|中位|范围|
|---|---:|---:|---:|---:|
|正常|192 / 192|19.08|19|5–39|
|当前视角可见|384 / 384|17.27|17|5–34|
|异常件当前视角不可见|192 / 192|18.36|19|5–34|
|合计|768 / 768|17.99|18|5–39|

**后续判据（workspace-inference）。** 若 support2 与同架构 replay 的差异能在配对端点复现，值得在该架构补做一臂。让第一参考负责待检选点，第二参考单独送入解码器。与 replay 比可估计固定选点换参考的效应，与 support2 比可估计固定第二参考输入后重新选点的效应。两者都是给定条件下的效应。若要检查交互，再补第二参考选点、第一参考送入解码器，组成完整 2×2。单看 DIV / Pool 子集也无法替代这组对照，路由对应不同训练照片且共享更新。若差异仅为偶发波动，先保留这里的输入证据，暂缓新增训练。

### 缓存和选点证据

训练准备运行 `$LT_ROOT/runs/20261228T071918Z-gpu41-5184fe1b3d424d83a1081e4ef7c71fcf` 的 `evidence.json` SHA-256 为 `f102ae340ce99921c8a2ce84be56e609b4db163310360c31d2b67c82febd86ec`。本次 CPU 输出 R 为 `$LT_ROOT/scores/view-diversity-20261228T072504Z-70cf02a7-1567-4f6b-88d3-db47c3bce49c`。按上节 `--visual` 命令复算。`R.log` 记录进度，`R/anchors.jsonl` 按重放位置保存两组 Global 索引及压缩特征摘要。

首次交叉核对在 `R/check.log` 中止，原因是选点已生成而主复算尚未写完 `cache.jsonl`。主复算结束后再执行 `R/recheck.py`，逐行比对保留的 768 组索引和摘要，确认完全一致。还核对了首次盘点的全部 2,424 个缓存文件摘要未变，本次增至 2,544 个。清单、三路原特征、原参考、选点交集与首次盘点一致。[八作业的配置检查](VIEW-FORK.md#第二参考登记后的配置复核)也写在同一复核日志中。

|R 内文件|SHA-256|
|---|---|
|cache.jsonl|`863eb4efedc83e614a391dbf7ea70df2f956d4da525be057c9c87daeb764e06b`|
|views.jsonl|`8cb0bcc78f21c6eacefcc34ec9a87f55398c3a1c9125bd9fe84e278ed632787a`|
|visual.jsonl|`6965b369e8e786d3dc18afd57e5f2fc83fcdcc9e5db4553d744a16d437a9100c`|
|anchors.jsonl|`5465da6f725776164b98bb58bf94ebf4367e270ab542f2ce270166615cdfa3a2`|
|recheck.py|`c458ca966176037fc97c18afa5580933fdd4abfbb2a1b0bfd9a226e57f7ac4e4`|
|recheck.log|`e38aa3217a7c62627349468f04e90a4781654a025c2737e9dd9db5d5bdd2a955`|

```bash
source env.sh
export CUDA_VISIBLE_DEVICES=''
R="$LT_ROOT/scores/view-diversity-20261228T072504Z-70cf02a7-1567-4f6b-88d3-db47c3bce49c"
taskset -c 12-15 timeout 1400 "$LT_PY" -B -u "$R/recheck.py" "$R"
```
