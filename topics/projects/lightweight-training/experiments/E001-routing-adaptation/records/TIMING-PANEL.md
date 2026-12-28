# 独立单请求的配对计时面板

[计时规范](../../../../../../protocols/latency-measurement.md) · [实验边界](../README.md) · [评价口径](../EVALUATION.md) · [实现](../lt/timing_panel.py) · [测试](../tests/test_timing_panel.py)

## 请求锁

只用 dev1 和 dev2，未读模型预测。无放回，单件单视角单问，所有臂使用相同题 ID、模板、选项、待检图和首张同产品同机位正常参考。预热和正式测量共 208 个不同工件。保留原四问与两张候选以便对照原清单，**每次只读指定的一题、第一张参考**。不生成新数据文件，不改原始数据锁。

| 分母 | 工件 | dev1 / dev2 | 正常 / 可见 / 不可见 | vis / type / loc / binding | C1 至 C5 | 不同参考照片 |
| --- | ---: | --- | --- | --- | --- | ---: |
| 预热 | 16 | 8 / 8 | 4 / 8 / 4 | 各 4 | 3 / 4 / 3 / 3 / 3 | 16 |
| 正式 | 192 | 96 / 96 | 48 / 96 / 48 | 各 48 | 38 / 38 / 38 / 39 / 39 | 107 |

取样结果为 gpu41 CPU local-measurement。预热 16 种产品，其中 15 张参考照片也会在正式请求出现。正式每个产品 8 件，每个产品在两组开发清单中各取 4 件，四题各一次。每组每题型均为 6 正常、12 可见、6 不可见。合并每题型各机位 9–10 件。微小可见 72 件。sim_card_set 两组一共只有一件不可见，按 3/4/1 分配，end_cap 为 1/4/3，其余产品均为 2/4/2。

取样 seed 20261228。按产品轮换可见状态与题型，dev2 为缺少不可见样本的产品交换一次同题型名额。在每个开发组×产品×状态内无替换选图，以八次固定随机起点、各至多六轮局部搜索降低机位计数平方和。总数、分组、题型、状态、产品机位项权重依次为 1000、100、20、10、1。各题型分别打乱后按 vis、type、loc、binding 循环。预热从剩余工件中优先取未用产品与计数少的机位。Python 3.10.18 下以排序键紧凑 JSON 的 SHA-256 锁定父清单摘要、处理版本、支持槽、两阶段完整请求及顺序。

| 内容 | SHA-256 |
| --- | --- |
| dev1 | `688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc` |
| dev2 | `b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6` |
| 预热与正式合并面板 | `e72f3a8d9a4441ba371ccbc314af6ab444284554d0d3557ced2a8c3b5eb53a94` |

## GPU 接入预案（unverified）

`timing_panel()` 默认使用 `$LT_ROOT/manifests`，也可显式传该目录。下例中 `run_one` 为生产端计时函数占位。每次测量前锁定有序臂名、实际路由、权重及源码摘要，臂序不是面板摘要的一部分。一次只提交一项 B1 请求。首臂为统计参照，Full 仅待检侧全留。

```python
from lt.timing_panel import timing_panel, arm_order, paired_latency

warm, measured, panel_sha = timing_panel()
arms = ("full", "k64", "k16")
times = {}
for i, row in enumerate(warm):
    for arm in arm_order(arms, i, 0):
        run_one(row, row["questions"][row["field"]], arm, warmup=True)
for repeat in range(3):
    for i, row in enumerate(measured):
        q = row["questions"][row["field"]]
        for arm in arm_order(arms, i, repeat):
            key = q["question_id"], repeat, arm
            if key in times:
                raise ValueError("duplicate request")
            times[key] = run_one(row, q, arm, warmup=False)
report = paired_latency(measured, arms, times)
```

- 固定同一张独占 RTX 3090 串行交错，记录实际 UUID、进程、BF16 宿主、FP32 适配、SDPA 后端与版本。448² 两图各 256 个原生视觉token。待检 256、64、16，参考均 16，语言模型入口总数 272、80、32，逐请求另存实际值、完整输入长度、首个预测、顺序、同步墙钟时间和显存。两图全留的 512 视觉token 原生系统另列。
- 每臂先预热 16 次，每轮对每件各臂先后次序采用 Williams 轮换。三臂时每件三轮恰好各位置一次，每轮 6 种顺序各 32 件，每一有向相邻组合 64 次，每题型每臂每个位置 16 次。若改臂数，核查实际秩次；臂数大于三时单件三轮不能覆盖所有秩次。
- 两张已解码的原始 1024² RGB 在内存就绪后同步 GPU，起墙钟。包含双图缩放、处理器、传输、双图视觉编码、逆窗口、检索、路由、支持池化、适配、位置、语言模型 prefill 和全词表首个贪心 token。同步 GPU 后停钟，再落盘审计。按 [Host](../lt/host.py) 的相同 RGB 路径和 `visual` 每次独立编码，重新构造 Routes 并调用 [learn.inputs](../lt/learn.py)。`Host.images(cache=False)` 仍会解包和解码文件，不能直接放入上述 RGB 起点。禁用已算视觉特征和跨臂选点复用。
- 正式面板仅 131 种不同提示。主测如需包含文字处理，应在每次起钟前一致清空 `host.text.encode.cache_clear()`，否则先跑的臂会独自承担首次构造。固定模板缓存或正常参考复用须另锁并单报创建和存储成本。冷启动另记。首 token 不等于完整生成，不能用三轮重复作三倍质量样本。保存同配置质量结果，含失败和非法回答。Profiler 另启独立进程。OOM 保留异常与峰值，停该配置；改变设置须另建对照。
- 每臂 192 件 × 3 次共 576 个原始单次请求，按 NumPy 线性插值给 P50/P95。输出 `report["rows"]`，`ms` 为该分位点，`delta_ms` 为该臂减首臂，`speedup` 为首臂除该臂。以工件为单位有放回抽取 192 件，保留三次重复和全部臂，每次重算上述三个统计量。2,000 次，seed 20261228，95% 百分位区间用 `_lo` 和 `_hi`。同产品与共用支持可能带来相关性，区间只描述本次抽样条件。漏项、多项、非正、非有限时长均拒计。原始记录建字典前须先防重复键覆盖。

## CPU 复验

gpu41 CPU 8–11，自查基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加工作树增量。仅抽样及模拟时长，未实测 GPU。脚本入口依赖标准库和 `lt.score_io`，统计用 NumPy 1.24.4。六项测试通过。模拟 1 至 576 毫秒的序列 P50 为 288.5、P95 为 547.25。复制完全相同时长的加速比与区间为 1 和 [1,1]，对半时长为 2 和 [2,2]。另以独立重抽核对分位点区间，故意漏测会拒绝。

```bash
source env.sh
out=$LT_ROOT/scores/timing-cpu-20261227T232131Z
export TMPDIR="$out"
timeout 180 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p test_timing_panel.py -v
for seed in 42 91; do
  timeout 120 taskset -c 8-11 env PYTHONHASHSEED="$seed" "$LT_PY" -B "$out/check.py"
done
```

证据目录如上。strata.log、initial.log、orders.log 为原始分布及调度检查。check-42.log 和 check-91.log 逐字节相同。各文件摘要如下。

| 文件 | SHA-256 |
| --- | --- |
| lt/timing_panel.py | `00effa19f3bcfc93f94550f0aefa9232fd32f6097d93baae5b5b24618b0b6eda` |
| tests/test_timing_panel.py | `8cf245d6c81b077e9f70301dcd2fce23c21829897634e76dcd3979ce1d8994f1` |
| test.log | `2f2f6198218b2faa42785ce2e6d4641bc04b1e55f61c4e54b4be988204c1a137` |
| check-42.log | `9cc923b49e784a3b4f56ecb5216bc5de00ab4953cde4dcb89e8a7931e61ccc13` |

## 实施与计时前核验

按 [PLAN](../PLAN.md#t1-至-t3-单卡首词时延约定) 各自使用独立计时进程。实际入口 [lt/timing.py](../lt/timing.py) 的 `run_one` 和 `measure`。GPU41 上 CPU 测试 8 项通过，含重复预测与位置不一致时的拒绝检查，见 `$LT_ROOT/logs/timing-tests1.log`。同一批 208 件实图的 1024² RGB、支持文件、父题单和三份配置中的全部权重逐一重放并对照父训练 Run 参数摘要，见 `$LT_ROOT/logs/timing-assets1.log`。抽取不依赖任何预测。每次请求前清理文字编码缓存，计时包括完整独立预处理。设备内存总量含同一作业同时驻留的轻量权重，增量另列。

## T1 · 共享 MLP，256 / 64 / 16

2026-12-28 GPU41 · local-measurement · [Run](../results/runs/20261228T021915Z-gpu41-8136164bd89d4fa99822e25c3b6d2aa8.json) · [T1](../configs/t1.json) · [读数](../results/latency_t1.csv)。GPU-35f143fb-349e-472c-ca50-1f0c7a86f6b6，PCIe 4.0 ×16，单卡无跨卡传输。`$LT_ROOT/logs/t1-pcie.txt` SHA-256 `890148a3ea69e9e2ffb6991596846d47fcd89cb45de15412601b066131b02ea9`。38 次同卡进程抽检均仅计时进程。其余卡原占位。零特征缓存读写，16×3 预热加 1,728 个独立计时请求，各生成一个符号，全在答案集合。三轮 Full 的 P50 分别为 366.32、359.36、358.64 ms，wide 64 为 318.04、309.93、309.94，wide 16 为 318.78、310.30、310.17。三臂首轮均略慢，轮转和按工件重抽保留轮间变化。区间不覆盖跨时段、跨设备或重训波动。

从实验根目录 `source env.sh`，完成登记后 `"$LT_PY" -B -m lt.timing_brief T1`。核对原始输入、热身顺序、正式计时、显存、回答重复性、独占抽检、指标与登记摘要，生成轻量表。时延表内的 secondary 指 16 减 64，使用同一原始请求补充比较。保留 Run 中 measurements.jsonl、timing_inputs.json、device.jsonl、latency.json 和 evidence.json。

## T2 · 固定 wide 64，替换 A1 网络

2026-12-28 · local-measurement。Run `20261228T032854Z-gpu41-00d86340be3347c7b145b877ac2c6c1b`，[配置](../configs/t2.json)与[结果](../results/latency_t2.csv)，CSV SHA256 `365e31c9150e021756cc92f090f85e416f31e87e143775ce0f3059f4a8b1363a`。同一张 RTX 3090，GPU 0，UUID `GPU-35f143fb-349e-472c-ca50-1f0c7a86f6b6`。38 次抽检仅计时进程。64 次预热，192 × 4 × 3 次独立请求，全部合法且同一臂重复回答一致。这里只抽每件一问，四题型各 48 问。无缓存。主机已有两张 1024² RGB 至首符号返回主机，正常参考固定 16 个视觉token。单个请求含 80 个视觉token，平均总长度 164.46。

|A1|P50 ms|P50 减 m512 与 95% 区间|P95 ms|可见性 / 类型 / 定位 / 绑定|合计 /192|
|---|---:|---:|---:|---:|---:|
|m512|304.94|参照|318.39|32 / 23 / 25 / 28|108|
|m128|304.40|−0.54 [−0.94, −0.03]|317.43|33 / 24 / 25 / 27|109|
|m1536|304.77|−0.17 [−0.61, +0.34]|318.27|33 / 25 / 25 / 29|112|
|t320|305.56|+0.62 [+0.23, +1.54]|318.82|34 / 24 / 25 / 29|112|

- 首轮各臂中位数 311.69 至 313.74 ms，第三轮 301.89 至 303.35。轮转后同一批次内相差不到 1.2 ms。所有臂对 m512 的 P95 差值区间均含零。T1 的 m512 同配置中位数 312.62 ms，跨作业差异比上述结构差异大。仅报告同一批的配对区间，不作跨批归因。
- 四套轻量权重一起驻留，分配峰值 16,073.94 MiB、保留 16,270 MiB、增量峰值 98.15 MiB，无法区分单独部署的权重显存。采样温度 49.81 至 61.31°C，功率 113.51 至 284.86 W，核心频率 1695 至 1965 MHz。GPU 0 未固定频率。抽检无法排除两次采样间的瞬时变化。
- 复核命令同 T1，把末参数换成 T2。机器上其他卡维持占位。开头有其他轻量 CPU 审计，运行期间未同步调度其他 GPU 实验。以[同工件选点对照](MATCHED-SPECIALIZATION.md)决定结构选择。

## T3 · 固定 wide 64，预热与专项权重

2026-12-28 · gpu41 · local-measurement。[配置](../configs/t3.json) · [Run](../results/runs/20261228T060028Z-gpu41-0e3e7affdb9e4fbc95d9320af5210765.json) · [计时](../results/latency_t3.csv) · [同题改对与改错](../results/latency_changes.csv)。同一 RTX 3090（GPU-35f143fb-349e-472c-ca50-1f0c7a86f6b6），38 次抽检均独占，同时保留其他七卡占位。实际测量 1,728 个独立请求。每个输入平均 164.458 个 token，生成一个答案符号。每臂 192 个不同工件，各题型 48 个。三次重复只计一次质量，无无效回答。

|权重|P50 ms|P95 ms|P50 相对预热差的区间 ms|可见性、类型、方位、绑定各答对|总答对|相对预热改对 / 改错|
|---|---:|---:|---|---|---:|---:|
|A1 MLP-512|306.74|319.69|参照|32、23、25、28|108|—|
|C1-wide|307.17|320.86|−.32 至 +.89|34、27、25、30|116|19 / 11|
|E1-map|308.42|321.94|+.96 至 +2.15|33、27、26、28|114|12 / 6|

- C1 相对预热 P50 多 .43 ms，E1-map 多 1.68 ms。三轮各自 P50 为 313.78、304.79、304.58 / 314.32、304.76、304.47 / 315.53、305.82、305.37 ms。工件配对 2,000 次，准确率差区间分别为 −1.56 至 +9.90、−1.04 至 +7.29 个百分点。质量差仍有不确定性。时延原始请求按 T1 口径从已解码双图至首个回答 ID 在主机可读，均无跨请求视觉缓存。不可与 T1、T2 跨时段计算加速比。
- 三套轻量权重同时驻留。峰值分配 16,040.45 MiB，保留 16,246 MiB，增量峰值 98.15 MiB。采样温度 48.59 至 61.34°C，功率 113.22 至 276.84 W，核心频率 1,695 至 1,965 MHz。期间未运行其他 GPU 实验。轻量 CPU 开发和配置核对仍有进行。
- 实验目录执行 `source env.sh` 后运行 `"$LT_PY" -B -m lt.timing_brief T3`。质量复查为 `"$LT_PY" -B -m lt.timing_transitions T1 T2 T3 | cmp - results/latency_changes.csv`。时间表摘要 `d31485d7fe312f22d3e8b6365d49f890759a7a8bf0ed3720805f33aa8f4d687c`。
