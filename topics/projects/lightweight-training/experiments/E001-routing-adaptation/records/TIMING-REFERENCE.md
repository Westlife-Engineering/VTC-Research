# T5 固定正常参考的单卡首词计时

2026-12-28，gpu41，Tier 3。**CPU 预验通过，GPU 计时未执行。** [六臂配置](../configs/t5.json) SHA256 `01783e6e12669bb39675849ed564dd7c0968c883037e0089861551323dd7f22e`，[执行与复查](../lt/timing_reference.py) SHA256 `8cb81d958cb40acbc5f39556ffc37794d1aaf4e06e3f932785bb43d0afedf506`。沿用 [T1 边界](../PLAN.md#t1-至-t3-单卡首词时延约定)与[固定题单](TIMING-PANEL.md)。

## 事前问题

**workspace-inference**。正常参考固定且可复用时，在线工作减少一张图的缩放和视觉编码。分别估计同预算复用参考的首词时延变化、复用后 wide 64 和 16 相对 Full 的变化，以及 wide 16 相对 wide 64 的变化。若复用后 16 相对 64 的 P50 或 P95 差仍接近零或方向不稳，则单靠移出参考视觉编码尚不足以区分这两档待检视觉token 的实际时延。缩短共同前缀可能改变比值，不能预设缩短额外 48 个视觉token 就能加速。每个结论同时报告同输入质量。跨作业不作时延比。

T1 登记 `20261228T021915Z-gpu41-8136164bd89d4fa99822e25c3b6d2aa8`，证据 SHA256 `d50f983c43964b81cc713d167dbab56251073e013242f08213d0f9c9ee3968b0`。T5 同时直连原始 A1-m512 父项 `20261227T212246Z-gpu41-d5fbef1f31d0492d8b1e05675fb380bc` 的第 96 步。六臂同一 FP32 Adapter 实例、冻结 BF16 Qwen 7B、SDPA、448²、B1，原首张同产品同机位正常支持。仅 dev1/2 已开放面板，题单 SHA256 `e72f3a8d9a4441ba371ccbc314af6ab444284554d0d3557ced2a8c3b5eb53a94`。

| 进入语言模型的视觉token，待检 + 参考 | 冷参考 | 常驻参考 |
|---|---|---|
| Full 256 + 16 | cold_m512_full_256 | resident_m512_full_256 |
| wide 64 + 16 | cold_m512_wide_64 | resident_m512_wide_64 |
| wide 16 + 16 | cold_m512_wide_16 | resident_m512_wide_16 |

## 工作集与边界

- 冷臂逐次调用 [T1.run_one](../lt/timing.py)。起点是两张已解码的 1024² RGB，依次缩放、处理及独立编码待检和参考。结束于首个全词表贪心 ID 到达主机并同步完成。计时器用 `perf_counter_ns`，前后同步。冷仅指每次重算参考，进程和模型已经预热。
- 常驻臂起点为已解码待检 RGB 与正常参考 ID。待检编码后计时内查进程 GPU 字典，取该 ID 的参考原始输出。每请求新建 Routes，重新计算参考池化、待检路由、文本编码、原位置、待检投影、语言前向和首选。每请求清空文字缓存，无磁盘视觉缓存、预计算选点、投影、文字或 KV 复用。读 JPEG、加载权重、答案解析、检查哈希及写盘都在计时外。为按同一件串行比较，冷臂所需参考 RGB 与待检 RGB 一起在请求组外解码。
- 只保留每张参考的第 16 块 BF16 `[256,4,1280]`、merger BF16 `[256,3584]` 和网格大小。按预热再正式题序首次出现逐张构造，校验支持 ID、原文件哈希、形状、精度、存储大小及无别名，结束复查全部张量摘要。预热使用 16 张参考，正式 107 张，合并去重 108 张。张量净载荷每张 4,456,448 B，合计 481,296,384 B 即 459 MiB。另报实际 CUDA 分配与保留量增量、准备与请求峰值。**冷臂也承担相同的常驻显存和预先执行视觉塔的影响**。
- `reference.jsonl` 每张记录从已解码 RGB 至缩放、编码、插入及同步完成的时间。首张有冷启动开销，保留首张、总和、P50、P95、最大值，不把参考初始化分摊进请求分位数。无法据此估算有淘汰、并发、换产品或跨进程访问的系统时延。对实际使用次数可另将准备总和除以实际请求数估计平均准备费。
- 16 件预热，192 件各一道题、每种 48 件、三轮相同请求。沿用 [arm_order](../lt/timing_panel.py) 六臂 Williams 轮换。每轮每题型，六臂在各顺位及每种请求内相邻有向臂对均出现 8 次。单件只有三轮，不能覆盖全部六个顺位。记录各臂六个顺位 P50。预热 96 次、正式 3,456 次。所有 3,552 次逐题按问题 ID、重复号和预算映射回 T1，除时钟、显存、顺位和臂名外所有原字段须相同，包括首符号 ID、解码、候选分数、支持、选点布局、位置及长度。冷与常驻各重放 1,776 次。
- `latency.json` 中 `rows` 沿用 T1 的冷 Full 基准，`paired` 给出 9 对直接比较，每对两项分位数。分别为各预算常驻减冷、两种参考状态内各自的 64 减 Full、16 减 Full、16 减 64。差定义为目标分位数减参考分位数，比为参考除以目标。每臂 576 次原始请求取线性插值 P50、P95，按 192 个工件整组有放回重抽，同一件三轮六臂保持配对，种子 20261228、2,000 次、95% 百分位区间。差值是分位数之差。`quality` 每件仅计一次，按字段列对题数、无效选择、长度及测量峰值。总峰值含预热和准备，见 `latency.json` 顶层 `peak_bytes` 与 `peak_reserved`。

## 执行前检查与复验

**local-measurement**。下列 [CPU 单测](../tests/test_timing_reference.py) 六项通过。读取已登记 T1 和锁定题单，重放真实答案及布局，时钟、设备和常驻输出均使用模拟数据。包含完整 worker 循环、缺测、位置、首 ID 和候选分数漂移反例。CPU 预检用 [dispatch](../lt/dispatch.py) 的默认字段和实际模型、面板、环境摘要构造配置，单项通用协议及 `validate(cfg)` 均通过，组合计时派发被拒绝。T1 的 timing、timing_panel、host、routes 模块与快照同哈希。learn 新增的分支开关在锁定配置中均未启用。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
LT_T5_REPLAY=1 timeout 1500 taskset -c 12-15 "$LT_PY" -B -m unittest discover -s tests -p test_timing_reference.py -v
```

CPU 日志目录 `$LT_ROOT/tmp/timing-reference-3d22a9d4-4c39-4dde-aeb1-e5cb86c9b011`，`tests2.log` SHA256 `f3e36f9d82b754323fd7039e11972d9e498b833926b602d8313e501558184d19`，`preflight.log` SHA256 `479c373751e819bb771aa0ae59d4f0d7d8fcce255950dca854daaf77abd2bc43`。未调用真实 materialize 或占位逻辑。

**estimate**。T1 进程内墙钟 638.13 秒，其中请求计时总和 589.39 秒。按同速两倍冷工作量粗估约 1,276 秒，尚未单独加准备开销或扣除复用节省，不能作为上界。派发前查资源账本、磁盘、独占 RTX 3090 和无 Profiler，单独新进程串行跑一个作业。检查硬限 1,740 秒和软限 1,580 秒，均受单作业 30 分钟上限约束。准备和预热、正式每 16 件及各阶段末核查 UUID 和进程。发现外部计算进程、超时、OOM 或一致性失败保留失败证据并停该配置，禁止缩样、缩分辨率、中途换卡或仅保留成功臂。原生 OOM 由 worker 写 `oom.json` 和日志。

**unverified**。已静态确认 dispatcher 在放卡前调用 `lt.timing_reference.validate`，worker 的 `action=timing`、`timing_reference=resident-vision-v1` 分支调用 `measure(host,rows,c,out,start)`。下列第一条在授权串行窗口执行，第二条在登记为 passed 后单独 CPU 重放。审计读全部原始计时、准备记录、设备、配置与证据，复核报告，JSON 输出到标准输出。

```bash
"$LT_PY" -B -u -m lt.dispatch configs/t5.json
CUDA_VISIBLE_DEVICES='' timeout 1500 taskset -c 12-15 "$LT_PY" -B -m lt.timing_reference --audit "$LT_ROOT/runs/$T5_ID"
```
