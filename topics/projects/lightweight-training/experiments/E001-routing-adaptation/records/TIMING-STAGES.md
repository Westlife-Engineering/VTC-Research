# T4 · 待检视觉token从 64 减到 16，首符号时间花在哪里

2026-12-28 · gpu41 · Tier 3 · [协议](../PLAN.md#t1-至-t3-单卡首词时延约定) · [计时面板](TIMING-PANEL.md) · [配置](../configs/t4.json) · [实现](../lt/timing_stages.py) · [测试](../tests/test_timing_stages.py)

## 待检验的解释

**local-measurement**　[已登记 T1](../results/runs/20261228T021915Z-gpu41-8136164bd89d4fa99822e25c3b6d2aa8.json) 的[同件比较](../results/latency_t1.csv)给出 wide 16 减 wide 64 的 P50 差 +0.067 ms，95% 区间 [−0.687, +0.769]，P95 差 −0.285 ms [−4.129, +2.137]。两档的四类题总正确数分别是 103/192、108/192，每件只计一次。P50 接近不代表已证实等效。T1 未采集分段时间。

**workspace-inference**　重点区分三个情形。

1. 若 `stream.prefill` 与 `stream.lm` 都没有可辨别的节省，且 256→64 存在清楚的缩短，则保留这一实现中较短提示处于相近耗时区间的解释。按题型复查输入长度。没有分析内核调度，不能据此认定某个矩阵块尺寸、显存带宽或某层注意力是唯一原因。
2. 若 `stream.prefill` 缩短而 `stream.lm` 没有同步缩短，检查 `head`、`first` 和主机提交延迟。若整个 LM 段缩短，再检查 `route`、`pack` 与 `after_images`。按配对**均值差**做可加分解，并看同件置信区间与三次重复的方向。P50 或 P95 的分段差不能相加解释总分位数差。
3. 若 `after_images` 缩短而端到端差异不清晰，先查本应与 K 无关的两次图像处理、轮转次序、重复漂移和标记开销。固定视觉代价会压低相对加速比，单凭固定项大不能解释绝对毫秒节省消失。两档的不同图像段时间可能来自运行时噪声或前一请求的影响。

同一作业中先看 16−64，再用 64−256 与 16−256 作对照。后两项同时换用不同选点办法。跨作业只核验相同输入和质量，不以 T1 的毫秒数为 T4 加速比分母。T4 有测量标记，正式端到端基线仍看 T1。

## 不变量与边界

`timing_stages=dual-clock-v1` 与 `action=timing` 使用 T1 的三臂、顺序和权重。Qwen2.5-VL-7B-Instruct、BF16 SDPA、FP32 m512、448²、16 个正常参考视觉token和待检 256/64/16 个视觉token。单卡独占 RTX 3090，B1，16 件预热不纳入估计，随后每臂 192 件 × 3 次轮转，每种问题 48 件。每轮、每个工件的臂顺序均与 T1 一致。面板 SHA-256 为 `e72f3a8d9a4441ba371ccbc314af6ab444284554d0d3557ced2a8c3b5eb53a94`。

从主机内两张已解码的 1024² RGB 图开始，至全词表贪心首个 ID 回到主机并完成末次同步。无跨请求视觉或文字缓存，无后续生成。权重载入、JPEG 读取、字符串还原、审计摘要和写盘均在计时外。沿用 T1 的独占抽检、计时前后同步、内存读数、运行限时和 OOM 处置。配置与 T1 对比时只放行工作快照、父项、标签、时限和计时版本等运行信息变化。逐条核验 T1 的 1,776 条记录，包括预热、次序、每题首符号、候选分数、原始输入长度、位置摘要、来源与视觉向量摘要。任何不一致中止，不发布分段结果。

| 段 | 终点与包含的操作 |
|---|---|
| `q_pre`、`r_pre` | 待检、参考分别从 RGB 缩放到进入视觉塔之前。包括 PIL、处理器、像素和栅格传输、原有钩子安装 |
| `q_vision`、`r_vision` | 对应视觉塔前向、merger、第 16 块中间量恢复原序、原有有限性检查及返回 |
| `route` | 构建 Routes、参考池化、待检选点等，保留原有的主机设备往返 |
| `pack` | 重新编码文字、原始稠密 M-RoPE、嵌入、投影、拼接 |
| `prefill` | `Host.logits` 的 B1 整理到语言模型返回隐状态，含全部语言层，关闭 KV 缓存 |
| `head` | 提取最后有效位置、词表投影、转 FP32、取 B1 输出 |
| `first` | 全词表 argmax 与首符号 ID 回读 |
| `host.fence` | 末次事件标记与 T1 末次设备同步返回 |

## 两套时间如何读

- 每请求沿同一当前 CUDA 流记录 10 个预先初始化的 event。仅在本进程当前视觉塔实例挂一个前置钩子，语言主干实例挂一个后置钩子，退出和异常时都清除。保留 `Host.visual`、`Host.logits`、检查和 `.item()` 本有的同步。没有新增分段等待，末次同步后才读事件。不启用 Profiler。
- `measurements.jsonl` 的 `stages.host_ns` 是各段终点调用 event.record 之前的主机时间，相对首次标记置零。`record_ns` 是每次调用的主机开销，落在下一段，已计入总耗时。`elapsed_ns` 包含完整末次同步。`host.*` 分解为九个相邻差和 `fence`，包含主机提交、运行和既有等待。异步工作可能在后续段才兑现。
- `stream_ms` 是九个相邻事件的设备流间隔，`span_ms` 独立读取首尾跨度。两者的闭合误差上限为 0.002 ms 加全跨度的百万分之二，防止事件错序或读数损坏。`stream.residual` 是主机总时延减九段流间隔之和，保留符号。设备事件之间可能夹着主机预处理、排队和空闲。两套钟只对齐边界，没有相同的时间原点，不能混用两套分段求和，也不能用二者之差估计纯 CPU 或纯 kernel 时间。
- `query`、`reference` 分别合并各图预处理及视觉塔。`lm=prefill+head+first`，`after_images=route+pack+lm`。主机上再加 `fence`，设备流上再加 `residual`，各自与两张图合计回到总量。`instrument.record`、`instrument.closure` 和 `instrument.abs_residual` 为诊断列，分别是主机事件提交开销总和、流间隔之和减首尾跨度、流与主机差额绝对值。事件开销不扣除。

## 输出与固定参考情景

保留 `latency.json` 及 T1 全部原始文件。`stages.json` 的 `rows` 列出各臂均值、P50、P95 和三种轮转位置下的均值。`contrasts` 按工件整块配对重抽，保留同件三次测量和全部臂，2,000 次、种子 20261228，给出均值差、2.5% 和 97.5% 分位数及每轮差值。`field=all` 是整体。分题型只读 16−64，组内 48 件。相同工件的重复不当作独立样本，区间不包含重新训练、跨卡或跨时段波动。

`direct.observed` 对 16−64 直接复用 T1 的原始请求 P50/P95 配对估计。`direct.ideal_gpu_resident_ref` 逐请求从主机总时间扣去 `host.reference` 后再算分位数。该 **estimate** 假设正常参考 z 与 h16 已常驻设备、零查找与搬运开销、其余阶段完全不变。仍支付参考池化、匹配及语言端 16 个参考视觉token。实际预热、索引、准入、换出、显存竞争与缓存未命中均未测，不能视为实测加速或严格上下界。按 BF16 计每参考 256 × (3584 + 4 × 1280) × 2 B = 4.25 MiB。T1 正式面板 107 个不同的首张参考共约 454.75 MiB，未计分配器和辅助结构。

## 预检与复核

CPU 12–15，禁用 CUDA。实测命令由调度器单作业执行，以下第二条为正式登记后 CPU 复核，当前 `unverified`，D 为 T4 登记目录。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
LT_T4_REPLAY=1 timeout 1450 taskset -c 12-15 "$LT_PY" -B -m unittest discover -s tests -p test_timing_stages.py -v
timeout 1450 taskset -c 12-15 "$LT_PY" -B -m lt.timing_stages --run "$D"
```

**local-measurement**　上述 5 项 CPU 测试通过。合成时钟检查边界顺序、异常退出、原 T1 与 T4 的三臂执行一致性、两次显式同步、闭合错误和等量抵消。另用已登记 T1 的 `measurements.jsonl` 原始总时间及全部输入，以合成阶段替代未知分段在内存中重放，复得 P50 差 +0.066892 ms [−0.686857, +0.769372]。K16 实际总输入长度分别为 vis 92、loc 114、type 129、binding 128/130/132。未在 CPU 测试中获取真实分段时间。测试仅终端输出，T1 原始证据位于 `$LT_ROOT/runs/20261228T021915Z-gpu41-8136164bd89d4fa99822e25c3b6d2aa8/`，证据清单 SHA-256 `d50f983c43964b81cc713d167dbab56251073e013242f08213d0f9c9ee3968b0`。

配置 SHA-256 `5d0b346ac1ab09bae6831f0b7b561e7d2320dc26f9e0103024d83c1be5172ba3`，实现 `4ec4711618c749380e2bb7d5a2e73f84be7eeccc4c6c0d69112b10c01a2103ee`，测试 `e1e9b6f3cf792e7101305f1e76c1239e52022f8f2241b41f67dc0399b67e3b68`。
