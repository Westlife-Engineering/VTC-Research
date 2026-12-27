# E003 单卡配对计时的设备核验

## 2026-12-27 研究者授权的新口径

[TA00 / TA01](records/TA00.md) 起，显式配置 `health_policy = paired-events-v1`。继续完整收集包括热告警在内的所有原始状态。保留每个已完成的请求作为主测量，按同图同遍与整图配对排除告警作敏感性。瞬时原因位、累计热增量均作为记录和解释条件，不再因此拒绝整轮或排除设备。监测完整性、计数器回退、占用冲突、设备身份、同步范围与输入输出核对不放宽。[实现](health.py) 与 [验收](timing_verify.py) 按同一配置区分协议。旧协议没有该字段，保留原规则和全部拒收证据。

## 历史口径与公共采样边界

2026-12-26 · gpu41 · Tier 3 · [计划 §4](PLAN.md) · [采样与核验](health.py) · [合成测试](test_health.py)

本记录为 workspace-inference，定义设备核验规则。已通过 CPU 假设备测试。真实 NVML、计数器、采样耗时和单卡独占状况须由实际 Run 单独验证。

## 接入

每个计时作业使用同一 UUID 和进程。建立 CUDA 上下文后，预热前新建一个 Health 实例，最后一次请求结束后再关闭。以下为调用示意，实际 runner 负责请求编号、预热、正反轮次、卡号、分臂和证据持久化。

```python
from health import Health, HealthError, verify

samples = []
try:
    with Health(assigned_uuid, pid) as h:
        samples.append(h.sample(counters=True))
        for request in schedule:
            samples.append(h.sample())
            run_one_timed_request(request)
            samples.append(h.sample())
        samples.append(h.sample(counters=True))
    summary = verify(samples, assigned_uuid, pid, expected_requests=len(schedule))
except HealthError as error:
    save_rejected_health(samples, error.summary)
    raise
```

健康采样、峰值重置与读数、日志和核验都在计时窗外。每次计时从内存 RGB 的预处理开始，至首位分差同步回主机结束。每次请求的前、后读数分别关联到该条请求，预热同样记录。作业的第一、最后两条独立读数含累计计数器。含预热共 N 次请求时应有 2N+2 条记录，序号从 0 连续递增。正式验收传入冻结计划的 N。不要按耗时、臂名或样本号重新排序后再验。

## 失效和缺项

沿用 [E004 timing_health.py](../../../industrial-visual-routing/experiments/E004-deployment-cost/timing_health.py) 和 [E006 efficiency/review.py](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/review.py) 的占用、瞬时告警和累计计数判据。每次请求前后直接读取 NVML。作业首尾复用 [E001 Watch.counters](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/ivt/timing.py)，每次调用仅启动一次 nvidia-smi，在同一条命令内读取四项计数器。本模块没有独立轮询线程。外部监控发现同卡干扰时仍须拒收。

| 检查 | 处理 |
|---|---|
| UUID、设备序号、进程身份、计算 PID 集合或已读图形 PID 集合异常 | 计算 PID 必须只有当前进程。任一外来进程令整次配对作废。采样时发现占用即报错，保留已采集证据 |
| 缺记录、序号断裂或乱序、单调时钟不递增，或关键字段缺失 | 拒收。必需字段包括时间、温度、功耗、SM 时钟、显存使用量、限制原因和首尾计数器 |
| 瞬时掩码与 232 按位与非零 | 拒收。含硬件降速 8、软件热降频 32、硬件热降频 64、硬件功率制动 128。保留告警数和首条序号 |
| 软件热降频、硬件热降频或硬件功率制动累计时间增加，或任何计数器回退 | 拒收整个采样作业，不能仅凭首尾差定位受影响请求 |
| 常规软件功率封顶 4 | 单列次数及累计微秒增量，不单独触发拒收 |
| 驱动不支持图形 PID、功率上限、显存频率或利用率 | 记为 null，按字段汇总缺失次数。图形 PID 不可用时只能证明已采样的计算进程情况。其他驱动错误阻塞 |

成功时 `status` 为 `accepted`，`delta_us` 逐项记录累计微秒差。温度为摄氏度，功率为毫瓦，频率为 MHz，设备已用显存为字节。端点显存最大值不代表瞬时峰值。另由 runner 记录进程峰值 allocated、reserved 和常驻库字节。通过采样也不能排除间隔内未观测到的短暂外来进程。

## 静态来源及 CPU 验证

- 代码基准为本工作树 HEAD `97e377afaa98635fcd0a0c9694c2cdb6bda0baeb`。E001 ivt/timing.py 的 SHA-256 为 `223cd01994a5c810a5cf3b12cd04b2420bd1082107d324a3e6739a706c5052ca`。保留 E004 的四项计数名称，见[旧采样代码](../../../industrial-visual-routing/experiments/E004-deployment-cost/measure.py)。
- 静态检查 gpu41 的 `~/VTC-Research-routing/.tmp/ivr/extra/pynvml.py`，nvidia-ml-py 12.570.86，SHA-256 为 `3c25b9a893e11ac86422121438e432517b3190255a3de4e2df447b2ec25be181`。该文件的 `nvmlClocksThrottleReason*` 常量对应上述掩码。
- 在 E003 目录执行 `CUDA_VISIBLE_DEVICES='' ~/vtc-envs/block-local-official/s2prune/bin/python -B -m unittest -v test_health`，六项通过。测试注入假设备和假计数器，覆盖首尾调用数、正常功率封顶、进程干扰、卡变更、瞬时告警、累计增量与回退、缺失字段和读数顺序。未访问实际设备。
