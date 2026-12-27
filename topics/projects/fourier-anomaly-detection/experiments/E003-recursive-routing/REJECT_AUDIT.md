# E003 计时拒收的只读复核

在 E003 已设置 `R` 的环境中调用 `reject_audit.inspect_run(tag)`，返回可直接编码为 JSON 的字典。适用于 gpu41 上已登记失败的 T00、T00a、T00b、T01 至 T01d 和 TC00 系列单字母后缀尝试。范围外标签抛出 `ValueError`。模块只读既有运行记录，无设备查询、清单读取、计时、写回或调度操作。

**结论边界**　`usable_for_timing` 恒为 `false`，`source_status="failed"` 表示已核对原登记的失败状态。原拒收及资源消耗均保留。空的 `issues` 只说明已做检查未发现额外矛盾。不得从拒收片段估计延迟、比较方法、选卡、选择缩图或推断触发原因。

## 可追溯性

- 从 `$R/queue/<tag>.json` 定位 `$R/runs/<run_id>/`，核对 `frozen.json`、`state.json`、`register.json` 与本目录 `results/runs/<run_id>.json`。核对规范化配置的 `config_hash`、父运行、样本清单摘要、原登记快照摘要和单进程 `gpu_hours = seconds / 3600`。进程资源账包含启动和等待。原始归档和样本清单均未重开。
- `receipt_sha256` 取本次读到的失败登记 `register.json` 字节摘要。失败没有成功验收回执。`hashes` 以运行目录相对路径为键，另有 `queue`、`public_register`，可选文件不存在记 `null`。`register_bound` 只列本次读取且与原登记 evidence 哈希吻合的文件。原失败登记通常不绑定分片健康、错误和请求文件。新索引给出的哈希只锚定本次审计所见。如有后继重试，另可用其冻结 `assets` 里绝对路径对应的旧摘要交叉核查。
- `checked`、`unknown`、`issues` 分别列出已核事项、证据限制和发现的矛盾。读取失败、字段缺失或结构矛盾时可只返回部分字段，`checks_after_failure` 表示其余检查未完成。调用方须保留这些记录和全部未知项，不能以默认值补零。缺少原登记细因时以 `no_reason_in_register` 标明，并独立重建健康拒收。

## 计数和触发

每臂 10 次预热，加 52 张 scale 或 200 张 latency_A 的正反两轮。总计划请求数为 N。序号从零开始。健康序列 0 和 2N+1 为首尾累计采样，2j+1 和 2j+2 对应第 j 次请求前后。以 PID、UUID、设备序号、计算进程、可得的图形进程、连续序号及单调时间核查全体已记录采样。对已保存请求核查臂轮转、反向顺序、内部样本身份、进程和时间窗。完整计划可与 `setup.json` 的顺序摘要对照，截断时只能核对已观察前缀。索引不输出样本标识、预测、逐次请求时间。

- `observed` 给健康、预热、实验文件记录数。`requests.completed_inferred` 按已观察请求后采样推断完成数，拆为 `completed_warm` 和 `completed_test`。`warm` 和 `test` 为实际写入数。即时拒收若触发于请求后采样，该次已完成且尚未写请求文件，`post_flag_unwritten=1`。请求前触发则该次尚未执行。
- `mode=full_sequence` 用 `health.verify` 重建全序列拒收，可能有瞬时告警、首尾累计增长或两者兼有。`mode=fail_fast` 核查前缀无较早告警、最后一行以 `timing_abort.fail_on_flag` 重建即时拒收。两者均要求重建摘要与 `health.json` 一致，并核查 `error.json` 为同因 HealthError 且无 OOM。
- `health.histogram` 保存完整十进制掩码频数。`rejection_basis` 独立列出瞬时掩码 232（8、32、64、128）和有增长的拒收累计项。普通软件功率限制位 4 单列。`counter` 的首尾与增量单位均为微秒，覆盖设备两次读取之间的整个区间。无末读数时末值和增长均为 `null`，各原因可能重叠，不相加估算时间。
- `trigger` 对应首次瞬时告警。若只有累计增长，标作 `counter_only`，不归到具体请求。请求边界保留 `load`、`pass_id`、`planned_arm`，后者只按计划定位，前采样尤其不能归因给尚未执行的臂。功率、SM、温度、利用率都是边界快照。

## 协议和干扰

`protocol=continuous` 没有规定额外空档，`paced` 在包括预热的每个请求前规定 500 ms。`gaps` 汇总已观测前采样相对上一后采样或初始采样的时间差，含触发即时拒收的前采样。该值包含边界之间的其他开销，只能查间隔下界。`device_policy` 保留各协议冻结的排除表、候选顺序和所选卡在表中的一基排名。T00 无预设顺序。无法重建调度瞬间其他候选卡是否空闲。

`telemetry` 复核独立监控的同卡 PID、干扰标记和对健康时段的覆盖。`other_devices_busy_samples` 仅统计同一时段其他卡有进程的监控采样次数，不计为本卡冲突。无窗口内独立读数或窗口内有读数未见本进程时保留未知。任何离散采样都不能排除采样之间短暂占用，亦不能区分板卡、散热、供电和工作负载等物理原因。

## 静态交付

`test_reject_audit.py` 使用合成证据和模拟文件读取，覆盖两类拒收、累计独立触发、边界截断、错序、间隔不足、错误 PID、外部干扰、哈希不符及缺失。测试未运行（unverified）。

