# 第二组真实在线路径的附加核验

Tier 2 静态实现。前检、合成测试、真实计时与验收均为 unverified。只在采用本附加检查且已单独锁定代码的后续作业中使用。保留先前计时与失败证据。

## 注册与挂接

`timing_path_more.EXTRAS` 给出每个新增臂的实际质量来源和扩展，`PROGS` 给出模块名，`TARGETS` 列出 17 个可选臂。是否可运行由实际质量父作业的已验收状态决定。只注册本轮使用的子集。临时配置中的 `extensions` 应包含选中新增臂及同场的旧扩展臂。`direct(a)` 和 `sources(arms)` 对旧臂沿用 `stage_timing` 的质量映射。质量来源选择物理实跑，不把同名重放当父证据。

- `config(name, decision, arms, full=True)` 生成 `study.py` CPU 预检，仅对新增臂。设 `full=False` 检查相应 v 回归父，否则用完整开发和独立校准父。逐图检查身份、签名字段和模拟的正式时延输出结构，复用 `configure.timed_sources` 验证原程序和资产。预检不接触设备，不证明运行路径已匹配。
- 时延配置把 `CODE` 放入 `extra`。在 `timing_verify.check_timing` 的 setup 循环对每个产品调用 `check_library(arm, product_name, metadata)`，随后在每条含预热的请求查出产品元数据后调用 `check_request(row, live)`。旧臂两项直接返回。
- 保留 `timing_verify.match`。质量配对和正反遍配对分别加 `match_path(timed, quality)` 及 `match_path(second, first, repeat=True)`，旧臂委托原 `timing_paths.match_path`。按冻结配置是否含 `timing_path_more.py` 选择入口。现有 `online.Online` 已优先调用 `bind`，无需切换 worker 或引入查询缓存。
- `timing_sensitivity` 只使用相同的时延、内存、设备、请求与采样字段。门的采集、检索和选择均在每次请求内，日志和额外核验在计时窗外。只比较同场同卡的真实请求。新协议中的主表和两种告警剔除见 [TIMING_SENSITIVITY](TIMING_SENSITIVITY.md)。

## 物理对照

每张图使用 672 输入和 192 个原格，始终经过完整视觉塔。令 n 为支持张数，通常为 32，MVTec/toothbrush 为 12。M 为 n × 576 × 3584 × 2 字节，P 为 n × 2304 × 1280 × 2 字节。下表按单臂单产品计，主机张量之外另加统计量。每条请求按实际路径传库，主机保留量不等于该次传输。

|质量父与模块|中层与主机常驻|每请求参考 H2D|关键检验|
|---|---|---|---|
|[R39](records/R39.md) medoid_router|典型行 M + 3P/4，统计 80 B|M + 3P/4|各层只压参考行，仍查 2304 个查询行，PKB 或去均值，按门执行 LF 或 UB/J 单轨|
|[R69](records/R69.md) simple_medoid|同典型行，统计 8 B|M + 3P/4|每产品一个 FP64 阈。信号 pool 和 cut 都用 G66 的八倍单位，严格小于走 L，同分走 H|
|[R40](records/R40.md) fork_router|M + 3P，统计 80 B，局部臂另留 4608 B|M + 3P，仅局部 B 再加 4608 B|非 L 才用 CP31，等于界值归 U。plain_4 使用原 A 和同一局部动作内核，不上传窗口|
|[R52](records/R52.md) two_tap_router|M + 2P，统计 64 B，三动作另留 4608 B|M + 2P，仅 B 再加 4608 B|只挂 8、24 层，不采集 16。三动作才判 CP31，二动作非低一律 H|
|[R88](records/R88.md) pin_router|M + 3P，统计 8 B|M + 3P|按层查 [2304,8,2304]、[8,8,8]、移位 288 格或三层全查。两格另有 16 B 设备索引，单列于 index_bytes|
|[U31](records/U31.md) partner_router|M + 3P，统计 80 B|M + 3P，前缀即决则只传 M + 3P × 8/n|两格、其余搭档与全回退共享设备后缀，回退行对数包含先前补查。无剩余搭档也可完整回退|

各臂由同一个常驻 `Product` 绑定主机资源。R52 的冷启动拟合仍读取完整四场留一记录，实际门只留三场统计。R69 对照 D22 行号与 G66 阈值文件，冷启动的映射范围和抽取数据重叠，不能相加解释为峰值。R39 和 R69 各自构造一份典型行，两者同时装载会实际保留两套。U31 与 U09 staged 及 U20 共用一套拆分副本。每个方法的 `all_products_bytes` 是该臂覆盖所有加载产品的独立常驻量，`setup.execution_payload_bytes` 另计本作业实际构造的共享数组与额外副本。

按 27 产品 844 张估计，原始 merger 与三层约 18.42 GB，两个典型行副本各约 3.73 GB，拆分表另约 14.93 GB，合计约 40.82 GB。上述为十进制张量估算，未含额外对照、统计、加载临时量、模型或系统开销。真实内存峰值需另行核对。

## 证据限制

质量作业可在同图同请求内共享完全相同的语言输入读出。预检拒绝从其他运行借用读出或复用检索的新增臂。计时禁止任何共享查询或读出，独立重查后核对门信号、分支、动作、单轨步数、选择集合、输入与位置哈希、Yes 和 No 首分及其差值。时延响应只含排序后送入模型的 192 个格，不能据此宣称已比对贪心原序。质量端的原始轨迹、场和 Gram 指纹、稀疏中间值仅作质量审计，不增加计时窗内同步。R88 只与 R88 物理结果核对，稀疏矩阵与完整矩阵的容差仅属于其原质量预案。

合成测试入口为 `python -B -m unittest test_timing_path_more`（unverified），覆盖两种支持规模、17 臂、CP31 同分、窗口和采集层、稀疏移位、搭档与回退、参考上传、预载误报及同图读出复用边界。
