# D138t　局部注意力打包的配对时延

[TA11](records/TA11.md) 在同一场次比较 [R138](records/R138.md) 的 packed 和每请求内复用掩码的 reuse。三条路径为 r94_11、Full、ag_random_16。六臂的顺序和九个有向比较见 [packed_plan.py](packed_plan.py)。本分析只判断时间。每种实现均须对自己的真实质量源验收，跨实现允许视觉摘要、分派、选集、读出变化。开发质量是否守线另看 S138。

## 来源与统计

[packed_times.config(name="D138t", clock="TA11", event="DTA11e")](packed_times.py) 生成 [study.py](study.py) 的独立 CPU 分析配置。上游依次为已注册的 TA11 与 [配对事件复核](TIMING_SENSITIVITY.md) DTA11e。核对父运行与收据、时钟及分析代码、决策页、名单摘要、原时延文件、健康验收、质量对齐计数和事件边界。计时入口验收负责各自的掩码格式及质量源绑定。统计核只在同图同臂两遍之间复核真实路径和读出，不要求跨实现逐位等价。

- 两库各 100 张，正反交错两遍，每方法 400 项完整请求，六臂合计 2,400 项。预热不进统计。从已解码图像到首步分差同步回主机。所有时差以毫秒计，比值无量纲。
- 复用 [mask_effects.analyze](mask_effects.py) 和 [clock_effects.pools](clock_effects.py)，按 [STATS](STATS.md) 的同产品实物组重抽 2,000 次，seed 42。每组的两遍和所有臂共用权重。原样本及每次抽样先汇合两库的对应请求，再算混合分位。每遍另算。区间为有效重抽的 2.5%、97.5% 分位，空支持留空。
- 每对先候选后对照。delta_p50、delta_p95 是两侧边际分位数之差，ratio_p50、ratio_p95 为相除。matched_p50 是每张图同一遍候选减对照后取差的中位数。它与两个中位数之差不必同向。主判据只用完整混合池两遍合并后的边际 P50。
- 逐条绑定 DTA11e 中相邻 pre/post 事件。任一侧该遍有标记，pass_clean 排除该图该遍两侧请求。image_clean 排除该图两遍两侧请求。保留完整池的原组权重，每次重抽再取相同掩码。两种过滤仅作敏感性对照。逐库、混合和每种过滤的样本量、两侧分位、比值与区间核回 DTA11e。事件关联不能单独证明时延成因。

## 判据与输出

每条路径固定为 packed 相对同场同方法 reuse。净节时 `saved_ms = P50(reuse) − P50(packed)`。按纳秒整数排序，各取中间两项求和，两个和之差至少 40,000,000 纳秒才算节时至少 20 毫秒。另须 P50 比值有完整 2,000 个有效重复且其 95% 区间上界严格小于 1。三者全部满足才记 `summary.common`。若 P95 点比大于 1.05，`tail_cost` 单列尾部代价，即使中位数过线也不据此声称整条路径更优。不能将跨场次比值、单遍、过滤子集或某一方法的结果替代共同判据。

- D138t 导出 decision（三个时间判据）、pairs（九对 × 两库及混合 × 合并和正反两遍）、sensitivity（九对 × 三池 × 两种事件过滤）及 arms（六臂 × 三池）四份 CSV。表中 point、lo、hi、valid 为点值、区间两端和有效重抽数。
- 同一命令同时导出 DTA11e，按 [mask_export.py](mask_export.py) 的列定义给 overview、arms、pairs、warnings。重新核对两份分析的双遍分位和主、过滤分母。若事件数为 1 至 160，另给 boundaries，仅含边界、请求序号、臂、遍次、时刻、温度、SM、功耗、掩码和毫秒数。原始带图像 ID 的事件留在运行端。两份导出各自给出来源摘要。

## 调用

以下为 Tier 2 静态说明，命令均未执行（unverified）。独占计时结束、验收并登记后，由 [stage_packed.py](stage_packed.py) 的 TA11 scores 生成两份配置，再依次通过 study.py 登记执行。仅在二者已验收后导出。

```bash
"$PY" -B -m unittest test_packed_times
"$PY" -B stage_packed.py TA11 scores
"$PY" -B study.py configs/DTA11e.json configs/D138t.json
"$PY" -B packed_times.py export D138t
```

[合成测试](test_packed_times.py) 覆盖版本漂移、同臂重复、跨实现差异、整组抽样、反向配对、事件过滤无支持、比值对账、严格区间端点和半纳秒边界。

## 交错顺序的描述性复核

2026-12-27 04:19 UTC，尚未运行 R138 和 TA11。独立复核指出六臂轮转及反序能平衡每对的前后顺序，图内相邻请求仍交替使用两套实现。保持主设计与 20 ms 判据。另导出 `precedence.csv`，按每图每遍首项是本对打包版、本对复用版、其他算法分层。给出相同图片同一遍的复用减打包时间的中位数，前序请求按起止时钟排序，第一条正式请求的前序不计入。先前实现相同的次数用来描述分层支持。不同层图像与运行位置同时变化，不能辨认前序负载的因果作用，也不能把本场完整请求的节时推到单一实现连续运行的吞吐上。
