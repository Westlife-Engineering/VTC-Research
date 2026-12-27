# D126j　同一视觉窗口实现下的系统时差

Tier 2 静态实现，未运行。遵循 [R126](records/R126.md) 与 [TA00](records/TA00.md)。仅处理同一次接受的开发 A 计时和它的[事件复核](TIMING_SENSITIVITY.md)。不读取 B，不把三种实现当成三种质量方法，不作晋级。

## 来源和抽样

[mask_effects.config](mask_effects.py) 默认 name=D126j、clock=TA10、event=DTA10e，生成 study.py 的 analysis 配置。使用 [mask_plan](mask_plan.py) 中固定的 18 臂、34 个有向比较，底层实现由 base 标识。前置 CPU 配置采用 `timing_sensitivity.config("TA10","DTA10e",mask_plan.PAIRS,mask_plan.CLOCK)`。TA10 冻结源码应含 mask_plan.py。D126j 直接核双方收据、清单、原始计时文件哈希、计时计划和事件分析版本。

- 每张图核两遍、同图臂序相反、原标识和毫秒边界。同底层算法在本次测了 native 时，所有实现两遍都核对该图 native 第一遍的 [timing_verify.match](timing_verify.py) 字段，包括分数、Yes、No、分支、动作、位置、原始输入签名及选格，另核参考上传与常驻字节。只有 reuse 的对照核两遍一致。各方法与独立质量记录的逐图匹配由已验收 TA10 提供，本轮核完整匹配计数，不重跑全量质量。
- 复用 [clock_effects.pools](clock_effects.py) 和 [paired.py](paired.py) 的时延抽样。每库各 100 图，按库、产品、组标签组成整组抽，seed 42，共 2,000 次。同图两遍和所有臂共享重数，混合池直接并入两库同一抽内的请求。先保留全部请求，再按方向或同对事件掩码筛选。两遍合计不平均同图两次时长。
- 核回 DTA10e 全请求原始两端分位数和比值的点与区间。按事件表逐一检查告警请求号及前后边界，排除预热、全局和第三臂的独立告警，重建 pass_clean 与 image_clean 两种敏感性。按每对保留的共同观测数、组数、图数、两遍数量、两臂分位数和比值逐项核原表，任一不一致则拒收。

## 表和判据

每项区间为同次配对重抽后取 2.5% 和 97.5% 分位。点估计、上下界、有效抽数的后缀为 point、lo、hi、valid。空筛选留空，不能以敏感性替换主结论。

| 表 | 口径 |
|---|---|
| arms.csv | 各库与混合池的全请求 P50、P95 和实测峰值、参考传输及常驻字节，保留 P95 尾部组数 |
| pairs.csv | 各库及 mixed，每对各列 both、forward、reverse。candidate 和 reference 为各臂分位数，ratio 为前者除以后者，delta 为前者减后者，负值表示节时。matched_p50 先对同图同遍请求时差取候选减参考，再取中位数。差值与各臂时长单位均为 ms |
| sensitivity.csv | 同一组对照的两种删事件敏感性，均汇合两遍。筛选后只有一遍可用的图只贡献那一次请求；筛选使库比例改变时一并保留分母 |
| relative.csv | 11 和 Full、ag_random_16、R69、merger-only 都同时测过 native 与 reuse。每抽的 gap_change 为 (reuse 11 − reuse 对手) − (native 11 − native 对手)，ratio_change 同理取两比值之差。正值表示 11 相对耗时增加。只用全请求，按库和遍分列 |
| decision.csv | 只判定 11、Full 各自的 reuse 对 native。全体 mixed、both、all 取 200 图两遍共 400 个请求。saved_ms 是原版 P50 减复用版 P50。达到 20 ms 且 P50 比值区间上界严格小于 1 方为 supported。按整纳秒中间两项之和比较 20 ms 边界，避免有限精度改判。两者都通过才支持共同大项 |

主项为 11。Bounds 对 native、reuse 对 bounds 的同路径比较用于定位时差。两个总体分位数之差与同图同遍差的中位数各有含义，后者不充当 20 ms 判据。观测到端到端变化也不能据此分配具体 CUDA 同步或计算核耗时。峰值受实际执行次序和分配器影响。两遍、单库、删事件和差中差均为稳健性或反例检查。事件可能与工作负载相关。

## 调用

以下命令为 unverified，需先按现有流程登记配置并满足调度与锁要求。合成测试覆盖同图权重、分位差与时差中位的反向例子、删事件空表、原表漂移、数值漂移及严格边界。运行端 summary.json 记录父签名、样本、匹配和行数。导出只含五张汇总表及 source.json。

```bash
"$PY" -B -m unittest test_mask_effects
"$PY" -B study.py configs/D126j.json
"$PY" -B mask_effects.py export D126j
```
