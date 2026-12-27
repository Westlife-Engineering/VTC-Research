# E003 系统门槛与一次性复核的判据函数

Tier 2 静态准备，测试和正式调用 unverified。依据 [PLAN §§4–5](PLAN.md)、[TA03 筛选冻结](records/TA03-screen.md)、[STATS](STATS.md)。[confirmation_stats.py](confirmation_stats.py) 只接收调用者已取得的原精度 paired.py 汇总对象，无文件、样本、设备或调度访问。仅对单次、同场、完整且已通过验真的结果作统计判定。禁止用展示 CSV 的舍入值或删告警后的子表替代。

## 接口

```python
assess(summary, *, candidate, parent, anchors, static, resize, scale_matched,
       parent_progress=None, structure=None, merger="merger-only",
       p61="P61-160510", full="Full", merger_progress="tiny")
ranking(reports, parameters)
```

- summary 需提供 split、seed、resamples、design、support、quality、pairs、timing、ratios。split 保留真实 A 或 B，seed 为 42，重抽 2,000 次。以 summary 中的方向为准，候选作分子或被减数。质量先核原分子、分母、组与单图粒度，核同图救回丢失、改变组数、点差和区间判定。计时核两库与固定混合分母、每图两遍和混合分位数之比。字段矛盾或重复键抛出 ValueError，外层应中止结论。缺证列出具体原因，不补零。
- anchors 传实际冻结的全套锚点，含 AP192 和静态对照。static 指出其中参与支配判断的静态方法，是否将某种排序列作静态须事先锁定。resize 是独立尺度选择结果，可能与 Full 同名。scale_matched 是选尺度阶段是否在 5% 内，函数再验本场混合 P50 的 |缩图 / 候选 − 1| ≤ 0.05。若 A 正式匹配也属于冻结资格条件，外层在复核时传入累计匹配状态。不得用当前结果换尺度。未匹配仍列原差，但不以缩图身份主张支配。
- parent_progress 有四种取值。tiny 为两库等权微小召回至少 +2 点，fpr 为等权误报至多 −1 点，p50 为混合 P50 比至多 0.95，structure 为实际结构删减。A 可传 None 检查有无任一进展。B 必须传入事前冻结的一项。TA03 的 merger_progress 固定 tiny，其他可选值 fpr、p50 仅预留给另行登记的协议。不能在复核中改选。
- structure 为字典，verified=True 表示外层已核实际路径，removed 为非空删除说明列表，candidate、parent 各为含 branches、layers、parameters、resident_bytes 的字典。前三项对应实际执行分支、检索层数、独立手调参数数。实际删掉至少一项，其他复杂度项均不升，常驻字节与本场摘要一致。仅省字节不通过。证据本身的来源、与冻结臂对应、参数是否转移至查表以及路径是否实际执行须由调用者核验。若已核无删减，可传空 removed 和未减少的计数；证据未知则省略，不能用缺项证明删减。

## 判定

checks 对直属父、P61、Merger-only 分别检查 VisA 和 MVTec 的微小召回、全异常召回均至少 −2 点，误报至多 +1 点。时间对直属父和 Merger-only 的混合 P50、P95 均至多 1.05，Full 分别至多 0.90、1.05。完全相同的对照去重。P61 的时间只在它也是直属父时触发上述父线。progress 分开列直属父与 Merger-only 的进展，只有冻结项参与 B 的判断。

- 逐行 point_pass 检查点。ci_pass 只判保守端，升益及召回用下界，降益、误报与时间用上界。结构项直接验路径，ci_pass 留空。质量比照 paired.guard 用 1e−10 的百分点容差，时间比直接对照门槛。置信区间使用同一轮配对差或比值的原始区间。等权质量必须取 equal 行，禁止平均两库上下界。
- robust 还要求支持充分。缺失、有效数不全、区间退化、端点太粗、删组无效或翻转均不支持确认。few_changed_groups 独立列在 warnings，按 STATS 不单独否决。质量的删除范围包含评价组删除及校准组删除重定阈。等权进展只删一个组，最小为 min((库一删组最小 + 库二原点)/2, (库一原点 + 库二删组最小)/2)，最大同理。时间只查与该行门槛相符的 delete_unstable，不以另一条线的翻转代替。尾部组数和告警相关风险还须结合验收、配对告警及敏感性分析审查。
- dominance 按六项质量和两个混合时间的同场点值判断，八项均不差且至少一项更好才支配。anchor_minus_candidate 是对照减候选，质量单位百分点，时间单位毫秒。相等不支配。是否全面覆盖所需静态方法由外层核对。
- 顶层 point_pass 为全部点线、实质进展和未受支配。conservative_pass 还要求相同进展的保守端通过，robust 再加证据支持与删组稳定。A 最好仅为 screen_pass。B 的 confirmed 才表示这些统计条件全满足。点失败或受支配为 failed，必要点缺失为 incomplete，B 点过但证据不足为 unconfirmed。检查结果不能代替设备有效性、时限、一次性开启锁、预登记和数据隔离审查。
- ranking 只接收完整同场 A 报告列表和按候选 ID 索引的独立参数数量。按最差库相对 P61 微小差降序、混合 P50 升序、参数升序、预登记 ID 升序返回通过点筛的名单。若有 incomplete，拒绝排名。B 禁止排名、递补或据结果挑其他主项。即便通过也只称已见数据上的复核。

[合成测试](test_confirmation_stats.py) 覆盖点和区间分离、单删库内一组、稀疏和退化、同图转移冲突、时间门槛特异的删组翻转、未匹配缩图、支配、结构成本及排序。
