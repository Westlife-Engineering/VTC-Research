# 工业视觉 Routing 的证据保留与代价

在相同视觉预算下，哪些区域应该多留位置，哪些位置真正改变读数或缺陷判断？以数字串和掩码作为可追溯的空间证据，以真实预测与同卡时间作为决策依据。

**[E001–E004 导引 · 五张图看懂工业路由](reports/阅读导引.md)**

相关调研见[工业异常检测中的 MLLM 视觉 Token 压缩](../../surveys/industrial-anomaly-and-visual-compression/README.md)，涵盖正常参考、微小缺陷重读、竞争方法与公平评测。

**研究思路**　[从一条划痕看懂 11 种选点方法](IDEAS.md) · [历次实验发现](FINDINGS.md)

**[E008 原始分辨率下不同压缩比](experiments/E008-native-compression-ratios/README.md) · [E007 原始分辨率重跑](experiments/E007-native-resolution-routing/README.md)**　输入用原图分辨率（此前各轮缩到 672²），每图保留 round(N/d) 行。VisA 上首选路由 P61_160510 在 1/2–1/12 各档微小检出 350–369（全量输入 309），每一档都高于全量输入和全部论文基线；MVTec AD 上 72–82，与全量输入（73）相当，1/8、1/12 才高于最强的论文基线。读数都来自已见测试图，论文基线为本机移植，原始分辨率下没有量端到端时延。详见 [E008 报告](experiments/E008-native-compression-ratios/results/REPORT.md)。

**[E006 在线视觉路由效率补测](experiments/E006-diversity-anomaly-suppression/efficiency/REPORT.md)**　7B、672²、单图同卡配对。P61-160510 将视觉行数从 576 压到 192，判分中位数却从 423.2 增至 473.1 ms。正常库检索是主要瓶颈。详见[分段成本和质量对照](experiments/E006-diversity-anomaly-suppression/efficiency/results/README.md)。

**前期质量研究**　[E006 追加研究 · 成果与路线图](experiments/E006-diversity-anomaly-suppression/extension/README.md) · [100 项实验索引](experiments/E006-diversity-anomaly-suppression/extension/INDEX.md) · [公式与参数范围](experiments/E006-diversity-anomaly-suppression/extension/REPORT.md) · [压缩对照和视觉专家](experiments/E006-diversity-anomaly-suppression/extension/COMPARISON.md)。P61 按图选择多样性、异常度和覆盖方式，保留 192/576 行。三库在已见样本上同时超过 30 个本地压缩对照，独立批次尚待验证。

**原 64 项**　[E006 · 多样性、异常度与抑制强度](experiments/E006-diversity-anomaly-suppression/REPORT.md) · [三库 64 项对照](experiments/E006-diversity-anomaly-suppression/results/MATRIX.md) · [机制与曲线](experiments/E006-diversity-anomaly-suppression/results/README.md) · [实机证据与复验](experiments/E006-diversity-anomaly-suppression/RUNBOOK.md)。VisA 的 11 个预设代表值均未同时超过两项内部参照并满足约束。46 个参数配置有 5 项通过，只有 D1 近邻 5 和 10 相邻通过，微小检出均低于新增对照 AP192。

**前一轮**　[E005 · 动态抑制与静态加权](experiments/E005-divprune-anomaly-routing/REPORT.md) · [公式与对照](experiments/E005-divprune-anomaly-routing/PLAN.md) · [实机证据与复验](experiments/E005-divprune-anomaly-routing/README.md)。在 VisA 微小组，动态抑制比同权静态加权净少检出 25 张，少误报 5 张。以下导引和原归档对应 E001–E004。

- [完整技术报告](REPORT.md) · [设计启示](FINDINGS.md) · [逐项验收](results/cells.csv) · [PDF 存档](REPORT.pdf)
- [当前状态](STATUS.md)、[实验登记](experiments/README.md)、[资产与实现](ASSETS.md)、[复验入口](REPRODUCE.md)和[复核记录](REVIEW.md)
- [唯一上游计划](../../surveys/block-local-freq-spatial-vtc/designs/06-GPU41-INDUSTRIAL-ROUTING/PLAN.md)与[问题来源](../../surveys/block-local-freq-spatial-vtc/designs/05-ROUTING-GPU41.md)
- [R1 发布路径](experiments/E001-qwen-public-replay/PLAN.md)与[R2 补方复核](experiments/E002-qwen-ocrbench/PLAN.md)
- [开发干预](experiments/E003-industrial-quality/DEVELOPMENT.md)与[统计口径](experiments/E003-industrial-quality/ANALYSIS.md)
- [工业质量、校准与归因](experiments/E003-industrial-quality/REPORT.md)与[同卡开销](experiments/E004-deployment-cost/REPORT.md)
- [交互浏览质量与成本](experiments/E004-deployment-cost/results/compare.html)、[后端、利用率和阈值](experiments/E004-deployment-cost/BACKEND.md)及[两个后端的交互对照](experiments/E004-deployment-cost/results/sdpa/compare.html)
- [SDPA 追加单元](results/cells-sdpa.csv)、[资源账本](results/resources.json)、[运行记录](results/runs.csv)与[逐表来源](results/sources.csv)

2026-12-14 研究者批准独立项目及 Tier 3 P0–P2。主线 0e1d653 上的 survey 只提供计划与历史对照。实验编号限定在本项目，未在其他分支分发。当前起点为原计划 SHA-256 `7c4976c541ca0211262b57ac0c729c465aee87ad4fab215f9a215e640f15fa9f`。各实验 PLAN 只记录执行落点与预先确定的实现选择。

E001–E004 的原始材料均在 gpu41 独立工作树的私有目录 `.tmp/ivr/`。该目录受 Git 忽略，含运行证据，请保留。关联上游权重和历史结果只读。提交 `f789557` 收录代码、报告与汇总表。原始样本、预测与日志留在服务器。
