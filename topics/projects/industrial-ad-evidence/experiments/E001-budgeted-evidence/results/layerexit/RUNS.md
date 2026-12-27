# PC03 · 运行与验收

[事前方案](PLAN.md) · [决策树](TREE.md) · [报告](REPORT.md)

Tier 3，gpu39，E001。用 [MF00b](../runs/20261227T061910Z-gpu39-df2e9eb64e3245568fc3ca8894726907.json) 先导对齐 [MF01 3B](../runs/20261227T062201Z-gpu39-3623649b98db4c90b194de89428bb8bb.json)。[PC02](../runs/20261227T115722Z-gpu39-cec9461dbe604cc89c1d502454001814.json) 仅提供事前层段选择，未读其余组预测。模型、数据、环境、原始命令及完整父链见下方 ./run 登记。首次三父，之后逐次加上先前 PC03 运行。各自源码、日志、输入和逐文件字节与 SHA-256 清单 artifacts.json 置于登记 artifact_uri。计时协议副本 plan.md 校验值 f74d88db4765211fccd16a5fade832aa1929fde0d0029a97e0b658ce874c432a。质量与计时共享 [service.py](../../layerexit/service.py)，SHA-256 为 3b342b9e2d5e8413179c7fbebb20c872d6953abf9bbd5843c4b6197585748a6d。

- [PC03-quality](../runs/20261227T120023Z-gpu39-52cf21f7d9c6449893fc2a117ed65ab3.json)，68.61 秒，[实现](../../layerexit/quality.py)。运行[三项回归](../../tests/test_layerexit.py)核正反遍、补齐遮罩、三轴坐标。用单卡 4 逐图核视觉内容、位置选取、模板、题号和旧端点分数，四臂 96 个请求，另有两臂 48 次全长遮蔽验证。原件 answers.jsonl 含每问回答、首步五候选、预填 K/V 逻辑字节及每步逐层输入与缓存宽度。
- [PC03-grade](../runs/20261227T120136Z-gpu39-3e289ab4ec04454d92bb00acc8c6761e.json)，6.28 秒，[计分](../../layerexit/grade.py)。独立 CPU，先于正式计时，核对题号、臂序和所有缓存跨度。按 MF 原题参考和评分逐问复算。参照答案由固定图与题号关联原面板。
- [PC03-time](../runs/20261227T120149Z-gpu39-fc418811337c495699936b93945ccb12.json)，176.15 秒，[计时](../../layerexit/wall.py)。单张 5 号 RTX 2080 Ti，GPU-c060bfef-7432-7496-a6e5-7848d0ddb446，驱动 525.105.17。latency.jsonl 逐请求记录同步时间与峰值，occupancy.json 采样 136 次，topology.txt 记录 PCIe 拓扑。未见同卡其它计算进程，离散抽查不能排除短时重叠或同机干扰。
- [PC03-kernels](../runs/20261227T120447Z-gpu39-413b1b2794e644b195646ede396b9bfd.json)，48.55 秒，[探针](../../layerexit/kernels.py)。计时进程退出后另用 6 号同型号卡，批 4 和 5 各一图，每臂各测。全部生成与质量一致，各 140 次 SDPA 均分派到 efficient attention，见[算子表](sdpa.csv)。只核这些形状，探针不用于计时。
- [PC03-audit](../runs/20261227T120537Z-gpu39-f86c09f308ec4248972ce7547b1f75c2.json)，7.22 秒，[审计](../../layerexit/audit.py)。CPU 回读全 424 个请求，按种子重建顺序，核对工件、题号、长度、缓存宽度、输出文本与 token，零分歧。计分两表与 PC03-grade 逐字节一致。抽查观测间隔最大 1.22 秒。共五项通过，无失败，单项限时 1800 秒，合计约 0.0815 GPU·h。

## 表格口径

仓内八表从 PC03-audit 回读。[配对表](pairs.csv)按前组减后组给出节省时间，按工件四次均值比较更快件数，另统计四遍都更快的件数。equal_calls 和 other 分开语言前向次数相同与不同的件，次数全同时只列 all。exact_sequences 为追加的同件所有生成 token 完全相同子集。[长度表](lengths.csv)除最大值外按每臂一遍汇总，行数含每题独立图像位置，padded_row_layers 为补齐后预填逐层累计，K/V 字节按实际张量元素计。时间表峰值取 96 次正式请求最大。原始证据留在 gpu39 本地，未另做异地备份。
