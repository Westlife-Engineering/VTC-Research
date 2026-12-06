# 同届评审原话与证据边界复核

**核查日期为 2026-12-01。** 对照会议展示身份、转载页面里的角色与原始 OpenReview note 链接，分别核对普通评审、作者回复、AC 初评和终评。实读内容来自带原链接的转载，评语和变化记录均为 `secondary-relay`。18 份用于复查的网页快照逐份计算 SHA-256，18/18 与[冻结的逐篇元数据](review-accepted-notes.jsonl)相同。

| 核查对象 | 证据与裁决 |
| --- | --- |
| FreshMem，Poster | AC qiWs 的同一条 note 有初评和终评。起初要求在相同内存 token 数下隔离频率表示和高范数残差，检查采样率敏感性与已有方法的区别。作者回复明确固定滑窗、STM 和总记忆 token 数。AC 终评记录 yQDF 从 3 调到 4，B6aw 从 2 调到 3，tkLd 保持 4。AC 将机制归因实验、跨任务表现和容易接入现有模型的设计共同列入建议录用的理由，同时保留原创性疑问。因此可以将受控实验与具体疑问的解决联系起来。会议展示结果为 Poster；对应的独立决定 note 仍缺。[AC 初评及终评](https://openreview.net/forum?id=KQx04YvcFT&noteId=WxQ1mBBmMv) · [预算对照回复](https://openreview.net/forum?id=KQx04YvcFT&noteId=FFjWzLUnOf) · [核读页面](https://acceptodds.com/papers/neurips2026-153565) |
| AdaCodec，Spotlight | AC 3dPS 的可见文字属于讨论前初评，要求用可比 token 预算拆清贡献。作者回复给出原生 H.264、同宿主基线和匹配帧率的时间覆盖对照。16 FPS 对照中长视频部分因成本未报。三位普通评审的最终解释更精确地给出分歧：191M 提到训练匹配与相同宿主后加分，ycvo 提到运动块、现有编码器和同宿主对比后加分，QYzB 维持原评。由此可把补证与两位评审的改分相连，最终 AC 如何权衡、为何选为 Spotlight 仍未知。[AC 初评](https://openreview.net/forum?id=utdVAXHnlv&noteId=7vAPwljVhA) · [两项对照的回复](https://openreview.net/forum?id=utdVAXHnlv&noteId=KtLuN2a6Qr) · [帧率对照回复](https://openreview.net/forum?id=utdVAXHnlv&noteId=zLBpUyMV5p) · [核读页面及三条 Final justification](https://acceptodds.com/papers/neurips2026-148821) |
| H6，作者申报类别 | 在 18 个冻结转载页面搜索贡献类型、声明类别、CT 以及类型全称并回读上下文，定位到一条明确记载。FreshMem 的 AC 初评写明作者申报 General。该项属于 AC 转述，来自目的抽样的 1/18；其余 17 篇未由该检索取得申报类别。官方展示目录未提供申报字段。仅凭这一条无法估计五类贡献与展示层级的关联。[FreshMem AC](https://openreview.net/forum?id=KQx04YvcFT&noteId=WxQ1mBBmMv) · [当届五类贡献的定义](https://neurips.cc/Conferences/2026/ReviewerGuidelines) |
| 两条核心负样本 | Stateful Token Reduction 和 Relevance Is Not Enough 的 Reject 标签分别与 5/5/5、1/3/5 的评分快照同见于 Paper Copilot，两个页面属于同一数据提供方。前者有可核对技术内容与作者的预印本，后者的摘要可用于纳排。本轮复核两者官方 forum 均未获得评审或决定正文，故每条拒稿的 AC 最终理由保持未知。另行核查邻近 WorldAttention 的作者项目页，只能佐证普通评审推荐；搜索相关题名及 forum ID 未补得额外同届 VTC 负样本的可验证终评。[筛选来源与行级台账](review-rejected-index.json) · [Stateful forum](https://openreview.net/forum?id=vQPxV27cby) · [TaSo forum](https://openreview.net/forum?id=CdmqDRgCnV) · [WorldAttention 作者页](https://alibaba-damo-academy.github.io/WorldAttention/) |

复核修订为两项。AdaCodec 从“至少一位评审提高分数”细化为两位提高、一位维持。作者申报类别的证据从“官方展示列缺失”细化为“本组有一项 AC 明确转述 General，其他样本及各层分母欠缺”。两处修订均已回读对应页核验。
