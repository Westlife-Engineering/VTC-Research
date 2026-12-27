# 工业 MLLM 的视觉压缩应当保住什么？

2026-12-27 · E001 初探收口 · [一页拓扑](TOPOLOGY.md) · [全部分支的发现与反例](experiments/E001-budgeted-evidence/results/review/README.md) · [详细报告](experiments/E001-budgeted-evidence/REPORT.md) · [决策与范围](STATUS.md)

**我最看好按任务阶段保留和补读视觉证据。** 对同一张图，识别哪件产品、说清哪种异常、指给别人看、决定如何处理，所需的空间精度和读图时刻都可能不同。压缩器值得优化的能力是，问题换了、工件移动了、检验标准变了，模型仍能用对应的视觉依据改对答案，也能保住本来正确的其他字段。

这会改变我们选择研究问题的顺序。先查一个错误发生在哪一步，再问能否靠多留视觉行解决。**如果原图也不会做，而把读到的字段交给确定规则就能做对，优先研究如何传递和使用事实。如果模型能辨类却指不回原件，优先研究局部细节何时保留、如何重新读取。** 两种错误混在平均准确率里，可能得出相反的压缩决策。

以下为 gpu39 的开发测量（local-measurement），准备成本的摊销另标估计（estimate）。解释、优先级及未决问题为 workspace-inference。正文的 3B、7B 默认指 Qwen2.5-VL。常用的 196→49 指 392² 单图经完整视觉塔后，进入语言模型前将每 2×2 行取均值。预填后的键值缓存压缩、跨层删行、降输入分辨率各自另计。

## 六个改变研究判断的观察

### 1　同样能答对，依赖图像的程度可以不同

在 [MMAD 129 对同题异答图](experiments/E001-budgeted-evidence/results/identical/REPORT.md)中，两图用相同文字，再交换两个目标选项的位置。7B 压缩前后，换图让分差在两种选项顺序下都朝正确方向移动的图对有 98→84 对（救 6 丢 20），四次生成都对却是 33→32 对（救 5 丢 6）。即使只看[两端位置和位移都得到框支持的 19 对](experiments/E001-budgeted-evidence/results/geometrycheck/REPORT.md)，原生也仅 4 对四答都对，17 对分差同向。

**保留两套读数。** 换图相当于追问视觉线索有没有影响选择。实际作答还受候选、题面偏好和其他干扰项影响。分差能揭示被总分遮住的损伤，也可能在错误选项之间移动。两套读数都无法单独证明模型能完成质检。

### 2　保住描述和保住复查位置需要不同的细节

7B [生成缺陷报告](experiments/E001-budgeted-evidence/results/reportbank/REPORT.md)时先用 49 行写外观，到写框才切回 196 行。24 份前文逐字不变，框中心命中从 1 到 11，救回 10、丢 0，其中 1 次修复格式。两边都合法的 22 件中，命中 1→10。反向切换从 13 到 3。另一条[由 3B 全宽描述、7B 找图画框的路径](experiments/E001-budgeted-evidence/results/referral/REPORT.md)上，32 对工件交换左右共 128 次。听者从 576 压到 144 行，框中心落在正确照片上 74→75 次，指中目标却从 35 降到 17，救 7 丢 25。

**最有价值的分界可能在输出字段之间。** 描述已经写出，位置仍然能靠后续读图改变。还应单独验证所指区域是否支持原话。[撤换真缺陷区域](experiments/E001-budgeted-evidence/results/phrasebox/REPORT.md)能影响一些指偏了的短语。反过来，[先盲写同一句话](experiments/E001-budgeted-evidence/results/reportbank/REPORT.md)也能在后来读图时指中 5/24 件。前文相同只说明文字固定。两套缓存切换提供机制证据，未证明可以廉价地找回已经丢弃的细节。

### 3　压缩改变关系，也会留下旧位置和旧状态

[复制同一张图](experiments/E001-budgeted-evidence/results/extentmass/REPORT.md)，只改变两侧视觉键的权重。在 7B 强制二选一中，问哪边大时有 9/72 次转向加权侧，问哪边小时有 17/72 次转离，没有反向变化。给一侧更多预算，可能同时改变比较的依据。[已知目标在哪张照片](experiments/E001-budgeted-evidence/results/referral/REPORT.md)时，取拼板编码后的 144 行改成单图坐标，命中 20/128。用相同局部像素单独重编 144 行则命中 62，救 47 丢 5。原拼板的位置、邻居和编码窗口仍然纠缠。

[两次拍摄有遮挡的合成批号](experiments/E001-budgeted-evidence/results/retakeupdate/REPORT.md)还暴露了时间问题。3B 使用六张底图，外部按可见性更新 49 行记录。换掉已过期的一行，48 次整码正确从 0 到 20。保留旧行时 42 次抄了该位的旧值。严格配准后按原像素补洞，整码正确 42 次。**复用一行时要知道它来自哪件、相对哪个坐标系、何时作废。** 这些信息对返修前后核对可能比保留更多候选点更有用。

### 4　多任务共享既能互助，也会互相妨碍

只断开[三张图的视觉行之间的直接访问](experiments/E001-budgeted-evidence/results/batchisolate/REPORT.md)，仍允许界符传递信息。用 24 批构造 90 组必须换结论的条款对照。每图 196 行时，按位清点再外查规则，两端都对为 62→85 组，直接问条款为 8→0，后者逐题却从 90 升至 96/144。改为每图 49 行，外查两端都对也从 31 降至 26 组。再看[果汁改签](experiments/E001-budgeted-evidence/results/juicerule/REPORT.md)，196 行、均值 49 行、中央 49 行均能分别读对 18 瓶的液色和果标。外部规则利用实读字段可对 216/216，直接问动作只对 62、48、56 次。文字给定真值后，应该保留原签时仅 2/72 次选对。

**把共享问题拆成保留事实、关联事实、执行判断。** 值得探索分件缓存和按需跨件比较。这里仅改注意力可见性，未实际分件缓存。事实齐全时也可能受动作措辞和答码影响。外部规则依赖明确的操作定义，可作定位错误来源的对照，成绩不能归给模型自身的推理。

### 5　跨架构更值得迁移的是问题和对照

[完整预填后只允许图后文字在中间一半语言层读图](experiments/E001-budgeted-evidence/results/layerbudget/REPORT.md)，Qwen 3B、7B 分别保留 404、403/420 个原生首词，[LLaVA-1.5-7B](experiments/E001-budgeted-evidence/results/llavadepth/REPORT.md)为 276，改留前半则为 416。另在两款 7B 的[同一批 24 对交叉干预](experiments/E001-budgeted-evidence/results/latejoin/RELAY.md)中，按换图分差误差看，选项末词比紧随其后的换行更适合直接读图，行尾则更适合把已有证据传给末步。[另 105 对](experiments/E001-budgeted-evidence/results/latejoin/REPORT.md)复测了直接读图。固定候选间的偏好也能[跨模型传递](experiments/E001-budgeted-evidence/results/claimkey/REPORT.md)，但 LLaVA 给 Qwen 传四个投影后，四答均对的 9/105 对全部来自 GoodsAD 正常属性。直接传答分变化可到 13/105。

[让两条键值近似四条的局部响应](experiments/E001-budgeted-evidence/results/localresponse/REPORT.md)，两架构的局部拟合都变好，整题分差误差只在 Qwen 上降低。**局部信息仍在、语言模型能取到、能绑定到正确选项，是三项不同的主张。** 换语种也有类似分离。[同一 7B 的中英文复测](experiments/E001-budgeted-evidence/results/languageshift/REPORT.md)用 64 图组成 128 对，同品去均值后分差损失相关 .881。中文原生四答都对的 46 对中丢 17 对。英文损失预测这些失败的合并 AUC 为 .426，[品内](experiments/E001-budgeted-evidence/results/languageshift/risk.csv)为 .467，仅三品可比。

### 6　额外计算的收益取决于实际交付

[同题内挑低置信回答复查](experiments/E001-budgeted-evidence/results/choiceconfidence/REPORT.md)，Qwen 比随机多救回 3 答，也多改错 4 答。[实际删行](experiments/E001-budgeted-evidence/results/layerexit/REPORT.md)给出一个有限的正例，3B 在第 27/36 层后删掉视觉位置，24 件 119 题所选选项全保留，整件均时省 9.04%，相同前向次数的 23 件省 7.53%。[晚接图生成工单](experiments/E001-budgeted-evidence/results/latecost/REPORT.md)自由生成时表面省 23.38%（未摊准备），框命中 8→0/24。固定相同开头后，命中 12→11/24，实测整件均时省 1.49%。热准备按 24 件摊销，估计省约 1.2%。

**预算应按交付一份可用工单来算。** 记录编码、跨问复用、读缓存、生成、重拍与改判的成本。把少出字段、缩短回答、改变错误类型与真正减少运算分开。只在各轮内部按同卡、同批、同实现比较时间。

## 最初四个设想，哪些值得保留？

| [最初设想](IDEAS.md) | 本阶段的判断 | 值得保留的方向 |
|---|---|---|
| ① 能预报压缩易损性吗 | [在编辑前靠 8 件正常参考选 4/8 处](experiments/E001-budgeted-evidence/results/susceptibility/REPORT.md)，16 件同品新底图上，3B、7B 塔的局部划痕辨别各比随机期望多 11、15 胜。换一套位置仅多 0.5、0 胜。[中英文复测](experiments/E001-budgeted-evidence/results/languageshift/REPORT.md)中，同一模型的分差损失能跨语言共变，实答损失却难以预报。 | 把“信号会损失多少”“是否越过答题边界”“哪种追加能挽回”分别预测。暂存跨模型共用一张风险图。 |
| ② 怎样才算证据足够 | [正常参考与第二疑点](experiments/E001-budgeted-evidence/results/review/FOUNDATIONS.md)各有用途。后续修正有界、所有可能终分都在阈值同侧时，能提前得到同一公式的二元报警，位置未必确定。缺同一位数字，抄码与[判断两码不同](experiments/E001-budgeted-evidence/results/retake/REPORT.md)的补证需求也不同。 | 让停止条件随承诺交付的字段改变。保留局部、正常上下文和未知项的显式记录。 |
| ③ 布局本身传递什么 | 从[等内容换位置](experiments/E001-budgeted-evidence/results/review/FOUNDATIONS.md)延伸到[图间界符](experiments/E001-budgeted-evidence/results/viewboundary/REPORT.md)、[有序查询](experiments/E001-budgeted-evidence/results/queryfields/REPORT.md)与缓存历史。分配本身能带来可预测偏移。 | 既研究布局能否传递信息，也查它是否暗示了错误的大小、归属或先后顺序。 |
| ④ 可否学习缺陷可辨别性 | [只在 3B 上学类型、位置的图间差](experiments/E001-budgeted-evidence/results/attributelearn/REPORT.md)，两模型位置分差均增大，同格异件干扰也放大。允许尾句点的位置实答 3B 为 93→100/144，直接迁到 7B 为 121→117。 | 同时奖励该换答时换对、无关改变时保持和多字段共同成立。用未见问题检验学到了什么。 |

**独立视觉线有可带走的发现。** 在 [DINOv2-S/14 的同额宽度调换](experiments/E001-budgeted-evidence/results/reexpand/LAYER.md)中，第 4–7 块比第 8–11 块保留更多细节，相较反向安排，213 件微小缺陷在八库 R30 重放下，同时报警且用 2,048 个原图像素覆盖至少一半标注的期望数[增加 15.95 件](experiments/E001-budgeted-evidence/results/overview/DINO52c-reversed.csv)。单块最优的判断换库后撤回。[逐件选宽](experiments/E001-budgeted-evidence/results/reexpand/CALIBRATION.md)能超过同额随机，却仍落后强固定方案。[位置替换](experiments/E001-budgeted-evidence/results/review/Q5.md)说明改善复查位置也可能完全不改报警。这几条足以支撑跨任务的机制问题。保留[完整视觉回顾](experiments/E001-budgeted-evidence/results/review/DINO.md)，暂存单个检测器上的档位与阈值精调。

## 我认为最值得解决的五个问题

这些是本项目尚未解决的问题，优先级依据[初探计划](experiments/E001-budgeted-evidence/PLAN.md)中的解释力、新能力、互补性和计算价值。它们没有经过全领域新颖性排查，也没有启动新的实验。

1. **压缩一次，能否回答事先不知道的下一问？** 我会优先保留一份低成本的整件记录，附上能回到局部原图的索引。只在新字段需要时读取细节。关键比较是未见问题、原图已无法访问、原图仍可取回三种条件。若每次都要重新编码全图，或只在已知题面上有效，跨问复用的价值就很有限。
2. **压缩后怎样把证据交给另一个人或模型？** 希望外观、部位、对应实例及参照系能一起传递。换检验员、换图序、改变工件朝向，要求接收方找回同一处，再用局部替换验证那句话。若只传类别名或答分也一样有效，当前压缩还没有交付可复查的视觉证据。
3. **如何保留跨件关系，同时撤销已过期的局部事实？** 一个有潜力的方向是让各件有独立记录，比较时再建立少量显式对应，重拍只更新可见部分。应同时看点名、换位、批次判定、遮挡后拒答与返修后撤销。若逐件改善仍以整批判断退化为代价，共享边界就没有找对。
4. **怎样学习跨模型可用的压缩目标？** 用同一变化对多个问题构造相反要求。例如换了缺陷位置，方位应变，类型应稳。换了规则，事实应稳，动作应变。让另一模型、另一语种和新产品检验这些关系。如果只保持原模型分差或某个答码偏好，迁移证据就不足。
5. **什么时候应该再看一眼，什么时候应该承认缺证？** 保留现答、局部补读、重新拍摄、询问人工可能解决不同错误。比较同一工件上救回、误改、漏报、误拒和等待成本，给出不同代价下的选择范围。若只比随机好，却不如固定补读某字段，暂不引入逐件路由。

### 哪些问题在 gpu39 上不便回答

- **完整工单的真实代价。** [gpu39](../../../AGENTS.md) 的 10 张 2080 Ti 每张 11 GiB。双卡分层可做 7B 质量诊断。要在相同后端比较高分辨率多图、长报告、跨问驻留缓存和按需局部重编，更适合在能单卡容纳全部对照的大显存设备上测峰值、冷启动、稳态和尾延迟。未用卡数外推加速。
- **让压缩器同时学习多问与多视角。** 同一工件的事实、位置和决策损失需要共享高分辨率前向，还想保留未压缩教师作对照。跨模型、多视角联合反传在当前单卡显存和共享调度下不便公平比较。可以先固定教师与问题分组，再考虑训练资源。这里没有给出显存需求估计。
- **真实复查与返修。** 更大的显存也给不出真实的重拍成本、工件坐标、修复前后对应、允许弃答的条件和专家意见。现有框、人工编辑与精确配准只覆盖其中一部分。这是数据与任务定义上的缺口。

## 证据边界

这是多轮选题后的开发观察，包含 Real-IAD、MVTec AD 2、修订版 MMAD 及其框标注上的子集和自建任务。反问、换序、多视角、合成编辑和跨分支重用的工件并不独立。原生可能答错，靠近原生仅代表保真。已知侧别、真框、外查规则和事后最优分配都单独标出。没有全榜、独立预留验证或部署保证。[分组与历史接触](experiments/E001-budgeted-evidence/results/stability/REPORT.md) · [证据审计](experiments/E001-budgeted-evidence/results/review/AUDIT.md) · [登记终查](experiments/E001-budgeted-evidence/results/integrity/README.md)
