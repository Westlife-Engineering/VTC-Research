# Fourier-Backbone VTC 调研进度

## 2026-12-06 23:06 · RefCOCO 位置映射与 ScienceQA-IMG 裁剪诊断：本轮收尾，报告以原版成绩为主表，改动已提交

**待拍板**（诊断本轮已收尾：研究者 2026-12-06 晚决定“本轮不再补跑”，最终报告把原版方法的成绩列为主表、诊断变体单列，核对后本轮相关改动按授权提交到 `codex/fourier-llava-2080ti`，未 push。仍待研究者决定的只是暂缓的各项工作何时恢复、论文提示校准是否做）。研究者的原话：“本轮不再补跑；请在 gpu39 当前分支的最终报告中，将原版 VisionZip、CDPruner 在本机 144-token 协议下的成绩列入主表，注明 RefCOCO 已按标准 UNC val 筛选并将预测框从补边坐标还原到原图后评分，将改位置编号、A1 等诊断变体单列，核对无误后仅提交本轮相关改动，执行 git commit，不 push。”收尾只用 CPU（存档预测的重评分），没有新的 GPU 运行：执行进度 `small-scale-eval-done`，资源 `ready`（gpu39），最近运行 `passed`。未改 Windows 工作树。数字为 `local-measurement`。

主表在 RefCOCO 上的两列（原版方法，没有诊断改动；六个臂在四库等全部数字见报告 §1 第 3 条）：

| 臂 | 进入 LLM 的视觉 token | RefCOCO 标准 UNC val（10,834 条，预测框还原到原图后）ACC@0.5 | 平均 IoU | 冻结子集（955 条）ACC@0.5 | 平均 IoU |
| --- | --- | --- | --- | --- | --- |
| Vanilla | 576 | 74.64%（8,087） | 61.33 | 75.18%（718） | 61.58 |
| Fourier F144 | 144 | 80.09%（8,677） | 66.71 | 80.84%（772） | 66.41 |
| MQT-LLaVA | 144 | 73.38%（7,950） | 60.46 | 73.72%（704） | 60.01 |
| TokenPacker | 144 | 77.12%（8,355） | 63.19 | 77.28%（738） | 62.48 |
| VisionZip（原版） | 144（120 + 24） | 3.89%（421） | 17.38 | 3.35%（32） | 16.91 |
| CDPruner（原版） | 144 | 4.38%（474） | 19.32 | 3.46%（33） | 18.86 |

RefCOCO 已按标准 UNC val 筛选（lmms-lab val 划分 25,080 条里属于标准 UNC val 的 10,834 条），预测框从补边坐标还原到原图后评分。运行报告总表与课题索引此前那一行里的 RefCOCO 分数（VisionZip 4.80%、CDPruner 4.78%、Vanilla 56.20%）是 25,080 条按原打包方式直接评分，两个口径不能混用。标准 UNC val 一列来自存档预测的 CPU 重评分（`diagnostics/records/original-methods.json`），与 benchmark 审查 §1、§3 的表逐格相同。

诊断变体单列在报告 §1 第 4 条：位置编号 14 行（CDPruner 原位置 54.35%、RPME 54.14%；VisionZip 原位置 38.01%、RPME 39.48%；不要求 token 回到自己位置的四种布局是 CDPruner 11.52%–26.18%、VisionZip 8.90%–19.58%），A1 38.85%（对原位置 +0.84 pp，区间 −1.06 到 +2.80），ScienceQA-IMG 中心裁剪 67.92%（对补边 −1.54 pp）。完整表格、核验、来源定位、异常清单和产物路径见[诊断报告](../experiments/E003-llava-baseline-comparison/DIAGNOSTICS-REPORT-GPU39.md)，授权原文、设计与执行记录见[诊断计划](../experiments/E003-llava-baseline-comparison/DIAGNOSTICS-PLAN-GPU39.md)；已核实的结论（含完整标准 UNC val 上的原版成绩）写入 [SYNTHESIS](../reports/research-synthesis.md) 与 [FINDING](verified-measurements-2026-12-06.md)。

五次独立审查共 45 处更正（第一版 8 处、第二版 7 处、第三版 14 处、第四次 9 处、第五次 7 处）；更正链在报告 §8，第一版原文存档为 `DIAGNOSTICS-REPORT-GPU39-V1.md`。报告的表格数据行、两处新表的表头与关键句子由 `diagnostics/diag_report_tables.py --check` 对照记录核对（其余各表的表头文字、未列入的句子以及 STATUS / FINDING / SYNTHESIS 不在核对范围内）；主表的标准 UNC val 两列在提交前由第五次审查者用自己的实现从原始分块文件重算，逐格相同。

资源：台账 107 行（其中 2 行是 0 GPU 时的复核记录，其余 105 行是尝试）、18.504 GPU·小时，约为原始授权 12 GPU·小时上限的 154%；墙钟 13:51–21:05；收尾没有增加 GPU 用量。

Git：本轮相关改动（诊断代码与记录、两份报告、计划文件、本课题的 STATUS / SYNTHESIS / FINDING 和课题索引）是 `0ae9120` 之后的一个提交，未 push；运行根目录、原始预测与 trace、台账和日志在仓库之外，不入库。

研究者 2026-12-06 晚的决定（范围与理由）：

- **本轮到此为止**：不再补跑。报告以原版方法的成绩为主表，诊断变体单列；改动核对后提交。
- **暂缓**（研究者明示，何时恢复由研究者决定）：VisionZip 的选点策略比较（A2，设计见诊断计划末节；它同时改变选点与这些位置上存的内容）；把 RefCOCO 位置诊断扩到完整 UNC val 与 testA / testB；追换回原位置后 CDPruner 与 F144 等方法剩余的 19–26 pp 差距（其中混有训练方式与视觉表示的差异，不当作新的复现故障）；在 2023 年的软件栈里复跑 ScienceQA 以定位剩余的 1.12 pp。
- **文档**：已核实的结论写入 SYNTHESIS 与 FINDING；IDEAS 未改。

仍待研究者决定的事项（均未授权、未执行）：暂缓的四项何时恢复；是否对四篇论文的特有提示与预算做校准（benchmark 审查的 P3）；是否据诊断更新 IDEAS。

## 2026-12-06 21:57 · RefCOCO 位置映射与 ScienceQA-IMG 裁剪诊断：第三次审查更正、锚点对照单元与第四次审查完成

> 2026-12-06 23:06 更正：本条“工作区改动未提交 Git”以及待决事项里的“是否提交 Git”“是否做 VisionZip 的选点策略比较”已由其后的决定处理：本轮改动按授权提交（未 push），选点策略比较列为暂缓；报告的主表与诊断变体单列以上一条为准。

**待拍板**（锚点对照单元已交付；研究者 2026-12-06 晚把三类后续工作定为**暂缓**，等待是否做选点策略比较、是否扩跑、是否提交等决定）。第三版报告经第三次独立审查（14 条意见，已全部处理），研究者读完后自己从原始回答重算了命中数（CDPruner 33/955 → 519/955、VisionZip 32/955 → 377/955，与报告一致），并指出两处：VisionZip 的原位置与 RPME 沿特征顺序不是升序的（955/955 条在主导段与上下文段的交界处回落一次），39.48% 应标为本机按论文公式重建的结果；“不给任何 token 自己的位置”应改为“布局没有要求 token 回到自己的位置”（打乱有 627/955 条至少一个 token 偶然留在原位）。两处只改文字归因，不改分数，已改入报告、计划与本页。随后按研究者定下的下一步（“下一步只在原 955 条上做 VisionZip 的单因素对照……与已有 38.01% 配对比较”），锚点对照单元 A1 于 20:44–21:05 在独占的 0/1 号卡上跑完并验收。合计 27 个验收记录，每个 0 个问题：执行进度 `small-scale-eval-done`，资源 `ready`（gpu39），最近运行 `passed`。权重、精度、分辨率、token 预算、解码与选点结果未改（A1 只换了 24 个上下文 token 的特征）；工作区改动未提交 Git。数字为 `local-measurement`。

| 结论 | 证据（同一 955 条或同一 2,017 题上的配对比较） |
| --- | --- |
| 第一轮的结果可复现，存档对照成立 | 原方法重跑对存档逐条相同：CDPruner 955/955、VisionZip 955/955、ScienceQA 补边 1,750/1,750；三个主结果各重跑一次，回答逐条相同 |
| CDPruner 的定位失效来自连续位置编号 | 原位置把 ACC@0.5 从 3.46% 提到 54.35%（+50.89 pp），RPME 为 54.14%；只把图像后文本与解码的编号换成原位置方案的样子、视觉 token 仍连续编号时反而降到 1.05% |
| 增益的大半需要每个视觉 token 的位置由它自己的原索引决定 | 两个臂 × 八种位置方案。不要求 token 回到自己位置的四种布局（尾部、打乱、散布、等距）只拿回原位置增益的 16%–45%（CDPruner）与 16%–47%（VisionZip）：尾部 11.52% / 8.90%，打乱 17.70% / 14.24%，散布 26.18% / 18.64%，等距 26.07% / 19.58%；拿回的部分集中在目标框较大的表达式上（CDPruner 小目标：原位置 32.7%，打乱 2.5%，散布 10.4%）。拿回全部的只有位置由各 token 的原索引算出的两个方案：原位置（54.35% / 38.01%）与 RPME（54.14% / 39.48%，本机按论文公式重建） |
| 位置方案之间没有可分辨的差别，保留的 token 之间有 | 原位置与 RPME 相差 +0.21 / −1.47 pp（区间都含 0）；位置由各 token 的原索引算出时 CDPruner 比 VisionZip 高 15–16 pp，位置不对应的布局下是 3–8 pp（散布、等距、打乱下区间不含 0） |
| 去掉上下文 token 的聚合项，定位正确率没有可分辨的变化（A1） | 同一 955 条上保持原位置、144 个 token、选点与顺序，只把 24 个上下文 token 换成各自锚点的原特征：38.85%（371）对原位置的 38.01%（363），+0.84 pp（区间 −1.06 到 +2.80）；错转对 34，对转错 26；回答改变 677 条；平均 IoU 39.65 → 40.59。输入、选点、顺序、位置与 R4 逐条相同，投影后的原始特征与 R4 逐位相同（955/955）。这是一次运行、128 张图上的区间：聚合项对位置对应时与 CDPruner 的 15–16 pp 差距的贡献至多约 2.8 pp（区间上端）；其余差距来自哪里没有分离，尚未检验的候选是保留哪些 patch 与 CLS 占用一个名额 |
| 同一 955 条上的未压缩参照 | Vanilla 75.18%，Fourier F144 80.84%，TokenPacker 77.28%，MQT 73.72%；CDPruner 原位置比 Vanilla 低 20.84 pp，VisionZip RPME 低 35.71 pp |
| ScienceQA 的协议因素已逐个排除 | eager 注意力：每条路径只有 2/1,750 道回答改变；32 道题换官方题面：128 次生成 0 改变；官方解析器 0 分歧；无回答触顶。裁剪净少 31 题；对历史 66.8 的差距仍是 +2.66（补边）/ +1.12 pp（裁剪），剩余 1.12 pp 未定位 |

四次独立审查共 38 处更正（第一版 8 处、第二版 7 处、第三版 14 处、第四次 9 处），另有研究者指出的两处；更正链在现行报告 §8，第一版原文存档为 `DIAGNOSTICS-REPORT-GPU39-V1.md`。现行报告的表格数据行与关键句子由 `diagnostics/diag_report_tables.py --check` 对照验收记录核对（表头文字、未列入的句子以及 STATUS / FINDING / SYNTHESIS 不在核对范围内）。A1 经第四次独立审查后，验收加上了“干预确实发生”的检查并重新验收（0 个问题，结果不变）。完整表格、位置与 KV 核验、来源定位、异常清单和产物路径见[诊断报告](../experiments/E003-llava-baseline-comparison/DIAGNOSTICS-REPORT-GPU39.md)，各单元的授权、设计与执行记录见[诊断计划](../experiments/E003-llava-baseline-comparison/DIAGNOSTICS-PLAN-GPU39.md)；已核实的子集结论已写入 [SYNTHESIS](../reports/research-synthesis.md) 与 [FINDING](verified-measurements-2026-12-06.md)。

资源：台账 107 行（其中 2 行是 0 GPU 时的复核记录，其余 105 行是尝试）、18.504 GPU·小时（第一轮 3.03；到 18:33 为 13.783；六个追加单元 4.043；锚点对照单元 0.678），约为原始授权 12 GPU·小时上限的 154%；依据是用户 15:07 的时间限制放宽、16:30 的补实验授权与研究者读完第三版报告后对 A1 的明确授权。墙钟 13:51–21:05。

研究者 2026-12-06 晚的决定（范围与理由）：

- **已做**：A1，即上表第五行。
- **暂缓**（研究者明示，何时恢复由研究者决定）：把 RefCOCO 位置诊断扩到完整 UNC val 与 testA / testB；追换回原位置后 CDPruner 与 F144 等方法剩余的 19–26 pp 差距（其中混有训练方式与视觉表示的差异，不当作新的复现故障）；在 2023 年的软件栈里复跑 ScienceQA 以定位剩余的 1.12 pp。
- **文档**：已核实的子集结论写入 SYNTHESIS 与 FINDING；IDEAS 暂不改。

待研究者决定的事项（均未授权、未执行）：是否做 VisionZip 的选点策略比较（例如 CLS 加 143 个主导 patch、位置取原位置；它同时改变选点与这些位置上存的内容，用来检验“保留哪些 patch”这个尚未分离的候选）；暂缓的三类工作何时恢复；是否据诊断更新 IDEAS；是否提交 Git。

## 2026-12-06 19:55 · RefCOCO 位置映射与 ScienceQA-IMG 裁剪诊断：第二次独立审查与追加对照单元完成

> 2026-12-06 21:57 更正：本条“不给任何 token 自己位置的四种布局”已按研究者的意见改为“不要求 token 回到自己位置的布局”（这些布局并不禁止 token 偶然留在原位）；A1 的结果、实际用量与待决事项以上一条为准。

**待拍板**（两项诊断、补充单元、补齐单元与追加的六个对照单元全部交付，等待是否扩跑等决定）。18:40 的第二版报告经第二次独立审查（7 条意见），其中指出一处归因缺口：当时的五列没有把“token 自己的位置”与“任意一种铺满原范围的布局”分开。按用户 16:30 的补实验授权（“如果你发现哪里疏忽了，或者之前做错了，可以补实验……不要把不确定的放过去”）追加打乱、散布、等距三个方案、六个单元，18:52–19:41 在独占的卡对上跑完并验收。合计 26 个验收记录，每个 0 个问题：执行进度 `small-scale-eval-done`，资源 `ready`（gpu39），最近运行 `passed`。权重、精度、分辨率、token 预算、解码与选择结果未改；工作区改动未提交 Git。数字为 `local-measurement`。

| 结论 | 证据（同一 955 条或同一 2,017 题上的配对比较） |
| --- | --- |
| 第一轮的结果可复现，存档对照成立 | 原方法重跑对存档逐条相同：CDPruner 955/955、VisionZip 955/955、ScienceQA 补边 1,750/1,750；三个主结果各重跑一次，回答逐条相同 |
| CDPruner 的定位失效来自连续位置编号 | 原位置把 ACC@0.5 从 3.46% 提到 54.35%（+50.89 pp），RPME 为 54.14%；只把图像后文本与解码的编号换成原位置方案的样子、视觉 token 仍连续编号时反而降到 1.05% |
| 增益的大半需要每个视觉 token 的位置由它自己的原索引决定 | 两个臂 × 八种位置方案。不给任何 token 自己位置的四种布局只拿回原位置增益的 16%–45%（CDPruner）与 16%–47%（VisionZip）：尾部 11.52% / 8.90%，打乱 17.70% / 14.24%，散布 26.18% / 18.64%，等距 26.07% / 19.58%；拿回的部分集中在目标框较大的表达式上（CDPruner 小目标：原位置 32.7%，打乱 2.5%，散布 10.4%）。拿回全部的只有原位置（54.35% / 38.01%）与 RPME（54.14% / 39.48%） |
| 位置方案之间没有可分辨的差别，保留的 token 之间有 | 原位置与 RPME 相差 +0.21 / −1.47 pp（区间都含 0）；位置由各 token 的原索引算出时 CDPruner 比 VisionZip 高 15–16 pp，位置不对应的布局下是 3–8 pp（散布、等距、打乱下区间不含 0） |
| 同一 955 条上的未压缩参照 | Vanilla 75.18%，Fourier F144 80.84%，TokenPacker 77.28%，MQT 73.72%；CDPruner 原位置比 Vanilla 低 20.84 pp，VisionZip RPME 低 35.71 pp |
| ScienceQA 的协议因素已逐个排除 | eager 注意力：每条路径只有 2/1,750 道回答改变；32 道题换官方题面：128 次生成 0 改变；官方解析器 0 分歧；无回答触顶。裁剪净少 31 题；对历史 66.8 的差距仍是 +2.66（补边）/ +1.12 pp（裁剪），剩余 1.12 pp 未定位 |

两版报告共有 15 处经独立审查更正（第一版 8 处、第二版 7 处），更正链在现行报告 §8，第一版原文存档为 `DIAGNOSTICS-REPORT-GPU39-V1.md`。现行报告的表格数据行与关键句子由 `diagnostics/diag_report_tables.py --check` 对照验收记录核对（表头文字与未列入的句子不在核对范围内）。完整表格、位置与 KV 核验、来源定位、异常清单和产物路径见[诊断报告](../experiments/E003-llava-baseline-comparison/DIAGNOSTICS-REPORT-GPU39.md)，追加单元的执行记录见[诊断计划](../experiments/E003-llava-baseline-comparison/DIAGNOSTICS-PLAN-GPU39.md)。

资源：台账 104 行（其中 2 行是 0 GPU 时的复核记录，其余 102 行是尝试）、17.826 GPU·小时（第一轮 3.03；到 18:33 为 13.783；六个追加单元 4.043），约为原始授权 12 GPU·小时上限的 149%；依据是用户 15:07 的时间限制放宽与 16:30 的补实验授权，追加的六个单元没有为此单独请示。墙钟 13:51–19:41。

待研究者决定的事项（均未授权、未执行）：是否把 RefCOCO 位置诊断扩到完整 UNC val 与 testA/testB；是否先做 VisionZip 的同预算消融（去掉 24 个合并的上下文 token、改保留 143 个主导 patch，位置取原位置）；换回原位置后 CDPruner 仍比同预算的 Fourier、TokenPacker、MQT 低 19–26 pp，是否作为后续问题；是否在 2023 年的软件栈里复跑 ScienceQA 以定位剩余的 1.12 pp；是否据诊断更新课题判断（SYNTHESIS、IDEAS、FINDING）；是否提交 Git。

## 2026-12-06 18:40 · RefCOCO 位置映射与 ScienceQA-IMG 裁剪诊断：补充实验完成

> 2026-12-06 19:55 更正：本条“增益来自视觉 token 各自的原位置”“不给真实位置时两臂没有可分辨的差别”“共 92 次尝试、13.783 GPU·小时”三处说法已由其后的追加对照单元改写（不对应各自 patch 的布局也拿回 16%–47%，两臂的差距在位置不对应时是 3–8 pp）；实际用量与待决事项以上一条为准。

**待拍板**（两项诊断、补充单元与补齐单元全部交付，等待是否扩跑等决定）。用户 16:30 授权补实验（“如果你发现哪里疏忽了，或者之前做错了，可以补实验……不要把不确定的放过去”），16:43 要求沿用后台占卡方案。第一轮加补充阶段共 20 个验收记录，每个 0 个问题：执行进度 `small-scale-eval-done`，资源 `ready`（gpu39，与他人共卡），最近运行 `passed`。权重、精度、分辨率、token 预算、解码与选择结果未改；四个单元把 LLM 注意力由 SDPA 换成 eager，是单独标注的协议变体。工作区改动未提交 Git。数字为 `local-measurement`。

| 结论 | 证据（同一 955 条或同一 2,017 题上的配对比较） |
| --- | --- |
| 第一轮的结果可复现，存档对照成立 | 原方法重跑对存档逐条相同：CDPruner 955/955、VisionZip 955/955、ScienceQA 补边 1,750/1,750；三个主结果用最终版代码重跑，回答逐条相同 |
| CDPruner 的定位失效来自视觉 token 的位置编号 | 原位置把 ACC@0.5 从 3.46% 提到 54.35%（+50.89 pp），RPME 为 54.14%；文本与解码的编号取得与原位置方案相同、视觉 token 仍连续编号时只有 1.05%（留在原处）或 11.52%（平移到紧接文本处） |
| 位置方案之间没有可分辨的差别，保留的 token 之间有 | 原位置与 RPME 相差 +0.21 / −1.47 pp（区间都含 0）；同一方案下 CDPruner 比 VisionZip 高 16.34 / 14.66 pp；不给真实位置时两臂没有可分辨的差别 |
| 同一 955 条上的未压缩参照 | Vanilla 75.18%，Fourier F144 80.84%，TokenPacker 77.28%，MQT 73.72%；CDPruner 原位置比 Vanilla 低 20.84 pp，VisionZip RPME 低 35.71 pp |
| ScienceQA 的协议因素已逐个排除 | eager 注意力：每条路径只有 2/1,750 道回答改变；32 道题换官方题面：128 次生成 0 改变；官方解析器 0 分歧；无回答触顶。裁剪净少 31 题；对历史 66.8 的差距仍是 +2.66（补边）/ +1.12 pp（裁剪），剩余 1.12 pp 未定位 |

下一条（16:06）里“使本机数字向历史 66.8 靠近”的说法撤回：差距缩小来自准确率下降。第一版报告另有 7 处经独立审查更正，更正链在现行报告 §8，第一版原文存档为 `DIAGNOSTICS-REPORT-GPU39-V1.md`。现行报告的表格数据行与关键句子由 `diagnostics/diag_report_tables.py --check` 对照验收记录核对，论文与代码引用由独立的核对者对照原始来源核实。完整表格、位置与 KV 核验、来源定位、异常清单和产物路径见[诊断报告](../experiments/E003-llava-baseline-comparison/DIAGNOSTICS-REPORT-GPU39.md)。

资源：两个阶段合计 92 次尝试、13.783 GPU·小时（第一轮 3.03），比原始授权的 12 GPU·小时上限多约 15%；依据是用户 15:07 的时间限制放宽与 16:30 的补实验授权，没有为此单独请示。墙钟 13:51–18:33。

待研究者决定的事项（均未授权、未执行）：是否把 RefCOCO 位置诊断扩到完整 UNC val 与 testA/testB；是否先做 VisionZip 的同预算消融（去掉 24 个合并的上下文 token、改保留 143 个主导 patch，位置取原位置）；换回原位置后 CDPruner 仍比同预算的 Fourier、TokenPacker、MQT 低 19–26 pp，是否作为后续问题；是否在 2023 年的软件栈里复跑 ScienceQA 以定位剩余的 1.12 pp；是否据诊断更新课题判断（SYNTHESIS、IDEAS、FINDING）；是否提交 Git。

## 2026-12-06 16:06 · RefCOCO 位置映射与 ScienceQA-IMG 裁剪诊断交付

> 2026-12-06 18:40 更正：本条“使本机数字向历史 66.8 靠近（差距 +2.66 → +1.12 个百分点）”的说法已撤回——差距缩小来自准确率下降；实际用量与待决事项以上一条为准。

**待拍板**（两项单因素诊断已交付）。按用户 2026-12-06 13:51 的授权，在 gpu39 上完成 P1/P2 两项诊断并通过逐题验收（0 个问题）：执行进度 `small-scale-eval-done`（RefCOCO 为 128 张图、955 条表达式的固定子集；ScienceQA-IMG 为全部 2,017 题的配对比较），资源 `ready`（gpu39），最近运行 `passed`。算法、权重、精度、分辨率、token 预算与解码未改，工作区改动未提交 Git。数字为 `local-measurement`。

| 诊断 | 唯一改动 | 对照 → 干预 | 错转对 / 对转错 |
| --- | --- | --- | --- |
| RefCOCO · CDPruner，144 patch | 视觉 token 的 RoPE 位置：连续编号 → 所选 patch 的原位置 | ACC@0.5 3.46% → 54.35% | 489 / 3 |
| RefCOCO · VisionZip，120+24 | 同上，换成 Nüwa 的 RPME 公式（本机按论文伪代码重建，不是其实现） | ACC@0.5 3.35% → 39.48% | 350 / 5 |
| ScienceQA-IMG · Vanilla | 补边 → 2023 年发布路径的中心裁剪 | 准确率 69.46% → 67.92% | 71 / 102 |

连续位置编号是 CDPruner 定位失效的主因；对 VisionZip 解释很大一部分，但不是全部。中心裁剪不抬高 ScienceQA 基线，反而降低 1.54 个百分点，使本机数字向历史 66.8 靠近（差距 +2.66 → +1.12 个百分点），这与历史运行采用裁剪路径相容，但不是证明。完整表格、位置与 KV 核验、来源定位、异常清单和产物路径见[诊断报告](../experiments/E003-llava-baseline-comparison/DIAGNOSTICS-REPORT-GPU39.md)。

**2026-12-06 用户在 CLI 的运行约定**（已写入[诊断计划](../experiments/E003-llava-baseline-comparison/DIAGNOSTICS-PLAN-GPU39.md)）：可与他人共用 GPU；共卡下墙钟与累计 GPU 时不再作为硬停条件；放置优先双卡 `16+16`，显存不足切四卡 `2+10+10+10`，不用三卡；15:45 起全部 10 张卡可用，范围内的工作尽量多卡并行。实际用量 3.03 GPU·小时，未超过原 12 GPU·小时与 8 小时上限。

待研究者决定的事项（均未授权、未执行）：是否把两项诊断扩到完整 UNC val 与 testA/testB，并在同一批图像上补 Vanilla 上界；VisionZip 是否先分离“合并的 24 个上下文 token”与“索引约定”两个因素；是否据诊断更新课题判断（SYNTHESIS、IDEAS、FINDING）；是否做论文提示校准；是否提交 Git。

## 2026-12-06 05:13 · gpu39 四基线五库全量评测与固定卡对测速交付

**待拍板**（四基线五库全量评测与固定卡对测速已交付）。用户 2026-12-05 17:40 授权的 MQT-LLaVA、TokenPacker、VisionZip、CDPruner 四基线五库全量评测、与 Vanilla/F144 的同协议对比，以及固定卡对六臂正式测速，于 2026-12-06 05:13 全部完成并通过严格验收。执行进度 `small-scale-eval-done`（四基线五库全量），资源 `ready`（gpu39），最近运行 `passed`。算法、模型快照、精度、注意力实现、分辨率、token 预算与解码未改，未用降精度处理显存。工作区改动未提交 Git。

质量为百分数（OCRBench 为得分点数，满分 1000）；时间为毫秒，GPU 8/9 固定卡对上 20 次预热加 100 次记录的均值。数字为 `local-measurement`。

| 臂 | 进入语言模型的 token | GQA | ScienceQA-IMG | OCRBench | DocVQA val | RefCOCO IoU / ACC@0.5 | 连续 prefill | 64-token 端到端 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 576 | 61.93 | 69.46 | 314 | 21.45 | 48.86 / 56.20 | 230.1 | 2400.0 |
| Fourier F144 | 144 | 61.69 | 68.91 | 293 | 17.40 | 51.88 / 64.45 | 100.5 | 2318.7 |
| MQT-LLaVA | 144 | 61.33 | 67.13 | 276 | 14.88 | 49.13 / 56.74 | 102.1 | 2278.9 |
| TokenPacker | 144 | 62.09 | 70.55 | 304 | 18.32 | 49.94 / 59.48 | 100.8 | 2267.5 |
| VisionZip | 144（120 + 24） | 58.02 | 69.01 | 304 | 18.85 | 19.37 / 4.80 | 100.8 | 2318.6 |
| CDPruner | 144（投影后 576 剪到 144） | 60.12 | 68.77 | 290 | 19.45 | 20.92 / 4.78 | 139.7 | 2298.0 |

Vanilla 与 F144 的 RefCOCO 为上一轮独占运行的锚点，其余为 2026-12-05 至 12-06 的本轮结果。逐库明细、新旧锚点对账（41,888 条回答零差异）、测速条件、资源与变更记录、异常清单见[运行记录](../experiments/E003-llava-baseline-comparison/RUN-REPORT-GPU39.md)。产物在 `~/vtc-runs/other-algorithms-baselines/`，汇总 `paired-summary.json`，验收脚本在 `experiments/other-algorithms-baselines/audit/`。

待研究者决定的事项（均未授权、未执行）：是否据本轮结果更新课题判断（SYNTHESIS、IDEAS、FINDING）；是否对四篇论文的特有提示与预算做校准（论文 Vanilla 行只在 GQA 与 ScienceQA-IMG 上对齐，OCRBench、DocVQA val、RefCOCO val 未与论文对账）；是否对 VisionZip 与 CDPruner 在 RefCOCO 上的失效做单因素诊断；是否提交 Git。

**2026-12-06 05:13 RefCOCO val 四新臂验收通过，本轮全部完成**。四个新臂各 36 个分块、25,080 条表达式，原生 scorer 逐块重算与记录值一致，同块六臂输入指纹相同，无空回答。Vanilla IoU 48.8605、ACC@0.5 56.2002，F144 51.8824、64.4537（沿用锚点）；MQT 49.1274、56.7424；TokenPacker 49.9430、59.4777；VisionZip 19.3655、4.8046；CDPruner 20.9211、4.7807。证据 `acceptance/refcoco/refcoco.json`。

- VisionZip 与 CDPruner 的指代定位接近失效：ACC@0.5 约为 Vanilla 的十二分之一，Vanilla 答对的 14,095 条里各有约 13,200 条变错。两臂按固定版本的官方机制执行并已复核，其余四库分数与论文量级一致。预测框系统性偏宽偏矮（约 0.44–0.50 × 0.33，真值约 0.36 × 0.55），纵向中心误差 0.20–0.21，其余四臂为 0.04–0.05。一个与现象相符但未经消融验证的解释：两者不训练，直接从 576 个网格 token 里选约四分之一，规则网格被打散；MQT、TokenPacker、F144 是训练过的 144 token 重采样器。两篇论文的 arXiv 全文没有 RefCOCO 或 grounding 类评测（VisionZip arXiv:2412.04467v2；CDPruner 即《Beyond Attention or Similarity…》arXiv:2506.10967v2，2026-12-06 读取 HTML 版），没有可对比的公开数字。
- 调度收尾：主队列每臂单流，按实测每块约 13 分钟，VisionZip 单流要到 06:25 前后。00:14 起在 GPU 0/1 另开一个 dispatcher 接走 CDPruner 的 018–035 块；03:14 放占位进程让主队列不再派发，在跑单元跑完后 03:25:22 以 SIGINT 停止主 dispatcher（退出码 130），随后按剩余分块起了 7 个尾段 dispatcher。03:26 一次启动失误把已验收的 MQT/024 重跑，约 1 分钟后停止并改为两个单臂 dispatcher，没有产生重复验收。全部 dispatcher 在 04:04–05:13 间正常退出（退出码 0）。

**2026-12-05 18:05 用户补充测速规则**（已写入[实验计划](../experiments/E003-llava-baseline-comparison/PLAN.md)）。质量评测可与其他用户共用 GPU；正式测速必须独占卡对。最近有人在用 GPU 就先搁置测速、做其余任务；其余任务全部完成后仍无干净窗口则停下等待，不改测速口径。

**2026-12-05 18:10 用户决定**：运行期磁盘下限由 30 GiB 降为 5 GiB，调度器已改为 `DISK_FLOOR`，续跑签名不再包含调度器自身。正在运行的 GQA 调度实例仍是旧代码，下次启动生效。同时按「质量评测可共卡」的决定，调度器允许质量评测以空闲卡为主卡、他人单作业卡为副卡组对（副卡留 2 GiB 余量），测速仍只用完全空闲的卡；ScienceQA-IMG 调度器已在 tmux `oab-scienceqa` 待命。

**2026-12-05 19:30 GQA 双锚点对账通过**。同入口新跑 Vanilla 7,790/12,578（61.9335%，GPU 5/6）、F144 7,759/12,578（61.6871%，GPU 8/9），与旧轮本机逐题一致：目标、题面、过滤后回答 12,578/12,578 相同，逐题得分零变化，提示/掩码/像素/RGB/prefill 指纹零差异，原生 scorer 重评分零不符。论文 Vanilla 参照为 MQT/TokenPacker 62.0%、VisionZip/CDPruner 61.9%。证据 `~/vtc-runs/other-algorithms-baselines/acceptance/gqa-anchors.json`。GQA 其余四臂与 ScienceQA 运行中，CDPruner GQA 开跑后启动 OCRBench、DocVQA val 与 RefCOCO。

**2026-12-05 20:07 ScienceQA-IMG 双锚点对账通过**。同入口新跑 Vanilla 1,401/2,017（69.4596%，GPU 4/1 共用卡对）、F144 1,390/2,017（68.9142%，GPU 6/5），与旧轮逐题一致，原生重评分零不符。论文 Vanilla 参照：VisionZip/CDPruner 69.5%（本机 −0.0404 pp，对齐），MQT 66.8%（本机 +2.6596 pp，沿用上轮提示格式诊断并单列），TokenPacker 缺该项。19:51 起 OCRBench、DocVQA val、RefCOCO 调度器已在各自 tmux 会话运行。证据 `acceptance/scienceqa-anchors.json`。

**2026-12-05 20:50 GQA 与 ScienceQA-IMG 六臂全量验收通过**。两库六臂输入指纹逐题配对，覆盖完整，原生 scorer 逐题重评分零不符，空答案为零。

| 臂 | GQA 正确数 /12,578 | 对 Vanilla | ScienceQA-IMG 正确数 /2,017 | 对 Vanilla |
| --- | ---: | ---: | ---: | ---: |
| Vanilla（576 token） | 7,790（61.9335%） | — | 1,401（69.4596%） | — |
| Fourier F144 | 7,759（61.6871%） | −0.2465 pp | 1,390（68.9142%） | −0.5454 pp |
| MQT-LLaVA | 7,714（61.3293%） | −0.6042 pp | 1,354（67.1294%） | −2.3302 pp |
| TokenPacker | 7,810（62.0925%） | +0.1590 pp | 1,423（70.5503%） | +1.0907 pp |
| VisionZip | 7,298（58.0219%） | −3.9116 pp | 1,392（69.0134%） | −0.4462 pp |
| CDPruner | 7,562（60.1208%） | −1.8127 pp | 1,387（68.7655%） | −0.6941 pp |

数字均为 `local-measurement`，命令、卡号与路径在各单元 `done.json`，证据 `acceptance/gqa.json` 与 `acceptance/scienceqa.json`。VisionZip 在 GQA 上的大幅下降与论文自身一致：arXiv:2412.04467v2 Table 1 在 LLaVA-1.5-7B 上报告保留 128 token 时 GQA 57.6、192 token 时 59.3（Vanilla 61.9），论文无 144 token 的行，Table 8 的配比为 108+20 与 162+30；本地 120+24 是接入时自定的拆分（`baseline_entry.py:53`）。记录在 `acceptance/visionzip-paper-context.md`。

**2026-12-05 21:20 共卡运行与正确性保障**。对方用户随后在每张卡常驻一个约 1 GiB 作业，18:10 的配对规则排不出卡对；20:50 起质量单元的两个角色都可落在带一个外来作业的卡上（空闲 ≥ 9,050 MiB），CDPruner 首卡要求 ≥ 9,900 MiB，加载自检失败自动重排队。RefCOCO 调度器于 20:50:41 由执行代理重启以加载新规则，在跑的 mqt 第 001 块从头重跑。用户 21:06 确认：重新排队无所谓，须保证在跑单元的跑分正确。保障依据：
- 共卡不改变结果的实证：OCRBench 共卡运行的 Vanilla 314/1000、F144 293/1000 与上一轮独占卡的结果逐题回答相同，连同 GQA 与 ScienceQA-IMG，两臂共 31,190 题零差异（`acceptance/ocrbench-anchors.json`）。
- 固定版本的 lmms-eval 在生成异常时直接抛出（`models/simple/llava.py` 的 `except` 首句为 `raise e`），入口脚本对每条样本断言视觉长度与 prefill，失败或残缺的单元不被验收。
- 在跑单元用 `audit/inflight.py` 逐题比对输入指纹，21:15 时 8 个在跑单元全部一致。
- 截至 21:15 启动期显存自检失败 4 次（RefCOCO visionzip/000 与 001、OCRBench tokenpacker、DocVQA f144），均未加载模型、不计入结果；调度器已把它们排到各自队列末尾重跑（每单元至多 3 次）。

**2026-12-05 21:35 固定卡对正式测速启动**。遥测显示 21:10:36 之后整机没有外来 GPU 进程。用户 21:30 决定抓住空窗：最先空出的卡对立即用于六臂串行测速，外来进程回到固定卡对就中止。OCRBench、DocVQA val、RefCOCO val 已完成的锚点与新臂结果：OCRBench Vanilla 314/1000、F144 293/1000，与上一轮逐题一致。RefCOCO mqt 的 000–002 块与 TokenPacker 的 000–001 块已验收。21:35:07 测速调度器在 GPU 8/9 启动 Vanilla，交接时基准调度器暂停 0.8 秒、无在跑单元受损；每秒一查的污染守卫与五秒遥测同时留档。测速期间其余四对继续跑基准单元。其余四库的验收、RefCOCO 全量与最终汇总未完成。规则与命令见[实验计划](../experiments/E003-llava-baseline-comparison/PLAN.md)的「抓住空窗」一节。

**2026-12-05 22:00 OCRBench 六臂全量验收通过；测速在 GPU 8/9 续跑**。六臂输入逐题配对，零空答案，原生 scorer 逐题重评分零不符。Vanilla 314/1000、F144 293（−2.1）、MQT 276（−3.8）、TokenPacker 304（−1.0）、VisionZip 304（−1.0）、CDPruner 290（−2.4），差值为 OCRBench 得分点数；两个锚点与上一轮独占结果逐题相同。证据 `acceptance/ocrbench.json`。

- Vanilla 测速臂 21:35:07–21:42:57 完成，遥测 90 个采样内固定卡对上只有本用户的一个进程、整机无外来进程。
- 对方的 8 个约 1.26 GiB 进程于 21:45:08 回到 GPU 0–7，未进入固定卡对。
- 发现调度缺口：单元结束后先放卡锁再校验结果，约 2 秒内别的调度器可以接手该卡对。Vanilla 测速通过后 RefCOCO 调度器据此接手了 GPU 8/9。已修改调度器：单元结束后先在仍持锁的同一卡对上启动下一个单元，再放锁。仓外 `launch/test_handoff.py` 回归四项通过（连续三臂持锁无缺口、交接口遇外来进程时让出后续跑、续跑不重测、并行与失败重排队不共用卡）。子脚本未改动，已验收单元的签名不受影响。
- 21:56:21 新测速调度器在 GPU 8/9 接手，Vanilla 按已验收结果跳过，从 F144 臂起串行；旧调度器停止时无在跑单元，无损失。污染守卫重新挂上。

**2026-12-05 22:20 DocVQA 双锚点通过；正式测速改为受控条件并重测六臂**。DocVQA val 共卡运行的 Vanilla ANLS 21.4467%（5,349 题）与上一轮独占结果逐题相同，MQT 14.8804%（−6.5664 pp）。至此已对账的锚点回答共 36,539 条（GQA、ScienceQA-IMG、OCRBench 各两臂，DocVQA val 的 Vanilla），新旧两轮之间零差异；DocVQA 的 F144 待其单元跑完后对账。DocVQA 的绝对值比一些公开报告低约 6 pp，与上一轮一致。当晚核对确认本机口径正确：lmms-eval 旧版对多参考答案的 anls 逐个参考计分并二值化（issue #363，2024-11-01 维护者确认 docvqa、infovqa 被高估），固定版本 `9a895c44…` 把完整参考列表传给 `anls`，逐题分含 988 条中间值；同一批预测按旧逻辑计分，Vanilla 为 27.99%，比正确值 21.45% 高 6.54 pp。证据与脚本 `audit/anls_check.py` 见[运行记录](../experiments/E003-llava-baseline-comparison/RUN-REPORT-GPU39.md)。

- 首个测速会话（21:35–22:20，`formal-profile-unpinned/`）固定卡对上无他人进程，但解码段在约 34–36 与 44–46 ms/token 两个档位间切换，各臂落档不同，不作正式结果；Vanilla 连续 prefill 229.4 ms、TokenPacker 64-token 端到端 2,376 ms 与上一轮同页数字一致。成因未证实。
- 22:20 起六臂在 GPU 8/9 全部重测：计时进程钉在 GPU 所在的 NUMA 节点 0，本轮其余进程在节点 1，基准单元原地暂停（不丢进度），每 0.5 秒采样计时线程位置与两张卡的频率、功耗、降频原因，守卫每秒检查外来进程。

**2026-12-05 23:02 固定卡对六臂正式测速完成并通过验收**。有序卡对 GPU 8/9（`GPU-941193d1-…`、`GPU-5884d538-…`），每臂 20 次预热加 100 次记录，六臂串行，22:20–23:02。每臂窗口内固定卡对上只有本用户的一个计时进程，无外来进程；计时主线程全程在节点 0，同一物理核无忙线程。DocVQA 第 56438 页，Vanilla prefill 长度 637，其余 205。数值为 `local-measurement`，均值 ± 标准差，单位 ms。

| 臂 | 连续 prefill | 1-token 端到端 | 16-token 端到端 | 64-token 端到端 | 相对 Vanilla 的加速（prefill / 1 / 16 / 64） | 双卡峰值 allocated（MiB） |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Vanilla（576） | 230.1 ± 0.9 | 268.8 ± 1.5 | 778.4 ± 6.8 | 2400.0 ± 21.7 | 1.00 / 1.00 / 1.00 / 1.00 | 7739 / 6566 |
| Fourier F144 | 100.5 ± 2.8 | 136.6 ± 2.9 | 657.3 ± 6.0 | 2318.7 ± 25.0 | 2.29 / 1.97 / 1.18 / 1.04 | 7473 / 6352 |
| MQT-LLaVA | 102.1 ± 1.7 | 138.3 ± 2.0 | 646.8 ± 6.9 | 2278.9 ± 25.2 | 2.25 / 1.94 / 1.20 / 1.05 | 7450 / 6352 |
| TokenPacker | 100.8 ± 3.1 | 136.5 ± 2.9 | 643.0 ± 12.0 | 2267.5 ± 37.2 | 2.28 / 1.97 / 1.21 / 1.06 | 7505 / 6352 |
| VisionZip | 100.8 ± 2.3 | 137.4 ± 1.9 | 655.4 ± 2.8 | 2318.6 ± 8.2 | 2.28 / 1.96 / 1.19 / 1.04 | 7641 / 6352 |
| CDPruner | 139.7 ± 0.8 | 176.5 ± 1.3 | 674.9 ± 3.5 | 2298.0 ± 10.8 | 1.65 / 1.52 / 1.15 / 1.04 | 7953 / 6352 |

连续 prefill 从视觉塔到首 logits；端到端为无插桩的整段请求。各臂 64-token 段的每 token 时间为 33.7–34.6 ms，压缩臂的端到端收益主要来自 prefill。CDPruner 的 prefill 比其余 144-token 臂多约 39 ms，来自请求路径上的 CLIP 文本塔与 DPP 选择。与上一轮同页结果相比，Vanilla 与 F144 的连续 prefill 分别为 228.5 与 102.1 ms，本轮 230.1 与 100.5 ms。证据 `acceptance/formal-profile/profile.json`、`placement.json`、`telemetry.jsonl`、`timing-sampler.jsonl`；首个未受控会话的记录在 `formal-profile-unpinned/`。基准单元于 23:02:40 恢复。

**2026-12-06 00:20 DocVQA val 六臂全量验收通过；RefCOCO 加开第二个 dispatcher**。DocVQA val（5,349 题，ANLS）六臂输入逐题配对，无空答案，原生重评分零不符；F144 与上一轮独占结果逐题相同。至此新旧两轮已对账的锚点回答共 41,888 条，零差异。

| 臂 | DocVQA val ANLS | 对 Vanilla |
| --- | ---: | ---: |
| Vanilla | 21.4467% | — |
| Fourier F144 | 17.3950% | −4.0518 pp |
| MQT-LLaVA | 14.8804% | −6.5664 pp |
| TokenPacker | 18.3177% | −3.1290 pp |
| VisionZip | 18.8465% | −2.6002 pp |
| CDPruner | 19.4486% | −1.9982 pp |

数值为 `local-measurement`，证据 `acceptance/docvqa.json`；绝对水平偏低的原因是 lmms-eval 旧版计分 bug（见 22:20 一条）。DocVQA 调度器于 2026-12-05 23:57:46 正常退出。RefCOCO 每臂同一时间只跑一个分块，CDPruner 每块约 13 分钟，单流要到 07:15 前后；GPU 0/1 自 DocVQA 结束后空闲，00:14:18 起另开一个只使用 GPU 0/1 的 dispatcher 接走 CDPruner 的 018–035 块（输出 `full-refcoco-b/`），主 dispatcher 继续其余分块。单元协议、代码与续跑签名不变，`audit_refcoco.py` 改为可列多个目录，同一分块在两个目录都被验收会报错。

## 2026-12-05 16:29 · gpu39 四基线接入与双卡短跑完成

**待拍板**（四基线全量执行）。本阶段 Tier 3 短跑 `small-scale-eval-done`，本轮短跑资源 `ready`，最近运行 `passed`。MQT-LLaVA、TokenPacker、VisionZip、CDPruner 与 Vanilla、F144 在双 RTX 2080 Ti 上通过五库短跑与同页计时，共 12/12 单元，150 条原生结果，输入全部配对。两个锚点 50/50 条输出与已验收全量预测相同。上一轮已提交为 `e1c353d`。新脚本、静态计划和短跑报告在 gpu39 工作树交接。下一阶段先锁定 GQA 全量锚点，再续四库和固定卡对正式计时。[四基线短跑报告](../experiments/E003-llava-baseline-comparison/SMOKE-REPORT-GPU39.md) · [CI 入口](../experiments/E003-llava-baseline-comparison/README.md)

## 2026-12-05 11:14 · gpu39 Fourier-LLaVA 原计划与 RefCOCO 验收完成

**已完成**（gpu39 Tier 3 本轮）。执行进度 `bounded-repro-verified`，资源 `ready`，最近运行 `passed`。原计划 85/85 单元，20 格全量质量与 3,600 条测速记录验收。Vanilla ScienceQA-IMG +2.66 pp 单列未对齐，保留正式和 CQM-A 对照。RefCOCO validation 180/180 分块，每臂 25,080 条，逐题对齐与七项原生分数重聚合通过。本轮 GPU 进程释放。 [运行与验收报告](../experiments/E002-llava-fourier-budget-sweep/RUN-REPORT-GPU39.md) · [实验计划](../experiments/E002-llava-fourier-budget-sweep/PLAN.md)

## 2026-12-05 03:03 · 原计划验收，RefCOCO validation 五臂运行中

**进行中**（gpu39 Tier 3）。四库与正式效率 85/85 单元已验收，原计划 GPU 进程释放。Vanilla ScienceQA-IMG +2.66 pp 为唯一未对齐格。用户授权追加锁定 val 的五臂 RefCOCO，每臂 36 个分块、25,080 条表达式。数据分块与锁定源文件已复核，五臂 tmux 作业已启动。原计划执行进度 `bounded-repro-verified`，RefCOCO 资源 `ready`。继续按分块验收、保留原始输出和故障证据，最终停在 Git 提交前。[原计划结果](../experiments/E002-llava-fourier-budget-sweep/RUN-REPORT-GPU39.md) · [增量计划](../experiments/E002-llava-fourier-budget-sweep/PLAN.md#6--refcoco-validation-五臂全量定位评测)

## 2026-12-05 00:06 · gpu39 更新验收停靠规则

**进行中**（gpu39 Tier 3）。用户授权跑完可独立验收的全部单元。校准 ±2 pp 改为诊断阈值，每个超限格最多两次单因素诊断，正式有效但偏差超限就单列未对齐并继续。补测与测速优先定位并复测受影响单元，无法修复的缺项保留证据，其余独立单元继续。Vanilla ScienceQA-IMG 正式 69.46% 与同卡 CQM-A 64.90% 分开留档。资源 `ready`，执行进度 `small-scale-eval-done`（校准运行中）。[gpu39 运行记录](../experiments/E002-llava-fourier-budget-sweep/RUN-REPORT-GPU39.md)

## 2026-12-04 23:26 · Fourier-LLaVA gpu39 获准续跑

**进行中**（gpu39 Tier 3）。用户授权将 Vanilla ScienceQA-IMG 的 +2.66 pp 单列为未对齐并续跑，其余校准格保留 2 pp 门槛。原评测记录继续作为正式结果，CQM-A 提示对照单独保存。对账偏差优先排查评测协议差异，硬件归因仍缺实证。正式调度器复用 34 个已验收单元，动态配对卡 0–9 的空闲设备。执行进度为 `small-scale-eval-done`，资源为 `ready`。[gpu39 运行记录](../experiments/E002-llava-fourier-budget-sweep/RUN-REPORT-GPU39.md)

## 2026-12-04 · Fourier-LLaVA gpu39 停在首轮论文校准

**待拍板**（LLaVA 校准门槛）。Tier 3 在双卡 RTX 2080 Ti FP16 上通过短跑、五臂同页探针和四库冒烟，完成 Vanilla/F144 的 GQA 与 ScienceQA-IMG 四格全量校准。Vanilla 的 ScienceQA-IMG 为 69.46%，高于论文参照 2.66 pp，超过 2 pp 门槛。原生逐题重聚合、同题输入和选项解析审查均已通过。其余六格校准、两库补测和正式测速待校准裁决。本轮 GPU 进程已释放。[实测和校准排查](../experiments/E002-llava-fourier-budget-sweep/RUN-REPORT-GPU39.md)

LLaVA 的执行进度为 `small-scale-eval-done`（首两臂两库全量，五臂冒烟），资源为 `ready`。最近一次调度结果为 `failed`（首轮校准门槛，四个任务单元各自通过产物验收）。续跑从正式根目录已验收的 34 个单元继续，剩余阶段以对该校准偏差的明确裁决为恢复条件。

## 2026-12-03 · Qwen 单页测速收官；Fourier-LLaVA 3090 方案与配置就绪

Qwen2.5-VL-3B 单页五档分辨率阶梯测速（DocVQA qid 56438，共 1,250 次请求）已完成：最高档纯 LLM prefill 加速 2.36×（116.3 → 49.3 ms），因 ViT 占 TTFT 63–67%，16-token 端到端 1.02×、64-token 0.97×。 [单页测速报告](../experiments/E001-qwen-fourier-reproduction/s2a-profile/SINGLE-PAGE-LATENCY.md) · [Qwen 汇总入口](../experiments/E001-qwen-fourier-reproduction/README.md)

下一阶段切至实验室 `gpu41`（RTX 3090）推进 Fourier-LLaVA-1.5-7B 五臂评测与效率实验；已完成跨机环境脚本、权重锁、可审计 `llava_compat.py`（`cache_position` + 本地绝对路径 CLIP）及实验计划审查，待 `gpu41` 实机验证。 [LLaVA 实验计划](../experiments/E002-llava-fourier-budget-sweep/PLAN.md) · [跨机配置](../experiments/E002-llava-fourier-budget-sweep/README.md)

## 2026-12-03 · 两库全量质量诊断完成

OCRBench 1,000 题原生 783 → 719，HME100k 大小写复算 799 → 731。DocVQA validation 5,349 题官方 ANLS ×100 为 92.701 → 85.126。两库共 6,349 条配对记录，分桶与每库 25 条退步例均已验收。按用户指令停在质量诊断，等待审查。 [全量结果与逐题诊断入口](../experiments/E001-qwen-fourier-reproduction/STAGE-2A-REPORT.md)

## 2026-12-03 13:23 · DocVQA W1 全量重跑已启动

单卡 RTX 4090 从头运行 5,349 题。原生 Chat 使用默认日志级别。评测成功并验证 5,349 条原生样本后，后台顺序执行 OCRBench 与 DocVQA 两库 CPU 诊断。运行记录位于仓外 `logs/s2a-docvqa-restart-20261203T052337Z/`；旧 W1 目录完整移至 `logs/archive/20261203T052337Z/s2a-full-docvqa_val-W1/`，四个文件 SHA-256 均已复核。

## 2026-12-03 · 服务器仓库整理完成

服务器仓库已对齐 GitHub main 的 `29e759f`，V2 项目脚本和插件已归位，原生成果、环境与重资产留在仓外。已通过离线 CLI 入口和 Git 忽略规则核验。本次仅完成目录整理，DocVQA W1 全量与独立测速等待下一步指令。 [迁移记录](../experiments/E001-qwen-fourier-reproduction/SERVER-LAYOUT.md)

## 2026-12-03 · V2 Stage 2A 按预算停靠

OCRBench 原生 783 → 719 / 1000（对→错 101，错→对 37），仅修正 HME100k 后 799 → 731。DocVQA W0 全量 ANLS 92.701/100；W1 完成 2,614/5,349，保留同题前缀，不报全量分。3.5 小时预算停靠，测速与上探尚无 GPU 测量。两库质量、错例与脚本见[实测报告](../experiments/E001-qwen-fourier-reproduction/STAGE-2A-REPORT.md)。

## 2026-12-03 · V2 Stage 0–1 完成，停在两库对账点

MME 2148.43 → 2127.02（-21.41 原始分），TextVQA val 78.49 → 76.24（-2.25 个百分点）。 MME 两臂偏差分别为 +10.13 和 +16.22 分，方向与论文一致，满足预设继续条件。TextVQA 两臂偏差为 +0.89 和 +0.14 个百分点，论文的两臂差为 −1.50 个百分点。 MME 每图压缩 56.70%，TextVQA 每图压缩 57.10%。Table 4 给出的 553 → 236（−57.3%）是论文汇总均值，未披露这两库各自的绝对 #I。 [对账表、命令与原始日志定位](../experiments/E001-qwen-fourier-reproduction/RUN-REPORT.md)

## 恢复点 · 2026-11-30

| 阶段 | 状态 | 已有产物 / 下一步输入 |
|---|---|---|
| 0 · 本地种子 | 完成 | 下列 SEED-INVENTORY 与双路检索表 |
| 1a · 变换主干 / 谱信号 | 通过 A1 | [01 全景](../literature/landscape.md)。用户已授权各阶段通过独立审核后连续执行至 A4。 |
| 1b · Extra Idea 血统 / A1 | 通过 A1 | [02 血统](../literature/method-genealogy.md)。21 个目标、53 个机制行、87 篇非 Fourier 邻居。 |
| 2 · 任务与基线 / A2 | 通过 A2 | 以过审论文的主表为计数母集 |
| 3 · 开源复现 / A3 | 通过 A3 | [04 资产与复现](../designs/reproduction-playbook.md)，7 个 Fourier 版本、12 项优先基线和 6 项固定评测。 |
| 4 · 综合 / A4 | 通过 A4 | [研究总览](../reports/research-synthesis.md)。独立复核数字、权重、成图与修订项已完成。 |

本次使用 Tier 1 文献整理与 Tier 2 静态核查。六会范围内核到 3 个变换主干、11 个谱近邻与 2 个缓存表示边界，近六个月预警另列 7 族。主表对手计数涵盖 43 个基线家族。全部方法的执行状态为 `not-run`，最近结果为 `n/a`。实际硬件与环境情况 `unchecked`，各方法公开资源在[复现手册](../designs/reproduction-playbook.md)分别标记。主进程直执 Phase 0，客户端未提供可独立核验的主进程型号与推理档位回执。分工与交付规格见[任务书](plans/GPT-TASK-PLAN.md)。

## SEED-INVENTORY

以下论文信息沿用旧资料时标为 `secondary-relay`。本轮本地清点数量为文件数量，旧档的论文阅读状态与本专题的原文复核进度单独记录。

| 只读入口 | 盘点结果 | 进入下一阶段时的用途 |
|---|---|---|
| [05-transform-coding](../../../../../MLLM/maintenance/research/visual-token-compression-research/cards/05-transform-coding/) | 已查 5 张卡的机制字段。TACT-KV 对三轴视觉 KV 做 DCT 并按频率配比特。AttentionPack 的候选信号为截断 SVD 与动态解压秩。另三张分别使用高斯、稀疏字典、按语义标签量化。 | TACT-KV 核验输出表示和缓存字节；AttentionPack 核验谱参与压缩的具体步骤。分别登记槽数、秩与比特。 |
| [06-hybrid](../../../../../MLLM/maintenance/research/visual-token-compression-research/cards/06-hybrid/) | 已查 29 张卡的机制字段。Beyond Selection 对应 Braco。FreshMem 的历史视频表示含多尺度频率系数与稀疏残差，应回查保留的时间轴及送入 LLM 的内容。VisionTrim 与 RESTORE 提供空间选择和回收的血统检索入口。 | Braco 以一个身份出现；FreshMem 加入视频主干候查。卡片归档桶与论文纳入资格分别判定。 |
| [Fourier / Braco 资产记录](../../../../../MLLM/maintenance/research/2026-11-14-fourier-questions/assets.md) | 2026-11-14 固定了两套代码、Fourier 144 槽权重清单、Braco 训练入口与 LLaVA 的 POPE 评分链。 | 提取下表的版本；Phase 3 再查官方发布和权重分片。POPE 子集按图片分组，预测与标签须同 ID、同序。 |
| [经典 VTC 索引](../../../../knowledge/classic-vtc/INDEX.md) | 22 个论文身份，其中 17 条增量记录与 5 条四会库映射。 | 用 FastV、DivPrune、VisionZip 等回查层内预算、选择与合并谱系；进入频次榜需有目标论文主表的实列。 |
| [已有频域–空间综述](../../../archive/freq-spatial-hybrid-vtc/literature/LITERATURE.md) | 提供论文原页、两个 Fourier 稿本页码、分底座训练记录、更新后的 5 个 Fourier checkpoint 版本及多条边界候选。 | 直接沿版本与页码回读。旧综述的论文池、阶段计数和选题判断各有自己的分母。 |

### 论文种子与分流

| 送核对象（均为既有记录线索） | 初步去向与待判项目 |
|---|---|
| Fourier Compressor / Fourier-VLM，2508.06038；Braco / Beyond Selection，2609.35232 | 变换主干。Fourier v1/v3 与 ECCV 章按同一身份比对，v3 的 15 页与本地 17 页稿分别引页。Braco 核 NeurIPS 名录及正文两支路。 |
| WaveZip，2607.23265；FreshMem | 视频变换主干候选。前者查 DWT 调制、逆变换、插值各自在缩短序列中的作用及录用状态；后者查时间系数与事件记忆。 |
| CLSE，2606.24165；FlashCache，2511.16786；SpecFlow | 近邻。分别是原 patch 的 FFT 变化分、原视觉 KV 的低通重建误差、图上扩散的选点信号。查实际入口 K、缓存位置、附加摘要槽。 |
| ST-Pruner，2610.38303；SVD-Prune，2604.11530 / 2611.02284；PromPrune，2603.14892 | 候查近邻。ST-Pruner 原记录标为 WACV 2027 录用；SVD 两编号登记扩展关系并逐稿引表；PromPrune 三月首投，核六会身份再决定主表资格。 |
| SWIFT（ECCV 章）；AttentionPack；TACT-KV，2611.07593 | 边界复核。SWIFT 的既有证据止于初筛，并与 SwiftVLM 分开。缓存压缩若只改变字节数，单列预算单位。TACT-KV 同时涉及变换编码与频率配额，由主干路读原文，近邻路引用同一身份。 |
| Frequency-Aware Token Reduction（NeurIPS 2025） | 既有记录为 ViT 分类。仅在目标论文提供直接借鉴证据时作为上游祖先引用。 |

### 固定源码与资产

| 方法 | 本阶段核对范围 | 复现时需要保留的条件 |
|---|---|---|
| Fourier Compressor | 本地固定快照 `3e30ffa8dd24fde54f1326cacf217529344f6a16`，`core-path-verified` 限 [compress.py · compress / compress_square](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/compress.py) 及[单图入口](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/examples/infer_llava.py)。 | demo 默认 vanilla LLaVA-1.5-7B，`reserve=12` 是边长，方格输出 144 槽。旧记录已分别列出 LLaVA 36/64/144/256 和 Qwen2.5-VL-3B 轴保留比约 2/3 的分片清单。发布档数与各档从何初始化须分别取证。LLaVA、Qwen 的插点、训练模块和类级 patch 各自核查。 |
| Braco | 本地固定快照 `05ef563f7720ca29bd5f58e081e141489d955bea`，`core-path-verified` 限 [src/braco/compressor.py · _spatial_residuals](https://github.com/zrrraa/Braco/blob/05ef563f7720ca29bd5f58e081e141489d955bea/src/braco/compressor.py#L301-L315) 与[默认配置](https://github.com/zrrraa/Braco/blob/05ef563f7720ca29bd5f58e081e141489d955bea/configs/braco.yaml#L41-L44)。 | L314 的加权对象是传入的 tokens；回读附录时要区分定义的投影误差与池化的张量。总槽 25 对应 C=4、S=9、low_idct=false。旧记录称首次训练开放的 mm_projector 含压缩器及 MLP，后续开放 LLM；公开预算权重待查。 |

### 双路检索协议

接下来以 2026-11-30 为检索截点。六会为 CVPR、ICCV、ECCV、ICLR、ICML、NeurIPS，按 2024–2026 实际举办年份逐届登记入口与命中，另查近期预印本。预警默认按首个公开版本落在 2026-05-30 至 2026-11-30；旧工作在窗口内有实质扩展时列关系与日期，再决定是否增列预警。每条保留首次公开日、检索渠道、录用证据、原文版本和访问日。

| 负责人 | 词组与证据入口 | 交叉项如何归档 |
|---|---|---|
| W1-Core-Transform | 主体词 visual token / vision token / multimodal / VLM / MLLM × DCT / Fourier / FFT / DFT / wavelet / DWT / Haar / frequency domain / transform coding / orthogonal basis / token parameterization / spectral compression；另加 video、document、memory。查会议目录、作者稿、Related Work 与 cited-by，记引用来源、查询日及不可得项。 | 变换系数或其重建参与形成供宿主消费的压缩表示。混合方法按同一身份登记各支路。涉及 KV 的候选另记单位。 |
| W1-Neighbor-Spectral | 同组主体词 × spectrum / singular value / SVD / leverage / spectral entropy / frequency band / high-pass / heat flow / reconstruction error × pruning / merging / allocation / KV cache；对别名、无 Fourier 标题、长视频与动态分辨率补检。 | 频谱用于打分或配额，保留原 patch、合并槽或原 KV。交叉候选用 arXiv ID、DOI、题名作者核并，交由实际输出的主责路线精拆。 |

## 审核问题台账

### A1 · 全景与血统

独立补检使用三组入口：ICCV 2025 的 rank/PCA/nuclear norm/effective rank；ECCV 与 NeurIPS 2026 的 spectral/memory/token/transform；公开预印本的 subspace/low rank/adaptive budget。回读 3/3 个主干工作、TACT-KV 与 10/10 个可取全文的近邻。SWIFT 的录用身份已核，全文、主表与模块出处尚不可审。其余原文页码及版本见 [01](../literature/landscape.md)。

| 原判断 | 核查定位 | 修正与影响 | 状态 |
|---|---|---|---|
| 第一版未纳入 METEOR | ICCV 2025 正式 p.4 §3.2、Fig.6(b) | 离线期望矩阵秩进入编码器/层配额；纳入近邻精拆、血统与主表统计。SparseVLM v4 p.4 Eq.7 用在线秩定预算，另作独立身份。 | verified |
| 将 FreshMem 混入单图物理槽数；TACT-KV 写作 34 页 | FreshMem v2 Fig.2 和历史记忆配额；TACT-KV v1 PDF p.35 App.J | 单图物理入口 2、历史表示 1；字节变换表独立，修正 PDF 总页数。 | verified |
| Braco 的拼接后归一化在正文与默认代码间混写 | 论文 Eq.37；固定代码 post_concat_norm=False、残差专用 LayerNorm | 分列公式、默认值与分支操作。直接池化原网格 X 的事实仍由固定代码支持。 | verified |
| AgilePruner 与 PruneSID 的方法卡漏写附录底座 | Agile 会议版 pp.16、19–20 Tables 14–16；PruneSID v2 p.8 Tables 3–4、Tables 11–12 | 前者补 Qwen2.5-VL、较大 LLaVA；后者补 Mini-Gemini 与 Video-LLaVA。 | verified |
| E-AdaPrune 按 v1 首发日列窗外 | v2 p.5 Fig.5(a)、p.10 实现细节，2026-07-30 新增 Qwen2.5-VL-3B | 按窗口内有实质扩展的规则纳入预警，一个家族计一次；旧版计时独立。 | verified |

A1 清单第 1–3 项已独立复核通过。固定分母为 3 个变换主干、11 个谱近邻（10 个精拆和 1 个初筛）、2 个缓存表示边界。预警 7 个工作族含 2 个边界。

| 血统表初稿 | 核查定位 | 修正与影响 | 状态 |
|---|---|---|---|
| 89 个非 Fourier 邻居、124 次命中 | MedSTP Ref.44 将 Sobel–Feldman 列作报告；SVD-Prune 扩展 p.2 只提定理名 | 两项留在技术史，从严格论文榜移除。METEOR 的 BRAVE 依 §3.3 改为明确对照，Cambrian-1 的依据在 §4.2/Table 3。现 87 篇、121 次。 | verified |
| Braco Eq.37 与空间加权和并写 | v2 Eq.13/36/37，GitHub 原文件 blob e2feed32ec16e0e39485e814759b4840e4a08f4b 物理行 301–315 | Eq.13 池化原 X，Eq.36 定义权重，Eq.37 拼接归一并投影；L314 einsum。QViD 排程出处另补 p.16 App.F，两个窗外方法独立成卡。 | verified |

A1 四项均已通过。独立重建并逐一复核 87 篇的次数、引用等级及覆盖身份，差异为 0。121 次命中分为采用或明示动机 42、明确对照 25、背景 50、未引机制相似 4。

### A2 · 任务与基线

| 核查前口径 | 一手反证 | 修正及对结论的影响 | 状态 |
|---|---|---|---|
| Fourier Table 3 中同名义 144 槽可全部视作固定入口对照 | PruMerge ICCV p.6 T1、p.8 T6；ATP-LLaVA CVPR §§4.1–4.2/T1；MQT NeurIPS pp.4–5/T1 | Qwen/LLaVA 配方与转引来源分列。PruMerge 两个 144 行是 PruMerge+、六任务平均 25%、图像 LoRA；ATP 用 32 层和输入的动态均值，且训练过。固定入口仅 MQT；10+5 个比较格落为同名义配额。 | verified |
| FreshMem 原宿主统称 dense、Braco 与 CLSE 两项关键消融不全 | FreshMem v2 T1–4；Braco v2 p.20 T6；CLSE v1 p.19 T6 | FreshMem 按宿主原策略配对；补 Braco 4/5 槽单分支与 CLSE 双 judge 共 22 格；展开热图补齐列头。 | verified |

A2 通过。逐任务账本复对 813/2,085 行。逐格比较随机抽 614/1,674，加入全部 245 个对手胜项、453 个至少 10% 的目标胜项和核心主表，去重共核 1,138 行。1,534 个 dense 比、控制比、差值及 1,674 个胜负方向已复算。Fourier v3 Table 4 Qwen2.5 的作者 Avg 与等权展示列无法闭合（open-disagreement），单项分数保留。[03 与可复算账本](../literature/tasks-and-baselines.md)


### A3 · 开源资产、评分与资源

| 核查前口径 | 固定来源与复核方法 | 手册内的修正及影响 | 状态 |
|---|---|---|---|
| 旧台账列 Fourier 5 个 checkpoint | 官方 HF 模型 revision、siblings、权重索引及仓库 README | 补 13B-144、Qwen2-VL-2B-0.67，总计 7。Braco 的公开训练路径与缺预算权重单列。 | verified |
| 通用 question_id 作为 RefCOCO 的逐行键 | lmms 0584277，refcoco/utils_rec.py 的表达展开及框解析 | 原图分组，按区域与表达共同配对；解析失败的零框与非法数值框另记。 | verified |
| OCRBench 只需记录得分单位 | 同提交 ocrbench/utils.py 模块计数器与聚合返回值 | 逐臂开评分进程；全量保留 /1000，小样本另算命中数/N。 | verified |
| 两个 POPE 入口可共享 yes/no 指标解释 | 同提交 pope/utils.py；LLaVA c121f04 的 eval_pope.py | 明列未识别字符串对准确率及 FN 的不同影响，保留原预测和无效数。 | verified |
| 默认以通用 lmms 加载同版原生 LLaVA 跑 dense | 两个项目固定 pyproject 明确要求不相容的 accelerate/transformers | 首日命令改为 LLaVA 自带 run_llava；单独环境统一评分。 | verified |
| DivPrune 前置裁减仅验长度、TokenPacker 以模型路径直接加载 | DivPrune 799e2d9 llava_arch.py 写死视觉起点 35 并从 batch[0] 选；TokenPacker 13B-144 原配置为作者机视觉塔绝对路径 | 增加视觉段/互异索引/文本保真验证，13B 改本地固定视觉塔并记录差异。 | verified |
| Qwen2.5 视频只需核对粗网格 | Fourier processor 缺 second_per_grid_ts，原生 4.51.3 的处理器及 M-RoPE 使用每格时间间隔 | 单图首跑；视频需核 FPS、保留时间元数据，并对照完整时间位置。 | verified |
| 显存估计另加整座视觉塔，AgilePruner 高分 tile 直接列 M | Fourier 144 的 HF index 含塔；AgilePruner 固定 llava_arch.py 的 squeeze(0) 与 torch.mm 接口 | 区分整模、短时副本与 KV；NeXT 多 tile 分支记待适配。 | verified |
| PruMerge 只记录名义平均配额 | 8989c43 clip_encoder.py 的 IQR、规则补点与 append summary 两个返回路径 | 加一摘要、去重、零比例或零步长，分别记录每图实出 K。 | verified |

A3 通过。独立取回全部 12 项优先基线及已标实作的近邻源码，逐项复核 7 个 Fourier、3 个 PruMerge、1 个 MQT、7 个 TokenPacker 适配快照的完整 revision 与真分片。六个数据集的版本、划分与三个命令入口均已静态回查。单图模板最终对齐为 llava_v1，原生 POPE 正式路径使用 vicuna_v1。以上通过项均为静态证据，执行状态 not-run。


### A4 · 跨分册终审

| 核查前表述 | 回查位置 | 修正 | 状态 |
|---|---|---|---|
| 单图比较写成同解码长度；两组论文多个图表共用首页页锚 | 04 的生成协议；Braco v2 Fig.5 p.9 / T6 p.20；Fourier v3 T3 p.10 / T4 p.11 | 总览改为统一生成上限并记录各臂实际输出长度；四处页锚独立。 | verified |

独立重建血统榜 87 行（引用等级 42/25/50/4），复算 2,085 个任务记录中的 1,534 个 dense 比、371 个控制比及 1,967 个差值，以及 1,674 个比较格与图中 64 个单元。12 个优先基线核心文件和 7 个 Fourier 固定 Hub revision 已复核，分片数依次为四个 7B 各 3、13B 为 6、Qwen2 为 1、Qwen2.5 为 2。A1–A3 的 18 条修订记录均已回查；Fourier Qwen2.5-VL 的原表聚合公式继续保留 open-disagreement。

A4 独立终审通过（verified）。本任务至此完成，Tier 3 实验尚未开始。
