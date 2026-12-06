# 课题状态｜地址与内容解耦的高分单页早压

> **2026-12-02 · 权威决定**　路线**推进到 Tier-P**，项目处置 **待拍板**（下一步需 Tier 3 资源与运行授权）。Tier 1–2 覆盖 Phase 0–4。研究价值 3.30/5、L3、主文有条件成立。自然交叉反转、低成本适配和等实测 TTFT 优势均待验证。立项日期为 2026-12-01。

[决策导读](../../literature/READABLE-GUIDE.md) · [原任务书](../plans/GPT-TASK-PLAN.md) · [近邻台账](../../literature/01-LANDSCAPE-AND-PRIMITIVES.md) · [方法与裁决](../../literature/02-METHODS-AND-VERDICT.md) · [实验及 Scaling](../../designs/03-EXPERIMENTS-AND-SCALING.md)

| 轴 | 最新状态 |
|---|---|
| 工作层级 | Tier 1 文献与方法；Tier 2 静态协议与费用估算 |
| Literature | `partial`，关键作者稿/正式版实读范围、页表逐项列于 01/02 |
| Code | 宿主现有 Qwen 路径 `core-path-verified`，固定提交与符号见 02/03；新原型 `unchecked`，尚待实现 |
| Resources | `requirements-listed`，实际 GPU、数据及 evaluator 访问和本地版本待核 |
| Execution Milestone / Latest Run Outcome | `not-run` / `n/a`，本课题 0 GPU·h |

## 阶段记录

- **Phase 0（防扎堆快检，2026-12-01）** 已完成。黄灯偏拥挤。公开搜索 2026-06-01 至 2026-12-01 的四组词为 `native resolution early vision encoder sparse mixed granularity patches document OCR`、`adaptive patch splitting keep position content residual document prefill`、`dynamic visual tokenization fine detail same position versus new spatial tokens`、`multi granularity positional encoding mixed resolution patches early sparse OCR`。新近预印本 RVLM、Glance-ETD 已占据区域聚合定位与高分选择编码；跨年追溯的 Quadformer 和 PS3 分别覆盖能量/语义选块与提示驱动的多尺度局部计算。放行的窄问题是在同源局部特征上比较原位置写入与新增语言位置。检索截至当日，早年返回按追溯项处理。[RVLM v2](https://arxiv.org/html/2611.29146v2) · [Glance v1](https://arxiv.org/html/2611.20006v1) · [PS3 正式版 Fig.3](https://openaccess.thecvf.com/content/CVPR2025/papers/Shi_Scaling_Vision_Pre-Training_to_4K_Resolution_CVPR_2025_paper.pdf#page=4)

- **Phase 1**　早期视觉分流和低成本内容/地址原语两路调研完成，独立回查 RVLM、Glance、UHD、Carry、APT。对最接近的结构与训练预算已修正口径。
- **Phase 2**　保留一套方法；同一组细源、四子均值等于父槽、页内交换；三档账本写明各源行、语言 KV 与估算吞吐。
- **Phase 3**　增量查重发现 VisionWeave 和 Foveated；独立红队判 L3，推进先导协议。没有触发重构。拥挤度更新为**宽命题红灯、早取源与语言分配分开定价的具体设计黄灯偏拥挤**。
- **Phase 4**　低成本先导与 Scaling 协议、两页导读已定稿。导读形成后完成独立实质与结构终审，返修并复核通过。Phase 0–4 结项。

## 审核纠错链

| 初始判断或缺口 | 定点证据与修订结果 | 状态 |
|---|---|---|
| “地址 vs 内容解耦”本身可冲 L4 | Carry §3、APT Fig.3、VisionWeave Eqs.1–9；Foveated §4 已做等长度区域干预。仅将昂贵视觉取源与长期语言位置两个分配决定保留为 L3。 | `verified`（核对方法与红队） |
| RVLM 提高定位说明必须新增语言子行 | v2 Table 12 的 86.6 vs 84.4 依赖可访问池化前特征的专用读出，已加入固定一行加细定位头对照。 | `verified` |
| UHD 的约 9,600 GPU·h 属 4M 样本预对齐 | v1 §4.1 是三个阶段约 300h×32 张 A100，Table 4 的 SigLIP2 消融与发布 MoonViT 分开。 | `verified` |
| 用 4K 的 Glance 加速预测普通 OCR | App.E/F 对低像素回退，OCRBench 约 15% 图触发，实际首 token 为 0.90×；先导按像素与触发分层。 | `verified` |
| Foveated 对缩图严格等 token、oracle 差即部署增益 | v2 Tables A2/A5 为 20.99% vs 19.82%，可部署选择器落后。零初始化 U 也会抹去全部高清信号；已加入共享读出训练与真源/置乱正控制。 | `verified`（文献与协议） |
| 两块交换足以断言单块因果 | 交换可识别联合分配，单块干预另固定其余相关格，以多个无关格平衡额外位置。 | `verified`（干预定义） |

## 终审与恢复点（2026-12-02）

**独立终审通过。** 审查者复算 8B/2M 的 608 行、约 119.3 ms，32B/4M/B8 的 2.875 与 8.50 GiB KV，以及完整 Tier-S 764.38–1,843.09 GPU·h；均为估算。复核 VisionWeave 与 Foveated 原文、权重说明、各文档中的源行/计时/评分口径。本轮修正如下。

| 发现 | 修订和复核结果 | 状态 |
|---|---|---|
| 专用细读头首次付费在 Tier-S，却出现在 Tier-P 门槛 | 同期只与预算内的 resize、最佳固定/能量、同源自由门控比。带专头的定位优越性留到后续专项验证。 | `verified` |
| 全页组合穷举远超先导预算；错漏占比的母数与止损逻辑含混 | 在选定 2–4 格中做局部穷举；自然页一页预抽一题，按来源文档簇重抽。任一必要收益或占比被排除即停，精度不足则未决。 | `verified` |
| 两读出训练及标签成本可能不匹配 | P1 同 1,024 页、128 个联合步，P3 的 6,144 次前向覆盖 256 页和两个读出，P4 冻结两读出及 LoRA，256 页×8 遍、256 个共享步。 | `verified` |

**下次恢复**从 03 的 P0 开始。需取得包含硬件、时间/磁盘、运行范围的 Tier 3 授权；先确认权重、数据、评分器及 runner，验证真源读出有效，才对自然交换作判定。本次仅核查现有代码和研究协议，未安装依赖、下载模型或启动 GPU。

## 立项决定与用户约束（2026-12-01）



本节保留立项时的授权和范围，当前路线判断及验证条件以页首为准。

- **立项决定**：用户在松绑固定 Fourier/DCT 主干限制后，批准将本方向作为「后 Fourier 4 路并发调研」之**路 1（理解端架构原语）**独立立项并落盘自主闭环任务书。
- **算力偏好约束**：**低 GPU·h 优先（小算力主力方案 + 免聪明路由器的一刀证伪 Tier-P）**，同时保留完整的 **4–8×A100/H100（80GB）Scaling 蓝图（7B/8B→32B，1M→4M 像素）**。
- **只读承接与复用边界**：
  - 只读复用 [路线 3 V2 导读](../../../fourier-channel-space-asymmetric/literature/READABLE-GUIDE-V2.md) 与 [增量表](../../../fourier-channel-space-asymmetric/literature/01-DELTA-LANDSCAPE-V2.md)（*Rescuing / RVLM / Glance-ETD / LLaVA-UHD v3 / DVSP / PixelPrune* 与 2M 像素 TTFT 账本）、[方向 1 归档裁决](../../../../archive/coarse-to-fine-feature-expansion/IDEAS.md)（防重踩红海）以及 [总版图方向 6](../../../../../knowledge/landscapes/2026-vtc-landscape.md)。
  - 严禁修改任何既有课题目录与只读 `MLLM/`。
