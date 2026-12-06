# 深度补读与消融解剖任务书（方向 3 / 3）：特征金字塔、跨层 MLLM 与频域/小波核心方法及消融深拆

> **给执行主进程（GPT Orchestrator）的定位说明**：首轮宽调研 [01-PYRAMID-AND-MULTISCALE-LANDSCAPE.md](../../literature/01-PYRAMID-AND-MULTISCALE-LANDSCAPE.md) 已完成 70 篇广度建图，但每篇被压缩成表格内 1 行（约 180–200 汉字，且 `../versions/STATUS.md` 如实标为 `partial` 定位核读），**绝大多数论文的完整方法细节、消融实验表与关键附录（组件拆解、层号敏感性、失败案例、计算代价）均未通读**。不读消融与附录，就无法看清“跨层融合到底有没有独立价值、多尺度金字塔收益是来自网络浅层还是高分辨率输入、以及频域/小波在消融中究竟赢没赢空间对照”。本轮专攻**深度补课**：对本路最核心的 **26 篇经典与前沿方法论文**逐篇做**完整段落级深拆**，产出 `../../literature/01B-DEEP-ABLATION-DOSSIER.md`，并据此**反向校验和修订**既有的 `02`、`04`、`../../literature/READABLE-GUIDE.md` 与 `../versions/STATUS.md`。

---

## 0. 全局硬约束与反偷懒红线

1. **禁止再写“一行表格敷衍交差”**：
   - `../../literature/01B-DEEP-ABLATION-DOSSIER.md` 严禁做成单行表！**26 篇必读核心论文每篇必须拥有独立小节（`### <论文名>`）与完整段落/子表拆解**，单篇有效深度信息不少于 350–600 汉字（以真实一手消融数字、公式、附录条款为准，严禁空话凑字）。
2. **必须读到原论文消融节与关键附录**：
   - 凡原论文有 `Ablation Study` / `Analysis` / `Appendix`（层号选择消融、横向连接开关、尺度/预算敏感性、多组件拆解、失败案例与计算/耗时拆账），**必须逐一打开原 PDF/HTML 核读并列出精确页码与表/图号**。
   - 若某篇确实无对应消融或附录未公开，必须明确写清“已查正文 pp.X–Y 与附录 A–Z，原文未报该项”，**严禁把“没看附录”写成“原文未报”**。
3. **保留首轮广度总表，增量新建 + 定点回修**：
   - 保留 `../../literature/01-PYRAMID-AND-MULTISCALE-LANDSCAPE.md` 作广度总索引；所有深度拆解写入 **`../../literature/01B-DEEP-ABLATION-DOSSIER.md`**；
   - 若深读消融与附录后发现需要修正或补充 `../../literature/02-DCT-RESIDUAL-VS-FEATURE-PYRAMID.md`、`../../designs/04-RESEARCH-OPPORTUNITIES.md` 或 `../../literature/READABLE-GUIDE.md` 的核心判断，**必须原地回修对应段落**，并将完整纠错链写入 `../versions/STATUS.md`。
4. **双库边界（严格只读 MLLM）**：
   - 本轮 `c:\Users\ZENGZX\Desktop\MLLM` **保持只读**（防并行写冲突）。若本轮深读为已入库经典（`S069–S083`）挖出值得回写的重要消融表或纠错，统一列在 `../../literature/01B-DEEP-ABLATION-DOSSIER.md` 末尾的 **《MLLM 已入库页面增量增强建议》**，待两路结束后由单写者统一回写。
5. **工作层级**：仍限 **Tier 1–2**，不跑 GPU 实验、不下载大数据集。

---

## 1. 必读深拆的 26 篇核心论文清单（严禁跳过）

> 下列 26 篇直接决定“DCT 全局 + 空域残差 vs 经典特征金字塔 vs 现代 MLLM 跨层/多尺度融合 vs 工业多尺度检测”的真实价值与立项边界；允许沿引文链**额外追加 2–5 篇**强消融工作，但不得缩减下方 26 篇名单。

### 组 A · 经典金字塔、多尺度视觉与频率抗混叠奠基（8 篇，交 `W-Deep-ClassicPyr`）
1. **FPN**（CVPR 2017）— 重点核：表 1/表 2/表 3 完整消融（去横向连接掉多少、只用 $P_2$ vs 全层 $P_2\text{–}P_5$、RPN 阶段 vs 检测头阶段分别靠什么涨分）；
2. **ViTDet**（ECCV 2022）— 重点核：表 1 及附录 A.2 完整消融（末层单尺度 vs 跨阶段 FPN vs 末层 Simple Feature Pyramid 为何几乎持平、窗口+全局注意力组合、何时单末层够用而何时不够）；
3. **The Laplacian Pyramid**（IEEE TCOM 1983）+ **Framing Pyramids**（Do & Vetterli）— 重点核：展开/预测滤波核选择、过完备冗余 $4N/3$、正交投影成立的严格数学条件；
4. **Mallat Multiresolution Wavelet**（IEEE TPAMI 1989）— 重点核：正交滤波器组精确重构条件、临界采样 $N$ 与边界延拓、高频三方向子带的局部化与平移敏感性；
5. **PANet**（CVPR 2018）+ **BiFPN / EfficientDet**（CVPR 2020）— 重点核：PANet 表 3 增自底向上路径反而令独立小目标框 AP 从 24.2 降至 23.3 的完整消融细节；BiFPN 表 5 双向路径与可学习权重的各自增量；
6. **HRNet**（TPAMI 2021）— 重点核：全程保持高分细格 vs FPN 先降后升的完整消融与算力代价、不同输出头（V1/V2/V2p）差异；
7. **OctConv**（ICCV 2019）— 重点核：低频通道比例 $\alpha \in \{0, 0.125, 0.25, 0.5, 0.75\}$ 完整消融曲线、表 2–3 精度与 CPU/GPU 延迟折中、无正交约束下“高低频”实质的核查；
8. **BlurPool**（ICML 2019）+ **MViTv2**（CVPR 2022）— 重点核：BlurPool 平移一致性与抗混叠完整消融（揭示进入 ViT/下采样前已混叠无法事后挽回）；MViTv2 表 9 同一层次骨干“单末层 vs FPN”增益拆解。

### 组 B · MLLM 多尺度、跨层融合与频域压缩核心（12 篇，交 `W-Deep-MLLM-MS`）
9. **TokenPacker**（IJCV 2025 / arXiv:2407.02392v2）— 重点核：附表 A1 单 23 层 vs 不同四层组合完整消融、点对区域局部交叉注意力 vs 双线性/AvgPool 消融、预算 144/64/36 退化曲线与吞吐口径；
10. **原始 DeepStack**（NeurIPS 2024 / arXiv:2406.04334）— 重点核：DeepStack-L vs DeepStack-V、注入层深度消融（表 4 证明过浅高分特征反而变差）、高分 2880→576 同数据训练对比；
11. **Qwen3-VL Technical Report**（arXiv:2511.21631）+ **Interpreting DeepStack-Style VLMs**（arXiv:2611.25713v1）— 重点核：Qwen3-VL 表 12 DeepStack 开关消融及多任务差异；2611.25713 替换主路 vs 替换后注入支路、模糊主路下细纹与短文本恢复失败的完整附录消融（**极其关键的反例证据！**）；
12. **MMFuser**（arXiv:2410.11829v1 / ICPR 2026）— 重点核：所选浅中层组合（3/8/13/18）消融、跨注意力 vs 简单拼接、为何 13B TextVQA 反而 61.3→59.9 下降的深层原因；
13. **DenseConnector**（NeurIPS 2024 / arXiv:2405.13800）— 重点核：STI / SCI / DCI 三种跨层连接方式的完整消融对比、浅层比例与过拟合/噪声风险、AnyRes 结合后的表现；
14. **S²-Wrapper (Scaling on Scales)**（arXiv:2403.13043v2）— 重点核：多尺度输入拼接（$336+672+1008$）vs 单一高分辨率的完整消融与编码耗时、为何小模型受益大于大模型；
15. **Cambrian-1**（NeurIPS 2024）— 重点核：SVA 空间查询聚合消融、表 4/表 5 不同视觉编码器（ConvNeXt 高分 vs CLIP/SigLIP/DINOv2）对 OCR/Chart 与 Vision-Centric 的真实贡献拆解；
16. **LLaVA-UHD**（ECCV 2024）— 重点核：v1（64 槽）与 ECCV 正式版（144 槽）切片策略、Resampler vs MLP、冻结 vs 解冻 ViT 的完整消融表（Tables 2–4）；
17. **FMVR**（CVPR 2026 Findings / arXiv:2603.11220v1）— 重点核：“池化低频 + 输入减池化高频分量”可学习调制 vs 纯 M³ 池化的完整消融与附表 11（作为空间拉普拉斯残差的直接硬核对手）；
18. **Fourier Compressor**（ECCV 2026 / v3）— 重点核：全部消融表（DCT vs AvgPool/Bilinear/Random、截断形状、是否微调 LLM/ViT、LLaVA vs Qwen2/2.5-VL 细粒度掉点）；
19. **Braco**（NeurIPS 2026 / v2）— 重点核：Fig.5a/b/c 与附录 Table 4/6/11/12 完整消融（纯频 vs 混合 vs 纯空间、Haar vs DCT vs Spatial、坐标切换阈值 $K_b^\star$ 跨编码器校准、与 TokenPacker 在 25 槽的胜负反超细节）；
20. **FastVLM**（CVPR 2025）+ **PyramidDrop**（CVPR 2025）— 重点核：FastViTHD 多阶段步幅（stride 64）相对普通 ViT 的精度–延迟消融；PyramidDrop LLM 层深金字塔剪枝在 OCR/细粒度上的逐层衰减消融。

### 组 C · 工业多尺度、浅层特征与仪表盘方法核心（6 篇，交 `W-Deep-IndMS`）
21. **PatchCore**（CVPR 2022）— 重点核：表 4 层级组合消融（`1+2` vs `2+3` vs `1+2+3` 为何加第 1 层像素级微涨但图级反而从 99.4 降到 99.2）、局部邻域池化核大小消融与记忆库压缩比；
22. **WinCLIP**（CVPR 2023）— 重点核：表 8 及补充材料完整消融（末层 patch vs 2×2 窗 vs 3×3 窗 vs 多尺度组合的像素 AUROC/PRO 跃迁与耗时 95→389→1442 ms 代价）；
23. **AnomalyCLIP**（ICLR 2024）— 重点核：多层抽特征（6/12/18/24）消融、DPAM 改注意力机制贡献、以及核查 2025-04 多层输出重复 bug 修复对原论文多层结论的实际影响边界；
24. **DialBench**（arXiv:2511.21982v1）— 重点核：表 5 各模块消融（早中晚同格特征融合 KFM vs MoE vs 模板注意力）、1% 容差准确率与归一化误差的反向变化原因、A800 耗时 605→688 ms 拆账；
25. **WDAM**（Neural Networks 2026）+ **WE-PaDiM**（IEEE Access 2026）— 重点核：WDAM 加权小波回原格为何令 PatchCore 图级 AUROC 微降（99.5→99.0）；WE-PaDiM 跨层×子带在图级与像素级上的完整最优子带冲突表；
26. **FO-PaDiM**（2026）+ **MVTec AD 2**（IJCV 2026）— 重点核：FO-PaDiM 为何 8 类里有 6 类反而是单层最优而非多层（极重要反例！）；MVTec AD 2 输入分辨率翻倍（256²→原图半高宽）让 AU-PRO@0.05 从 28.8→62.3 的消融，分离“分辨率红利”与“金字塔红利”。

---

## 2. 每篇必须填齐的 6 项深度解剖模板（写入 `../../literature/01B-DEEP-ABLATION-DOSSIER.md`）

每篇核心论文严格按以下 6 个子项写作，绝不省略消融和附录：
1. **身份与本轮实读范围**：标题、版本、正式录用状态、本轮实际通读的正文章节/页码 + **具体附录节/页码**（未读部分显式说明）。
2. **核心方法精确拆解**：实际取哪几层、各层真实 $H\times W$ 与步幅 stride、融合/变换公式、最终占用语言槽数、可学习参数与训练阶段。
3. **核心消融实验全剖析（必须带表/图号与原始数字）**：
   - 跨层/多尺度开关消融（去掉浅层或去掉多尺度，真实掉多少分？有无反而涨分的反例？）；
   - 同预算/同算力替代对照（如单末层上采样 vs 跨阶段 FPN、DCT vs 空间池化/拉普拉斯残差/Haar、不同分辨率输入）；
   - 关键超参敏感性（所取层号、通道比例、预算档位、融合方式）。
4. **关键附录深挖（实现细节、隐藏开销与失败案例）**：
   - 核查附录里的实现细节、训练暴露是否对齐、隐藏计算/显存代价（如多视图 ViT 编码、多层特征搬运）以及失败样例（Failure Cases）。
5. **去水分后的真实方法价值判断（`workspace-inference`）**：
   - 用 2–3 句直白判断：**剥掉更高输入分辨率、额外训练或更强检测头后，该方法把收益归功于“金字塔/跨层/频域”是否站得住脚？其最脆弱的边界在哪？**
6. **对本方向（回应导师质疑 + 工业微缺陷/仪表 + 小 Qwen）的直接启示**：
   - 它究竟支持“收益来自更细空间网格”、“更早视觉层特征”还是“频率分解本身”，以及应如何嵌入我们的 2×2 判别实验？

---

## 3. 执行编排与独立审核（并发 ≤ 3）

| 角色 | 阶段 | 指定模型与推理档 | 核心权责 |
| --- | --- | --- | --- |
| **主进程 Orchestrator** | 统筹、合并 `01B`、反向修订 `02`/`04`/`READABLE-GUIDE`/`STATUS` | `gpt-6.2-astra (high)` | 统一组装深度档案、提炼跨论文消融真相并完成回修 |
| `W-Deep-ClassicPyr` | Phase D1（深拆组 A：8 篇经典金字塔与抗混叠奠基） | `gpt-6.2-sol (high)` | 通读正文消融与关键附录，剥离检测头红利与真浅层细节红利 |
| `W-Deep-MLLM-MS` | Phase D1（深拆组 B：12 篇 MLLM 多尺度/跨层/频域核心） | `gpt-6.2-sol (high)` | 通读正文消融与关键附录，重点深挖 DeepStack/TokenPacker/FMVR/Braco 真实增减 |
| `W-Deep-IndMS` | Phase D1（深拆组 C：6 篇工业多尺度/小波/读表核心） | `gpt-6.2-sol (high)` | 通读正文消融与关键附录，重点核实工业“单层 vs 多层”“分辨率 vs 金字塔”反例 |
| **`A-Deep-Audit`** | Phase D2（独立原页核验与防偷懒终审） | **`gpt-6.2-astra (high)`** | **100% 核查凡导致 `02`/`04` 结论修订的条目** + **≥40% 其余条目随机回查原 PDF 消融表与附录页码**；严打“没看附录写未报”“把高分输入当跨层收益”；发现同类偷懒即打回整组重读 |

### 完成标志
1. 生成完整、高密度的 [01B-DEEP-ABLATION-DOSSIER.md](../../literature/01B-DEEP-ABLATION-DOSSIER.md)（26 篇全部按 6 项模板深拆，文末附《横向消融真相总表：收益究竟来自更细网格、更早层深还是频率分解？》及《MLLM 已入库页面增量增强建议》）；
2. 将新挖出的消融反例、失败案例与边界回修进 `../../literature/02-DCT-RESIDUAL-VS-FEATURE-PYRAMID.md`、`../../designs/04-RESEARCH-OPPORTUNITIES.md` 和 `../../literature/READABLE-GUIDE.md`；
3. `A-Deep-Audit` 终审通过并在 `../versions/STATUS.md` 登记本轮深度补读验收状态与纠错链。
