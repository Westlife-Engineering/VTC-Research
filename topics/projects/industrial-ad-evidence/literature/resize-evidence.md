# 缩图完全相同的窄纹理可以验证什么？

2026-12-27 北京时间访问 · ALIAS1–2 独立复核 · [研究树](../experiments/E001-budgeted-evidence/TREE.md) · [高分辨率检索核查](exact-search.md)

**判断（workspace-inference）。** 第一轮支持一个受限结论。已存在不同的 1024² RGB 像素数组，经固定的 Pillow 12.3.0 双三次缩图后，产生逐字节相同的 280² RGB 数组。仅取该数组和相同外部信息的确定性首读，对同一组三种编辑只能作相同决定。高清复查可利用丢失的信息，但能否检出、是否需要整件复查要另外验证。现有证据不能说明真实细划痕有多大比例会被缩图抹去，也不能把人工符号乱序当作已验证的正常工艺变化。

## 三个相邻问题

以下论文按指定版本局部核查（`partial`）。原文栏为 `primary-paper`，本地解释栏为 `workspace-inference`。PDF 从 1 起算并附印页，HTML 按章节与图表定位。外部代码及资源 `unchecked`，执行 `not-run`，最近结果 `n/a`。arXiv 仅按预印本指定版本记录。

| 原文与定位 | 原文证据 | 本地解释 |
|---|---|---|
| Menon 等，[PULSE: Self-Supervised Photo Upsampling via Latent Space Exploration of Generative Models](https://openaccess.thecvf.com/content_CVPR_2020/papers/Menon_PULSE_Self-Supervised_Photo_Upsampling_via_Latent_Space_Exploration_of_Generative_CVPR_2020_paper.pdf#page=5)，CVPR 2020 会议版，PDF 3、5，印页 2439、2441，图 3、式 (5)–(6) | 多幅可能的高分辨率图可以对应同一低分辨率观测。可行性按降采样偏差落在容限内表达。 | 已有多解性先例。距离足够小与同一软件版本输出每个 uint8 完全一致是不同强度的核验。 |
| Wang 等，[GAN Prior Based Null-Space Learning for Consistent Super-resolution](https://ojs.aaai.org/index.php/AAAI/article/download/25372/25144#page=3)，AAAI 2023 会议版，PDF 3，印页 2726，Method 的 Preliminaries 与式 (4)–(7) | 对线性观测算子做值域与零空间分解。改变零空间分量可保持降采样观测不变。 | ALIAS1 的浮点投影可以用这类线性分解解释。整数化、逐轴舍入和截断使整个 Pillow 过程非线性。最终等值要靠实际量化区间及字节复核。仅证有限组等值，不命名为整个算子的严格线性零空间。 |
| Chaman & Dokmanić，[Truly Shift-Invariant Convolutional Neural Networks](https://openaccess.thecvf.com/content/CVPR2021/papers/Chaman_Truly_Shift-Invariant_Convolutional_Neural_Networks_CVPR_2021_paper.pdf#page=3)，CVPR 2021 会议版，PDF 2–3，印页 3774–3775，§3.1–3.2、式 (1)–(2) | 以步幅二说明偶、奇多相分量及平移造成的选样差异。 | 抗混叠、移位敏感性和多对一映射互有关联，但不能从字节相同推断是哪种频谱机制。ALIAS1 的 `phase` 指随机排列行符号，实际没有改变缩图采样网格。 |
| [Detection of Scratch Defects on Metal Surfaces Based on MSDD-UNet](https://www.mdpi.com/2079-9292/13/16/3241)，Electronics 2024 正刊 HTML，13(16), 3241，§1 图 1、§3.4.1 图 3 | 划痕分割网络在编码器中采用空间转通道的下采样模块，保留邻近像素的不同位置分量。 | 这类方法在降采样前能访问源格信息，适合对照额外读取代价。已经缩成完全相同数组后，再改网络内部下采样不会凭空恢复差异。 |
| [The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection](https://arxiv.org/html/2503.21622v1#S3.SS5)，arXiv:2503.21622v1，2025，§III-A 表 III、§III-E 的 Sheet Metal 段 | 金属薄板的小划痕与孔洞采用低角度暗场照明，并考察灯光角度和曝光变化。 | 真实划痕与表面几何、光照及拍摄系统共同决定可见性。对已解码 RGB 加等幅数值，不能模拟整个成像过程。 |
| [Decoupled Candidate Detection and Multi-Evidence Verification for Tiny Surface Defect Inspection](https://www.mdpi.com/2079-9292/15/21/5142)，Electronics 2026 正刊 HTML，15(21), 5142，§2.2、§3.3.1 | 增广从已标注缺陷估计残差。复查按候选框从原分辨率图像裁剪并扩展上下文。 | 检测到候选后才裁图，与知道人工编辑窗口再评分相比，多了承担前端召回损失的实际步骤。两者均要与整图输入分列。 |

## 从数值约束到实际工件

**实现复核（workspace-inference）。** 本次只读[首轮几何代码](../experiments/E001-budgeted-evidence/samplingnull/geometry.py)与已登记证据。六份成功 Run 的 `source/samplingnull/geometry.py` SHA-256 均为 `06454cff5d3e97024250039e598e7a4986c0934c3b65d06d1d7cef661464dd7c`。按该快照核对，后续变体按各自 Run 区分。

- `profiles` 的连续投影后有整数舍入。改变量每行在每通道上的整数和为零，等幅施加到三个通道。保持的是 RGB 码值和，不能据此推出线性辐射亮度或实际光照不变。
- `feasible` 以对应源行的整数余量逐行判定，检查两个符号及全部三个通道。对当前双三次缩小，固定水平中间值相同足以让后续相同的纵向处理给出同值。证据最终以完整 Pillow 输出复验为准。前端更换尺寸、滤波器、裁剪、色彩变换、编码或量化次序后应当重新核验。
- `signs` 与 `edit` 保留每个源像素改变量的绝对值，包括未改动像素。因而源域总绝对差、平方和、支撑位置均匹配。卷积把不同行的符号混在一起，高图重采样后的能量、局部峰值和边缘方向都可能改变。中心裁剪还会改变坐标、视野、上下文和 patch 对齐。
- 第一轮 line 为中心同号，blocks 为每四行切换，phase 为按模板固定的一次符号乱序。中央同号对正负混合，同时改变极性占比和相邻行相关性。即使正负行数相同，幅值和失活行也可能让有效正负权重不同。标称 32 行、25 列窗口包括侧带，不能直接称为连续 32 像素的单像素宽实物划痕。

**测量复核（local-measurement）。** [首轮汇总 Run](../experiments/E001-budgeted-evidence/results/runs/20261226T234800Z-gpu39-6bc150445f72481c8d193d22a9b45b74.json) 的 `summary.json`、`geometry.csv`、`macro.csv` 和 `by.csv`，以及各品 `summary.json` 与 `cases.csv` 均按归档 SHA-256 核对。各链接记录命令、硬件、数据与模型修订、输入父本和原始目录。[首批旧 Run 示例](../experiments/E001-budgeted-evidence/results/runs/20261226T234438Z-gpu39-c5494dd44a5445ee8601d7dce060504a.json)在汇总 NumPy 整数时 JSON 写入失败，数字按修正后的 Run 报告。

| 已复算的产品 | 正常底图 | 设定 | 完全失活 | 最多激活行数 length |
|---|---:|---:|---:|---:|
| [bottle_cap](../experiments/E001-budgeted-evidence/results/runs/20261226T234513Z-gpu39-13dd900f133248db848af46dee8fd0d3.json) |16|128|0|25|
| [usb_adaptor](../experiments/E001-budgeted-evidence/results/runs/20261226T234513Z-gpu39-795c75366fb84c0c9d296901127ca14e.json) |16|128|0|25|
| [end_cap](../experiments/E001-budgeted-evidence/results/runs/20261226T234513Z-gpu39-963037da4d2e48f0a55f73a99fbc3558.json) |16|128|0|25|
| [tape](../experiments/E001-budgeted-evidence/results/runs/20261226T234513Z-gpu39-8b30b55adc914455ae8e9463073bb362.json) |16|128|118|3|
| [plastic_plug](../experiments/E001-budgeted-evidence/results/runs/20261226T234513Z-gpu39-49eb956daea6430ab9b60105240225c8.json) |16|128|2|21|
| [audiojack](../experiments/E001-budgeted-evidence/results/runs/20261226T234513Z-gpu39-10fd47a5e92f4f0d9ecf08c2a8e027d5.json) |16|128|0|24|

共 96 张 trainfit 正常底图，每张四个固定模板、两个幅度上限、三种符号，共 768 项设定、2,304 个变体。在 280² 共核对 541,900,800 个输出字节，差异为零。120 项设定没有发生编辑，没有一项 32 行全部激活。不能把 2,304 个变体当作独立工件，也不能把所有变体视为非平凡的同像素样本。

[ALIAS2 的 macro.csv](../experiments/E001-budgeted-evidence/results/runs/20261226T234800Z-gpu39-6bc150445f72481c8d193d22a9b45b74.json) 中取 DINOv2-S/14 第 12 层、幅度上限 48、含失活设定。[特征与参考库](../experiments/E001-budgeted-evidence/samplingnull/tower.py)用八件同品正常参考做全图余弦最近邻，参考和查询采用同一视图变换。[排序诊断](../experiments/E001-budgeted-evidence/samplingnull/score.py)从其余 15 件同品正常底图无放回抽 14 件，取严格超过其最大值的概率。下表为同号减行乱序的概率差。括号为固定正常比较池、各品内按底图成组重抽 4,096 次得到的 2.5% 与 97.5% 分位数。三列展示口径敏感性，不能据单列选择成功指标。

| 784² 输入 | 已知位置窗口最高分 | 整图双峰 far32 | 整图双峰 g2 |
|---|---:|---:|---:|
| 整图双三次缩放 | +.0427 [.0141, .0720] | +.0026 [−.0004, .0078] | +.0024 [−.0004, .0075] |
| 源像素中心裁剪 | −.0248 [−.0518, .0005] | −.0170 [−.0359, .0001] | −.0411 [−.0609, −.0226] |

[双峰读出](../experiments/E001-budgeted-evidence/peakspace/peaks.py)取两峰均值。g2 从不重叠的 2×2 patch 分组中选最高的两个组峰值。far32 在第一峰外按 1024/56 的网格尺度排除半径 32 以内的候选，两种视图均按此尺度。因此相邻格在源像素上的中心间距是缩放约 18.29、裁剪 14，不能把两种视图的排除距离都按源图 32 像素解释。

**判读（workspace-inference）。** 已知窗口下的正差没有稳定出现在整图报警中，换到裁剪还出现反向点估计。不能将其解释为高分辨率模型普遍偏好连贯真划痕。裁剪和缩放各自的区间也不能充当两者交互差的区间。若检验插值作用，应在相同底图和相同有效设定上直接估计二者差中之差，并核对高图实际能量、相位与裁剪位置。建议保留失活设定在内的总体效果，同时按有效改动和覆盖率另列，尤其不要把 tape 的其余极少设定与其他品等量解释。

## 可证伪的后续问题

**推断（workspace-inference）。** 若首读唯一观测是缩图，给定同一产品、库和历史状态，组内各符号变体的决策必须相同。独立随机路由只能使组内动作同分布。路由仍可按背景决定某张底图是否整体升级，因此组内不可分并不推出逐件升级无效。读取原图的附加统计量可能拆分这些样本，须把取像和计算成本一起计入。

优先比较正负整体反号成对、等有效行数下的长短符号分段和多次行符号乱序对照。分离已知窗口、未知位置、真实缺陷三个问题。若事先按正常参考余量筛位置，应单列条件覆盖率，避免把更易实现的子集当作总体改进。所有这些人工干预都只说明指定的已解码像素条件和固定缩图程序。

2026-12-27 经 Web 按 `downsampling identical low resolution images`、`null space consistent super-resolution`、`adaptive polyphase sampling shift variance`、`high resolution surface inspection thin scratches` 检索，回到论文正文。未核遍所有版本和工业实现，本文不裁定优先权。
