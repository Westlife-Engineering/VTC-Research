# 网格平移、入口重叠和微小缺陷定位

2026-12-27 · D82，Tier 1。[缩图信息](resize-evidence.md) · [D71](../experiments/E001-budgeted-evidence/results/shiftphase/REPORT.md) · [D78](../experiments/E001-budgeted-evidence/results/phasetransfer/REPORT.md)

**判断（workspace-inference）。** 预测类别不变、位置随物体移动、以及相同预算下仍能看见小缺陷，是三个独立要求。入口重叠可以改变采样支持，不能保证三个要求同时满足。举例说，一整幅图都给背景，类别和回投像素完全稳定，却没有一次正确定位。已有工作覆盖多相择一、低通和重复推理，不以这些操作本身主张新颖性。当前暂缓专门的 DINO 扩展。

## 原文与反例

以下各行的原文证据为 `primary-paper`，末栏是 `workspace-inference`。只核列出的段落和表图，阅读状态 `partial`，代码与资源 `unchecked`，执行 `not-run`，最新结果 `n/a`。页码是指定 PDF 自 1 起的页数。arXiv 行按预印本版本核查，不以其他同名刊印版本替代。

| 来源与核读范围 | 原文证据 | 对本项目的限制 |
|---|---|---|
| Ding 等，[Reviving Shift Equivariance in Vision Transformers](https://arxiv.org/pdf/2306.07470v1#page=5)，2023，v1，PDF 5–6，§3.2 算法 1、引理 3.2、§3.3 | 计算各同余类采样的范数，按最大者循环平移整个输入。位置编码也改为循环填充深度卷积。 | 选择一次入口是已有路线。镜像边、绝对位置、范数并列或全图主纹理与小缺陷无关时，完整保证不能直接套用。 |
| Rojas-Gomez 等，[Making Vision Transformers Truly Shift-Equivariant](https://arxiv.org/pdf/2305.16316v2#page=4)，2023，v2，PDF 4、7–8，§4 式 13–14，§5.4–5.7 表 4–6 | 以不同相位投影后的嵌入择一，并改窗口、合并和位置。表 5 中 A-Swin-T 的圆周位移像素一致率为 100，常规位移只到 93.48，原 Swin-T 为 93.37。常规口径忽略边界像素。 | 全图逐像素一致容易被背景主导。表 4 的自适应入口另有开销，不能按一次主干就视作等时。 |
| Wang 等，[PVT v2: Improved Baselines with Pyramid Vision Transformer](https://arxiv.org/pdf/2106.13797v7#page=2)，2023，v7，PDF 2、6，§3.3、表 6 | 重叠嵌入以步长 S、核 2S−1、零填充 S−1 卷积实现。新增该模块使 RetinaNet AP 从 40.4 至 42.2，参数和计算量也变。 | 这是训练过的不同入口。只看 AP 没有分离跨边界细节和其他效应，不能推出冻结 14 步长改读 18 的方向。 |
| [Alias-Free ViT: Fractional Shift Invariance via Linear Attention](https://papers.neurips.cc/paper_files/paper/2025/file/0234a34d7c581d82dd94dfa6517841de-Paper-Conference.pdf#page=7)，NeurIPS 2025 会议版，PDF 3–4、6–8，§2.3、§4、表 1–2 | 采用带限假设，改造多处运算并训练。表 1，XCiT-Nano-APS 整像素循环平移一致率 100%，半像素 87.5%，分类准确率 68.4%，原模型 70.4%。 | 半像素与半个 patch 在这里相差 14 倍。改入口不能代替对后续算子的检查。 |
| Manfredi 与 Wang，[Shift Equivariance in Object Detection](https://arxiv.org/pdf/2008.05787v1#page=9)，2020，v1，PDF 9、12，§5.1、§5.4 表 3、5 | 最大位移一像素的 COCO 实验，重训 RetinaNet 加 Blur Pool 后 AP 变化范围由 2.2 缩至 1.4，原位 AP 从 36.5 降到 35.2。Faster R-CNN 原位结果反而略升。 | 稳定性和质量须并列。原位下降也可能让两侧同时出错。 |
| Jinwang Wang 等，[A Normalized Gaussian Wasserstein Distance for Tiny Object Detection](https://arxiv.org/pdf/2110.13389v1#page=2)，2021，v1，PDF 2，§1 图 1 | 同样的对角坐标偏移对小框和大框 IoU 影响不同。 | 框的 IoU 对尺度敏感。固定像素预算下本项目算标注覆盖比例，几何量不同。应同时看回投中心误差、连续覆盖与过半跳变。 |
| Ercan，[Phase Marginalization for Patch-Grid Instability in Vision Transformers](https://arxiv.org/pdf/2606.08132v1#page=4)，2026，v1，PDF 3–4、6、8–9，§3.1–3.2、表 1、§4.5–4.6 表 6 | 以反射填充改变采样偏移，对齐输出再平均。GTA5→Cityscapes 的冻结 DINOv3/F 单相位 mIoU 为 51.94，四相位为 52.76，注意力前平均入口嵌入却为 44.48。 | 输出融合需要多次前向。此处的入口平均失败不能推成所有单次相位选择均失败，也不能等同 D80 的固定滤波。 |

## 与本地证据的交点

- **local-measurement。** [D71b 运行](../experiments/E001-budgeted-evidence/results/runs/20261227T051702Z-gpu39-3944640513184dc491bbbb08677fbd2b.json)与 [D78 运行链](../experiments/E001-budgeted-evidence/results/phasetransfer/RUNS.md)均限六品开发。D71 里 M392 在横移半格与整格的 213 件微小样本上，联合判定分别翻转 41.5 与 11.5 件。D78 保持同件总配额时，同相位相隔整格比错相位近半格多净救 10.5 件，但用首个预测中心推测两侧位置优劣，原位仅比同品同额随机多 0.88 件。机制诊断依赖真值，不能充作逐件收益。
- **workspace-inference。** [D80 入口](../experiments/E001-budgeted-evidence/aperture/input.py) 的 `transfer`、`filter_bank` 和 `Projection` 将 18 点的输入先按固定坐标线性映到 14 点滤波器，等效权重折进 18 核，步长仍为 14。overlap 的位移依赖当前滤波器位置，blur 让各位置使用相同的边际位移分布。两者保持常量响应，未保证匹配高频能量、权重范数或跨界纹理。padded 同宽补零能查数值偏差，gap 与横纵臂能查支撑方向。这里只核设计，未使用其尚在推进的结果。

## 暂存的一次主干检验

**workspace-inference，未执行。** 固定参考与原始标尺，在待检图已缩放的 RGB 上，计算横向相邻像素绝对差。按列坐标模 14 分组，只比原切缝和偏 7 像素切缝，各相同数量的内部缝。选跨缝总差小者，平局留原位。给定该相位只编码一次，交付中心按实际位移逆映射。先与固定相位、反向择缝、同品同额乱派及输入多相范数比较。参考也选相位须另列，避免同时改两端。

检查每件从原位到扰动后是否确实选择同一物理切缝，并列共同成功、共同失败、误报、得失和小目标覆盖。已有原位和半格轨迹能评价原图选哪条路。二次镜像平移在边缘通常不等于一次总位移，复测稳定性时要逐字节核或另算。若主要轮廓支配选择，缺陷跨缝没有减少，或只增加共同失败，即可否定。对 MLLM 更直接的复用是固定图像入口、文字位置和行数，单独操纵视觉行的压缩相位，再问同一图上两类属性是否要保留不同位置。

访问日 2026-12-27。通过公开题名与关键词检索原始论文，核版本、篇内标号和反方向结果。此页为局部自审，未核外部代码，未作全面优先权判断。
