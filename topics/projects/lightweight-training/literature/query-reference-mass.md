# 待检图与正常参考的比例会改变报警吗

2026-12-28 · [开发结果](../experiments/E001-routing-adaptation/REPORT.md) · [干预配置](../experiments/E001-routing-adaptation/configs/l1.json) · [实现](../experiments/E001-routing-adaptation/lt/mass.py)

M1 发现，保留 16 个待检视觉token 时，原来在 64 个上训练的 map 更常报警。可见件的类型和象限首选未同步提高。两种输入给正常图都保留 16 个视觉token。正常图和待检图的数量比从 1∶4 变到 1∶1，图文数量比也随之改变。下文把注意力重新分配与实际内容缺失分开查，尚无新颖性或性能结论。

## 核读的一手依据

primary-paper，literature partial。访问 2026-12-28（北京时间）。只就下列 PDF 片段做机制对照。未核官方实现，未复现各文的实验。

- [Token Merging: Your ViT But Faster](https://arxiv.org/pdf/2210.09461v3#page=3)，ICLR 2023，arXiv v3，PDF 第 3 页式 (1)，第 4–5 页 §4.1。在 softmax 前加上合并规模的对数，可以补上多份相同键的权重。其消融还显示不同预训练架构对该步骤的依赖有差异。
- [CAR: Reducing Decoder Output Shift in Visual Token Pruning via Coverage Selection and Attention Reallocation](https://arxiv.org/pdf/2611.29489v1#page=4)，arXiv v1 预印本，2026，PDF 第 4 页式 (2)–(5)。在固定头、固定查询的分析中，将变化写成图像汇总向量变化与图文注意力份额变化两部分。跨层隐状态也改变时，这不是最终回答的精确误差分解。
- [StandIn: Restoring Position and Attention Mass in Training-Free Visual Token Pruning](https://arxiv.org/pdf/2612.00844v1#page=6)，arXiv v1 预印本，2026，PDF 第 4 页图 2、第 6 页 §§3.3–3.5 式 (5) 及其后的偏置与分组标定、第 10–12 页消融表 5 及讨论。把删除的特征分配给保留集合中最相似者，按相似度非负部分计入代表权重，再归一至原图总量。原位置与权重之间有交互，覆盖不足时相同修正并不保证有效。

## E001 的反证

workspace-inference。先冻结 A1 或 E1-map，保持待检图的 16 个视觉token 和参考图的 16 个视觉token 不变。L1 用相同 SDPA 掩码形式的零干预作主基点，另保留原生因果调用，单列内核路径差异。各层统一在普通因果约束内改视觉键的加性偏置，等价于 softmax 归一前乘固定比例。先验目标是短调时的 64∶16，未标定原图 256∶256。

1. 待检乘 4 和正常参考乘 1/4 得到相同的两图相对倍数，但总视觉权重变化相反。同时乘 4 保持两图比，反向各改一次可查是否单调。若参考变化没有对应效应，不支持只用两图比例解释。
2. 只给待检视觉token 内部的查询加偏置，或只给其后的文本查询加偏置。前者还会改变后续层读到的视觉表征。逐处复制四份相同内容与位置作昂贵的长度控制。重复后实际输入 64 个待检视觉token，前缀可见范围随副本而变。第一层晚出的查询可等效，不能类推到整个解码器。
3. wide 另对比相似度分配。用冻结 merger 输出的余弦相似度，每个保留位置的基数为 1，加上分配到它的未保留位置的非负相似度，最后归一到 64。这里借鉴 StandIn 的计算，只检验训练时份额与均匀分配，不作整套算法复现。

本机 Transformers 4.49.0 的模型文件 SHA-256 为 `076a9b98955abe003ad90f9240372996bbc72d9f24e303346f23b77735106cd7`。定位 `transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py` 的 Qwen2_5_VLModel._update_causal_mask、_prepare_4d_causal_attention_mask_with_cache_position 与 Qwen2_5_VLSdpaAttention.forward。原环境未改。显式掩码会改变计算路径和显存，不据此声称加速。
