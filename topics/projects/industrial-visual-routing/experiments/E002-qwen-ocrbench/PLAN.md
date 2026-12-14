# R2　补方后的 OCRBench 工作点

执行[总计划 §4–6.1](../../../../surveys/block-local-freq-spatial-vtc/designs/06-GPU41-INDUSTRIAL-ROUTING/PLAN.md)。仅同工作点移植复核。均值色取处理器 RGB 通道均值乘 255 向下取整，短边居中补齐，奇数差的额外一像素留在右或下，再双三次缩到 1008²。7B 原生 1296 对入口 DivPrune 和 CDPruner 512、256。全 1000 题，原问题去首尾空白，最多 128 个新 token，EOS 停止。使用锁定 OCRBench v1 逐题规则，包括 HME100k 特例。

入口保持原三轴位置与原序，FP32 贪心选点和固定平局规则。使用 TextVQA 开发图做符号与位置的单因素复查。正式 OCRBench 不参与路径选择。论文数值仅作出处核对。未得到原始评测快照时标明实现差异。验收要求每题清单、原生与变长路径、缓存和分数可查。资源计入全局总额。
