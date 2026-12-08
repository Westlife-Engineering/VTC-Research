# gpu41 发布版本复现对账

2026-12-08（Asia/Shanghai）。Tier 3。正式质量评测包含 Bifocal 两档各 1,000 道 OCRBench 题和 5,657 条 RefCOCO testA 表达式，以及 S²Prune 两档各 4,329 道 MMBench EN dev 题。

## 论文值与本机值

| 方法 | 任务 | 论文表值 | gpu41 实测 | 实测 − 论文 | 正确数 / 样本数 |
|---|---|---:|---:|---:|---:|
| Bifocal 576 | OCRBench test | 314 | 314 | +0 分 | 314 / 1,000 |
| Bifocal 576 | RefCOCO testA Acc@0.5 | 64.4% | 64.416% | +0.016 pp | 3,644 / 5,657 |
| Bifocal 128 | OCRBench test | 262 | 224 | -38 分 | 224 / 1,000 |
| Bifocal 128 | RefCOCO testA Acc@0.5 | 66.4% | 65.706% | -0.694 pp | 3,717 / 5,657 |
| S²Prune 64 | MMBench EN dev | 84.6% | 84.546% | -0.054 pp | 3,660 / 4,329 |
| S²Prune dense 576 | MMBench EN dev | 88.7% | 87.387% | -1.313 pp | 3,783 / 4,329 |

表值为 `primary-paper`，实测为 `local-measurement`。Bifocal 128 表示前 16 层各 224 个视觉 token、后 16 层各 32 个的层平均。S²Prune 64 在 Layer 0 后将 576 个 decoder-visible 视觉 token 物理缩为 64 个，dense 保留 576 个。[Bifocal v2 表 1](https://arxiv.org/pdf/2610.18399v2#page=10) · [表 2](https://arxiv.org/pdf/2610.18399v2#page=11) · [S²Prune v1 表 1](https://arxiv.org/pdf/2609.01224v1#page=6)

## 分差核查

- **OCRBench。** 1,000 行问题、类别和答案与 OCRBench v1 原发布标注逐行匹配。两档冻结预测用原脚本计分规则重算，逐题得分变化均为 0。两档共用锁定的 LLaVA、CLIP、图像预处理、`vicuna_v1`、128-token 贪心解码及 scorer。128 档实测比本机 dense 少 90 分，同题 8 道错转对、98 道对转错。单卡重放每类均匀抽取 10 题，两个预算各 100 道，逐题得分均与正式多卡评测一致。只加入 OCRBench 原脚本的短答后缀后，128 档由 24/100 变为 39/100，576 档由 40/100 变为 39/100。该实验显示提示词影响在两个预算下不同。论文表 1 的逐题输出和确切 OCR 提示未见公开，38 分差距的具体来源仍未确定。[OCRBench v1 提示与评分](https://github.com/Yuliang-Liu/MultimodalOCR/blob/5770b5c93855027207b3d6511f11d108853a18c3/OCRBench/scripts/LLaVA1_5.py#L68) · [Bifocal 发布代码](https://github.com/EIT-NLP/Bifocal/tree/e50d76571ac933e641d8259f0f5e6c80953d9d85)
- **RefCOCO testA。** 锁定分片的 1,975 个标注区域来自 750 个按原始图像字节去重的图像，展开为 5,657 条表达式。两档都用发布评分器解析归一化 xyxy 方括号输出并计算 IoU，零框计数均为 0。128 档相对本机 dense 提升 1.290 pp，541 条错转对，468 条对转错。论文表 2 的两行相差 2.0 pp。[RefCOCO testA 评分](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/a863517758764b2da7be0b5649d68fa744ab73e6/lmms_eval/tasks/refcoco/utils_rec.py)
- **MMBench EN dev。** 两臂均通过 4,329 个唯一 ID、原问题和答案、作者选项提取、逐题得分及实测视觉预算验收。64 档相对本机 dense 为 -2.841 pp，80 道错转对，203 道对转错。双卡上按索引均匀抽取 16 题，原生 Qwen 与本机 dense 使用相同预处理张量，首 token logits 最大绝对差均为 0，贪心答案与冻结预测一致。论文 dense 行的 88.7% 仍比本机高 1.313 pp，公开的表格和发布脚本不足以定位这部分差异。[S²Prune v1 表 1](https://arxiv.org/pdf/2609.01224v1#page=6) · [发布评分器](https://github.com/yuanyuanjia71-spec/S2Prune/blob/de3e6d497bc03e286c29fd79a3e443d76864a140/s2prune/metrics.py)

## 卡数、显存和耗时

| 质量臂 | RTX 3090 卡号 | PyTorch 峰值分配（GiB/卡） | 墙钟（分钟） | 分配 GPU·h |
|---|---|---:|---:|---:|
| Bifocal 576 | 0, 5 | 13.72 / 13.72 | 46.21 | 1.540 |
| Bifocal 128 | 6, 7 | 13.72 / 13.72 | 40.54 | 1.351 |
| S²Prune 64 | 1, 2 | 8.38 / 8.18 | 28.55 | 0.952 |
| S²Prune dense 576 | 3, 4 | 8.38 / 8.39 | 37.89 | 1.263 |

Bifocal 每档用两卡数据并行，表中墙钟覆盖同档两个任务。S²Prune 每档用双卡连续层段模型并行，并逐卡记录加载完毕后的峰值分配。07:30 两套 smoke 同时启动，8 张卡随后用于四个质量臂。S²Prune 四个预算 smoke 均通过，Layer 0 后缓存长度和各层所在设备通过检查。两臂各 4 题的 1,024-token 上限探测和全量 MMBench 全部自然生成 1 个 token。单卡延迟测量为可选，本轮未测。

## 本地改动与证据

- Bifocal 保留作者 Llama 补丁，在发布脚本加入非零动态通信端口和 smoke 输出目录，在插件记录实际序列和逐卡峰值。首次多卡启动因 Accelerate 1.4 向两个 rank 传入静态端口 0 而终止，随后两档重试成功。lmms-eval 改动限于两个 parquet 路径绑定。Bifocal 环境使用 Python 3.12.11、Torch 2.11.0 cu130、Transformers 4.54.0、PyArrow 20.0.0 与 protobuf 的 Python 实现，保留 sentencepiece 0.1.99。
- S²Prune 固定视觉塔、embeddings 和 Layer 0 在第一张卡，将后段 decoder 与输出投影放在第二张卡，对齐 KV/M-RoPE 的设备和索引，增加同入口 (576) dense 与逐卡峰值统计。Python 3.10.18、Torch 2.4.1 cu121、Transformers 4.49.0。六项官方 CPU 测试通过，另核对 dense 前向和剪枝后的缓存、位置索引。
- gpu41 证据目录 `/home/zengzx/vtc-runs/block-local-freq-spatial-vtc/gpu41-20261207T193956Z-c54ac4a820ae`。每个 attempt 含真实命令、显卡 UUID、`environment.txt`、源码 diff、逐题输出、日志和带 SHA-256 的 manifest。全局对账在 `quality-summary.json` 与 `quality-summary.csv`，分差诊断在 `ocrbench-diagnostic/` 和 `dense-stock-parity-*/`，CPU 证据和资产账本在同级 `prep/`。收尾回读核对 86 个 attempt 文件，资产账本记录 29 项字节数与哈希校验。
