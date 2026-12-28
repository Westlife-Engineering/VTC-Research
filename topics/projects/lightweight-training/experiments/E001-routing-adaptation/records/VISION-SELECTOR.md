# VS0–VS2 · 外部选点头迁入同一宿主

2026-12-28，Tier 3。问题是通用数据训练的视觉token选点头在 Real-IAD 的小缺陷、低预算或专项适配下是否改变相对排名。文献 partial，代码 core-path-verified，资源 ready 限冻结头迁移。CPU 重放通过，GPU 分开验收。没有重训原压缩器或复现论文的整套训练和评测。

## 论文与代码

- primary-paper　Jiaying Zhu 等，[VisionSelector: End-to-End Learnable Visual Token Compression for Efficient Multimodal LLMs](https://arxiv.org/abs/2510.16598v2)，arXiv v2，2026-08-10。作者项目 README 报告 ACM MM 2026 接收。核对 [PDF 第 3–5 页](https://arxiv.org/pdf/2510.16598v2#page=3) §3.2–3.4、§4.1。每个视觉token 的 query 与所有 key 点积缩放后取均值。训练用二分法解掩码总和为 K 的连续约束，隐式反传，任务损失外逐渐加强软硬掩码一致性约束。推理直接取前 K 个。作者训练数据约 14.4 万例，来自 Cambrian-737K，含 ChartQA、OCRVQA 和部分 COCO。该暴露属于外部先验，无法计入本实验的等步训练。
- [官方仓库](https://github.com/JulietChoo/VisionSelector/tree/0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1)，提交 `0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1`，访问 2026-12-28。`qwen-vl-finetune/scripts/sft_7b.sh` 训练 1 轮，保留比例 .2，仅训练压缩器，学习率 5e-5，一致性权重 .1→2。`qwen-vl-finetune/qwenvl/train/train_qwen_selector.py` 189–200 与 `compression_method/selector_model.py` 55–88、154–173、310–311 确认评分维度、训练仍保留完整序列及损失构造。
- 推理见 `qwen-evaluation/token_compression/selector_scorer.py` 7–55 的 TransformerScorer 和同目录 `selector_model.py` 179–194、245–254、304–319。merger 重排回原网格后，带偏置的两个 3584→1792 投影，先乘后除以 √1792，再对 key 求均值，不用 softmax。取 `max(1,int(N*budget))` 个后按原索引排序，保留原始位置。官方 `qwen-evaluation/run_selector.sh` 用 .3、.2、.1 和 FA2。代码只读快照在 `$LT_ROOT/upstream/VisionSelector-<提交>/snapshot.json`，SHA-256 `b1591eb8273b7ee5d25d7deeed0c5649c881b4bbb85fb4cdbe771710674b16ec`，记录 8 个源文件的 Git blob。评分源码 SHA-256 `393fcf7c504a6ffeaed6f2073269d9786c529d6a4c513ff648052c58c90abb14`。

## 资源与重放

[官方 7B 权重](https://huggingface.co/JulietChoo/VisionSelector-Qwen2.5-VL-7B/tree/14fcfd71d53b56024efe0d4caf8f261c77ab1dd3)固定 `14fcfd71d53b56024efe0d4caf8f261c77ab1dd3`，访问 2026-12-28。直连超时，hf-mirror 初次 429，重试按 revision 下载索引与唯一需要的第一分片，核 Git blob 与 LFS SHA-256。目录 `$LT_ROOT/assets/VisionSelector-Qwen2.5-VL-7B/<revision>/`。只读取 safetensors，不加载发布版语言模型。索引 SHA-256 `39f4d9225d0cd8ad8de7534cfaabe77582be97ce915d83327b12ca36969a48f5`，第一分片 4,993,941,032 字节，SHA-256 `4adecadd7a21f2dd48972685ceb313d472655b8b417bc629c694e22f6bb09103`。

local-measurement　[提取脚本](../lt/vision_selector.py)核对 390 个原视觉塔张量均与 [PLAN](../PLAN.md) 宿主形状、类型和数值完全相同。另有 `visual.importance_scorer.{q_proj,k_proj}.{weight,bias}` 四个 BF16 张量，共 12,848,640 个参数。提取后 `scorer.safetensors` 与 `scorer.json` 的 SHA-256 分别为 `3ccfb9984b42ba9da15cadb8b848e2d7fd4fb17476d7251e91cc5c3eb0139ec6` 与 `6485d38ffaa2a9d639143d03a9b098b94a6160b208c5d2cb2da32c7f764fda31`。无证据说明未下载分片数值相同。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD"
timeout 300 taskset -c 12-15 "$LT_PY" -B -m lt.vision_selector
LT_SELECTOR_REPLAY=1 timeout 210 taskset -c 12-15 "$LT_PY" -B -m unittest discover -s tests -p test_vision_selector.py -v
```

`$LT_ROOT/logs/vision-selector-extract-1.txt` SHA-256 `44d8043a25647b99ee115d169be91986fa11785eaf7f7da9ccfd8517c7c82849`。`$LT_ROOT/logs/vs-replay-1.log` SHA-256 `4b7c1babaa56e1678ec8251cbfc0eee6d9c7eb6b80408f388db94d3587734a44`。[三项测试](../tests/test_vision_selector.py)通过，含合成并列与 8 件 tune 的 CPU 重放。与官方独立实现比较全部分数和两档选点。CPU 与 GPU 的 BF16 截点并列可能不同，另存阈值、严格高于阈值数量和并列数。

## 同协议比较

[VS0](../configs/vs0.json) 先在 dev1 前 8 件逐分数和索引核验 GPU，原模型与冻结 A1 分开。待检图 448²，输出给语言模型 16 或 64 个视觉token，分别是 256 的 6.25% 和 25%。正常参考单独池化到 16 个视觉token，不参与待检图排序。Transformers 4.49.0，BF16 SDPA。相同缓存额外保留第 8、24 块供 R69 使用，VisionSelector 只读 merger。原始位置和候选菜单不改。

VS1 在 dev1/2 比原模型与 A1 的 selector、wide、DIV、R69-1s、均值池化，并单列 Full 256。VS2 固定上述选点头，各路由从同一预热权重出发只更新 3.67M MLP，384 件 tune、48 步、每件三问。训练所得权重再交叉更换路由，复用同协议的 C1-wide 和 M2-mlp-wide。以同预算可见件定位、去空属性、实际三问和正常误报为主，分报原样、共享、专项、跨路由。小缺陷覆盖仅用于已完成预测的解释，不能把覆盖本身当作正确作答或成本优势。

## VS0 GPU 核验

2026-12-28 · local-measurement。四份 GPU 评估 [16 原模型](../results/runs/20261228T015048Z-gpu41-5f7b6d486af14e42b27f8d4526d2e659.json)、[16 共享](../results/runs/20261228T015048Z-gpu41-86088ec394a144ddb596c683dff81863.json)、[64 原模型](../results/runs/20261228T015048Z-gpu41-657afc05668648478beaab67d90846aa.json)、[64 共享](../results/runs/20261228T015048Z-gpu41-545cfee6e999453d815b868748211f13.json)通过。共 8 个不同工件，4 次核对各自 256 个 BF16 分数和两个预算的有序索引。逐件查 `official_check` 及实际长度，全部相符。原始输入及索引相同不排除截点并列。执行 smoke-passed，质量留给 [VS1](../configs/vs1.json)、[VS2](../configs/vs2.json) 与[选择核验](SELECTOR-AUDIT.md)。
