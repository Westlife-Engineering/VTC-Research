# E001 VisionSelector 冻结宿主移植

本次 Tier 3 在 gpu41 核对发布权重及宿主兼容性。组件里程碑为 `smoke-passed`，最近一次冒烟为 `passed`。验证覆盖视觉塔、打分、选格和位置，完整回答质量与端到端时延由 E001 主试验测量。

## 来源与实现

- VisionSelector，ACM MM 2026 作者稿 arXiv v2，PDF pp.3–4 §3.2 与 p.13 式 18。官方 `TransformerScorer.forward` 用 BF16 Q/K 投影计算两两积，再对键维取均值。发布视觉路径在 merger 后恢复原顺序，按分数做硬 Top-K，恢复行索引升序，并额外计算 64 次二分的软分支。作者稿 §3.3 和附录 D 的推理描述列硬 Top-K。发布代码在硬选之后仍写入软分数，调用方取硬选行、索引和原行数。[论文 v2](https://arxiv.org/pdf/2510.16598v2#page=3) · [打分源码](https://github.com/JulietChoo/VisionSelector/blob/0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1/qwen-evaluation/token_compression/selector_scorer.py#L34) · [视觉 forward](https://github.com/JulietChoo/VisionSelector/blob/0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1/qwen-evaluation/token_compression/selector_model.py#L179) · [软 Top-K](https://github.com/JulietChoo/VisionSelector/blob/0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1/qwen-evaluation/token_compression/selector_model.py#L56)
- gpu41 本地工作记录始于 `e134d5a36eb3094c20bc043b3af45f14cab5c408`，分支 `codex/efficient-industrial-vtc-gpu41`。官方代码保持 GitHub 提交 `0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1`。发布权重 `14fcfd71d53b56024efe0d4caf8f261c77ab1dd3` 的四个 `visual.importance_scorer` 张量全部来自首分片。直连 Hugging Face 超时后，采用报告同一 revision 的镜像，按 LFS SHA-256 校验完整下载。共四个 BF16 张量，Q/K 权重各 `[1792, 3584]`，偏置各 `[1792]`。访问于 2026-12-20（北京时间）。[官方权重索引](https://huggingface.co/JulietChoo/VisionSelector-Qwen2.5-VL-7B/blob/14fcfd71d53b56024efe0d4caf8f261c77ab1dd3/model.safetensors.index.json) · [首分片](https://huggingface.co/JulietChoo/VisionSelector-Qwen2.5-VL-7B/blob/14fcfd71d53b56024efe0d4caf8f261c77ab1dd3/model-00001-of-00004.safetensors)
- 宿主继续用 Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5`。按旧资产锁重新校验承载视觉权重的宿主分片、权重索引、模型及预处理配置。两份视觉塔共有的 390 个张量全部逐字节相同，两侧视觉塔键集合一致，预处理 JSON 逐字节相同。以上为本机数据，语言生成沿用 E001 宿主。[宿主版本](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5) · [宿主资产锁](../../../../industrial-visual-routing/experiments/E003-industrial-quality/results/assets.lock.json)

从 E001 目录加载模块。逐图传入视觉塔返回的 BF16 `[N, 3584]` merger 行。调用者应先按图分开参考与查询，分别算分。K 用 E001 的逐图取整规则，主路径沿用官方 `torch.topk` 的并列处理和升序坐标。硬选索引交给调用方收紧视觉行及相同位置的 M-RoPE。默认对严格压缩执行原 64 次二分，预算覆盖全部行时直接返回全行。与发布实现的预算、软分支状态和后端差异应按冻结宿主移植记账。

```python
from visionselector import load

head = load(checkpoint_path, device)
scores = head.scores(merger_rows)
indices = head.select_scores(scores, k, include_soft_branch=True)
```

`head.select(merger_rows, k)` 可直接取主路径索引。`implementation="matrix"` 关闭软分支，保留相同矩阵打分。`implementation="mean_key"` 先求平均键，再作点积，同时关闭软分支。两项用于消融。

## 本机冒烟

gpu41 GPU 7（RTX 3090）独立运行视觉塔，Torch 2.4.1+cu121、Transformers 4.49.0、BF16 SDPA、TF32 关闭。合成输入为两张 RGB 图，另有固定种子的合并后行。测试调用固定提交的打分函数、软阈值函数和视觉 forward，在相同输入下核对处理器数值、merger 原序、硬选行、软分支和 M-RoPE。CPU 和 CUDA 的矩阵分数、同预算硬选索引及软概率均与各自设备上的官方函数逐值一致。矩阵关闭软分支后，全部冒烟选集相同。

| GPU 合成 RGB | 处理器网格 T×H×W | merger 行 N | E001 K（1/3，1/8） | 发布向下取整 K |
| --- | --- | ---: | --- | --- |
| 672×672 | 1×48×48 | 576 | 192，72 | 192，72 |
| 340×532 | 1×24×38 | 228 | 76，29 | 76，28 |

本机测到均值键消融在 GPU 的六个样本预算组合中保持同一选集，两个 RGB 输入的最大分数绝对差均为 0.03125。CPU 合成行在 K=192 的并列边界有 1 行被替换，K=72 不变。后续若比较均值键，应保留逐图选集及答案差异。

GPU 冒烟进程耗时 11.96 秒，峰值 allocated 1,842,370,048 B。进程前后的两次快照均记录 1 MiB 和 0% 利用率，采样仅见本次 GPU 计算 PID。路径占用约 5.03 GB，主要是发布首分片。MMAD 本地只做文件查验，看到标注、说明及主轨四源的归档和图像目录。

## 证据与复验

gpu41 的证据根为 `/home/zengzx/vtc-runs/efficient-industrial-vtc/visionselector/`。原分片 `model-00001-of-00004.safetensors` 为 4,993,941,032 B，SHA-256 `4adecadd7a21f2dd48972685ceb313d472655b8b417bc629c694e22f6bb09103`。提取文件 `visionselector-7b-head.safetensors` 为 25,697,712 B，SHA-256 `e6277802d7b5f533ac869a1416bfaf8c9809fe0610147057a58fb4a4ff279c7e`。

原始记录包括 `endpoints.log`、`download-shard1.log`、`source-attestation.log`、`asset-check.json`、`smoke-cpu.json`、`smoke-gpu7.json`、GPU 占用快照与 `pip-freeze.txt`。`asset-check.json` 列出四个打分张量与两份视觉塔的逐张量哈希。冒烟 JSON 保存输入、分数、选集和压缩后位置指纹。

从该工作树根目录，在 gpu41 使用现有权重和环境复验。GPU 命令须在 GPU 7 空闲时运行，UUID 对应本次设备。

```bash
run="$HOME/vtc-runs/efficient-industrial-vtc/visionselector"
host="$HOME/vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct"
lock=topics/projects/industrial-visual-routing/experiments/E003-industrial-quality/results/assets.lock.json
py="$HOME/vtc-envs/block-local-official/s2prune/bin/python"
export PYTHONPATH=topics/projects/efficient-industrial-vtc/experiments/E001-lightweight-routing
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

CUDA_VISIBLE_DEVICES='' "$py" -B -m visionselector.prepare --assets "$run" --host "$host" --host-lock "$lock"
CUDA_VISIBLE_DEVICES='' "$py" -B -m visionselector.smoke --assets "$run"
CUDA_VISIBLE_DEVICES=GPU-3393c1d2-8347-32b3-7ef9-e81bbf8a0192 "$py" -B -m visionselector.smoke --assets "$run" --host "$host" --device cuda:0
```
