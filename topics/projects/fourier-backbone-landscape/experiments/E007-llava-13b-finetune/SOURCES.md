# 训练配方与 13B 权重来源

2026-12-10 在 gpu41 核对模型快照、源码和数据缓存。版本及路径见 [assets.lock.json](assets.lock.json)，训练集另见 [DATA.md](DATA.md)。

## 配方出处

- `primary-paper` · *Fourier Compressor: Frequency-Domain Visual Token Compression for Vision-Language Models*，ECCV 2026 正式出版（Springer，2026-09-09，pp.284–300）。实读 arXiv v3 §5.1，PDF pp.8–9/Table 2。两阶段始终压缩视觉特征；558k 对齐只训 projector，665k 指令训练更新 projector 与 LLM LoRA。两阶段 batch 256、AdamW、cosine、warmup 0.03；对齐 1 epoch、LR 1e-3；指令 2 epochs、LR 2e-4、projector LR 2e-5、LoRA 128/256。p.10/Table 3 的 13B Fourier 行只报告 144；固定版官方仓库的 Model Weights 表也只列出 13B-144。 [v3 原文](https://arxiv.org/pdf/2508.06038v3#page=9) · [出版记录](https://link.springer.com/chapter/10.1007/978-3-032-37035-8_16) · [官方权重表](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/README.md#model-weights)
- `primary-paper` · 同篇早期预印本 v1 题名 *Fourier-VLM: Compressing Vision Tokens in the Frequency Domain for Large Vision-Language Models*。§4.3 pp.5–6 明确两阶段均启用压缩，附录 A p.10/Table 6 与 v3 Table 2 的训练参数一致。v3 的 pp.13–15 是参考文献，训练表已移至正文。v1 报告 Ada6000/A100 工时，没有给出本次 13B/3090 两档的实测速率。 [v1 §4.3](https://arxiv.org/pdf/2508.06038v1#page=5) · [v1 附录 A](https://arxiv.org/pdf/2508.06038v1#page=10)
- 源码核查 · 序列上限 2048、Stage 1 的 plain 模板、Stage 2 的 v1 模板、pad 图像处理与按 modality length 分组都来自 LLaVA 脚本。上游 Stage 1 示例采用 ZeRO-2，Stage 2 示例只训一轮。E007 按目标硬件使用 ZeRO-3，Stage 2 轮数取 Fourier 论文。 [pretrain.sh](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/scripts/v1_5/pretrain.sh) · [finetune_lora.sh](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/scripts/v1_5/finetune_lora.sh)

## 同机模型快照

下表直接读取固定版本的 `config.json`、`tokenizer_config.json`、`special_tokens_map.json` 和权重索引；Fourier 分片逐个读取 safetensors 头。两者均为 40 层、宽 5120、词表 32000，CLIP 取倒数第二层 patch，经过 1024→5120→5120 的 GELU projector。 [Fourier 文件树](https://huggingface.co/whyisverysmart/Fourier-LLaVA-v1.5-13B-144/tree/afdc9c9e4fa12d31a00af2eda7ffb8467a3317fe) · [Vanilla 文件树](https://huggingface.co/liuhaotian/llava-v1.5-13b/tree/901a44b9113dea67b976e71f58d4e372cf9de81a)

| 字段 | 官方 Fourier-13B-144 | Vanilla-13B-576 |
|---|---|---|
| `_name_or_path` / `model_type` | `lmsys/vicuna-13b-v1.5` / `llava_llama` | `llava-v1.5-13b` / `llava` |
| 架构 / 配置内 Transformers 版本 | LlavaLlamaForCausalLM / 4.37.2 | LlavaLlamaForCausalLM / 4.31.0 |
| 权重 / dtype | 6 个 safetensors，全为 F16，索引 758 键，含 391 个 vision_tower 键和 4 个 projector 键 | 3 个 PyTorch bin，配置 float16，索引 407 键，另有 projector 文件 |
| tokenizer | LlamaTokenizer，legacy=false，右填充，pad=unk=0，BOS=1/EOS=2；自动加 BOS。tokenizer 文件限长 4096，模型内记录训练截长 2048 | 同一 SentencePiece 文件、相同 BOS/EOS 行为；tokenizer 配置限长 2048，pad 字段 null，special_tokens_map 指向 unk |
| 视觉设置 | 外置 `openai/clip-vit-large-patch14-336`，`flat`，`mm_projector_lr=2e-5`；配置无 reserve 字段 | 同一外置 CLIP，均禁用 image start/end 和 patch 占位词 |

在现有 Transformers 4.40.2 上用 CPU、离线 `AutoTokenizer.from_pretrained(..., use_fast=False)` 读取以上两份 tokenizer 和固定版 Vicuna tokenizer。Vicuna 的特殊词表与词表模型按同一 blob 复用本机文件。三者实际解析出的 pad 均为 `<unk>`/0；Vicuna 与 144 的实际限长均为 4096，Vanilla 为 2048。因此官方 merge 从 Vicuna 重新载入 tokenizer 即可保留 pad。

`workspace-inference` · 发布物是已合并权重；它不能恢复历史 LoRA adapter 或证明所用 Vicuna 修订。E007 的 Vicuna 修订是此次固定的可复现起点。官方 `find_all_linear_names` 对 nn.Linear 收集末级名字，跳过 mm_projector、vision_tower、vision_resampler，移除 lm_head。从纯 Vicuna 初始化时，PEFT 注入发生在创建视觉模块之前；按两份模型的 40 层布局，七类正好是 q/k/v/o_proj、gate/up/down_proj（40 × 7 = 280 个模块）。已逐类数过 144 索引。 [LLaVA train.py](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/train/train.py#L169-L182)

## 复用与下载

gpu41 本地已有 lock 中的 CLIP 与两个评测权重。E002 评测环境中已装 Fourier，`compress.py`、`dct.py` 和 `integrations/llava/monkey_patch.py` 的 Git blob 均与固定 commit 一致，原始归档在 `~/vtc-runs/fourier-llava/bootstrap-20261203T220955-TGO8hR/sources/`。同目录有 E002 版本的 lmms-eval 归档。评测清单 `~/vtc-assets/datasets/fourier-llava-snapshots.json` 指定 GQA testdev、ScienceQA-IMG test、OCRBench test、DocVQA validation 的 revision 与 parquet，逐条确认文件存在。 [官方 Fourier 实现](https://github.com/whyisverysmart/Fourier-Compressor/tree/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor)

Vicuna 已于 2026-12-10 获取：在 gpu41 按下述命令下载，9 个文件逐一通过 LFS SHA-256 或 Git blob ID 校验，合计 26,032,412,263 字节（24.245 GiB）；`sha256sum` 与 `git hash-object` 另行独立复核，结果一致（`local-measurement`，原始记录 `~/vtc-runs/E007/download-vicuna-20261210T084717Z/verification.txt`）。固定 commit 与三片 LFS SHA-256 来自 hf-mirror 模型 API，三片权重合计约 24.24 GiB；镜像出现过限流。命令在 E007 目录运行，下载按完整 SHA 固定并在本地校验；三片并发下载，失败或中断后原样重跑，按 `.incomplete` 断点续传。`HF_HUB_DISABLE_XET` 与 `OPENSSL_CONF` 是 gpu41 的 `~/vtc-envs/fourier-llava/env` 所需：其 Python 自带 OpenSSL 3.5.3，默认握手对 hf-mirror 与 `cas-bridge`、`cas-server`、`transfer.xethub.hf.co` 全部超时，[openssl-clienthello.cnf](openssl-clienthello.cnf) 将曲线组限制为经典曲线后恢复（仍为 TLS 1.3）；`hf_xet` 1.8.0 的 Rust 客户端不受该配置影响，对 `cas-server.xethub.hf.co` 的请求仍全部超时，因此关闭 Xet、改走普通 HTTP。 [Vicuna 文件树](https://huggingface.co/lmsys/vicuna-13b-v1.5/tree/c8327bf999adbd2efe2e75f6509fa01436100dc2)

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 OPENSSL_CONF="$PWD/openssl-clienthello.cnf" ~/vtc-envs/fourier-llava/env/bin/python - <<'PY'
import hashlib
import json
import pathlib
import subprocess
from huggingface_hub import snapshot_download

model = json.loads(pathlib.Path("assets.lock.json").read_text())["models"]["training_base"]
root = pathlib.Path(snapshot_download(
    model["repo"], revision=model["revision"],
    cache_dir=str(pathlib.Path("~/vtc-assets/cache/hf-hub").expanduser()),
    allow_patterns=list(model["lfs_sha256"]) + list(model["git_blob_sha1"]),
))
assert root.name == model["revision"]
for name, expected in model["lfs_sha256"].items():
    digest = hashlib.sha256()
    with (root / name).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    assert digest.hexdigest() == expected, name
for name, expected in model["git_blob_sha1"].items():
    assert subprocess.check_output(["git", "hash-object", root / name], text=True).strip() == expected, name
PY
```
