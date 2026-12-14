# E008 论文配方与模型来源

2026-12-11 · Tier 2 静态核查。模型与源码修订及校验值见 [models.lock.json](models.lock.json)。

## 论文配方

Huanyu Wang 等的 *Fourier Compressor: Frequency-Domain Visual Token Compression for Vision-Language Models* 已发表于 ECCV 2026，Springer 于 2026-09-09 上线，LNCS 17009，印刷 pp.284–300。下文训练与评测数字取公开的 arXiv v3（2026-05-18）。实读 v3 PDF §4.1–4.3、§5.1、§5.3、Tables 2/4 和 v1 HTML §4.3、附录 A/B。v3 PDF 共 15 页，参考文献始于 p.13 的结论之后，训练参数在正文。Springer 版只核了出版元数据。 [出版记录](https://link.springer.com/chapter/10.1007/978-3-032-37035-8_16) · [arXiv v3](https://arxiv.org/abs/2508.06038v3) · [v1 附录 A](https://arxiv.org/html/2508.06038v1#A1)

| 项目 | Fourier-Qwen（`primary-paper`） | 定位 |
|---|---|---|
| 初始化与数据 | Qwen-VL 系列继续微调，Qwen2.5 实验为 3B。LLaVA-NeXT 的 600k 单图对话 | v3 PDF pp.9、10，§5.1、§5.3；v1 HTML §4.3 |
| 插点和更新范围 | 原生 MLP merger 后接压缩。视觉编码器、merger 和语言模型均更新，无 LoRA | v3 PDF p.9 §5.1、Table 2 |
| 训练负载 | 2 epochs，表列 batch size 128；未列单卡 batch 或梯度累积 | v3 PDF p.9 Table 2 |
| 学习率 | 基础 LR 1e-6、MM LR 1e-5、Vision LR 1e-6。训练模块结合 §5.1 分别对应 LLM、merger 和视觉编码器 | v3 PDF p.9 Table 2 |
| 优化与调度 | AdamW、cosine、warmup ratio 0.03 | v3 PDF p.9 Table 2 |
| 训练分辨率 | 像素范围 200704–1806336，即原生 merger 后每图名义 256–2304 槽对应的像素范围 | v1 HTML §4.3、附录 A/Table 6；v3 p.11 Table 4 明示评测范围 |

[v3 §5.1/Table 2](https://arxiv.org/pdf/2508.06038v3#page=9) · [v3 §5.3/Table 4](https://arxiv.org/pdf/2508.06038v3#page=11) · [v1 §4.3](https://arxiv.org/html/2508.06038v1#S4.SS3) · [v1 附录 A/Table 6](https://arxiv.org/html/2508.06038v1#A1)

查阅的训练段落、固定代码树和模型卡未给出 600k 的发布仓/修订/样本 ID、抽筛和去重规则、初始化完整修订、训练模板与 mask、序列截断与 packing、种子和样本顺序、AdamW 的 betas/epsilon/weight decay、梯度裁剪、精度、分布式配置、Qwen 训练硬件/工时或具体训练启动命令。模型配置的上下文容量及 tokenizer 的限长字段属于发布物元数据，历史训练截长仍待证。数据候选与本地训练选择由实验计划登记。 [v3 §5.1](https://arxiv.org/pdf/2508.06038v3#page=9) · [v1 附录 A](https://arxiv.org/html/2508.06038v1#A1) · [固定仓文件树](https://github.com/whyisverysmart/Fourier-Compressor/tree/3e30ffa8dd24fde54f1326cacf217529344f6a16)

## Table 4 参照

下表按 v3 PDF p.11 Table 4 原值登记（`primary-paper`）。`#I` 是进入 LLM 的每图视觉 token 均值，论文该比较报告减少 57.3%。`Avg.` 的归一化与权重未公开。v3 §5.1 将 TextVQA、MMBench 指向 LLaVA-v1.5 评测脚本，Table 4 caption 则把各模型统称为 lmms-eval 评估。论文未固定逐任务评测器提交、实际数据修订、提示与解码参数。逐指标对照采用 E001 的可审计配置并显式登记差异。 [v3 §5.1](https://arxiv.org/pdf/2508.06038v3#page=9) · [v3 Table 4](https://arxiv.org/pdf/2508.06038v3#page=11) · [E001 评测版本审计](../E001-qwen-fourier-reproduction/EVAL-VERSION-AUDIT.md)

| Qwen2.5-VL-3B | #I | Avg. | MME | TextVQA | POPE | RWQA | MMB | MMStar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 553 | 71.1 | 2138.3 | 77.6 | 87.2 | 59.6 | 77.8 | 56.2 |
| Fourier | 236 | 72.6 | 2110.8 | 76.1 | 87.8 | 64.3 | 76.8 | 55.3 |

`workspace-inference` · 论文对照同时改变了压缩和继续训练。把相同训练数据、更新模块、优化步数及评价协议锁到 dense 与 Fourier 两臂，才可估计启用压缩的差异。官方 Fourier 成品用于外部参照，发布权重与论文 Table 4 训练/评测记录的逐项关联尚未公开。 [v3 Tables 2/4](https://arxiv.org/pdf/2508.06038v3#page=9) · [固定权重卡](https://huggingface.co/whyisverysmart/Fourier-Qwen2.5-VL-3B-0.67)

## 官方实现

Fourier Compressor 固定提交为 `3e30ffa8dd24fde54f1326cacf217529344f6a16`。按该提交递归文件树取得源码并复算 Git blob SHA-1。固定树提供单图推理、接入辅助函数与 source-edit 说明。训练 launcher、训练数据配方与批量基准入口未在该文件树中找到。 [固定提交](https://github.com/whyisverysmart/Fourier-Compressor/commit/3e30ffa8dd24fde54f1326cacf217529344f6a16) · [固定文件树 API](https://api.github.com/repos/whyisverysmart/Fourier-Compressor/git/trees/3e30ffa8dd24fde54f1326cacf217529344f6a16?recursive=1)

- `compress.py::compress` 接收 FP16/BF16，转 FP32 做正交 2D DCT，切左上低频块，在较小网格做 iDCT 并恢复输入 dtype。 `dct.py::dct/idct/dct2/idct2` 分别使用 FFT/IFFT 及两轴变换。 [compress](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/compress.py#L7-L53) · [dct](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/dct.py)
- `qwen2_5.py::apply_to_qwen2_5_vl` 转发到 `monkey_patch.py::apply_to_qwen_vl`。模型先走原生 `visual.forward`，`helpers.py::compress_visual_output` 再压缩 merger 输出。在原始 patch 网格 `(T,H,W)` 上，令 `h=H//2`、`w=W//2`、`ratio=2/3`，压缩后每项槽数为 `T*max(int(h*ratio),1)*max(int(w*ratio),1)`。官方 helper 原地写回两个新轴的两倍，供下游位置计算。模型卡的 0.67 是档位标签，55.6% 是忽略取整的名义减少量。 [接入](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/qwen_vl/monkey_patch.py#L36-L61) · [网格](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/qwen_vl/helpers.py#L6-L91)
- `processor_patch.py::compressed_placeholder_count/patch_processor` 以同一规则展开图像占位符，并替换 processor 类的 `__call__`。训练侧需同步 labels、attention mask 和 M-RoPE，并在 processor 类被修改时隔离不同臂。官方补丁原地改变网格，训练实现复用输入或做梯度重算时需验证原始网格仍可用。 [占位实现](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/qwen_vl/processor_patch.py#L5-L116)
- `examples/infer_qwen2_5_vl.py::main` 默认是 vanilla 模型、BF16、`ratio=2/3`、`min_pixels=200704`、`max_pixels=1806336`、greedy、最多 64 个新 token。官方仓的 Qwen 接入说明指定 Transformers 4.51.3。运行作者成品须显式传入其固定快照，并启用对应压缩路径。 [单图入口](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/examples/infer_qwen2_5_vl.py#L9-L70) · [接入说明](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/README.md#installation)

## 模型修订与配置

两个公开固定修订各有两片 safetensors 和权重索引。镜像 API 的 `sha`、文件名、文件字节数、Git blob SHA-1 和分片 LFS SHA-256 与 E001 锁逐项一致。两份快照的锁定文件大小分别约 7.52 GB、7.51 GB，直接取文件清单合计。 [Vanilla 固定树](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3) · [Fourier 固定提交](https://huggingface.co/whyisverysmart/Fourier-Qwen2.5-VL-3B-0.67/commit/efa34af7f4a8a63503d700e5e8595235960f8a67) · [E001 资产锁](../E001-qwen-fourier-reproduction/assets.json)

`local-measurement` · 在 gpu39 复用两份本地快照，从磁盘复算 19 个普通文件的 Git blob SHA-1 与四片权重的 SHA-256，23 文件大小和散列均匹配。四片 safetensors 的头均为 BF16；每片键集合与各自索引一致，两模型索引共用同一个 824 键集合，各自张量载荷为 7,509,245,952 字节。命令为 `ionice -c3 nice -n 10 python3 verify_models.py`，脚本、检查时的锁副本与原始输出 `checksums.txt` 均位于 gpu39 的 `~/vtc-runs/E008/model-assets-20261211-wcJhCv/`。路径与输出 SHA-256 见 [模型资产锁](models.lock.json)。

| 字段 | Vanilla 初始化 `66285546d2b821cf421d4f5eb2576359d3770cd3` | 官方 Fourier 参照 `efa34af7f4a8a63503d700e5e8595235960f8a67` |
|---|---|---|
| 模型配置 | `Qwen2_5_VLForConditionalGeneration`，BF16，LLM 36 层、宽 2048，视觉塔 32 层、宽 1280，patch 14、merge 2。配置中的 Transformers 4.41.2 | 上述结构和精度字段相同。配置中的 Transformers 4.51.3，`mrope_section=[16,24,24]` 与 Vanilla 一致，两者的 rope 类型序列化不同 |
| Processor 原始像素默认 | 3136–12845056 | 200704–1806336 |
| Tokenizer 文件 | `Qwen2Tokenizer`，`model_max_length=131072`，含 `tokenizer.json`、`vocab.json`、`merges.txt` | `Qwen2Tokenizer`，`model_max_length=8192`、右填充，由 `vocab.json`、`merges.txt` 及 `added_tokens.json` 和 `special_tokens_map.json` 提供，多份 blob 与 Vanilla 不同 |
| 模板与占位 | `chat_template.json` 两臂同一 blob，图像占位 151655、视频占位 151656 | 模型配置的占位 ID 相同，DCT 档位由接入代码选定 |
| 生成配置文件 | 记录 EOS [151645,151643]、pad 151643、sampling=true、temperature 1e-6、repetition penalty 1.05，保存版本 4.49.0 | 同组生成字段，另记录 flash_attention_2，保存版本 4.51.3。实际评测设置由实验命令固定 |

Fourier 的公开页面显示上述配置文件来自上传权重的父提交 `7bfee6b`，固定提交 `efa34af…` 的改动仅涉及 README，固定 revision API 给出了各文件 blob。Vanilla 权重附 Qwen Research License Agreement，Fourier 权重卡列 Apache-2.0。 [Vanilla 配置](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/config.json) · [Vanilla processor](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/preprocessor_config.json) · [Vanilla tokenizer](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/tokenizer_config.json) · [Vanilla generation](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/generation_config.json) · [Vanilla 许可](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/LICENSE) · [Fourier 配置](https://huggingface.co/whyisverysmart/Fourier-Qwen2.5-VL-3B-0.67/blob/main/config.json) · [Fourier processor](https://huggingface.co/whyisverysmart/Fourier-Qwen2.5-VL-3B-0.67/blob/main/preprocessor_config.json) · [Fourier tokenizer](https://huggingface.co/whyisverysmart/Fourier-Qwen2.5-VL-3B-0.67/blob/main/tokenizer_config.json) · [Fourier generation](https://huggingface.co/whyisverysmart/Fourier-Qwen2.5-VL-3B-0.67/blob/main/generation_config.json)

`local-measurement` · gpu39 CPU 离线加载两份 config、processor、fast/slow tokenizer 与 generation config。Transformers 4.51.3 将两份 M-RoPE 配置解析为相同字段和值。Tokenizers 0.21.4 下全部 151665 个词到 ID 的映射一致，151387 条 BPE 合并规则及顺序一致，Fourier 的合并表多版本首行。多轮单图模板的展开文本一致。七条探针涵盖中英文、Unicode、OCR 式数字与空白、视觉占位和多轮模板，fast ID 与 offset、slow ID 均逐样本一致。显式给两臂相同像素界限后，三张小图、方图及大图探针的输入 patch 网格与预处理张量逐元素一致。Vanilla 的 `from_pretrained` 覆写有效像素界限后，保存用的 `size` 仍保留原始值，E008 训练入口同步该字段。在 gpu39 加载 `~/vtc-runs/E008/prescreen-20261211/env.sh` 后执行 `CUDA_VISIBLE_DEVICES="" python compare_tokenizers.py`。脚本与原始输出 `tokenizers.txt` 位于同一审计目录，输出 SHA-256 见 [模型资产锁](models.lock.json)。

| 范围 | Literature | Code | Resources | E008 execution / latest |
|---|---|---|---|---|
| 官方 Fourier 核心与成品 | `partial`，实读范围见上 | `core-path-verified`，仅固定版推理及张量/网格/占位链 | 模型文件已在 gpu39 校验，整套训练与评测资源见 PLAN | 模型文件与 CPU 配置检查通过 |
| Vanilla 权重 | `partial`，实读配置和 Table 4 相关段落 | 本文限模型文件配置 | 模型文件已在 gpu39 校验，整套训练与评测资源见 PLAN | 模型文件与 CPU 配置检查通过 |
