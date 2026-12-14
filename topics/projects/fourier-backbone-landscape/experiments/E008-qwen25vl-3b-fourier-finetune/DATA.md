# E008 续训数据

## 主方案与证据

`primary-paper`。Fourier Compressor（ECCV 2026 Spotlight）使用约 600,000 条 LLaVA-NeXT 单图对话对 Qwen-VL 续训。arXiv v3 PDF 第 9 页 §5.1 与表 2 给出数据来源、近似数量和 2 个 epoch。v2 PDF 第 6 页 §4.3 与第 10 页表 6 也给出同样的数据来源与数量。已查作者仓库的公开目录和 README，以及 3B 权重卡，未定位到逐条训练清单、数据 revision 或筛选规则。E008 冻结公开原始数据的版本，作者训练行的交集仍未知。 [arXiv v3](https://arxiv.org/pdf/2508.06038v3#page=9) · [arXiv v2](https://arxiv.org/pdf/2508.06038v2#page=6) · [作者仓库](https://github.com/whyisverysmart/Fourier-Compressor/tree/3e30ffa8dd24fde54f1326cacf217529344f6a16) · [3B 权重卡](https://huggingface.co/whyisverysmart/Fourier-Qwen2.5-VL-3B-0.67/blob/efa34af7f4a8a63503d700e5e8595235960f8a67/README.md)

发布方元数据，访问日期 2026-12-11。锁定 `lmms-lab/LLaVA-NeXT-Data@c8aef391ce214167c4ebc7f06bc05a50dee2e75f` 的 `train`，原始格式为一份标注和 11 个配套图像包。发行卡的默认 `data/train-*` 配置记录 779,289 行，并说明约 15,000 条用户数据因许可及政策未公开。发行卡描述 DocVQA、SynDog-EN、ChartQA、DVQA、AI2D 等图文构成，这些来源影响 OCR 和文档类评测的解释。评测只读取冻结的评测 split。使用同名源任务时，分开记录训练来源和评测图像 ID 的交集核查，未核查时保留重叠未知。 [固定版数据卡](https://huggingface.co/datasets/lmms-lab/LLaVA-NeXT-Data/blob/c8aef391ce214167c4ebc7f06bc05a50dee2e75f/README.md#dataset-description) · [原始格式目录](https://huggingface.co/datasets/lmms-lab/LLaVA-NeXT-Data/tree/c8aef391ce214167c4ebc7f06bc05a50dee2e75f/llava_next_raw_format)

实验协议。读取完整发布标注，恰好有一个图像路径且未引用视频的对话全部进入训练。其他行按纯文本、多图、视频计数。保留原顺序与重复出现的图像，每行保留原 `source_id`，以从 0 开始的源行号作为唯一 `id`。保留每轮问答文本与顺序，规范单图占位符至一个，优先保留最早的人类消息标记，无标记时加在第一条人类消息，额外的人类消息占位符去掉并计数。助手或系统消息中发现图像标记，或其他无法解析、无法解码的输入，均使验收失败。全量至少应产生 600,000 条单图对话。gpu41 实测原始格式的 738,590 条单图全部保留。三个训练档及任何匹配续训对照读取同一份清单与图像树。

## 传输与磁盘

| 数据源 | 锁定下载字节 | 磁盘与路径 |
| --- | ---: | --- |
| LLaVA-NeXT 主方案 | 54,173,131,069（50.45 GiB），含 844,510,658 B 标注。最大临时单包 5,297,225,303 B（4.93 GiB） | `~/vtc-assets/training/e008/next`。逐个归档解包，写入并核对解包凭证后释放临时归档。 |
| LLaVA-1.5 665K 备选 | 73,104,046,043（68.08 GiB）基础数据。OCR 补充包 8,943,548,609 B，含补充包合计 82,047,594,652 B（76.41 GiB） | 复用 gpu41 上 E007 已验收数据的路径。E007 报告已解包 70 GiB，另留空间写 E008 清单。重新建库见 E007 的数据流程。 |

`local-measurement`，2026-12-11。gpu39 经 `hf-mirror.com` 验证了 12 个主方案对象和 7 个 665K 备选对象。请求 `Range: bytes=0-65535` 与 `Accept-Encoding: identity`，匹配 206 和精确的 `Content-Range` 后每次最多读取 65,536 B。主方案前缀均与第一次探测的 SHA-256 一致。带计时的复探包括跳转、前缀传输和解析，成功请求耗时约 1.5–2.1 秒，其中多次响应来自缓存，可用于比较可达性。整包吞吐尚未测量。直连 `huggingface.co` 抽查两对象均在约 24 秒后超时。早前对镜像另发一次 16 KiB 标注请求收到 429，未读取对象正文。主发布方的 JSON 与首包指针的完整文件 SHA-256 与镜像版本 API 一致，整文件哈希与归档覆盖仍须在落盘后复验。 [定时复探原始记录](results/data-range-probe-gpu39.ndjson) · [data.lock.json](data.lock.json) · [标注文件指针](https://huggingface.co/datasets/lmms-lab/LLaVA-NeXT-Data/blob/main/llava_next_raw_format/llava_next_raw_format_processed.json#xet-pointer-details) · [首包文件指针](https://huggingface.co/datasets/lmms-lab/LLaVA-NeXT-Data/blob/main/llava_next_raw_format/llava_next_raw_format_images_1.tar.gz#xet-pointer-details) · [固定版本 API](https://hf-mirror.com/api/datasets/lmms-lab/LLaVA-NeXT-Data/revision/c8aef391ce214167c4ebc7f06bc05a50dee2e75f?blobs=true)

## 全生命周期磁盘账本

`local-measurement`，gpu39 2026-12-11 23:21:48 +08:00。目标 `/home` 已用 5,604,667,707,392 B，可用 **46,402,719,744 B（43.22 GiB）**。`du -s -B1` 显示 W0 初始化约 7.00 GiB，W1 官方参照约 7.00 GiB，E008 现有训练环境约 0.75 GiB，E008 已有运行记录约 46 MiB。工作区共享的 datasets 目录约 9.05 GiB。上述资产已占用的字节已反映在可用量中。同一卷当时未发现 E008 主训练数据目录，三个正式出口和续训断点均按新增项预算。gpu41 E008 实测账本见本文末节。

`estimate`。一个 16-bit 参数 payload `W = 7,509,245,952 B ≈ 7 GiB`，包含训练中三个档都持有的同数量参数。一个可恢复 ZeRO-3 断点按全参数 FP32 master 权重、Adam 一阶与二阶状态各 `2W`，再计一份分片 16-bit 模型 `W`，得到 `7W ≈ 49 GiB`。Trainer 的 `save_model` 还可能在同一个断点目录另外写一份聚合 HF 权重，保守计单断点 `C = 8W ≈ 56 GiB`。这两个估计按全部 rank 的文件总和计，另有目录、分片 padding、配置、tokenizer、scheduler、RNG 和日志。CPU 优化器 offload 的状态同样进入断点，实际持久化量通过第一次可恢复保存测定。 `save_total_limit=2` 在新断点完成写入后轮转，写入期间可能并存三份。导出先写同卷暂存目录再重命名，正常路径只有一份新导出。 [Transformers v4.51.3 的保存与轮转](https://github.com/huggingface/transformers/blob/5f4ecf2d9f867a1255131d2461d75793c0cf1db2/src/transformers/trainer.py#L2910-L2955) · [聚合保存分支](https://github.com/huggingface/transformers/blob/5f4ecf2d9f867a1255131d2461d75793c0cf1db2/src/transformers/trainer.py#L3554-L3569) · [DeepSpeed 断点](https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html#zero-checkpoint-fp32-weights-recovery)

| 阶段 | 新增盘位估计 | 与其他阶段的关系 |
| --- | ---: | --- |
| 主数据下载、解包与验收 | **90 GiB 数据预算** | 49.67 GiB 图像归档逐包处理，压缩图像与小文件分配开销粗估展开 60–78 GiB。另计约 5 GiB 单个归档和 2–4 GiB 标注、清单及凭证。等首包实测后修订。 |
| 某档正常训练 | `2C`，另有已验收上档导出，每份 `W` | 每次只训练一档。进入下一档前，已完成档的导出完成加载/等价性验收，其用于恢复的断点才进入授权清理范围。 |
| 第三档写新断点、轮转前 | `3C + 2W ≈ 182 GiB` | 前两档仅留两个已验收导出，当前档三份断点瞬时共存。 |
| 第三档结束写导出 | `2C + 3W ≈ 133 GiB` | 当前档断点轮转完成，三档的导出总占约 21 GiB，含一个当前档待验收导出。 |
| 全部验收完成 | `3W ≈ 21 GiB` | 账本默认经授权后只长期保留三个导出与轻量证据。最后一个可恢复断点持续保留至本档验收，默认不会与下一档共存。 |

始终预留 **15 GiB 可用空间底线**。主数据阶段要求至少约 **105 GiB** 可用，按上面的 gpu39 快照尚需释放 **约 62 GiB**。在数据与 run 使用同一卷、按 90 GiB 数据预算、逐档训练且旧档断点获准清理的情形，公式为 `90 + 182 + 15 ≈ 287 GiB` 可用，按当前快照正式全程尚需释放 **约 244 GiB**。启动规划取 **约 290 GiB** 可用（释放约 **247 GiB**），由约 3 GiB 余裕覆盖小文件、配置和日志，实际增量超过余裕时上调。该值使用了含数据下载的 90 GiB 预算作为训练期保守上界。解包后可用实测数据占盘替换这个上界，不重复计入已经存在的字节。新卷缺少 W0/W1 时另加各自约 7 GiB，并按实际情况加入环境、评测缓存和输出。若上一档的最后一个可恢复断点跨档留在同一卷，每份另加 `C ≈ 56 GiB`，例如只跨档保留一份时全程约 **343 GiB**，两份约 **399 GiB**，均在小文件额外余裕之前。落盘时未获授权清理的中断断点和临时导出按实际占盘另计。

准备脚本一次读取完整 JSON，CPU 内存需求待现场测量。在开始首包、第一轮保存、导出和切档前后分别记录可用量与对象占盘。另在首次轮转窗口定期记录 `df -B1` 的最小可用量，逐个保存节点的快照可能漏掉写入与轮转之间的高点。分卷时分别保留各相关卷的空间底线，按各卷已有数据与未来增量进行核算。以下只读命令与训练阶段路径一起保存至 run 证据。

```bash
e008_data="$HOME/vtc-assets/training/e008/next"
e008_runs="$HOME/vtc-runs/E008/official-calibration"
date -Iseconds
df -B1 "$HOME"
df -Pi "$HOME"
for path in "$e008_data" "$e008_data/downloads" "$e008_runs" \
  "$e008_runs"/*/checkpoint-* "$e008_runs"/*/.export-step-* "$e008_runs"/*/export; do
  if [ -e "$path" ]; then
    df -B1 "$path"
    du -s -B1 "$path"
  fi
done
```

## 全量落盘与 PIL 验收

执行前按授权在目标卷运行 `df -B1`。主方案下载器可替换，保留锁定文件大小与 SHA-256。运行需 Python 3.10+、Pillow 和 curl。

```bash
e008_data="$HOME/vtc-assets/training/e008/next"
python prepare_data.py stage-primary --data-root "$e008_data" --workers 8
du -s -B1 "$e008_data"
```

`stage-primary` 保留校验通过的同版标注、解包后的图像和各包 SHA-256 / 成员 SHA-256 凭证。重跑从凭证和下载断点恢复。已通过外部工具放入同名归档的情况可直接离线运行 `verify-primary`，置于 `$e008_data/downloads/`，标注置于 `$e008_data/`。离线模式同样验证文件与解包，逐包释放此暂存区的归档。对全部引用图检查相对路径、完整图像解码和 RGB 转换，并核对主方案每张图的成员哈希。门槛为源标注总行数固定、单图数达标、所有引用图可读、任何 SHA-256 不一致数为零、格式错误数为零。

训练同时接受 `$e008_data/train.jsonl`、`$e008_data/images/` 和 `$e008_data/acceptance.json`。每条 JSONL 含 `id`、`source_id`、相对图像路径 `image`、`conversations`。验收记录包含清单 SHA-256、数据锁 SHA-256、类别行数、出自每个图源的行数、唯一图像数与失败示例。将轻量 `acceptance.json`、实际命令及 `du` 写入运行证据。较大的清单和归档成员凭证留在资产目录，Run 记录保存其路径和哈希。

2026-12-11 在 gpu39 用 Python 3.10.18 与 Pillow 12.3.0 对 4 行、2 张合成图测试了归档解包、凭证重试、重复来源 ID、分类和单图占位符。篡改图像与越界归档路径均触发拒绝。公开实包的行数对齐、图像解码与训练 tokenizer 长度核查仍待执行。

## 665K 备选

只有在另行锁定数据协议后使用。作者版标注为 `liuhaotian/LLaVA-Instruct-150K@011f884bcf152693aca1d531d067f31e748bea02`，配套使用 `sanaka87` 五个图像包与已经记录的 `kaiyuyue` OCR-VQA 修复。E007 验收记录测得 665,298 行、40,688 条纯文本、349,034 张唯一图像，12,918 张 OCR-VQA 补齐记录在 `.e007-download/ocr-fallback-provenance.jsonl`。该路径预计形成 624,610 条单图对话，E008 复验时要求这一数目和全部唯一图像数吻合。备选数据体量与 600K 接近，但图源构成与 LLaVA-NeXT 不同，须将其作为单独的比较配置。 [665K 作者发布](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/tree/011f884bcf152693aca1d531d067f31e748bea02) · [E007 数据证据](../E007-llava-13b-finetune/DATA.md)

```bash
python prepare_data.py verify-e007-665k \
  --e007-root "$HOME/vtc-assets/training/playground/data" \
  --data-root "$HOME/vtc-assets/training/e008/665k" --workers 8
```

主方案和备选由同一个 `write_manifest()` 执行单图筛选、顺序保留和占位符处理。备选另外要求 E007 四个类别行数、五个图源的唯一图像数均吻合。备选分支从 E007 只读已验收标注和图像，记录 `stage2.ready`、`stage2.pil.json` 和 OCR 补图记录的 SHA-256，重验作者标注 SHA-256 与全量 PIL。现有图像字节的旧归档校验沿用 E007 现场证据。gpu39 未挂载这套 E007 图像树，从该工作区访问 gpu41 时 SSH 未过已知主机密钥校验，备选现地全量复验仍待执行。

工业诊断与正式续训使用独立输入根目录和入口。主方案清单只能从锁定标注与图像包凭证生成，训练入口只接受标注为 `primary` 的验收报告，校验输入清单及数据锁 SHA-256，并要求图像根目录与报告一致。665K 使用独立清单及 `fallback_e007_665k` 验收标记。工业数据无需传入上述准备或正式训练入口，也不参与 600K 门槛。

2026-12-11 本地用 3 条合成标注检查两个分支，生成了 SHA-256 一致的清单。加入另一图源的可解码合成图后，备选的行数仍吻合，图源验收失败。以 E007 子目录作为输出根时，命令在写入前退出。19 条成功 Range 记录逐条复核了范围、总长、前缀 SHA-256 和归档首成员。

`local-measurement`，2026-12-12。对主标注固定对象的首 65,536 字节复核锁定 prefix SHA-256，提取其中 46 条完整行；`write_manifest` 保留 46 条 COCO 单图对话，格式错误为零，输出 SHA-256 `d718a5ad57a81451fbad7011aee96961cdde7c0696039a779b93a17ec67fd5ed`。最后一条不完整记录未参与前缀测试。这里只核了公开格式和转换行为，完整发布版来源组成与总行数验收仍待全量落盘。证据在 gpu39 的 `~/vtc-runs/E008/prescreen-20261211/annotation-prefix-check.json`。

完整数据验收后，[audit_overlap.py](audit_overlap.py) 将四个通用校准 split 按已锁分片和源图顺序读取，对全部训练清单中的唯一图像比较尺寸与解码 RGB 字节 SHA-256，输出对应训练路径、来源行标识、评测 doc_id 和源图组。训练与评测共用原图但有损重编码或裁剪会避开精确匹配，须按来源 ID 补核。脚本已在两种不同编码的同图、相同像素数但尺寸不同的图和重复训练引用上做合成检查。四库全量交集尚未完成；[训练计划](PLAN.md) 将 overlap.json 的训练清单指纹和四库分母作为阶段 2 的放行条件。

## gpu41 全量数据与磁盘实测（2026-12-12）

`local-measurement`。锁定 raw JSON 的 844,510,658 B 与 SHA-256 `2feb5f5a24b5b80f2833153ce5ab160c935f355e639aec6c2e621be5b08b2efe` 一致。按顶层数组逐项解码和独立全量解析均得 738,590 条，全部为单图，格式错误为 0。此前预期的 779,289 来自发行卡的 `data/train-*` 默认配置。首次数据流程沿用了该值，在解包后因行数门槛退出；将锁文件的预期行数修正为同一 raw 对象的实数后，`prepare_data.py verify-primary --workers 8` 通过。对象 revision、标注和 11 个归档的大小、哈希与 600,000 行门槛沿用原锁。原锁、发行卡、两种计数及首次退出见 `~/vtc-runs/E008/gpu41-migration-20261211T174455Z-ac56a43a-3c6b-42e5-a150-b25c5d47134d`。 [固定版数据卡](https://huggingface.co/datasets/lmms-lab/LLaVA-NeXT-Data/blob/c8aef391ce214167c4ebc7f06bc05a50dee2e75f/README.md)

全部 11 个包通过 SHA-256、解包并释放临时归档。436,445 张引用图与归档凭证的唯一图像集合一致，PIL 解码及 RGB 转换全部通过，损坏、缺图、缺失凭证和成员哈希不符均为 0。数据目录实占 **56,648,929,280 B（52.76 GiB）**。清单 SHA-256 为 `d9b78e51fd94cafb511a459be78dcf0945dd302bcff4936ae3bf67a6e1c03207`，验收报告 SHA-256 为 `b13d1d6d8fc3e03318a3eccb03e3ede0aaf89384c5bf9b262c2d1a3107885850`。证据在 `~/vtc-runs/E008/gpu41-migration-20261211T174455Z-ac56a43a-3c6b-42e5-a150-b25c5d47134d/acceptance.json`、`data.log`、`data-acceptance.log` 和 `data.allocated.tsv`。

三档 `train.py --preflight` 各完整扫过 738,590 行，长度统计使用同一训练编码器，按每行 token 数统计。证据在 `~/vtc-runs/E008/gpu41-migration-20261211T174455Z-ac56a43a-3c6b-42e5-a150-b25c5d47134d/preflight-r*.log` 与同名 JSON 直方图。

|每轴比例|P50|P95|P99|最大|
|---|---:|---:|---:|---:|
|2/3|334|987|1,193|5,333|
|3/4|375|1,041|1,385|5,370|
|1/2|265|923|994|5,260|

用 `audit_overlap.py` 的相同逻辑审计现场已核验分片。OCRBench 为 0/1,000 道题精确 RGB 重叠，DocVQA 为 9/5,349 道题，涉及 2 张训练图、2 个评测源图组。本机缺少锁定的 MME、TextVQA 分片，四库全审计待完成。报告 `~/vtc-runs/E008/gpu41-migration-20261211T174455Z-ac56a43a-3c6b-42e5-a150-b25c5d47134d/overlap-available-only.json` 的 SHA-256 为 `088e9950357e0449f0678117192cdd737ca471424dee6738df814d6927cb3642`。来源 ID、改码和裁剪重叠仍待补核。

|8 卡 BF16 3B 实测|文件字节合计|目录实占字节|
|---|---:|---:|
|ZeRO-3 `checkpoint-2`，含可恢复状态和聚合 HF 权重|52,584,227,459|52,584,337,408|
|从 step 2 恢复至 step 3 后的 HF 导出|7,525,461,466|7,525,502,976|

两项约为 48.97 GiB 和 7.01 GiB。占盘从 `du -s -B1` 读取。明细、文件尺寸、导出指纹及清理凭证在 `~/vtc-runs/E008/gpu41-migration-20261211T174455Z-ac56a43a-3c6b-42e5-a150-b25c5d47134d/8-real-minimal/checkpoint-export-receipt/`。此前 gpu39 账本的全生命周期容量属于估算。
