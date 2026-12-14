# 输入、协议与版本

2026-12-14，gpu41。下列数量来自本机复核。外部数据版本与发布协议见[原计划 §3–5](../../surveys/block-local-freq-spatial-vtc/designs/06-GPU41-INDUSTRIAL-ROUTING/PLAN.md)的原始链接。实际下载、校验、取样和纠错以这里的版本和证据为准。

## 资产与实验锁

- [资产清单](experiments/E003-industrial-quality/results/assets.lock.json)列出归档、逐文件登记表、提示、冻结划分、模型各片、代码及完整环境的 URI、字节和哈希。清单 SHA-256 为 `bff4c6217e488ce30c491f58a0f8d4233f4acc5d863db6be9bb84c0ca38d7589`。[重验脚本](shared/assets.py)已重新读取归档内容对应的 30,197 个解压文件、两份模型的 safetensors 文件头与完整分片、八套题目清单和实际图像。
- 私有执行根目录 `R=/home/zengzx/VTC-Research-routing/.tmp/ivr`，仅 gpu41 本人目录内使用。为满足独立工作树要求，工业原件、临时下载、分析环境和大结果均在此目录。模型、首轮历史证据与已有上游源码只读复用。没有将原图或实例截图收入轻量文件。
- `$R/inputs/industrial-lock.json` 的 SHA-256 为 `5c3351b69dabe41b13571643f4e09aa32d5e1cf87ffa6662b2e7fef1f9c2a859`，在 2026-12-13 19:42:07.980 UTC 写入。覆盖 36 个协议、实现与测试文件，42 个输入，含预先入选的等时尺寸、各臂、清单及逻辑分片的有序哈希。[分发入口](shared/driver.py)重验后才启动。补充的 CPU 分析和制图脚本分别保存在各次运行快照中。
- [有效划分与切片分母](experiments/E003-industrial-quality/results/splits.csv)按库、类别、角色分组。每张工业图对应一个固定问题，样本键就是题目键。留出包含读数 1,936 图与缺陷 4,891 图。7B 分别为 TRODO 37 臂、KSDD2 32 臂、另两库各 28 臂。3B 各 10 臂。加上缺陷训练正常图每臂独立校准，总计 724,842 条质量记录。跨库不汇总准确率。

补充的[后端约定](experiments/E004-deployment-cost/SDPA.md)以 `$R/inputs/backend-protocol.json` 独立封存，SHA-256 为 `1380993af70bb7a4287ca1bdf94d737dbe9d014cea2c0bc54f9b70a65830e698`。它指向原工业冻结文件，保存同一质量矩阵的匹配子集、测速清单摘要、上游 SDPA 参数与每层实现断言的补丁。标签以 `sd` 起头的重测保留原模型、精度、提示、位置和评分，原 eager 版本不改。计时、内核跟踪与 CPU 汇总分别留存快照。

[后验数值检查](experiments/E004-deployment-cost/DRIFT.md)以 `$R/inputs/drift-checks.json` 冻结 220 图核查组和 7B 完整输入的两库交叉对照，SHA-256 为 `97b4e1906d5fc7e7c7fe8137d87dde4c997b5f174b06eaa1e1c072767aa45b26`。下游仅用其解释质量敏感性。

## 归档与隔离

|数据源|原件字节|解压文件|开发图|正常校准图|留出图|边界|
|---|---:|---:|---:|---:|---:|---|
|[TRODO v1](https://data.mendeley.com/datasets/6y8m379mkt/1)|186,580,124|4,839|453|无|1,936|按图像簇探索，不能验证车辆身份|
|[KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/)|853,126,555|6,677|663|1,668|1,004|110 异常，894 正常|
|[MVTec AD 2019](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads)|5,264,982,680|6,644|721|2,908|1,725|15 类，1,258 异常，467 正常|
|[VisA 20220922](https://registry.opendata.aws/visa/)|1,929,840,640|12,037|1,726|6,932|2,162|12 类，1,200 异常，962 正常，另隔离 1 张训练图|

TRODO 和 VisA 按所列 CC BY 4.0，MVTec AD 和 KSDD2 按 CC BY-NC-SA 4.0 在本次研究范围使用。分发另需核对各发布页条件。原始文件与逐图衍生材料不对外传输。

- **TRODO** 的 public-files 入口返回 403，外层整包下载及分段尝试未取得有效件。改用[发布页单文件](https://data.mendeley.com/datasets/6y8m379mkt/1/files/563bd4b1-26a5-42a4-ac7d-c7bf8573bccd/trodo-v01.zip)，下载成功且与[官方清单](https://data.mendeley.com/public-api/datasets/6y8m379mkt/files?folder_id=root&version=1) SHA-256 相同。2,389 对 JPG 与 XML 均可匹配。78 张 JPEG 缺 EOI，另存补结束符副本，解码像素与宽松解码逐一相同，留出占 65 张。读数按 [XML 规则](experiments/E003-industrial-quality/trodo.py)和[事先复查](experiments/E003-industrial-quality/review_readings.py)叠加，旧文件不改。1,662 张可核的 9,463 个字符中，机械 537 张，数字 1,125 张，192 张含点，473 张有前导零。另 274 张仅作数值判分。
- **跨组风险**。原始图像内容、pHash 和显示窗外模板检索后，1,426 个待审相似对又经窗外 SIFT 仿射核查。309 对满足合并条件，其中 70 对横跨初版划分，于推理前重新分组。最终 1,940 簇，留出 1,527 簇。已知跨界同组和完全相同像素均为零，但另有 110 个未确认近邻对。时间字符串也可能是成批转发时间。[附加敏感性](experiments/E003-industrial-quality/robustness.py)排除与开发组同类型同数值或相同文件时间的整簇，并按每簇一个样本复算。时间相同、数值相同均不能认定来自同一车辆。
- **缺陷库**。MVTec 和 VisA 的归档与固定版 anomalib 提供的[前者](https://github.com/open-edge-platform/anomalib/blob/b0919c273688472955bbe450b408a22890cb8d5a/src/anomalib/data/datamodules/image/mvtecad.py#L61)及[后者](https://github.com/open-edge-platform/anomalib/blob/b0919c273688472955bbe450b408a22890cb8d5a/src/anomalib/data/datamodules/image/visa.py#L63)哈希相符，属于第三方校验依据。VisA 按[作者 1cls](https://github.com/amazon-science/spot-diff/blob/2a692ab575001cbde74d402d897a7286086c6199/split_csv/1cls.csv)划分，使用原掩码的非零并集，训练 candle/0470 因与测试近重复而隔离。KSDD2 用官方原包的本机 SHA-256，未找到独立官方哈希。额外的 10301 图像与标注副本仅计一次，246 张训练异常只供开发。每库训练正常按类别划分开发与校准。无产品序列号，不能外推跨产线或跨零件身份。
- [坐标索引](experiments/E003-industrial-quality/results/coordinates.csv)对应 geometry 批次下的压缩记录，以归一化前的带分母边界表示网格。第 i 行对应 y=floor(i/n)、x=i mod n，原图上取横纵相邻边界组成半开矩形。补边用 clipped 数组截到原图。粗格边界见[坐标约定](experiments/E003-industrial-quality/results/coarse.json)。M3 全保块和余块锚分开。读数框面积加权与几何并集并列。空间交叠不代表所有视觉信息。
- [错图复验](experiments/E003-industrial-quality/results/controls.csv)中图像哈希字段标识被评测样本，实际输入按 wrong_id 连接。wrongviews 的 links.csv 同时记录两者。512 个错图控制的像素张量哈希、视觉特征哈希和生成 ID 均与实际供图的 dense 记录相同。7B 在 MVTec 和 VisA 的全正常小试换图后自然回答无变化，不能据此排除图像分数变化。

## 模型、提示与执行入口

|对象|路径、版本与审查范围|本机使用|
|---|---|---|
|[7B 原版](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)|5 片，729 个张量，16,584,333,312 B 张量数据|28 层，4 KV 头|
|[3B 原版](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3)|2 片，824 个张量，7,509,245,952 B 张量数据|36 层，2 KV 头。无 Fourier 权重|
|[S²Prune](https://github.com/yuanyuanjia71-spec/S2Prune/tree/de3e6d497bc03e286c29fd79a3e443d76864a140)|s2prune/qwen.py 的 prepare_input、s2prune_prefill 与 greedy_decode，allocation.py 的 select_s2prune_tokens，data.py 与 metrics.py|R1 走发布路径，C 调用原生选择和缓存路径。3B 归为移植。该提交根目录未找到 LICENSE|
|[DivPrune](https://github.com/vbdi/divprune/blob/799e2d950aa01ba7860907f5a6d86061f885dca6/LLaVA/llava/model/llava_arch.py#L152)|LLaVA 选择函数与 [EADP 参照](https://github.com/SJTU-DeepVisionLab/EADP/blob/e1a08801461c181871b9ff1cb0803b8e9966f083/Qwen_vl/model/divpruner.py#L36)|V 是本地 FP32 重新实现。原仓 CC BY-NC 4.0|
|[CDPruner](https://github.com/Theia-4869/CDPruner/blob/9541616c40fcd5625de1cdb8ea6c33c129eb7864/llava/model/llava_arch.py#L141)|LLaVA 的 encode_images 与 [EADP 的 forward](https://github.com/SJTU-DeepVisionLab/EADP/blob/e1a08801461c181871b9ff1cb0803b8e9966f083/Qwen_vl/model/cdpruner.py#L64)|Q 为本地正向权重移植，N 仅将相关性全部置 1。原仓 Apache 2.0，EADP 根目录未找到 LICENSE|
|[FastV](https://github.com/pkunlp-icler/FastV/blob/d1659729b5bf1be225e99ee15783deeea80f63b1/src/transformers/src/transformers/models/llama/modeling_llama.py#L728)|LlamaModel.forward 的注意力选点|以代码聚合对象移植，两层全长，取第 2 层最后文本对视觉的平均注意力。根目录未找到 LICENSE|

原 S²Prune 有三处既有文件补丁，`$R/s2.diff` 的 SHA-256 为 `a5dae6389d3247afbf6a6e9e4ef283976c888ff4702723f8bc271f88323bbd12`，与启动时相同。涉及签名适配、缓存设备、可选分卡及脚本。本次单卡一份模型。其他主仓与社区文件用于算法核查，没有将第三方框架整体加入本机公共宿主。主环境 Python 3.10.18，torch 2.4.1+cu121，transformers 4.49.0，Pillow 10.4.0。补充 scipy 与 NVML 绑定放在私有路径。每一对计时使用同一后端。OCRBench 另有隔离依赖版本的对比。

[代码路径](shared/engine.py)先算原图三轴位置，按原顺序收紧视觉行与已计算层的缓存。主实验用 B1、BF16、eager、贪心、种子 42。[工业 SDPA 对照](experiments/E004-deployment-cost/SDPA.md)和[OCRBench 后端复验](experiments/E002-qwen-ocrbench/SDPA.md)单列，沿用预处理、权重与评分。672² 有 48×48 个 patch，merger 后 24×24。入口 192 为各层 192，首层后方案为 576 + 后续各层 192。预算指**每图每层实际保留的视觉行**，不含提示和生成。质量推理在同一张图、同一几何和提示下复用内存中的视觉编码，各方法从独立语言状态顺序运行。计时逐请求全量重做。

- 读数提示为 `Read the total odometer mileage. Return only the displayed digits and decimal point, preserving leading zeros.`。Q 只读首句。禁止删除重复数字。只接受完整的数字与可选小数部分。点错位主指标比较小数位数。无效或 32 ID 截断按空串计。
- 缺陷提示为 `Does this image show a defective product or surface? Answer yes or no only.`。Q 只读问号及以前的文字。两种模型在真实聊天边界的 Yes 和 No 均为单 ID 9454 和 2753。首生成位置 FP32 log-softmax 相减。自然回答、按库按类别的本臂报警和转用同模型 dense 阈值报警均分开。
- `$R/inputs/{3B,7B}-texts.json` 按源与 ID 固定题干和 token。通用四库的输入、评分与例外分别见 [R1](experiments/E001-qwen-public-replay/REPORT.md)和 [R2](experiments/E002-qwen-ocrbench/REPORT.md)。POPE 沿用已核作者问题，TextVQA 使用本机 v0.5.1 规则，OCRBench 固定 v1。源文件及每套题的精确 revision 见上方资产清单。

