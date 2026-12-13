# gpu41 工业图像 Routing 复现实验计划

2026-12-14 · 面向 CLI 执行端 · Tier 2 方案，新增实验 `not-run`。本文件接续[路由选读与初筛](../05-ROUTING-GPU41.md)，取代其中的短时试验预算，保留[首轮官方复现计划](../../experiments/PLAN.md)和旧证据。文中命令均为 `unverified`，没有启动作业。论文数值标为 `primary-paper`，旧结果与现场读数为 `local-measurement`，规模预测为 `estimate`，设计、优先级及判断规则为 `workspace-inference`。数据页和源码访问日为 2026-12-14。

**快速定位**　[现场与首条命令](#现场与首条命令) · [数据与拆分](#数据与拆分) · [开源实现](#开源实现) · [运行矩阵](#运行矩阵) · [八卡调度](#八卡调度) · [结果分析](#结果分析) · [测速](#测速) · [最终验收](#最终验收)

## 1　执行摘要与授权范围

**研究问题**　同一张图只留约三分之一的视觉 token，如何把有限预算分给能改变答案的区域？用真实里程表检查小数点和整串转录，用正常件与缺陷件分开检查误报和漏检。让数据决定下一步优先改区域配额、区内选点、背景编码还是输入分辨率。

**交付顺序**　先获得作者路径的可复查分数，再运行同宿主比较，随后做工业四库验证、路由拆解和速度复测。各阶段用下文验收条件自动衔接。独立数据源、下载与代码适配并行，单一数据源失败时继续其余部分。结果必须包含逐图输出、漏检样例、时延和下一步裁决。核心实验不训练模型。

| 优先级 | 必须回答的问题 | 最小交付 |
|---|---|---|
| P0 原始结果 | 本机能重复旧结果吗？公开算法移植与论文差多少？ | 7B 的 S²Prune 全量回归与 192 扩测，DivPrune、CDPruner 在 Qwen 上的论文工作点检查 |
| P0 工业主表 | 三种经典选择策略对数字、细小缺陷和正常纹理分别有什么影响？ | 7B、192 档和本机 dense，四个工业库各一张配对表，含简单缩图和空间基线 |
| P0 归因 | 区域分配、子格覆盖和问题文本分别贡献多少？ | 同 K 的受控消融、按图覆盖与失败分析、同卡实测 |
| P1 泛化 | 改变预算、模型大小和余块编码后，结论是否保持？ | 7B 128、3B 192、固定选区的 Pooling / DCT 四格、预算匹配缩图 |
| P2 追加诊断 | 收益来自问题、位置、输入几何还是视觉细节本身？ | §6 预设扩展。按剩余资源依次执行，未完成项单列 |

### 启动前一次性确认

本专题目前是 survey。[登记工具](../../../../../tools/new_experiment.py)仅接受 project。**当前文件用于评审和交接**。启动前由研究者一次性确定承载项目、批准实验和总资源范围，按[仓库规则](../../../../../AGENTS.md)在共享基线登记实验 ID。原有官方重放沿用旧记录并建立父子关系。新工业比较使用新 ID，独立协议分别登记。不得占用 Fourier 的 E001 等既有编号。正式登记时以本文件为单一计划来源并修复相对链接。Git 提交、推送各按当次授权，未获授权的结果留在服务器待同步。

**可直接使用的执行委托文本（待研究者授权，本文不生效）**

> 在已登记的实验范围内，授权在 gpu41 本人工作区使用最多 8 张实时空闲 RTX 3090，完成本计划 P0–P2。允许下载四套公开工业数据和锁定源码，补齐已锁定但损坏的缓存，建立独立环境、编写与测试适配器、执行冻结权重推理、复测、评分和分析。总墙钟 96 小时、累计 512 GPU·h、新增磁盘峰值 240 GiB，先到者为准。允许在总额内自主排程、调整并发和分片、修复实现、选择合规镜像、重试和跳过受阻子项。验收通过自动继续，收尾交付报告与可追溯证据。本次范围不含训练、付费服务、操作他人的任务、对外传输或 Git 提交推送。

**只设全局资源边界**　不逐阶段卡墙钟、重试次数或磁盘。总时从启动准备起计，GPU·h 按各作业实际占卡时间相加，包含加载、失败、重试和预热。75% 记一次预警并重估，90% 优先补 P0 缺口和收尾，预计不能在余额内完成的分片不再派发。暂停写入前保证足够空间保存日志和清单。共享盘可用不足 100 GiB 时优先释放本任务可重建缓存并降并发，不清理旧实验。网络、OOM、单卡被占、环境兼容、脚本报错、非关键结果偏差均由执行端先解决。只有缺权限、需要更改核心协议、预算耗尽或所有剩余工作均被阻断时汇总一次。

<a id="现场与首条命令"></a>

## 2　现场、目录与依赖

**gpu41 只读快照**　2026-12-14 01:01 UTC+8，8 × 24 GiB RTX 3090 均 1 MiB、0% 利用率，驱动 620.70.06，主存 377 GiB，/home 余 890 GiB，/tmp 所在分区余 5.6 GiB。GPU 0–3 属 NUMA 0，4–7 属 NUMA 1。已发现 tmux、screen、flock。开跑时重查，不保留空卡。

- **隔离仓库**　`~/VTC-Research` 当时位于 `codex/e007-fourier-13b-finetune@deab8e7057b45a2b4e22063cfcd123c95de33d4a`，领先其远端两个提交，且 `E002…/refcoco_val.py` 有未提交修改。不要在该目录切分支、pull、stash 或覆盖。使用基于已登记 GitHub 提交的独立服务器工作树，记录 SHA。无权推送时在自己的隔离工作树留存变更。禁用零散 scp 回传。
- **路径**　沿用 `~/vtc-assets/{models-by-rev,block-local-official,baseline-sources}`。工业原件放 `~/vtc-assets/industrial/<source>/<revision>/`，下载、解压、TMPDIR、HF 与 pip 缓存全部指向 /home。实验代码、配置、测试和轻量报告放已登记的实验目录。大文件放 `~/vtc-runs/block-local-freq-spatial-vtc/<run_id>/<attempt>/`，不同臂和分片再分目录。
- **主环境**　`~/vtc-envs/block-local-official/s2prune` 有 Python 3.10.18、torch 2.4.1+cu121、torchvision 0.19.1+cu121、transformers 4.49.0、accelerate 1.0.1、numpy 1.24.4、Pillow 10.4.0、pandas 2.0.3、pyarrow 17.0.0。先以该环境回归。新依赖放独立 venv 或隔离分析环境，建议 scipy、scikit-learn、matplotlib 和必要的解析库。用固定小例校验 AUROC、AP、编辑距离、坐标投影和 bootstrap。不要就地升级旧环境。禁止把 E008 的 site 目录混入。
- **宿主**　7B 为 `Qwen/Qwen2.5-VL-7B-Instruct@cc594898137f460bfe9f0759e9844b3ce807cfb5`，路径 `~/vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct`，5 片，依[旧资产锁](../../experiments/assets.lock.json)。3B 为 `Qwen/Qwen2.5-VL-3B-Instruct@66285546d2b821cf421d4f5eb2576359d3770cd3`，路径 `~/vtc-assets/models-by-rev/Qwen/Qwen2.5-VL-3B-Instruct@66285546d2b8`，2 片。校验权重索引覆盖、大小、版本与文件哈希、chat template、processor、tokenizer，锁定 offline 本地加载。均已见分片，预计新增权重为零。原版 3B 与已有 Fourier-Qwen-3B-0.67 分开，后者不进入冻结基座主表。
- **旧实验**　[质量报告](../../experiments/REPORT-GPU41.md)、[速度与 POPE 对账](../../experiments/REPORT-GPU41-LATENCY.md)及 `~/vtc-runs/block-local-freq-spatial-vtc/{prep,gpu41-20261207T193956Z-c54ac4a820ae,gpu41-latency-20261209}/` 为回归证据。先验证旧预测、评分器和清单哈希；只读旧目录。Bifocal 使用 LLaVA-1.5-7B，128 指 224→32 的层平均，继续保留历史对照，不把它塞入固定入口 192 表。

### 启动核查与第一个可用入口

以下是服务器 Bash 示例。先在已授权的独立仓库运行；RUN_ID 和 GPU 由执行端生成和分配。TOOLS_PY 指向装有 tools/requirements.txt 的 Python 3.11，和推理解释器分开。若登记工具只在本地可用，先在本地生成 Run ID 并传入。原版 collect_mmbench 在切片前先把全部 4,329 张图编码为 quality=95 JPEG，--max-images 8 仅缩小推理量。先单写入一次并核字节，随后以只读索引复用，避免八路重复写缓存。旧入口只能验证接线，严禁将前八行当成正式开发集。

```bash
set -euo pipefail
date -Is
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
nvidia-smi topo -m
df -h "$HOME" /tmp
git status --short --branch
git rev-parse HEAD
RUN_ID=$("${TOOLS_PY:?Python 3.11 with tools/requirements.txt}" tools/register_run.py --new-id --host gpu41)
RUN="$HOME/vtc-runs/block-local-freq-spatial-vtc/$RUN_ID/attempt-01"
mkdir -p "$RUN/tmp"
export TMPDIR="$RUN/tmp" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="$HOME/vtc-envs/block-local-official/s2prune/bin/python"
SRC="$HOME/vtc-assets/baseline-sources/gpu41-official/S2Prune"
DATA="$HOME/vtc-assets/block-local-official"
git -C "$SRC" rev-parse HEAD
git -C "$SRC" diff > "$RUN/s2-local.diff"
"$PY" -m pip freeze > "$RUN/environment.txt"
cd "$SRC"
CUDA_VISIBLE_DEVICES="${GPU:?select an idle card}" "$PY" scripts/evaluate.py \
  --model-path "$DATA/Qwen2.5-VL-7B-Instruct" --dataset MMBench \
  --data-root "$DATA/MMBench" --mmbench-lang en --split dev --budget 192 \
  --device cuda:0 --seed 42 --max-images 8 --max-new-tokens 1024 \
  --output-dir "$RUN/smoke-192" 2>&1 | tee "$RUN/smoke-192.log"
```

<a id="数据与拆分"></a>

## 3　数据下载清单与准入测试

只需新取下列四套工业数据。主体归档合计约 7.67 GiB（按文件字节计，不含解压与重试）。以下均用于许可允许的学术研究。图像、掩码及派生可识别样例留在本人目录。四库分别下载和验收，先启动 TRODO 和 KSDD2，同时准备另外两库。归档校验后读取成员清单，拒绝绝对路径、越界路径和越界链接，再解压到独立目录。

| 数据源与发布版本 | 文件与 gpu41 实查 | 判定完整的条件 |
|---|---|---|
| [TRODO v1](https://data.mendeley.com/datasets/6y8m379mkt/1)，DOI 10.17632/6y8m379mkt.1，CC BY 4.0 | [官方 JSON 清单](https://data.mendeley.com/public-api/datasets/6y8m379mkt/files?folder_id=root&version=1) 返回 200，`trodo-v01.zip`，186,580,124 B。[单文件](https://data.mendeley.com/public-files/datasets/6y8m379mkt/files/563bd4b1-26a5-42a4-ac7d-c7bf8573bccd/file_downloaded) HEAD 403，[整包](https://data.mendeley.com/public-api/zip/6y8m379mkt/download/1) 跳转后超时。 | 原 ZIP 的官方 SHA-256 为 `fe8a7f9c441a9ba246a07e0eb69d7617c59ec5d502d398ee6cb89972041fb93f`。若下载外层 ZIP，核内层原件。按[数据说明 §1–2](https://pmc.ncbi.nlm.nih.gov/articles/PMC8424208/)核 2,389 张 JPG、同名 VOC XML 和 groundtruth.json 的 ID、类型、读数；分数字屏与机械滚轮。 |
| [MVTec AD 原版](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads)，CC BY-NC-SA 4.0 | [完整 tar.xz](https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz) HEAD 200，5,264,982,680 B。原版 15 类，排除 AD 2、3D-AD。 | [CVPR 2019 正式版表 1，PDF p.4](https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.pdf#page=4) 共 3,629 张 train/good、1,725 张 test（467 正常、1,258 异常）。按类别、缺陷子类、stem 连接 ground_truth 的 _mask.png，正常配零掩码。 |
| [VisA，AWS 20220922](https://registry.opendata.aws/visa/)，CC BY 4.0 | [官方 tar](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar) HEAD 200，1,929,840,640 B。取 [SPot-the-Difference 作者 1cls.csv](https://github.com/amazon-science/spot-diff/blob/2a692ab575001cbde74d402d897a7286086c6199/split_csv/1cls.csv)。 | 本次逐行统计 10,821 个唯一图路径，12 类，train 正常 8,659；test 正常 962、异常 1,200。依列 object、split、label、image、mask 连接，区分大小写。参考[作者脚本 1cls 分支](https://github.com/amazon-science/spot-diff/blob/2a692ab575001cbde74d402d897a7286086c6199/utils/prepare_data.py#L31)并保留原掩码值，定位用非零并集。 |
| [KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/)，CC BY-NC-SA 4.0 | [ViCoS ZIP](https://data.vicos.si/datasets/KSDD/KolektorSDD2.zip) HEAD 200，853,126,555 B，Last-Modified 2023-09-28，ETag `65155804-32d9ad9b`。 | training 246 正、2,085 负，test 110 正、894 负，合计 3,335 图。按原路径与文件名配 mask，排除标注图作为输入。没有核到官方 SHA-256，正式源成功后先登记归档和逐文件哈希。 |

**校验与恢复。** 以下两项来自固定版 anomalib 的 `DOWNLOAD_INFO`，属于 `secondary-relay`，供验证相同归档。不得将 ETag、Content-Length 或本次 HEAD 当成已下载验收。

- [MVTec AD](https://github.com/open-edge-platform/anomalib/blob/b0919c273688472955bbe450b408a22890cb8d5a/src/anomalib/data/datamodules/image/mvtecad.py#L61) SHA-256 `cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d`。
- [VisA](https://github.com/open-edge-platform/anomalib/blob/b0919c273688472955bbe450b408a22890cb8d5a/src/anomalib/data/datamodules/image/visa.py#L63) SHA-256 `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362`。

执行端可自主使用续传、限速、换镜像、刷新官方下载链接、按类取官方分包。先检查响应状态、文件魔数和哈希，持久记录去掉签名参数的 URL。不同打包只在有权威逐文件参照能证明内容一致时替换。TRODO 可先尝试官方正常 GET 和新版清单，403 不等于 GET 已失败。若无法获得合规且可校验原件，单列 blocked；继续三套缺陷库及 OCRBench 的数字串切片，后者只作代理。MMAD 含 MVTec 和 VisA 母图，首轮不额外下载。指针表 RealGauges 留待另案，TRODO 不支持指针角度结论。

### 本机通用基准

| 源、版本与取数 | 必查事项与打分 |
|---|---|
| MMBench EN dev，`lmms-lab-encoder/MMBench@56ba1af8954932c4804bd3f522e05ed96e63b654`，`$DATA/MMBench/en/dev-00000-of-00001.parquet` | 4,329 唯一 ID，按 `collect_mmbench`、`extract_choice` 复原提示、选项和 JPEG 解码，Accuracy。 |
| POPE adversarial，`lmms-lab-encoder/POPE@4db1276663dfa5eb8ad16a52d24c31a09e470896` | 用旧测速 `data/POPE-native/{coco,val2014}`，[官方问题文本](https://github.com/RUCAIBox/POPE/blob/08d957b917e5a378a2f99d35b6293c536a66298b/output/coco/coco_pope_adversarial.json)修正镜像 57 处转录差异。500 图整组保留 3,000 题。作者 `pope_statistics` 算 F1，另报 Accuracy、TP/FP/TN/FN、无效数和按真值分组的无效率。作者的 FN 只计明确的 no，另用 TP / 全部正例报告全分母召回。 |
| TextVQA val，`lmms-lab-encoder/textvqa@9c0699cd19768ac5ab97568f6b3cbac4c0062884` | 同目录 `verified.json` 锁三个 parquet 和 v0.5.1 标注。用图 ID 绑定原始字节并建立 loader 期望的 `val_images/train_images/<image_id>.jpg`，或等价直接读取。缺图会被原 loader 静默过滤，必须对齐 5,000 题。按 S²Prune `vqa_soft_score` 计算 min(同答案数/3,1)，标作本地规则。 |
| OCRBench v1 test，`echo840/OCRBench@92a54bd1384387c178d5a07140a2d85e0a3d12e1` | `~/vtc-assets/datasets/fourier-llava-snapshots.json` 指向本机 parquet。1,000 题，按[锁定 scorer](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/a863517758764b2da7be0b5649d68fa744ab73e6/lmms_eval/tasks/ocrbench/utils.py)逐题计分再求总和，保留 HME100k 特例和 Digit String Recognition 分项。严禁用于里程表整串评分。 |

### 锁定开发、校准、终评

1. 先生成清单再读模型输出。每行含 source、revision、split、group_id、sample_id、question_id、原图与标注哈希、尺寸、方向、标签、原坐标。图键至少包括库、类、子目录与文件名，拒绝按 stem 跨类拼接。记录 EXIF 与统一变换，掩码以最近邻变换，框按原像素核验。损坏先重取，未修复逐 ID 说明。
2. MVTec、VisA 全部官方 test 和 KSDD2 全部 test 封存，合计 4,891 图。先以 KSDD2 train 正例及各库 train 正常图开发。每个类别按 `SHA256("42|source|group_id")` 顺序，把 train 正常独立组前 20% 作 dev，其余作正常阈值校准。缺实体 ID 时用原图及近重复簇，承认只能测试图级泛化。KSDD2 的 train 正例只用于开发和诊断。禁止用 test 挑提示、模型、阈值或臂。
3. TRODO 按真实仪表或车辆 ID 优先组；缺失则用像素去重、感知哈希近邻和显示窗外模板相似性聚类，并检查疑似跨组近邻。冻结分组和冲突记录。按显示类型分层、上述哈希顺序分配完整组，目标 20% dev / 80% 留出。混合组整体分配。无法可靠分组时单列探索集，不宣称跨实体。对照 XML 中数字、点、X 与 JSON 里程，显式标记前导零和点位能否从标注确认，先锁可评分分母。
4. 通用库用于历史回归和对表。开发先用 TextVQA 64 图、POPE 32 图全部同图问答，工业各库从 dev 取至多 64 图，含可用的正负与两种读数类型。正式结果单独运行完整清单。工业留出清单封存至所有对照、容差、种子、代码和配置哈希固定后一次性执行；若技术故障，保留失败证据，按相同条件补跑。


<a id="开源实现"></a>

## 4　使用哪些开源代码，哪些需要实现

**代码边界**　用官方 S²Prune 的加载、提示、位置和解码路径作为公共宿主。DivPrune 和 CDPruner 原作者主仓核到的是 LLaVA 路径，Qwen 参考移植按以下约定重建和验证。原版、社区移植、我们编写的消融分别登记来源，记录各仓许可证和实际加载的文件路径。只取需要的源码与测试，无需安装多套完整 benchmark 框架。

| 方法 | 原文与源码定位 | 执行端必须保持的行为 |
|---|---|---|
| S²Prune，WACV 2027 已接收 | [v1 §4、表 4、附 A 和表 S2](https://arxiv.org/pdf/2609.01224v1#page=8)，PDF pp.4–5、8、11–14。[官方仓库](https://github.com/yuanyuanjia71-spec/S2Prune/tree/de3e6d497bc03e286c29fd79a3e443d76864a140)，`s2prune/allocation.py:select_s2prune_tokens`、`qwen.py:prepare_input/s2prune_prefill/greedy_decode`、`data.py:format_prompt` 和 `metrics.py:score_sample` | 复用 `$SRC`。原图 Laplacian 响应方差、最少一区一个名额、封顶最大余数、递归子格和每格最大 ERC。ERC 为首语言块输出减输入的 L2 范数。64/128/192 档用 5²/8²/9² 网格。当前该仓三处本地补丁的 `git diff` SHA-256 为 `a5dae6389d3247afbf6a6e9e4ef283976c888ff4702723f8bc271f88323bbd12`。启动时重新比对、存档，不重置旧改动。 |
| DivPrune，CVPR 2025 | [v1 算法 1，PDF p.4](https://arxiv.org/pdf/2503.02175v1#page=4)，[原作者 llava_arch.py:DivPrune](https://github.com/vbdi/divprune/blob/799e2d950aa01ba7860907f5a6d86061f885dca6/LLaVA/llava/model/llava_arch.py#L152)，[EADP 的 divprune_core](https://github.com/SJTU-DeepVisionLab/EADP/blob/e1a08801461c181871b9ff1cb0803b8e9966f083/Qwen_vl/model/divpruner.py#L36) | merger 后视觉行，余弦距离。首个点取最近邻距离最大者，随后取距已选集最近距离最大的点。掩去已选项，平局取原始小索引；与作者算法在无并列例上比索引。不能硬编码 LLaVA 的文本前缀 35。[MMTok](https://github.com/Ironieser/MMTok/blob/8e2686836ed5bbe05d064f1d1c20e50c73c70b94/mmtok/qwen/modeling_qwen2_5_vl_mmtok.py#L65)用合并前四行均值，另列变体。 |
| CDPruner，NeurIPS 2025 | [v2 式 5、§§3.3–3.4、表 4，PDF pp.5–6、8](https://arxiv.org/pdf/2506.10967v2#page=5)，[作者 encode_images](https://github.com/Theia-4869/CDPruner/blob/9541616c40fcd5625de1cdb8ea6c33c129eb7864/llava/model/llava_arch.py#L141)，[EADP Qwen 版 forward](https://github.com/SJTU-DeepVisionLab/EADP/blob/e1a08801461c181871b9ff1cb0803b8e9966f083/Qwen_vl/model/cdpruner.py#L64) | 用问题正文的输入词向量均值与 merger 输出算正向余弦。按图 min-max 后令核为 diag(r) S diag(r)，S 为单位化视觉特征 Gram 矩阵，贪心 DPP Fast MAP。全等相关性退为全 1；FP32 选点，记录 epsilon、负残差、退化与重复。无条件 DPP 共用代码，仅置 r=1。 |
| FastV，ECCV 2024，P2 | [v3 §4.1，PDF pp.7–8](https://arxiv.org/pdf/2403.06764v3#page=7)，[LlamaModel.forward](https://github.com/pkunlp-icler/FastV/blob/d1659729b5bf1be225e99ee15783deeea80f63b1/src/transformers/src/transformers/models/llama/modeling_llama.py#L728) | 两层后按第 2 层末文本词对视觉行的多头平均注意力剪枝。原论文描述与源码聚合对象有差别，标注代码版 Qwen 移植。原 in-place 路径注明不支持 KV cache，先验证 Qwen 多步，再报告时延。 |

**需要自己实现的部分**　将选择器作为独立函数输出原位置索引、分数、区域配额和子格。统一宿主负责执行 gather、读出和记录。另写工业数据适配、按图分片、完整答案解析、掩码投影、四格块编码、验收及成表脚本。建议提供 `prepare → verify → smoke → evaluate → merge → score → analyze → verify-report` 等价入口，保存每步真实命令和解析后配置；这里列的是接口职责。代码未实现前不可将这些名字作为已存在的命令。冻结上游改动前后 diff，独立进程运行不同补丁，单进程内不切换类级 monkey patch。

**必须拆开的两条前向路径**　gpu41 上的 `s2prune/qwen.py:376` 硬性断言视觉行数为 576，386、399 行又以 budget=576 表示不剪。仅 `prepare_input` 允许改变目标方格。R1 和共同主表的 C 保留原版入口；入口删行、Z、R2 和 M3 用独立变长适配，显式区分原始 N、保留 K 与是否剪枝。删行时保留原图的 M-RoPE，真实缩图按新网格重算。196、121、256、576、1296 各自先与原生同尺寸 dense 核对，再验 gather。不要删除断言后沿用写死的 576 分支。

**有证据的复现风险**

- [作者说明 9](https://github.com/Theia-4869/CDPruner/issues/9#issuecomment-3067742257)指出相似度取负只用于 LLaVA 的 CLIP。EADP 的 Qwen 路径也取负，[生成入口](https://github.com/SJTU-DeepVisionLab/EADP/blob/e1a08801461c181871b9ff1cb0803b8e9966f083/Qwen_vl/VLMEvalKit/vlmeval/vlm/qwen2_vl/model_fixed_res.py#L393)未显式传回原三轴位置。按[作者说明 10](https://github.com/Theia-4869/CDPruner/issues/10#issuecomment-3067757043)保留原位置。开发集分别只改符号或只改位置做复核，禁止按终评分数择版。
- [作者说明 13](https://github.com/Theia-4869/CDPruner/issues/13#issuecomment-3093402242)使用 Torch 2.7.0、Transformers 4.51.3、VLMEvalKit 0.1.0，均值色补方后缩至 1008²。[社区 requirements](https://github.com/SJTU-DeepVisionLab/EADP/blob/e1a08801461c181871b9ff1cb0803b8e9966f083/Qwen_vl/requirements.txt)为 2.8.0 / 4.57.1 / flash-attn 2.8.3。先按已核共同宿主复核算法。对表差异大时在隔离环境复验作者栈和原题模板，保留两套记录。没有原评测 commit、逐题预测或确切提示时注明缺口。
- 两条优先外部基线均有独立 Qwen2.5-VL-7B 执行证据。[IWP v3 §6.1、表 4，PDF pp.7–8](https://arxiv.org/pdf/2604.00757v3#page=7)明确重跑各臂，[ST-Pruner v1 表 4，PDF p.7](https://arxiv.org/pdf/2610.38303v1#page=7)明确同一 1008² 设置重跑。这支持选择对手，各团队的数字不作为本地验收阈值。

## 5　冻结共同协议并跑通回归

### 5.1 输入、位置与输出

- 共同主表使用 Qwen2.5-VL-Instruct 原版，单图 B1、BF16、eager、seed 42，eval 和 inference_mode，贪心。按 `prepare_input` 将统一方向的原图转 RGB，直接双三次缩到 672×672，视觉 48×48 patch，2×2 merger 后 24×24 即 576 行；空间打分使用映射一致的原图。保留原图尺寸、图像哈希、输入张量哈希、grid_thw、模板、实际 token ID 与精度。补方 1008² 对表和缩图各自单列。
- 先求原始 M-RoPE 位置；保留索引按原序排，文本、视觉起止符全部保留。入口臂在第 0 层前同时收紧嵌入、mask、位置和占位，首层后臂沿用 `_gather_cache` 压缩已算的第 0 层 KV，后续重建因果 mask；区分原始三轴位置与压实缓存的物理下标。解码接原末文本位置。7B 有 28 层，3B 有 36 层，不能照搬旧脚本的 28 层断言。输出 LLM 入口、逐层实发、实际 KV、视觉/文本/生成长度。
- 通用回归固定作者 `format_prompt`、`default_instruction`、停止词和 1,024 上限。OCRBench 以原始 question.strip() 作为 user 文本，不加后缀，greedy 到 EOS 或 128。TRODO 用 “Read the total odometer mileage. Return only the displayed digits and decimal point, preserving leading zeros.”，最多 32 个新 token，EOS 停止。数字任务禁用旧 runner 的 `_repeated_suffix_start`，否则 000 或 111 会被提前裁掉。记录未截断生成 ID 与原文。
- 缺陷统一使用 “Does this image show a defective product or surface? Answer yes or no only.”。所有臂共用 processor 的单图 chat template。以实际回答起始位置的候选串 `Yes`、`No` 计算 s=log P(Yes|图,问)−log P(No|图,问)。先验 tokenizer 边界和大小写，若为多 token，用相同前缀分支分别 teacher-force 并累加完整条件对数概率，禁止两个候选共享已被改写的 cache。另记自然生成 yes/no 与无效率。CDPruner 只读问题正文，剔除格式指令、角色、图占位和答案；TRODO 的动作指令保留第一句，缺陷取问号前正文含问号，MCQ 取题干。文本列表及 token ID 先保存。
- 质量矩阵在同一几何和 prompt 下重跑同宿主 dense。不同宿主、分辨率、后端、层位置不可共用一个 dense 分母。7B 的首层后 192 路径实际是 576 + 27×192，入口 192 为 28×192。二者比较系统表现，机制归因使用同一插点的成对对照。

### 5.2 自动验收顺序

1. **CPU 单测**　先跑上游 allocator tests。增加常量图、极端宽高比、相同向量、全相似、强并列、跨块细线和单像素掩码。核整数分配之和、唯一索引、有限数、无越界、原图到网格往返。小矩阵用直接行列式贪心核对 Fast MAP，DivPrune 用朴素距离循环核对。验证 XML 坐标基准、图像方向、零与点、无答案、类间同名文件，以及打乱标签和重复 ID 会被验收拒绝。
2. **单卡回归**　先取每任务约 8 条开发或历史回归样本，核每层实际行数、cache、首 logits、真实生成和峰值。原生 dense 与手写 dense 用完全相同张量比首词、逐 token 输出和最大绝对差，报告任何差异。K=全量时各路径应可旁通。短答案另用固定后缀 teacher forcing 检查至少 8 个位置；首层剪枝对照须重现同一缓存删除语义。以固定选点对照逐步检查，避免将普通 dense 无缓存重算用于验证已删 KV 的路径。
3. **小试**　同图、同题、同 ID，按 §3 开发组先跑全方法。做错图配对、随机选点、真值覆盖上界。错图尽量跨标签或不同答案，不能把同一图的不同问题相互交换当错图。若原图与错图近似，检查视觉输入、标签和能力下限。若 dense 接近随机，另做高分辨率或 ROI 诊断，保留原结果并降低该任务归因强度。
4. **自动放行**　数据、索引、预算、身份、评分和缓存通过才派发相应正式单元。作者分数未追平时先诊断并保存差异，可继续已验收的同协议比较。禁止按接近论文程度挑选配置。无法排除接口错误的臂隔离，其余继续。

<a id="运行矩阵"></a>

## 6　运行矩阵

### 6.1 两组复现，独立汇报

| 编号 | 宿主与任务 | 全量工作点和对账依据 |
|---|---|---|
| R1 · 原发布路径 | 7B，672²，MMBench EN dev、POPE adversarial、TextVQA val | 三库 dense 与 S²Prune 192；MMBench、POPE 再跑 64。旧机 MMBench 576/64 为 87.387/84.546%，POPE F1 为 83.48/74.10%。[S²Prune 表 S2，PDF p.14](https://arxiv.org/pdf/2609.01224v1#page=14)的 9×9、192 档 MMBEN 86.4、POPE F1 81.9、TextVQA 69.6 为论文参照。核子集与评分差异。 |
| R2 · Qwen 论文工作点复核 | 7B，按作者预处理补方后 1008²，1296 行，OCRBench 全 1,000 题 | dense、DivPrune、CDPruner，后两者均跑 512/256。[CDPruner 表 4](https://arxiv.org/pdf/2506.10967v2#page=8)为 863、800/692、827/749。主宿主与评分器有别，标为同工作点移植复核。DivPrune 对的是这张比较表。 |

R1 约 31,987 个问答实例，R2 为 5,000。新旧同路径出现分差，按“原始题目与 JPEG → prompt IDs → 首处不同的特征、索引、位置 → 原始输出 → scorer”查找。先对冻结输出重评分，再做小规模单因素复测。差异原因未知时并排报告，不能通过改提示追分。

### 6.2 工业主表

D 表示不删行的原生 dense。下列均为冻结模型，主档 K=192。P0 全量前先在 dev 做 §9 的等时缩图选点，同时冻结 P1/P2 配置。各臂只跑一次相同配置，额外复用必须核对完整配置和样本哈希。

| 代码 | 保留策略 | 主要对照 |
|---|---|---|
| D | 672²，完整 576 | 质量与代价参照 |
| Z | 392²，14×14=196 个视觉行，处理器实测确认 | 简单缩图，相差 4 行，另做等时间点 |
| U | 入口均匀取样，在 24×24 的每个 2×3 区域取局部 (0,0)、(1,2)，共 96×2 | 同 K 的廉价空间参照 |
| V | 入口 DivPrune | 视觉多样性 |
| N | 入口无条件 DPP | 与 Q 共享候选和求解器 |
| Q | 入口 CDPruner | Q−N 只变问题权重 |
| A | 首层后全局 ERC Top-K | 不强制区域覆盖 |
| B | 首层后 9×9 等配额、递归子格、ERC | 各区先 2 个，另 30 个按固定图 ID 哈希排列分配，避免常落左上 |
| C | 原版 S²Prune 192 | C−B 检验局部复杂度配额，C−A 检验整套空间规则 |
| L | 复制 C 的每区配额，区内直接取 ERC 前若干名 | C−L 检验递归子格防扎堆的贡献 |

**M1 · P0**　7B 跑四库完整留出 × 上述 10 臂。优先 D、Z、U、C、V、Q，再补 N、A、B、L。输入冻结后只把测试集交给既定矩阵，开发时不看测试排名。校准集按同一臂、类别、宿主、分辨率和问句独立打分，每臂另需至多 3,629+8,659+2,085 张正常训练图的约 80%。不可借用另一个臂的得分作本臂阈值。追加同一 672² 7B 下 U/V/N/Q/A/B/C/L 在 TextVQA、POPE 开发组上的分组结果，保留问题内容多样的参照。

**M2 · P1**　7B 用 K=128，8×8 分区跑 V、N、Q、A、B、C、L，B 每区两个。缩图 308² 为 121 行，作为相邻点。另在开发组用相同 9×9 跨 128/192 控制网格变动。3B 用 192 重做 D、Z、U、V、N、Q、A、B、C、L。每库同一清单和评分。重点比较相对各自 dense 的变化。3B 的 S²Prune 写作移植版。无需重新训练压缩器。

**M3 · P1**　恢复历史 TRODO 问题，并把它扩成 7B 的四库对照。24×24 网格分 36 个 4×4 块，4 个重点块保全，其余块保 4 行，共 4×16+32×4=192。重点块按「四象限各一块，图 ID 哈希固定」和「每个象限各取原图 Laplacian 方差最大的一块」选择。每种选区分别与以下两种余块表示组合，得到四臂。逐图保存选区文件，后两种编码必须读同一份。

- **Pooling**　各 2×2 象限求均值，写到块内零基 (0,0)、(0,2)、(2,0)、(2,2)。
- **DCT**　merger 后按通道对 4×4 空间做 FP32 正交 DCT-II，保留左上 2×2 四项，其他置零，逆变换后取相同四个锚点，再转回 BF16。常量输入、完整频带往返及 DC=4×均值做单测。只把 DC 与均值比较没有信息增量。

据 12 月 7–8 日原方案交付记录（旧文件后被[12 月 8 日决策](../../experiments/PLAN.md#L62)取代，未找到旧版独立提交），gpu39 方案是 LLaVA 336²，9 块全保、27 块各 4 行，共 252/576，另有 224² 缩图 256 行。本轮改为 Qwen 192，以便与主表共用宿主和预算。P2 可在 TRODO 追加 Qwen 的 9 块 252 对照与 448² 缩图 256，明确标注迁移。

**M4 · P2，按序追加**　① 7B、192 复用 C 的 9×9 分配器，在 dev 固定候选后按预注册规则补做区域灰度方差、指定高频占比、区内随机代表（保持 C 子格，种子 42/43/44）。定义灰度块高 H、宽 W，用正交 DCT-II，在 u/H+v/W≥1 的频带求平方和，除以所有非 DC 项平方和，分母为 0 时取 0。全 AC 占总能量等于总体方差除以二阶原点矩，仅作一致性检查。统一灰度映射，按图 min-max，分数全零走等额分配。除随机代表臂外均只换配额信号。② 7B 在 POPE、TRODO、KSDD2 补 FastV 192 和 C/V/Q 的 64 压力档，FastV 两层全看。③ TRODO 的 252 扩展。④ 在长宽比极端的 KSDD2 和 TRODO dev 上成组比较直接缩放与补方，再做高分辨率 1008² dense、真值裁剪读出诊断。所有候选和预算在揭盲前锁定，扩展按预定顺序及资源决定，不能按测试结果挑方法。


<a id="八卡调度"></a>

## 7　八卡执行与自动恢复

**默认一张卡放一份模型，八个独立进程分任务或分样本。** 只在空闲卡上启动，按 UUID 认卡。无需等待八卡齐备。质量评测沿用独立进程和单一代码版本，长队列统一调度。下面是一种满卡时的可行排法，卡号不绑定方法。

| 波次 | 八卡同时空闲时 | 何时转下一项 |
|---|---|---|
| 准备与预检 | 一卡原入口回归，一卡新宿主 dense，一卡测试选择器，其他卡在对应输入就绪后逐步启动。CPU 同时下载、核哈希、做清单和评分单测。 | 首个合法输出就核配置、显存与位置，避免八卡同时复制同一错误。 |
| R1、R2 | MMBench 和 POPE 各开 dense、64、192 共六个 worker，另两卡 TextVQA dense、192。先结束者领取 OCRBench 1008² 任务或长尾分片。 | 不要求波次同步。先把所有正式配置跑小样本，再铺开。 |
| M1 | 八个主 worker 分别跑 D、Z、U、V、N、Q、B、C。A、L 与剩余长尾按预计完成时间回填。 | 同一方法可多卡分不同图，分组 ID 与卡数无关。标签与清单先锁，禁止抢写同一 CSV。 |
| M2–M4 | 按模型与预算组织队列，优先补完整配对；开发诊断与受阻源重试穿插。 | 容量不足时先放弃未启动 P2，保留失败及未完成状态。 |
| 正式计时 | 每套 dense 与候选在同一张独占卡交错串行。优先留同一 NUMA 域安静窗口；另一域可做不干扰的质量验收。 | 若检测到 CPU、I/O 或功率竞争使时间不稳，安排整机安静窗口复测。 |

### 后台由执行端自行组织

建议用一个 `tmux` 会话或等效持久化方式管理四项职责。可以合并进程，保留可查询状态和日志即可。

1. **资产准备**　单写者下载、断点续传、锁文件、原子改名，校验通过才发布 ready。数据集解压和图像索引不要在八个 rank 重做。对超时、429、临时断网换源与退避，校验 SHA 或官方内容证明。复用同一上游正式目录，隔离新 wrapper 和临时副本。
2. **作业队列**　按 `run/config_hash/source/split/model/arm/K/shard` 唯一定位，领取分片时加锁，输出经 flush 和校验后原子标记完成。每个样本带完整 ID。可将同一图组按哈希映射到固定数量的逻辑分片，worker 从队列动态领取；长回答组单独归队，允许改变 worker 数而不移动已完样本。恢复时仅接受配置、输入、代码、评分器哈希匹配的完成记录，部分写入文件隔离回读。旧 S²Prune 会按已有 CSV 跳题，重试不得仅因文件存在判通过。
3. **资源与进度监视**　记录 UTC、UUID、PID 与进程启动时间、已完成数、最后成功 ID、速度、错误、GPU·h、磁盘和心跳。结合日志、I/O 和历史分片耗时判断长尾。NVML 可能短时残留退出 PID，核对进程归属与时间窗口后再判冲突。只回收确认属本次作业的进程。多进程若需通信，使用彼此独立的有效非零端口。可参考[已有调度器](../../tools/latency/schedule.py)、[进程守卫](../../tools/latency/worker_guard.py)和[占用核查](../../tools/latency/occupancy.py)，先去掉旧实验路径和方法假设。
4. **合并与唤醒**　主控持续检查分片与数据源。异常、队列低水位、首次有效样本和整批完成时通知当前 CLI；不支持事件时让等待命令在上述条件返回。断线后先读存活进程、队列租约及证据，再接管。执行端持续跟到分析、验证和报告完成，不能把启动后台任务当成交付。

### 自动排障表

| 触发 | 允许自行采取的动作 | 验收底线 |
|---|---|---|
| 下载、依赖或 CUDA 扩展失败 | 复用可靠缓存、换镜像、建隔离 venv、调整非核心依赖、补兼容 wrapper | 记录命令、freeze、git diff 与上游 SHA。输入、算子或后端变化必须分组重验。 |
| 质量单卡 OOM | 先释放本进程冗余缓存和全层输出，避免整序列词表投影；必要时同 NUMA 两卡显式按层切分，最多四组，首卡含视觉塔、embedding、首层，逐层核设备与 KV | 先做新旧 logits / 输出等价检查，同配置 dense 复测。不能为过显存暗改精度、量化、分辨率、预算或早停。不要把双卡串行切层当两倍吞吐。 |
| 延迟 OOM、外来进程、频率异常 | 记录现场并另选独占卡，全组重新预热。单卡仍 OOM 则单列缺测 | 不混用跨卡时延，保留质量，其他单元继续。 |
| 错位、重复、NaN、空输出 | 先冻结错例，单图逐层比对；定位受影响分片并作废重算。ID 偏移必须回查原始图、题、标签 | 无效回答保留在分母；技术失败以 incomplete 留档，不得当作有效零分或悄悄删题。 |
| 分数偏差或修复 | 冻结原始预测，先 score-only，必要时重放最小差异集。修复影响所有臂时同步重验，独立复测另建父子记录 | 记录旧值、证据、修复、复测。正文同时报告未解释偏差。 |

**耗时和显存估算**　旧 7B 在 672²、192 档 NVML 约 17.528 GiB，单题均值 TTFT 约 405 ms，dense 约 471 ms；旧固定题的视觉塔约 277 ms。单卡 24 GiB 先验收短生成。1008²、DPP 和长回答另测。P0 约 36,987 个通用实例，加 10×(4,891 + TRODO 留出量) 个工业实例；若留出约 1,900 张，合计约 10.5 万。按 0.5–1.5 秒/实例粗估仅主要评测的串行单卡时间约 15–44 GPU·h。另有约 11.5 万个 P0 正常校准实例。P0 总约 22 万次前向，按同一粗估约 31–92 GPU·h，未计重试、适配与测速。P1/P2、缩图校准按同法滚动核算。每组首批实测后按剩余题数、真实生成长度、并发实测吞吐和排队时间更新 ETA，禁止按卡数直接线性外推。日志与选点优先存稀疏索引，避免长期保存全量 attention、特征和全词表 logits。

<a id="结果分析"></a>

## 8　评分与 Routing 诊断

### 8.1 任务质量

| 任务 | 主指标 | 分析与评分规则 |
|---|---|---|
| TRODO | 完整显示串 exact match、微平均 CER | 以 XML 可核的字符顺序、点位及 JSON 数值一致性先冻结答案。仅统一全半角并去首尾空白，完整匹配数字和可选小数部分；保留前导零，禁止抽取第一个看似正确的数字。无法核实的字符标注分开报，仅数值可核的另报 numeric exact。无效、拒答、截断计整串失败，CER 以空串计，另报原文和有效率。按机械/数字、字符高度、点与前导零分层。在点位可核的子集报漏点、错位和无点样本假点。 |
| MVTec AD、VisA、KSDD2 | 图级 AUROC、AP、固定工作点召回和实际误报率 | 使用 s，逐类别计算，库内以类别宏平均为主，KSDD2 单列。只在正常校准集上确定各类每臂阈值，按升序第 ceil(0.95n) 个取值、严格大于为报警，目标校准误报率 5%。正式集报告实际 FP/正常数与 TP/异常数。另用相同宿主 dense 阈值评估所有压缩臂的分数漂移。小样本同时给原始计数，单类缺正或负则 AUROC 记 NA。 |
| 通用代理 | 原始 scorer 的绝对值和相对本机 dense 的差值 | OCRBench 报总分及分项，TextVQA 报题均软分，POPE 分开报 yes/no、TPR、FPR、F1 和错答方向。阈值、文本归一化和数据集协议不同的分数不合并。 |

每个确定性对照保存同图配对结果。对二值正确性列出两者都对、dense 对压缩错、dense 错压缩对、两者都错；分别以 dense 原本正确和错误的数量为条件分母。软分直接报逐题差。不同任务按图或实体重采样，类别内分层做 2,000 次配对 cluster bootstrap（seed 42），重算指标差和 95% 区间。若有效独立组太少或退化重采样频繁，列每组原始结果及有效重复数。主对照预先指定 C−B、C−L、Q−N、同选区 DCT−Pooling。多组切片均按探索性结果呈现，不能以区间跨零宣称等效。

### 8.2 从每次选点追到任务错误

每个样本保存原尺寸到实际输入和网格的映射、每格原图范围、粗区边界、分数、名额、选中索引、保留顺序和生成结果。**网格交叠衡量空间覆盖，不能直接表述为模型看见的全部信息**。视觉塔早已有上下文混合。全图缩放与局部汇聚须单独标记，避免把汇聚区域的完整支撑算成所有细节都保留。

1. **区域是否得到足够预算**　对有掩码的每个异常实例或字符框 T，以选中原生格在原图的并集 R 计算面积覆盖 `|R∩T|/|T|`，另报零覆盖率、覆盖 ≥50% 的目标占比和字符全部命中率。对缺陷同时给按图和按连通域结果，连通域只是掩码派生对象。比较目标区预算占比、相对同面积均匀期望、背景预算和补边浪费。对 M3 只按全保重点块算细粒度覆盖，余块另报有效槽数与表示方式；Z 只进质量–代价表。
2. **预算被谁拿走**　对正常训练图冻结 Laplacian 方差的第 10、90 百分位和亮度第 95 百分位。按类别分正常强纹理、高亮、低纹理、微小缺陷和低对比缺陷。微小预设为缺陷面积占图 <0.25%；对比以掩码内与邻接外环灰度均值绝对差计算，灰度归一到 [0,1]，外环为原图膨胀 5 像素后扣除所有异常区域，以 0.05、0.15 为界分组，外环无效记 NA。高亮仅作反光代理。绘制配额、掩码、实际点叠图；每类从两向翻转和两者都错按 ID 哈希各取最多 5 例，附总分母。
3. **同图换问**　POPE 保留同图六问，比较选点 Jaccard、目标存在/缺失的误判差。只打乱路由器读到的题干，保持送给 LLM 的正确问题不变。区分逐图固定的路由与逐题重算。对图像先于问题且使用因果注意力的 Qwen，检查首层视觉 ERC 是否随问题变化；若位置和像素相同却变化，先查实现和数值误差。工业固定提示只能说明此类指令有无帮助。
4. **覆盖增益是否能救回答案**　仅在有标签的开发样本，分别对 V、C 的当前 K，在相同插点用最多 8 个漏掉的目标格替换等量已选背景格。先按目标交叠降序补，背景按重叠升序及原索引决定，保留原顺序与同一 K。对照用相同数量随机未选格替换同一批被移除点。报两向翻转和净增益。该干预使用真值，仅估计覆盖改进机会，无法充当部署方法。样本若无可交换格，说明排除原因。
5. **表示是否仍有价值**　M3 分别计算同选区的 DCT−Pooling、同编码的 Laplacian−均匀及两者的差中差。位置、精度和 token 数保持一致。对跨块数字、点、划痕单列边界切片。开发组可平移块起点复核，边缘策略和实际 K 必须一致。

### 8.3 把结果转化成下一项研究决定

| 看到的组合 | 首要排查和建议 |
|---|---|
| C 优于 B，C 与 L 接近 | 优先研究复杂度配额。对正常强纹理组核误报和预算挤占，再决定是否学区域评分器。 |
| C 优于 L，C 与 B 接近 | 主要线索是防扎堆，优先试更廉价的分层采样或空间覆盖约束。 |
| 覆盖差、真值换点比随机换点救回更多 | 预测“多给这块名额能否纠错”值得继续。用开发集生成候选监督，另案训练。 |
| 真值覆盖已高，答案仍错 | 查原始 M-RoPE、字符几何、读出与整体参照。再看 M3 是否支持换编码。 |
| Q 提高正例召回，同时推高正常误报 | 估计问题引导的收益与错误代价，研究对问题权重的校准，保留无条件分支。 |
| Dense 原图也差，放大或裁剪能救回 | 转向更高输入分辨率、局部重读或视觉塔更早位置；若均差，报告宿主能力下限。 |
| 缩图在相近 TTFT 追平，或路由耗时吃掉节省 | 报告该预算下的负结果。仅在质量优势明确的切片继续投入。 |

每条裁决至少给相同样本上的差值、区间、分母、失效案例和仍可解释差异的因素。不同模型、不同库方向相反时分别说明，不强制选一个总冠军。


<a id="测速"></a>

## 9　速度、资源与公平比较

遵循[延迟规范](../../../../../protocols/latency-measurement.md)。真实全流程重跑，离线复用特征仅服务选择器诊断。P0 以 7B 的 D/Z/U/V/N/Q/A/B/C/L 为对象，P1 增加 3B 的 D/Z/V/Q/C 和 7B 的 M3。固定同一套已冻结的文字读取与缺陷图样本，各 10 张预热、100 张正式，缺陷按库、正常和异常平衡抽样。TRODO 受阻时用 TextVQA 补通用测速并标明边界。固定 seed、ID 列表与运行顺序，按输入尺寸和形状分桶。每卡都跑自己的 dense，A/B 交替并反向复测，周期间记录 GPU 温度、时钟、功率、占用与主机负载。

| 测量 | 计时边界和复核方式 |
|---|---|
| 真实单请求 | 从内存 RGB＋问题起至首生成 ID 返回并同步为 TTFT；至自然停止为 E2E。记录实际生成长度、空输出和 TPOT。缺陷候选打分另计到两串分数可用。禁止拿只生成一词的 OCR 计时输出评价质量。 |
| 固定长度 | 选一个读数和一个正常或异常样本，20 次预热、100 次正式，强制 1/16/64 token，记录首词与贪心前缀一致性、均值、中位数和 P95。 |
| 分段 | 预处理、视觉塔含 merger、路由算法含 CPU 排序/搬运、LLM prefill、词表投影、decode。另列整段无钩子时间。S²Prune 原生 prefill 已含路由，做分段加和时剔除重计。同步 CPU 墙钟与 CUDA event 分开解释。 |
| 资源 | PyTorch 峰值 allocated/reserved、NVML、每层 KV 形状与字节、视觉/文本/生成行数。逐项记录卡 UUID、后端、精度、CPU 亲和性。 |

**避免重现上次的计时偏差。** CUDA profiler、内核检查和正式 timing 用不同 PID，正式进程从未启用 profiler，先完成计时再用新进程采 trace。旧机出现过关闭 profiler 后仍变慢、短时残留 PID 和少数长尾。保留原样本和全分布，找到竞争或异常的证据再重测。如果换 eager 为 SDPA，要新建完整的匹配组并先比较预测，不能只给某一方法换更快后端。

**等时缩图**　在 dev 上以 28 的整数倍试 308、392、448、504、560、616、672。对 7B C、V、Q 分别找 TTFT 中位数最近的尺寸，在测试前冻结。目标相对差 ≤5%；达不到则给相邻两点与实测差，不能内插准确率。对命中尺寸补同模型同清单的完整质量。另画质量与 TTFT、E2E、峰值显存的关系，给出每个库非支配点。若只省 prefill 或不省总时间，按实际边界报告。

<a id="最终验收"></a>

## 10　验收与 CLI 最终交付

**中间产物契约**　文件名可调整，索引必须能从一行汇总追到输入、代码和原始输出。执行端依据[运行规范](../../../../../protocols/reproducibility.md)、[公平评测](../../../../../protocols/benchmark-evaluation.md)与[登记格式](../../../../../tools/README.md)操作。

| 交付 | 最低要求 |
|---|---|
| 输入与实现 | 资产锁、归档及解压清单、分组去重表、split 清单、提示模板、解析后的配置与哈希、实际命令、完整环境、Git SHA、dirty diff 与新文件快照、各方法来源及偏差。 |
| 运行证据 | 每个逻辑 Run 有 UTC/host/UUID，分 attempt。独立日志、GPU·h、起止时间、退出码、峰值、失败原因、父 Run 和重试关系。大文件登记 URI、字节与 SHA-256。重评分使用 score-only 记录。 |
| 逐图数据 | 每题至少记 source/split/group/image/question、模型和臂、K 与实际长度、原始输出、无效原因、金标、逐题评分或 Yes/No 对数似然、选点文件引用、掩码覆盖与失败分组。独立的计时表通过同配置和 ID 连接。 |
| 报告 | `REPORT.md`、`results/metrics.csv`、配对差与区间、误报漏报表、`acceptance.json`、资源账本和复验入口。至少给一张质量–时延图、一张覆盖–错误转移图、一组同图多方法可视化。工业材料按许可在本人目录内浏览。 |
| 结果检查 | 每个计划单元有 passed / failed / incomplete 或明确未派发原因。ID 集与预期完全一致，无重复、标签漂移和未解释丢行；按 ID 显式连接，禁止仅靠 zip 顺序。抽查原始输出，在独立 CPU 进程从冻结预测重算全表。代码与记录可定位每个异常分数。 |

**最终报告首页回答五个问题**　哪些论文行与本机一致、哪些仍有分差？在约三分之一预算时每类任务哪个方法最好，代价是多少？区域分配、区内代表和问题权重分别改变了多少次错误？小数点、小缺陷和复杂正常件最主要的损失发生在哪个环节？下一步优先做哪一项实验，什么结果会推翻该决定？

交付前核查证据与哈希、运行登记、生成索引、报告链接和状态。保留负结果和作废链。服务器原件与独立备份分列，未获授权不额外外传或执行 Git 提交推送。交接信息只含结论、剩余阻塞、实际资源消耗、报告与原始证据位置，以及最短重放命令。

### 计划落笔时的状态

| 对象 | 阅读 / 代码 | 资源 | 里程碑 / 最近结果 |
|---|---|---|---|
| S²Prune、Bifocal 历史配置 | partial / core-path-verified，见旧报告 | 历史 ready，本轮须重验 | bounded-repro-verified / passed，仅原范围 |
| R1 新预算及通用四库 | partial / 原路径 core-path-verified，新组合待接 | requirements-listed，权重分片与数据文件已见 | not-run / n/a |
| R2、V、Q、FastV | partial / 链接源码 core-path-verified，公共移植 unchecked | requirements-listed | not-run / n/a |
| TRODO | 发布页与清单已核 / 本地接口 unchecked | blocked，包体可达性待解 | not-run / n/a |
| MVTec AD、VisA、KSDD2 | 来源及划分已核 / 本地接口 unchecked | requirements-listed，仅 HEAD 成功 | not-run / n/a |
| 新消融、工业 scorer 与自动流程 | workspace-inference / unchecked | requirements-listed | not-run / n/a |

**复核记录**　独立回读及结构复查核实 R1/R2 样本数、四库拆分、原版选点与服务器参数。原拟直接复用所有 prefill 路径，实查存在 576 断言，改用分开的变长适配并要求逐层复验。均匀配额与子格覆盖分开比较。全部 AC 能量的归一化比例退化为对比度统计，追加指定频带。上述为静态修正，GPU 等价性、数据包内容和运行时间均待现场验证。
