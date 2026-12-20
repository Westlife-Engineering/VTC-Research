# Real-IAD 1024 原件、角色与 S0 样本锁

2026-12-20 · gpu41 · Tier 3 CPU 数据准备 · [S0 计划](PLAN.md) · [共用拆分约定](../MLLM-EVALUATION.md#2数据分工和隔离) · [执行摘要](results/DATA.md)

Real-IAD 1024 使用 Hugging Face 修订 `6713deac4c5fb286c2139b2d674258a25af5ddde`。原件位于 `/home/zengzx/vtc-assets/datasets/industrial/Real-IAD`。发布目录说明该版本为 1024² 下采样版。完整 `realiad_jsons/{category}.json` 的 `train` 和 `test` 都用于枚举视角和掩码，原划分记录为 `official_split`。多视角依据官方样本目录、每目录五个相机和采集时间一致性核对。目录的 `S...` 序号只在该目录路径内使用。没有从编号或时间戳推断跨目录配对。发布数据之外的 ADOPD、正常对应框、裁图和衍生问答不进入此锁。[CVPR 2024 正式论文 §3.1，PDF p.3，印刷 22885](https://openaccess.thecvf.com/content/CVPR2024/papers/Wang_Real-IAD_A_Real-World_Multi-View_Dataset_for_Benchmarking_Versatile_Industrial_Anomaly_CVPR_2024_paper.pdf#page=3) · [官方归档](https://huggingface.co/datasets/Real-IAD/Real-IAD/tree/6713deac4c5fb286c2139b2d674258a25af5ddde) · [发布组织与缺陷词表，2026-12-20 核对](https://realiad4ad.github.io/Real-IAD/#dataset-organization)

原始同视角 PNG 和 JPEG 校验 ZIP CRC 与 SHA-256。JPEG 另外计算带原始尺寸的 decoded RGB SHA-256。每个掩码核对它与 JPEG 的路径、1024² 尺寸、单帧、方向和单通道编码。官方像素 AUROC 在评估前把灰度值 `>0` 设成前景，S0 按相同规则从 1024² 原件定义前景，再投影至 24×24 格。目录记录原 PNG 及其 SHA-256、前景像素数、灰度级数量和 `>=128` 的像素数供审计。显式 `OK`、`mask_path=null` 且有有效阳性兄弟视角的异常工件视角标为 `invisible`；原件全零但标签异常的视角剔除。`fire_hood` 的两件发布目录标 `HS`，相机文件名和七个有掩码视角的官方代码标 `QS`。目录保留两套代码，该组按同视角掩码作二元监督，类型字段留空。[官方代码 `98c28ffbe95b380d17a3777d77219152368c19e9`，`explicit_dataset.py` 掩码读取](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/datasets/explicit_dataset.py#L158-L178) · [同版本 `eval_helper.py`，`EvalPerPixelAUC`](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/utils/eval_helper.py#L264-L274)

## 拆分与提图

按 `SHA-256("42/category/<category>")` 排序，末六类整类留出。先将同实物的五个视角和源字节或 decoded RGB 完全相同的视角连通。跨类别的连通组整体隔离。已核的相同字节及相同 RGB 可定位到原件，近似图像相似度与未知采集历史未核。每个开发内类对剩余连通组按种子 42 的 `object` 哈希排序，索引 `⌊0.8N⌋` 和 `⌊0.9N⌋` 切为训练区、校准区和开发区。在开发区用独立的 `development` 哈希对半切设计与封存复核。训练区用 `bank` 哈希另留最多 32 件全部视角均正常的工件，正常库和 S0 训练分开。

- 训练清单以类别、可见性分层，同时优先不同实物和来源指纹。冒烟取同序前 128 图，训练共 4,096 图。
- 验证从设计区等轮次取正常与可见异常，同类同视角源哈希或 RGB 去重并限制每个连通组一个视角。设计区共取 512 图。
- 校准、封存复核、整类留出均未进入 S0 训练或选模，正常库也未提图。类别与物件角色可从锁定目录复查。

## 文件接口

以下文件留在 gpu41 的 `/home/zengzx/vtc-runs/efficient-industrial-vtc/E003/real-s0/data`。

| 文件 | 用途 |
| --- | --- |
| `lock.json` | 注明归档验签、数据与脚本版本、角色计数、样本与记录文件 SHA-256 |
| `sources.json` | `s0.records.real_sources(path, sha256, root)` 所需记录；`image` 和 `mask` 相对于上述 `data` 根目录 |
| `splits.json` | `train`、`design`、`smoke` 三个键及固定视角 ID 序列 |
| `catalog.jsonl` | 每个官方视角完整记录，含 `view_id`、`object_id`、`group_id`、`role`、`camera`、`category`、`official_view_code`、`object_defect_code`、`defect_type`、`visibility`、图和原始掩码 ZIP 成员、SHA-256；跨类冲突样本在此标为 `quarantine` |
| `catalog-design.jsonl`、`catalog-calibration.jsonl` | 单角色记录，复用 `lock.json` 内的对应摘要 |
| `originals/` | 本次冻结训练与验证视角的原始 JPEG 和掩码 PNG；冒烟重用训练原件 |
| `geometry-review.json`、`overlays-*.jpg` | 真实 `load_rasters` 的 CPU 样本检查、面积守恒和叠图 |

由 [materialize.py](realiad/materialize.py) 按指定视角 ID 和角色提图，调用 `locked_rows(data, lock_sha256, {view_id: role})` 后再调用 `originals(rows, output)`。两个公开的单角色目录可直接用于共用制题，后续 E001/E002 可读取 `image_member`、`mask_member` 与 `defect_type`，再从 `archive_path` 中按哈希提取所需原件。

## 复跑命令

在 gpu41 的本实验目录执行。使用全新 `data` 目录保存复跑。同一次归档验证的 `assets/verified.json` 和 `assets/archives.tsv` 重新用于校验。

```bash
dataset="$HOME/vtc-assets/datasets/industrial/Real-IAD"
run_root="$HOME/vtc-runs/efficient-industrial-vtc/E003/real-s0"
repeat_data="$run_root/rebuild/data"
py="$HOME/vtc-envs/block-local-official/s2prune/bin/python"
mkdir -p "$repeat_data/tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' TMPDIR="$repeat_data/tmp"

taskset -c 8-13,24-29,40-45,56-61 "$py" -m realiad.audit \
  --dataset-root "$dataset" --output "$repeat_data/audit-native" --workers 14
taskset -c 8-13,24-29,40-45,56-61 "$py" -m realiad.freeze \
  --dataset-root "$dataset" --audit "$repeat_data/audit-native" \
  --verified "$run_root/assets/verified.json" --output "$repeat_data" --workers 6
lock_sha=$(sha256sum "$repeat_data/lock.json" | cut -d ' ' -f 1)
taskset -c 8-13,24-29,40-45,56-61 "$py" -m realiad.review \
  --data "$repeat_data" --lock-sha256 "$lock_sha"
```

若按计划触发扩样，`realiad.freeze --training-views 8192` 写到另一运行根的 `data`。训练顺序的前 4,096 图以及冒烟名单、设计验证名单由同一排序复现。扩样尚未提图。
