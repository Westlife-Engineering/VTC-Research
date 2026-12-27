# E003 样本清单和分辨率预检

2026-12-26 · gpu41 · Tier 3 · [计划 §4](PLAN.md) · [冻结清单摘要](configs/split/lock.json) · [逐产品分母](configs/split/products.csv)

本页数量为 local-measurement，规则为 workspace-inference。样本清单已冻结。B 仅完成源数据校验、标签分层和清单写入校验。此步骤未读取预测、提取模型特征或评测 B。B 和 latency_B 的评测共用 [ROUND](ROUND.md) 的一次性开启条件。A、B 均为历史选型已见数据，无独立新批次 C。

## 冻结决定

按库、产品和组标签组合分层，使用原 group_id。预览只用组和标签。MVTec AD 三成预览中 B 有微小 38 张、正常 141 张、全异常 378 张，各自最大组占比为 2.632%、0.709%、0.265%。微小单图变化超过 2 个百分点，按原计划改为约一半。VisA 保留三成。下表每项写图数 / 组数，全异常包含微小。

| 数据库 | 分区 | 正常 | 微小 | 全异常 | 微小单图变化（百分点） | 微小最大组占比 |
|---|---|---:|---:|---:|---:|---:|
| VisA | A | 674 / 674 | 506 / 505 | 842 / 841 | 0.198 | 0.395% |
| VisA | B | 288 / 288 | 216 / 216 | 358 / 358 | 0.463 | 0.463% |
| MVTec AD | A | 236 / 236 | 60 / 60 | 629 / 629 | 1.667 | 1.667% |
| MVTec AD | B | 231 / 231 | 63 / 63 | 629 / 629 | 1.587 | 1.587% |

B 实际占 VisA 图数的 29.88%、MVTec AD 的 49.86%。各端点原池与预览分母、最大组数及占比、单图粒度和描述性标记见锁文件的 `datasets`。分母粒度通过只说明单图变化未超容差。仍须按计划检查变化组数、区间退化和留一组敏感性。

- VisA 的 macaroni2 没有其他异常，A 中 candle 有一个双图微小组。VisA 校准有三个双图正常组。
- MVTec AD 的 bottle、metal_nut、tile、wood 两区均无微小。cable、hazelnut、toothbrush、zipper 各仅一张微小，均分入 B。transistor 唯一微小图分入 A。空分母留缺。两个库都没有混合组。
- 分配算法见 [split_pool.py](split_pool.py) 的 `split`、`resolve`。对每层整组按 seed 42、用途和组 ID 的 SHA-256 排序。B 配额按组数乘目标比例就近取整，半数平局按层哈希破同分。层内至少两组时两侧各保留至少一组，单组层按组哈希模 100 与目标百分数比较。混合组按 normal、tiny、other 顺序合并为一个层名。

## 角色、子集和输入

源为 [工业 E003 资产锁](../../../industrial-visual-routing/experiments/E003-industrial-quality/results/assets.lock.json) 的 VisA 20220922 和 MVTec AD 2019。数据包 revision、原 JSON 的 SHA-256 和源路径均在锁文件。依照 [E005 partition](../../../industrial-visual-routing/experiments/E005-divprune-anomaly-routing/protocol.py) 重建并核对[六项有序身份哈希](../../../industrial-visual-routing/experiments/E005-divprune-anomaly-routing/results/roles.csv)。VisA 一个原隔离训练图仍排除。与历史基准 `970d749d34b866815169cec7f4c70072fa2914c6` 相比，本次工作树 HEAD `97e377afaa98635fcd0a0c9694c2cdb6bda0baeb` 的 E005 protocol.py、audit_inputs.py 和 roles.csv 相同。

[逐产品记录](configs/split/products.csv) 的零行保留缺项。各文件在 gpu41 的 `$R/manifests/<名称>.jsonl`，字节数、行数、组数及 SHA-256 在 `lock.json → files`。只读原图和掩码位于原清单的绝对路径。

| 名称 | VisA | MVTec AD | 来源及用途 |
|---|---:|---:|---|
| support | 384 | 460 | E005 正常支持图，按原产品及库内顺序。每产品 32，toothbrush 仅 12 |
| calibration | 6,932 | 2,908 | E005 独立正常校准，原序保留，只用于报警校准及其重抽 |
| scale | 24 | 28 | 剩余正常开发图按产品哈希抽两张。toothbrush 无剩余，不借用校准图 |
| latency_warm | 5 | 5 | 各库在五个不同产品各取一张剩余正常开发图。与 scale 和正式时延池隔离 |
| A | 1,516 | 865 | 开发，保留历史研究池相对顺序 |
| B | 646 | 860 | 保留复核，冻结后隔离 |
| smoke | 3 | 3 | regression 子集，candle 与 capsule 各正常、其他异常、微小各一张 |
| regression | 35 | 37 | A 各产品每个非空组标签层按哈希取一组 |
| latency_A / latency_B | 各 100 | 各 100 | 各自母分区内按正常与异常各 50 图。每层按产品轮转、组哈希抽取，整组不超限，再按组哈希混排两库 |

前六项互斥，共 14,633 张图、14,629 组，图像文件和解码 RGB 各有 14,633 种哈希。其余是母分区的固定整组子集，保留母分区 role。隔离边界沿用原近重复分组，未重新识别实物或重建近重复关系。

JSONL 保留 E005 字段，增加 `dataset`（VisA 或 MVTec）、`product`、`label`（0/1）、`tiny`（布尔）、`image`、`mask`（正常图为 null）、`role` 和 `group_label`。原 `split` 表示历史划分。微小按原像素计数满足 `0 < 400 × area < width × height`。掩码及其派生字段只用于抽样与事后评价。

## 执行与验证

仅 CPU。原隔离项之外的 16,174 张源图已逐一核对文件 SHA-256、RGB 尺寸和像素 SHA-256，2,458 张阳性图核对原掩码字节、尺寸、面积、标签、微小定义及历史网格投影，正常图核对零掩码声明。环境为 Python 3.10.18、Pillow 10.4.0、NumPy 1.24.4。下列命令记录本次执行，工作目录为本实验目录。重放须保留现有日志，冻结程序拒绝替换不同内容。

```bash
umask 077
set -o noclobber
export R="$HOME/vtc-runs/fourier-anomaly-detection/E003-recursive-routing"
export TMPDIR="$R/tmp" CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PY="$HOME/vtc-envs/block-local-official/s2prune/bin/python"
PYTHONPATH='' "$PY" -B -c 'import split_pool as p; print(p.encode(p.verify_source(4), True).decode(),end="")' \
  > "$R/manifests/source_check.json" 2> "$R/manifests/source_check.log"
"$PY" -B -m unittest -v test_split_pool > "$R/manifests/tests.log" 2>&1
"$PY" -B split_pool.py preview > "$R/manifests/preview.log"
"$PY" -B split_pool.py freeze > "$R/manifests/freeze.log"
```

[五项 CPU 测试](test_split_pool.py)均通过，覆盖阈值边界、混合组和次序、冲突拒绝、稀疏层、历史分母和子集完整性。逐文件落盘回读与预期字节一致后才发布锁文件。锁 SHA-256 为 `f5b8a9cf714217b91d8785e3502b909f80a236503e2044a1b4fc9e137fe6147c`。证据留在 gpu41 同盘，未验证独立介质副本。

## 2026-12-27　独立正常来源诊断

[normal_dev 单独锁](configs/split/normal_dev.json)及[复核](RESERVE_NORMAL.md)由原锁剩余的 1,541 个官方训练来源单例正常组生成。VisA 1,313，MVTec 228，已排除支持、校准、预热、缩图、跨组和重复。仅供 [R106](records/R106.md) 误报来源分析，不进入拟合、阈值估计或复核池。原清单和原锁保持字节不变。
