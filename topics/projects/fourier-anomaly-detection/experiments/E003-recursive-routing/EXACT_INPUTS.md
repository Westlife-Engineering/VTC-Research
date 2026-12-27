# D91 逐图去重的原始 LM 输入

Tier 2 静态实现。由 `exact_inputs.config()` 登记，决策记录为 [R91](records/R91.md)。D91 只为同输入的数值复核整理证据，禁止把这些材料用于线上路由、跨图复用或修改原报警。原 yes、no 分别是对 BF16 首位向量做 FP32 log_softmax 后的两个值，score 为二者作为 Python 浮点数之差。原始 BF16 双 logit 必须由 R91 实际前向另取。

## 固定来源与覆盖

- 父为 D86 和 [score_precision.py](score_precision.py) 中的 PRED。核登记 ID、收据、D86 程序和配置、清单与 summary 中的逐臂来源映射。study.info 重新验签各登记源的 predictions.jsonl。只取 D86 指定的 28 臂，各 2,381 张 A 和 9,840 张独立正常校准，合计 342,188 个图臂记录。拒绝外来图、重复、缺失或来源不符。其他已登记臂不参与分组。
- 比照 [worker.get_cache](worker.py) 核 R01 已验证的 review、cache_index.json 指纹、逐图 ID 和图像 SHA。逐臂核对 [frontend.prompt_signature](frontend.py) 的全部七键，即 visual_hash、position_hash_full、ids_hash、mask_hash、n、text_rows、grid。固定为 576 格、37 个文字位置、24×24 网格。D91 使用已验收的缓存索引，不逐个重读实体张量。
- 每个 selected 必须是严格升序、无重复的 192 个原格号，取值 0 至 575，且与真实 order 的排序结果相同。贪心顺序可以不同。逐图按 selected 分组，组内 position_hash 和原 score、yes、no 必须逐字节一致，分数须有限并满足 score = yes − no。相同选集出现分歧立即报错，不允许拆组掩盖。不同选集或不同图像即使分数相同也各自保留。
- 同一图内分组按 D86 臂序首次出现排列，组内臂同序。原始分支按臂单独保留。这里的唯一组数只代表待复核 LM 输入数，不是样本数，也不能代替原始推理计时或独立观测数。

## 执行端文件

预留 800,000,000 字节。输入索引和逐图证据保留在运行目录。

| 文件 | 内容 |
| --- | --- |
| out/inputs.jsonl | 按字符串 ID 排序，每行一个图像对象，UTF-8，行尾 LF |
| out/index.json | 顶层 meta 与 offsets。offsets[sid] 为字节偏移、含 LF 的长度、含 LF 的 SHA-256、唯一组数 |
| out/summary.json | 完整 meta 加 index_sha 及 counts。counts 按角色记录 images 和 unique |

每行键为 `id, role, sha256, signature, cache_sha, branches, groups`。sha256 为原图指纹，cache_sha 对应 R01 缓存索引的 file。signature 为完整 prompt 签名字典，branches 为原臂名到原分支。groups 中每个元素为 `{selected, position_hash, yes, no, score, arms}`。arms 是该输入覆盖的全部原始臂名列表。

meta 保存 D91 的 run、R01 的 source_run 与 source_receipt、cache_index 指纹、samples、arms、inputs（原臂名到来源标签）、parents、receipts、config_hash、version、images、predictions、unique、bytes 与 sha256。最后两项专指 inputs.jsonl。生成器逐行读回复核组、顺序、分支、总量和内容，再核文件总指纹。

## R91 读取

以下为接口示意，**unverified**。index_path 可以是绝对路径或相对 R 的路径，index_sha 必须取自已验收 D91 的登记证据。source_run 为 R01 的运行 ID。

```python
from exact_inputs import Reader

with Reader(index_path, index_sha, source_run=r01_id) as reader:
    if reader.meta["run"] != d91_id:
        raise ValueError("D91 lineage mismatch")
    loads = [(sid, reader.count(sid)) for sid in reader.ids]
    for row in reader.rows(shard_ids):
        sid = row["id"]
        groups = row["groups"]
```

`len(reader)` 为图数。`reader[sid]` 用 pread 读取单图，`reader.rows(ids)` 按调用方顺序取图，`for row in reader` 遍历全部。初始化只读索引并核指纹、偏移连续性、组数和文件长度。读取时验证该行独立哈希、图 ID、签名格式、臂分组与数值约束。各工作进程只需解析本分片的行。单行校验不覆盖未读取的行，正式资产锁仍可用 meta.sha256 核对全文。

R91 另须将清单 ID、角色、图像 SHA 与该行对齐，用已验签的 R01 缓存索引核对 cache_sha 和 signature，按 [read_cache](frontend.py) 复核实体文件哈希、模型及库元数据。恢复后的 prompt_signature 应与该行严格相同。每个唯一组按原 selected 复现实际压缩位置，核 position_hash 及原 FP32 读出，再独立记录该次 BF16 首位原始双 logit。分派和选择均不重算。

## 合成检查

`python -B -m unittest test_exact_inputs` 为 **unverified**。测试使用合成样本与临时目录，覆盖同图异序合并、跨图隔离、同分异读出、位置或签名冲突、错臂与缺失、UTF-8 字节偏移、单图读取、索引和数据行破坏。
