# R01 同图读出索引

[reuse.py](reuse.py) 供后续 **A 与独立正常校准的质量前向** 使用。它只索引已经验收并登记的 R01 原始读出，不产生新预测，不能用于速度测量、独立重复验证或其他数据角色。构建和使用均受 [PLAN §3–4](PLAN.md) 的输入等价条件限制。

## 生成

由 [study.py](study.py) 分配 CPU Run。登记 `program=reuse.py`、`kind=analysis`、`parents=pred=["R01"]`、`samples=["A","calibration"]`、`code=["test_reuse.py","REUSE.md"]`、`outputs=["readouts.sqlite","summary.json"]`，另给唯一名称、决策路径及空间预留。正式构建在本实现步骤未运行（unverified）。

1. `study.info("R01")` 检查研究记录、通过状态、回执与分片哈希。再核父 Run、模型、672²、BF16、SDPA、TF32 关闭、全行投影的 Yes 9454 减 No 2753 读出、样本清单、逐图 ID、角色、图像哈希和臂顺序。
2. 对照父回执中的缓存索引，逐图核原 cache 文件 SHA-256 和样本、模型、正常库身份，重算视觉张量、完整位置、ID 和掩码哈希。保留完整提示 613 行，包括原图 576 格和 37 个文本及特殊符号。按严格升序的选集重新拼出 229 行压缩后的三轴位置并核对字节哈希。Full 保留原 613 行。
3. 每张图的每个不同输入选集只存一次。首条必须是实际执行前向的臂，后续同选集臂必须指向它。每条都核对真实轨迹排序后等于选集，并核验分差完全等于 Yes 减 No。同选集须有完全相同的三个浮点值和压缩后位置。SQLite 中的独立读出条数需与 R01 的 `primary_forwards` 一致。
4. `out/summary.json` 记录相对于 R 的 `path`、`sha256`、`bytes`、`source_run`、`cache_index`、来源凭证、样本与分片摘要、原预测数、去重后读出数及实际执行臂计数。数据库和逐图信息留在运行端。生成需读取原提示缓存，预留足够读盘时间。

## 读取

由调度器核验本索引 Run 已成功登记、数据库文件与摘要，并将数据库相对路径及 SHA-256 锁进后续任务的 assets。显式绑定原 R01 Run ID 与其缓存索引摘要。只有真实加载该缓存并按 [frontend.read_cache](frontend.py) 验证完整性、复核当前提示签名后才可查询。模型、提示、预处理、位置、掩码、投影、精度与评分函数必须沿用 R01。以下为接入示意。

```python
from reuse import Reader

with Reader(relative_path, locked_sha256, source_run=cache_run) as reader:
    assert reader.metadata["cache_index"] == verified_cache_index_sha256
    hit = reader.lookup(sid, prompt_signature(prompt), sorted_selected)
```

`sorted_selected` 为 Full 的空列表或 192 个升序、唯一的 0–575 原格编号，允许对应元组。未知 ID、签名不符、预算不支持或非规范选集均报错。已验签同图没有完全匹配的选集时返回 `None`，必须执行新的语言前向。命中返回 `(source_arm, dict(score, yes, no, position_hash))`，原样保存 R01 来源 Run 与实际执行臂。新臂仍需独立计算分支、动作、逐步轨迹与选集。优先级轨迹可以不同，实际送入模型的升序行必须完全相同。不得复用分派、轨迹、标签或报警。读取端以 `mode=ro&immutable=1` 打开并启用 `query_only`。

## 审查要点

- `metadata.data` 是单行 JSON，包含冻结协议、父回执、原始缓存索引与分片摘要。`images.sid` 唯一，`signature` 依次拼接四个原始 SHA-256 字节串，顺序为 visual_hash、position_hash_full、ids_hash、mask_hash。其余三项必须为 n=576、text_rows=37、grid=[24,24]。
- `readouts` 以 `images.id` 与 `selected` 为联合主键。压缩选集是 72 字节小端位图，第 i 位表示第 i 格入选。Full 用零长度 BLOB。位图保留全部成员信息，升序约束使输入序列唯一。`arm` 为原实际执行臂。`payload` 按 `>ddd32s` 存分差、Yes、No 和位置 SHA-256，保留三个二进制双精度数的原始位。
- CPU 合成复核命令为 `"$PY" -m unittest -v test_reuse`。覆盖相同签名跨 ID 隔离、不同轨迹同选集、空选集、缺失选集、原始分数精度、签名与位置漂移、父来源错误、缺行和只读约束。合成复核未触及正式样本或预测。
