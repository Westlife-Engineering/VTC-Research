# R14 · 固定两条贪心动作，改变实际检索库

[选择器](compact_action.py) · [合成测试](test_compact_action.py) · [R03 缩库](REDUCED.md) · [原动作入口](route_arms.py) · [原始检索](frontend.py)

## 比较边界

以下设计说明为 workspace-inference。R14 的这个组件分别运行 b6_p_bin 的两个固定动作，保留各自的独立轨迹，供后续把门的决定和执行动作时使用的库分开比较。组件不执行分派、阈值拟合或语言模型读出。[worker](worker.py) 将选格顺序转为原行号升序，沿用原位置和首分读出。两个动作的质量记录要配对到相同查询、相同产品和相同物理库后才能用于门的重建。

| 上限 | L 动作 X_RO_2_FO | H 动作 X_OO_8_FO | 作用 |
|---|---|---|---|
| 8 | a14_r8_l | a14_r8_h | 小库动作 |
| 16 | a14_r16_l | a14_r16_h | 大库动作 |
| 32 | a14_r32_l | a14_r32_h | 恢复原库，供恒等检验 |

每产品从 R03 已验签的 D01 和 R00 来源读取原序 ID、留一张量和记录。每次建库用 [refs.plan](refs.py) 的 seed 42 复核完整随机排列。截取前缀后按原库图号升序，从 merger 存档只复制选中图的完整 BF16 行。每张图核对其 visual_hash，完整库另核对总哈希。实际参考图数取上限与原库图数的较小值。12 张的 MVTec/toothbrush 在 16 和 32 档使用相同的完整图集。

两臂通过新建的 `Fields` 对实际物理库求每格最近正常距离 A。L 复用原始稳定十近邻、残差和贪心路径，H 只需 A 和查询 Gram，无需排序取近邻。未选中的参考图不参加检索和残差。若从完整库直接复用近邻，可能读到已删除的图。即使只对 A 做重放，变更库大小也可能改变矩阵乘法分块和浮点结果。因此门重建用本次物理搜索的真实 A。

## 接口和核对

- `ARMS` 按 8L、8H、16L、16H 排列。`CHECKS` 为 32L、32H。`SPECS[arm]` 返回上限和原动作名。`config()` 沿用 [reduced.config](reduced.py) 的凭证和资产信息。
- `needs(arm)` 返回两个空元组。质量入口 `pick(f, arm, k=192)` 只从父对象获取查询和产品信息，忽略父对象的全库 A、近邻和中层特征。输出为原生选格顺序及字典。`branch="single"` 表示直接执行一条指定动作。门最终选用的分支由后续分析决定。
- `search_n` 是实际图数。`bank_signature` 对产品、原库大小、所选原图号、ID 哈希、merger 哈希、锁页标记和有效载荷求签名。可从 R03 的 ag 元数据独立复查。32 档对应 `ag_32`，其余用 `ag_random_8` 或 `ag_random_16`。若以未锁页 CPU 构造器复查锁页运行，须将 pinned 设为真。
- 质量阶段两臂的 `maps_sha` 均是实际 A 的连续 FP32 字节哈希，可与同输入、同产品、同物理库的 R03 ag 比较。仅 L 保存 `a_b64`，用标准 Base64 编码 576 个小端 FP32 值，共 2304 字节、3072 个编码字符。`decode_a(info)` 检查动作、长度、范围和哈希，返回只读数组。在线不写这两项。

```python
import compact_action as ca
import reduced
from control import digest

ag = reduced._Builder.open(name, False).host("ag_random_8")
assert l_row["bank_signature"] == h_row["bank_signature"]
assert l_row["bank_signature"] == digest(ca.project(dict(ag.metadata, pinned=True)))
assert l_row["maps_sha"] == h_row["maps_sha"]
merger_map = ca.decode_a(l_row)
```

## 在线和质量的计算范围

质量阶段每张图单独缓存同签名的 CPU A 和查询 Gram。先 L 再 H 时，H 可复用。先 H 再 L 时，L 必须重算检索以取得真实邻居。相同物理签名、动作、预算三者同时相等才可共用轨迹。用 `search_reused`、`route_reused` 和 `bank_bytes` 记录复用及实际搬库字节。不会在缓存中保留距离块、GPU 库、残差或近邻。

[online](online.py) 在计时前调用 `preload(name, arm, pin=True)` 构造独立单臂对象。每次 `host.pick(p, k)` 重新完成实际检索与贪心。主机只保留压紧的 merger 张量和轻量识别信息，无窗口、风险分布、留一表或中层库。按 576 × 3584 × 2 字节估计，每张参考图为 4128768 字节。单臂 `resident_bytes` 等于 `tensor_bytes`，`statistic_bytes=0`。两动作单独预装时分别记常驻量。以上只描述动作组件，部署完整二分门需另计分派所用的实际检索、统计及传输。

## CPU 合成复核

2026-12-26，gpu41，local-measurement。仅运行下列 CPU 合成测试，使用已有内核及运行目录 tmp 内自动清理的临时合成库。

```bash
source env.sh
taskset -c 116-119 "$PY" -B - <<'PY'
from control import R, lock, sha
with lock("timing", shared=True, wait=True):
    import unittest, test_compact_action
    assert (R / "build/e001-bank-0411767661d40dd40a2c1a3d.so").is_file()
    for source in ("compact_action.py", "test_compact_action.py"):
        print(source, sha(source))
    unittest.main(module=test_compact_action, verbosity=2)
PY
```

7 项测试通过。合成输入为 576 格、8 维 BF16。核对 32 图下的实际切片和 R03 元数据投影，12 图下的 16 与 32 档恒等、稳定十近邻与残差、两动作顺序、质量共享和独立请求、错误签名及错误编码拒绝。测试构造 11 个并列近邻，按完整距离矩阵独立稳定排序求前 10 个。未验证真实查询或预测、GPU 数值、模型质量与时延。终端输出未另存。

| 验收入口接入前的测试文件 | SHA-256 |
|---|---|
| compact_action.py | `a17b8b0efc61db3234ced5dae71db68a096b1a14a22f5a0d85eb9e629c96543e` |
| test_compact_action.py | `17d10decdea1fe896ae21288a668a38352e8a03a914f02621e7f9031bbe2551b` |
