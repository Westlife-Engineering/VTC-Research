# P20e 数值接口

从本目录运行。合成测试使用 E006 已有的独立专家依赖，用 scikit-learn 核对标准 AP。

```bash
source ../../runtime.sh
cd "$E6/extension/level_steps"
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -m unittest -v test_level_ops
```

## 数据和路由

`data(phase, ds, previous_stamp) -> q, x, meta`。接收 VisA、MVTec、KSDD2 的 `cal` 与 `test`，以及 KSDD2 的 `dev`，具体按 `SPLITS`。调用方传入已验签的 P20b stamp。接口通过 P20b 的 `tier_replay.data` 读取签收分数及决策，并检查封存、查询顺序、门控父记录、产品分组及参考图隔离。返回的 `q` 沿用 P20b 查询顺序。选路只读取签收端点、偏移和门控字段。

`GROUPS` 依次为 MS1339/U4、MS1339/Min4、mean/U4、mean/Min4，每种背景各按 P20b `T` 的 33 个门限。每组按 `MASKS = (0, …, 7)` 枚举。位值 `1`、`2`、`4` 分别应用 `1→0`、`2→0`、`2→1`。掩码 `0` 用 base，`7` 用 lower，其余掩码按每张图对应的原子变化选择 base 或 lower 的已签收端点与偏移。原第 3 档均用 base。端点表和正常参考沿用 [P20b](../top_tier/PLAN.md)。

- `x` 是 `(n, 3232)` 的 `float64`。列按 `ARMS = ALL + PATHS + ONLY + REM`，含 `common6.ALL` 的 64 列、1056 列原答、1056 列 `ONLY_`、1056 列 `REM_`。原答取选定端点，`ONLY_` 取 AP192 加该端点偏移，`REM_` 取原答减该端点偏移。
- `meta["choices"]` 与 `meta["shift"]` 形状均为 `(n, 1056)` 并按 `PATHS` 排列。前者是 `int16` 的 `ALL` 列索引，后者是带符号的 `float64` 偏移。每次读取均逐值检查掩码 `0`、`7` 的端点、偏移和三套分数。
- `meta["base_level"]` 与 `meta["lower_level"]` 形状均为 `(n, 132)` 的 `int8`，按 `GROUPS` 排列，等级为 0 到 3。
- `SEEN[signal, mode, threshold, mask]` 返回 `LS0000` 形式的规则名，`DESIGN[arm]` 保存对应参数，`CHECKS[arm]` 返回掩码 `0` 或 `7` 对应的 P20b 规则。列索引可查 `ARM_INDEX`、`PATH_INDEX` 与 `GROUP_INDEX`。

## 标准化 AP

`prior_ap(y, scores, pis)` 接收二元标签和有限原始分数，支持 `(n, n_cols)` 或一维单列输入。阳性率 `pis` 是取值严格介于 0 与 1 的一维序列。返回 `(len(pis), n_cols)`，保持调用方给定的阳性率与分数列顺序。

分数降序排定后，每张正图使用所在完整同分块末位的 `TPR`、`FPR`。在指定阳性率 π 下，将该正图的精度 `πTPR / (πTPR + (1−π)FPR)` 对所有正图等权平均。输入缺任一类别时，对应结果填 `NaN`。函数按分数列分块，产品筛选和跨产品平均由调用方计算。
