# P46 固定静态对手的配对重抽

P35 按 59,693 条实际分流出表，保留 255,860 个原参数位置的映射。P43 按 136,139 条实际分流出表，保留相同数量的原位置。每库沿用历史产品顺序、正常校准和测试图组、种子和 2,000 次配对重抽。VisA 与 MVTec 要求微小检出更多、正常误报不增、宏 AUROC 差值至少为 −1e−14。KSDD2 要求全异常 AP 严格增加。

## 结果与列顺序

每库产物位于 `$R/extension/fixed_static/{P35,P43}/<dataset>`。三个 NPY 的首轴均为该轮的路径顺序。

- `packed.npy` 每路径每列为 250 字节大端位图。字节 0 的最高位对应首次重抽，最后一字节的最低位对应第 2,000 次重抽。
- `observed.npy` 每路径每列为原样布尔判定。它对应重抽表的原样索引 0，原样没有占用重抽位。
- `counts.npy` 每路径每列为该位图的置位次数。
- 列顺序为 `X_RO_2_LR`、`X_RO_2_FO`、`X_OO_8_FR`、`X_OO_8_FO`、`A5_side_3`、`A5_side_5`、`all24`、`own_static`。前六列分别是 W 胜对应静态方法的独立位图。第七列是 W 同抽胜全部 24 项。第八列是 W 同抽胜该路径自己的 L/U/B，允许与第七列求交。
- `accepted.json` 记录代码及历史签收的 SHA-256、三份 NPY 的 SHA-256、固定静态项来源、路径数、原位置数和重抽规范。

前六列对每条路径始终采用同一组静态方法。P35 的全图 `A5_side_5` 取自 P43 动作 7 的常量 B。跨轮复用前，核对校准与测试样本摘要、产品顺序、重抽分母，以及每产品 24 项控制加五个共有静态方法的全部原样及重抽向量。每库逐路径重算历史全 24 与自身 L/U/B，并检查每个单项位图、原样判定、历史摘要中的联合胜次和历史参数位置的胜次。

## 读取与求交

```python
from fs_draw import STATIC, read

draws = read('P43', 'VisA')
bitmap, count, original = draws.intersection(STATIC, with24=True)
own_bitmap, own_count, own_original = draws.intersection(own_static=True)
past_bitmap, past_count, past_original = draws.intersection(own_static=True, with24=True)
subset = (STATIC[0], STATIC[2], STATIC[5])
subset_bitmap, subset_count, subset_original = draws.intersection(subset, rows=slice(0, 500))
```

`with24` 默认为真。只比较子集时设为假。空子集在没有额外门槛时保留全部重抽与原样。静态方法用名称选择，可传任意子集。布尔列和位图的次序都见 `draws.columns`。读取默认检查输出哈希，数组以只读内存映射打开。

`draws.positions['slot']` 将原位置映到路径。用它索引 `packed`、`observed` 或 `counts` 可回到原位置顺序。位图可逐块回映，避免一次展开 P35 的全部重复位置。用 `loc[owner]` 取各路径首例。由签收的位置接口读取的字段：

- 两轮共有 `loc`、`cuts`、`rates`、`slot`、`owner`、`line`、`ends`。
- P43 增加 `alternate`、`state`、`t_bounds`、`cp_bounds`、`p39_slots`、`p39_score`。
- `loc` 的列为历史研究编号、原位置、风险号、集中阈值编号、动作号、两个单删标记。P35 的研究编号 0 至 3 对应 P31、P33、P34、P37。P43 的研究编号 0 对应 P39。原坐标和边界的完整语义见两轮接口。 [P35](../structure_pressure/API.md) · [P43](../mixture_pressure/INDEX.md)
- 用 `read(..., position_fields=('mask', 'ends'))` 可另取原路径分流位图和各图像段的边界。

## 生产与复验

在 gpu41 的独立 E006 工作树中加载环境，长任务在 tmux 内运行。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/fixed_static"
"$PY" -B -m unittest -v test_fs_draw
run_draw() { "$PY" -B -u ../operations/control.py run fs_draw.py "$@"; }
run_draw P35 VisA --smoke
run_draw P43 VisA --smoke
run_draw P43 VisA
run_draw P43 VisA --verify
```

生产命令对 P35、P43 分别使用 VisA、MVTec、KSDD2。写入按历史结果分块进行，临时目录和运行锁在 `$R/tmp/fixed_static`。单库只有在全部历史对照通过、输入哈希复查通过后才发布。复验完整重算并逐文件核对先前签收。小试每种动作取首、中、末路径，动作 7 的两条路径均纳入，输出留在临时目录并核验可重读。小试日志见 `$R/tmp/fixed_static/smoke-<study>-<dataset>.log`。
