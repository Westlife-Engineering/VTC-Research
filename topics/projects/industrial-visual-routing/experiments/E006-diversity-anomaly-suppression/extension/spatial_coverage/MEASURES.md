# P19 逐图机制与回答复核

每库独立读取正常整图留一和正式测试的签收证据。四个参照为原 AP192、均匀空间覆盖 WC01、均匀无空间覆盖 WC05、P5 签收 FL_plain。测试 AP192 用原 E006 签收矩阵和逐图回答，正常留一 AP192 用 P1 逐产品签收矩阵和对应逐图回答。P5 FL_plain 两阶段均用该阶段签收矩阵和逐图回答。WC01、WC05 来自 P19 同图签收。每个比较端点使用 192 个原视觉行。

## 复验入口

从 E006 实验目录运行合成 CPU 单测。

```bash
source ./runtime.sh
"$PY" -B -m unittest -v extension.spatial_coverage.test_wc_mechanism
```

P19 正常留一和对应库测试签收后，可在独立的 `ivr-e006-wcm-*` tmux 中执行以下只读复验。命令打印表名和记录数。按需替换 `KSDD2` 为 `VisA` 或 `MVTec`。

```bash
source ./runtime.sh
"$PY" -B -m extension.spatial_coverage.wc_mechanism KSDD2 \
  > "$R/extension/spatial_coverage/mechanism-KSDD2.log" 2>&1
```

统计引擎直接调用同一接口，使用现行运行时提供的模块路径。

```python
from extension.spatial_coverage.wc_plan import check
from extension.spatial_coverage.wc_mechanism import tables

result = tables('KSDD2', check())
```

## 表口径

每条记录含 `dataset`。三张分析表还含 `category`、`phase`、`stratum` 和 `arm`。每产品与库内 `ALL` 分别汇总。库内 `ALL` 的均值按图计算。正常留一用 `phase=normal, stratum=all`。测试用 `phase=test`，分全体 `all`、正常 `normal`、全异常 `defect`、微小异常 `micro` 与其余异常 `other`。`defect` 含 `micro` 和 `other`。只输出有图的分层。

| 表 | 分母与内容 |
| --- | --- |
| `wc_diagnostics` | 每臂的 `images` 为所在分层全部图。记录前 32、64、192 步加权覆盖除以 576，终步全图未加权覆盖均值与最小值的图均值，第 1、32、64、192 步边际增益和全程增益总和的图均值。记录每图入选原异常、乘 λ 后的有效异常贡献及扣减量的均值，异常贡献大于覆盖边际增益的步数，和候选边际计算次数。零目标值步数 `zero_steps`、零覆盖增益步数 `zero_gain`、抑制估计大于零的步数 `positive_C`、原异常为正却被截成零的步数 `clamped`、`dominant` 与 `penalty` 各给有这些事件的图数。另给常量信号触发 AP 选序及内核稠密回退的图数、三层热点前 6 格的三个前缀命中、最终前 96 格命中及与 AP192 的重合行数。原生覆盖和增益取各臂自身的需求权重与空间核。 |
| `wc_selection` | 每个 `arm/reference` 比较用所在分层全部 `images`。置换行数按 192 减交集大小计算。完全同集、贪心选序也相同各有单独图数。第一次选序分歧步从 1 起算，只在选序有差的图上求均值。给当臂与参照各自入选行的原 AP 总分、前 32/64/192 步命中的三层热点前 6 格数、终步命中的前 96 格数及相对参照的均差。常量三层信号的热点按 AP 稳定顺序定义。 |
| `wc_selection` 的微小面积列 | 使用真实投影掩码在原格的面积。每图入选面积除以整图异常掩码面积，按 `micro_images` 取均值。覆盖增减按比例差绝对值超过 `1e-10` 计数，另给有覆盖与无覆盖之间的两个方向。覆盖均值在零微小图时留空。 |
| `wc_response` | 每对端点按 `selection_scope=all/same/different` 给全部同图配对、同集子集和异集子集。各行 `images` 为本子集分母，空子集无行。记录两个原始 Yes−No 均分、逐图分差及其增减图数，实际文本、首 token 和完整 token 序列改变的图数。原分差扣去同产品留一均差产生 `normal_adjusted_delta_mean`。原分差扣去同产品当臂阈值减参照臂阈值产生 `cutoff_adjusted_delta_mean`。只在测试应用阈值，各端点在自己的冻结阈值上取严格大于，给各自报警及配对开启和关闭图数。微小图另给覆盖增加且报警开启、覆盖下降且报警关闭的图数。 |
| `wc_mechanism_sources` | 接受清单、原始矩阵及阈值的来源在 `$R` 下的相对路径及 SHA-256。签收清单进一步定位原始索引。 |

同集判断使用排序后的 192 个行号。读出还核对原位置摘要、分数、实际词元序列以及输入长度。两端点同集时这些读出一致。各自固定阈值仍可使同集报警转移。WC01、WC05 的自身比较保留为恒等核对。留一指标依赖去掉查询图及其整图视觉行后的参考库。检测报警使用完整产品库对应的测试校准阈值。

## 证据与当前验证范围

[wc_mechanism.py](wc_mechanism.py) 通过 [wc_accept.py](wc_accept.py) 读取 P19 签收索引及矩阵，按签收行序连接 P17 原始几何、P5 FL_plain 与 E006/P1 AP192。每条 P19 gzip 回执从磁盘读一次，核对其签收大小及完整压缩字节 SHA-256。每图释放 Gram 负载后再汇总，逐产品及库级只保留计数和数值和。正式签收已经解包并核对 Gram 原始字节的摘要、选择器诊断和逆序回执。机制复验使用签收后的诊断，独立核对 AP192 稳定选序、行集合、热点命中、覆盖增益对最终加权覆盖的等式、原分和同集回答。

`local-measurement`。2026-12-18 北京时间，gpu41 的六项合成 CPU 用例通过。检查流式读取和摘要拒绝、AP192/P5 图像与分数连接、热点与掩码面积、常量信号回退、不同选序的同集读出、同集报警转移、库和产品分母、不同产品正常校正及统计引擎的 CSV 格式。另抽查 KSDD2 的一对 P1 和 P5 正常留一签收行、一条原 E006 AP192 测试签收行和原校准摘要。该库 P5 测试及 P17 对应签收尚待完成。正式三库复验依赖 P19 的正常留一、各库校准及对应测试签收，当前为 `unverified`。
