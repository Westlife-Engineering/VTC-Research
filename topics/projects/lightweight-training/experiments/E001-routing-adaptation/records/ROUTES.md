# E001 · 路由实现与 CPU 核验

2026-12-28 · [B0–B6 协议](../ROUTING.md) · [接口](../lt/routes.py) · [合成测试](../tests/test_routes.py)

## 首版选择（workspace-inference）

一次 `Routes(q, refs)` 绑定一张待检图和有序支持图。对同图各臂调用 `.route(name, k)`，复用第 16 块偏离、merger 相似度及同预算 Detail 布局。独立调用用 `route(name, q, refs, k)`。输入位于同一设备、同尺寸和精度，已恢复原网格顺序。余弦、均值与残差用 FP32，返回原精度。每个图槽独立返回视觉token 向量 `z`、原坐标索引 `idx`、布局所属原格 `sources` 和决策 `meta`。每个视觉token 的代表面积是对应布局集合大小。槽序、图片 ID、坐标与耗时由宿主记录。

| 路由 | 固定做法与对照 |
|---|---|
| full / pool | full 恒取全部待检视觉token。pool 按向下取整的连续边界均分，无重叠，左上格作锚点。8 用 2×4，其余取平方网格。参考单图 16 或双图各 8，独立于待检预算。 |
| global / partition | 每张支持图独立在 3×3 格内取各子块最近邻，子块取最大偏离，再跨支持取最小值。global 降序，partition 先按 2×2 内名次、再按偏离降序。平分取原索引小者，送入语言模型前恢复原序。 |
| div / merger | div 按非自身最近邻距离最大的点起步，再逐个最远点，优先级计算在 CPU。merger 取待检视觉token 对全部支持原格的最近邻余弦距离，无空间限制。 |
| [detail](../lt/routes_detail.py) | 2×2 均值，奇数边缘逐格保留。每次展开增加 3 个视觉token，每次相邻四组粗化减少 3 个。先实现净差，再加最多 4 对交换。枚举四相位，固定展开和粗化次数，用动态规划最大化展开峰值和减粗化峰值和。16×16 到 64 用 4 对，36 不可达。24×24 到 36 仅可全部粗化，此时等价于 pool。不可达预算报错。 |
| detail_repeat / detail_normal / detail_peak | 固定 Detail 布局，依次用展开处重复原组均值、全部组换为第一张支持图原位内容、各组取偏离最高的原向量。实际取值另记于 `meta.value_groups`、`meta.value_support`、`meta.value_rows`。 |
| residual / enhance / enhance_shuffle | 固定 Global 索引。每张支持图独立取 merger 3×3 余弦最近邻，匹配索引保存在 `meta.support_matches`。其均值为 r。分别传 z−r 或 2z−r，范数恢复为原范数，替代向量范数 ≤10⁻⁶ 时回退。置换对照将排序后的匹配滚动半个预算。 |
| [expected / expected_center / expected_shuffle](../lt/routes_expected.py) | 在支持图取四邻余弦距离均值的八邻域局部峰。用最近两峰在 ±1 格内共同平移，使邻峰平均相似度最高。中心分为结构峰值 × 该中心反向 3×3 最近邻缺口 × 非负邻峰平均相似度。按分数跨支持去重，保留最多 max(1, ⌊K/6⌋) 个正分预测中心，附同位移邻峰，再按 merger 补齐并截至 K。两个对照分别只留中心后补齐、将按距离排序的邻接候选循环移位一半后重算。少于三峰时该支持不提议，`meta.landmarks` 可核对回退。 |

## CPU 证据（local-measurement）

gpu41 AMD EPYC 7742，禁用 GPU，0 GPU·h，PyTorch 2.4.1+cu121。合成特征固定种子 20261228，无模型、真实数据、训练或任务分数。此模块 CPU `smoke-passed`，latest_run `passed`。GPU 一致性、吞吐与真实任务质量需单独核对。

[上游基线](https://github.com/Westlife-Engineering/VTC-Research/tree/67c791f3f5a24d0a0986d26682d841d947ef2040/topics/projects)为 `67c791f3f5a24d0a0986d26682d841d947ef2040`。对照 [MF01 distance/selectors](../../../../industrial-ad-evidence/experiments/E001-budgeted-evidence/multitask/read.py)、[NH01 decide](../../../../industrial-ad-evidence/experiments/E001-budgeted-evidence/reallocateqa/automatic.py)、[NH02 locations](../../../../industrial-ad-evidence/experiments/E001-budgeted-evidence/reallocateqa/multiread.py) 与 [pooling](../../../../industrial-ad-evidence/experiments/E001-budgeted-evidence/reallocateqa/measure.py)，14×14 随机及全平分特征的偏离、Global、分区选点、均值、Detail 三种取值和坐标逐项一致。对照 [DIV diversity](../../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/ivt/route.py) 调用的 [E007 内核](../../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007/kernel.cpp)，16×16 和 24×24 的选择轨迹与最终索引一致。

从实验目录运行，日志根为 `~/vtc-runs/lightweight-training/E001-routing-adaptation/logs/`。各测试目录保留源码快照、SHA-256、环境及 `test.log`。

```bash
source env.sh
timeout 600 taskset --cpu-list 12-15 "$LT_PY" -B -m unittest discover -s tests -p 'test_routes*.py' -v
```

- `routes-20261227T211425Z-gpu41-e2ee3ec3-8ef9-479f-b47a-5b6d58170fa6` 元数据采集被管道提前关闭中断，未进入测试。改为直接读取 CPU 信息。
- `routes-20261227T211428Z-gpu41-8fb423c2-ca28-41c1-b05c-6ae9a1b6808a` 两项上游对照因测试根目录多退一级而失败。修正路径后 `routes-20261227T211433Z-gpu41-f5be83b5-b8a0-4209-818e-fa44acb108fa` 7/7 通过。
- `routes-20261227T211606Z-gpu41-33ca7d43-c21e-4738-a23c-742d5f23fd77` 加入 B4 范数与 B6 缺件平移检验，9/9 通过。日志 SHA-256 为 `fb963986e5805bea2222c80b18653e44d25da071b284ad87c45cc921cc7e84e9`。

## LF、UB 与 R69 少样本迁移（workspace-inference）

[迁移代码及 12 个依赖摘要](../lt/routes_r69.py) · [独立核验](../tests/test_routes_r69.py) · [迁移协议](../ROUTING.md#强对照和-r69-的迁移)

- `lf`、`ub` 只需 merger，允许 `taps=()`。使用当前 1 或 2 张支持图。两者均以最近邻余弦距离表示偏离，以 0.1 系数压低已覆盖的邻域。UB 在原方向上计算多样性，偏离权重 8。LF 减去十个最近归一化正常视觉token 的均值，用残差方向确定多样性排名并映回原距离尺度，偏离权重 2。分别调用 [E001 router](../../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/router.py) 和 [native.select](../../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/native.py) 的既有实现。
- `r69-1s`、`r69-2s` 需 `taps=(8,16,24)`。每层每格从支持图四个子块中按 [typical](../../../../fourier-anomaly-detection/experiments/E003-recursive-routing/row_subset.py) 选一个原始代表，待检图四个子块都参与 [全图检索](../../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007/features.py)，各取跨支持最近邻，再取格内最大偏离。三层结果与 merger 偏离图按格累加，FP64 求最高两格之和 F。沿用 [classify](../../../../fourier-anomaly-detection/experiments/E003-recursive-routing/simple_medoid.py) 的阈值方向，F ≥ cut 走 UB，其余走 LF。仅当选择 LF 时计算十近邻和残差。
- 调用方锁定训练区内独立的正常查询及支持，按 shot、网格分开采集 `gate_score(routes)`。用 `fit_gate({产品: [F, ...]}, shot, hw)` 拟合。各产品总质量相同，产品内各查询等权，累积正好一半时取相邻值中点。门限是加权中位数加 1.255 × 1.4826 × 加权 MAD。MAD 为零则 cut 为空，保留两个单支。保存拟合 JSON 和原样本清单，分数摘要只锁每产品的分数多重集。部署用 `routes.gate = fit` 或 `route(name, q, refs, k, gate=fit)`。门限校验内容摘要、参考数量和尺寸。参考独立性、样本角色与分辨率配置由调用方核验。未读取历史拟合或额外正常图。

### 版本与核验（local-measurement）

`LT_EXP` 指向工作树的 E001 目录，运行代码可来自仓外快照。上游源码取自 `LT_EXP` 所属的 `topics/projects`，首次使用前按 `PINNED` 逐文件校验 SHA-256。12 个文件均与上引基线提交逐字节一致。g++ 9.4.0 按 [native.FLAGS](../../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/native.py) 编译，`$LT_ROOT/compiled/r69/build/e001-bank-0411767661d40dd40a2c1a3d.so` 的 SHA-256 为 `f46926848097d75217ff6b5726e86e4c9d8793335bd1f37a417bc04b60b0df5d`。

- 同前 CPU 环境及命令。加入 R69 后 `routes-20261227T211937Z-gpu41-1b91551f-be4f-4beb-8b30-dc399cc2b4ea` 12/12 通过。调整仓外定位并加入依赖校验后，`routes-20261227T212016Z-gpu41-0690ca09-9b1b-4f3e-8bea-ea32a1bbb591` 的独立 `src/` 快照作为当前目录及 `PYTHONPATH` 再测，12/12 通过。后者 `test.log` SHA-256 为 `e18baba126e2ff0af65d12cbb1c2cbcf5ac3a439f63463ab94d94c9b9525aa85`。
- 16×16 单支持 K=64，24×24 双支持 K=72，合成 BF16。对照 E007 的 stable_neighbors、residual_profile、[独立选点内核](../../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007/kernel.cpp)，LF 和 UB 的轨迹、索引以及残差矩阵逐项一致。四图、F、分支、分支输出与原算子或单支核对一致。另测无中层时的单支、等产品权重、退化或错误门限。此处只核算子，真实训练区标定与任务评估独立登记。
