# E005 本地复核 · 2026-12-15

**本次只验收 Tier 2。** 独立审查覆盖 [PLAN](PLAN.md)、程序和 E003/E004 来源，修订后由主审在 Windows 复查。合成矩阵、假模型、静态路径和代码哈希不提供任何真实任务分数。实机待验项不计入 smoke。

| 项目 | 证据、问题与修订 | 状态 |
|---|---|---|
| 动态分数示例 | 初稿在邻居相似度 0.95 时仍取最近距离 0.4。按 [divorder](../../shared/routing.py#L28) 重算，最近邻距离应为 0.05，ST 0.95、DY 0.19，远处 0.80。已更正并对照[实现](selector.py) | verified |
| 建库与调参 | 原建议每类 32，实际 [splits](../E003-industrial-quality/results/splits.csv) 显示 toothbrush 仅 12。修订为 32 上限，不借校准样本。28 类共 876 张。KSDD2 排除建库组，631 张开发评测。VisA 的隔离图不进入任何角色 | verified（汇总与合成） |
| 旧预测核对 | 旧 SDPA 仅含 cal/test，无法要求开发集逐图比对旧行。开发先在新 V 上做零权重回归；旧 D/V 在新 cal/test 同图核对。全量重跑 | verified（协议） |
| 校准前置 | 初版仅检查 dev freeze。增加 [check_cuts](protocol.py) 及 [worker](worker.py) 的测试前校验和收据绑定，[评估](evaluate.py) 和[区间](intervals.py) 均查来源；错库、过期冻结、校准同分有合成用例 | verified（本地） |
| 选档单测 | 初次测试把第五个候选值写成 0.5。复核网格第五项为 1，调整用例，未改变选参规则 | verified |
| 环境复用 | 旧 launcher 的截止、分片和工作目录绑定旧实验。新入口只复用共享包和已锁 SDPA 变体；[预检](preflight.py) 增加五片权重、上游文件、补丁与提示的逐文件校验 | pending-check（gpu41） |
| 快照路径 | 原预检用未规范化的 SNAP 路径保存模块哈希，worker 用真实路径查找。预检、环境导入检查和 worker 统一解析真实路径。用包含 `..` 的路径验证键一致，实际 Linux 软链接待现场核对 | verified（本地） |
| 诊断覆盖 | 仅有 192 格终点无法判断分歧在哪一步消失。增加三个前缀、逐图定位、正常图尺度和 A_max 独立校准。对照相同输入下开关快照的贪心轨迹，确认选点一致。开发网格保持 21 个配置 | verified（合成） |
| 误报与旧表 | 原“每个对照”会混入次要臂。限定 V、ST、ST_match，按净增误报数裁决，另报按类别平均的旧口径。测试覆盖边界、异大小类别和缺少纯视觉阈值的拒收 | verified（合成） |

## 本地可复验

从仓库根以 PowerShell 运行。Python 3.11，PyTorch 2.12.0.dev20260408+cu128，禁用 GPU，未下载或加载模型。

```powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OMP_NUM_THREADS='1'
$e='topics/projects/industrial-visual-routing/experiments/E005-divprune-anomaly-routing'
python -B -m unittest discover -s $e -p 'test_*.py' -v
```

本轮修改由主审自查，21 项通过。[选择器 7 项](test_selector.py)包括独立慢速公式、BF16 576→192 对原始 V 的逐步索引及分数、重复/并列、3×3 边界、分块检索和异常输入。[协议 7 项](test_protocol.py)覆盖分组、λ、分数、严格阈值、配对和过期锁。[工作进程 3 项](test_worker.py)用假引擎跑通开发、校准、测试全链和分片发布、中断拒收。[区间 4 项](test_intervals.py)验证跨组隔离、加权分位与两套独立点估计。上轮 engine 字节及生成的 SDPA 补丁哈希见[接入页](INTEGRATION.md)。

**结构与命令复核。** 10 个 Python 源文件按 Python 3.10 语法解析通过。Git Bash 的 `bash -n` 检查了三段 Bash，内嵌 Python 亦通过解析。Windows 原树含 Git 忽略的旧目录 `topics/fourier-backbone-landscape`，全库工具将其判作未知分类。保留旧目录，用当前受跟踪文件和 E005 文件的临时副本运行原索引生成器、`build_index.py --check` 和 `validate_repository.py`，通过后仅同步两个生成索引。没有修改全库校验规则。

## 尚待执行端确认

- 共享基线已合入并取得本次执行授权后，按[交接](RUNBOOK.md)重验权限、源工作树、空闲卡、磁盘、全部原件与真实导入。新服务器命令 unverified。核对真实预处理与 merger 张量形状、Linux 发布、正常库跨分片一致性、GPU 版零权重、错图和历史复核。
- 真实样本分配与评分、正式结果、真实吞吐和资源上限均未验收。后续代码变更保留快照并回归。正式交付前另做独立结果复核。
