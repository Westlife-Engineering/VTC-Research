# DScale4 · 同图增广的选步与复查

2026-12-28 · gpu41 · Tier 3 · [预注册](VIEW-EVAL.md) · [四种续训](VIEW-FORK.md) · [共享对照](SCALE-CHOICE.md) · [评测入口](../lt/view_probe.py) · [分析入口](../lt/view_choice.py)

冻结副本 `$LT_ROOT/scores/dscale4-prereg/VIEW-EVAL.md` 的 SHA-256 为 `64343223850aba65a54eb1eb1d3160755f69434bc3e6f2ca5bcb5a43be29d378`。下文给出预注册约束、实现与 CPU 合成核验。真实训练、质量和成本须查相应运行收据。

## 评测时统一输入

m512 和 t320 各有 route_plus、route_minus、support2、options 四条独立轨迹。用 `lt.view_probe.plan(stage, arch, arm, step)` 生成评测字段，`init` 指向实际保存该步的训练分片，父链由 `lt.view_fork.audit` 回溯。训练的路由轮换、第二参考与选项重排只在相应训练臂生效。所有评测都使用清单原题、首张参考和 Global、DIV、Pool 轮换，每张待检图 64 个视觉token，单张参考 16 个视觉token，每件三问。每个清单都从 Global 重新开始。

- 选步只对新增的 8 × 3 个快照读取 `a6_select` 的 576 件和 `fit_anchor192` 的 192 件。后者与 warm 前 192 件逐项相等，只作训练回放。按架构复用 A6 原序第 384 步及 DScale3 三个后缀 replay、camera、new 的 480、576、672 步。合计 44 个独立快照，20 个来自已有运行。
- 只需 DScale3 选步的 `scale_choices.json` 及其冻结目录。由它定位 A6 选步记录，核对 20 个对照的权重、来源摘要、候选网格和六个既有决定。调度器的 `jobs.json` 仅提供标签索引。按请求标签筛选后才读取运行配置，校验阶段和清单后回读证据。选步不读取 DScale3 复查运行、复查分数或复查预测。
- 每条新增轨迹在 384、480、576、672 四步独立选取 `a6_select` 件均三问候选 CE 最小者，同分取早。原序父快照按架构共享。复查保留 384、576、672 步及各自选择，只有选中 480 的臂才加测该步。对照按其自身决定复用。新臂共需 16 至 24 个复查作业。
- `view_choices.json` 的 `evaluations` 仅列新增复查标签和对应快照 SHA。每个复查作业绑定绝对路径 `fit_choice` 和文件摘要 `fit_choice_sha256`。打开复查清单前验证收据、输出文件、选步规则与父快照。CPU 复查先重算全部选择，与锁定收据逐项核对，通过后再回读 `a6_recheck` 的 576 件。单件题号、选项、首符号、位置、参考与压缩输入沿用 [A6 的逐题核验](../lt/fit_read.py)。

## 表格口径

| 输出 | 读法 |
|---|---|
| `branches.json` | 保留 DScale3 的六条训练链和新增八条。各新臂全程 5,376 件次、16,128 题次，独立工件和待检图各 3,072，图与字段组合 9,216。另列实际压缩输入、改动的路由、参考、待检特征和目标位置。support2 两套支持共 48 件、240 图，其余各 24 件、120 图。训练开销只累计各后缀自身分片，祖先共享 |
| `training.csv`、`exposure.csv` | 仅选步。固定 192 件训练回放，另依 replay 后缀截至各步的工件集合分层。paired 表示属于该集合，revisit 是本臂的实际复见条件。new 与原序保持同一分层，复见记为 none |
| `grid.csv`、`decisions.csv` | 仅选步。32 个候选位置、八个决定，列重抽选择频率及相对该臂所选点的 CE 差。对照决定单独保存在收据的 controls |
| `metrics.csv`、`comparisons.csv` | 逐快照统计与配对差。三问 CE、全词表首符号命中、可见召回、正常和不可见误报、去空双属性、可见三问全对分别列出。原始回答在相应运行的 pred.jsonl |
| `sources.csv`、`cost.csv` | 逐快照列运行、父分片、权重、配置、代码、证据与回放成本。reused=1 的开销归原作业。进程耗时包含启动和保存，A6 选步原作业还含较长训练回放，不能用来比较单请求时延 |
| `summary.json` | 命令、模块、输出摘要、选择来源及重抽参数 |

**主比较看复查的 policy=576、metric=ce、subset=all。** 每项为名称中前臂减后臂，CE 负值表示前臂较低。先看各臂减 replay，再看与 camera、new 和原序的差。route_mean 逐件等权平均正反轮换的指标，保留两次独立训练，不融合预测。interaction 为 t320 相对 replay 的差减 m512 的对应差。按 24 产品配对重抽 2,000 次，种子 20261228，报 2.5% 和 97.5% 分位数。二元指标 up、down 为 0→1、1→0 的件数，误报上升代表恶化。均值和交互没有二元转移计数。

**workspace-inference**　672 步为敏感性检查，末段产品构成有差异。chosen 可跨步，须同时列各臂步数。重用同一批评估工件不增加独立证据。单训练种子下的产品重抽不能衡量训练种子波动。

## CPU 核验与调用

工作树基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加本地增量。[入口测试](../tests/test_view_probe.py)和[分析测试](../tests/test_view_choice.py)共 10 项 CPU 合成测试通过。覆盖训练臂隔离、首参考与路由、面板边界、快照替换、调度错配、对照来源复算、同分取早、权重绑定、重复曝光、均值与交互方向、收据篡改和复查顺序。该核验未读取真实预测。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp"
taskset -c 40-43 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$LT_PY" -B \
  -m unittest discover -s tests -p 'test_view_[pc]*e.py' -v
```

**正式分析命令 · unverified**　S3SEL 是 DScale3 选步目录，S4SEL、S4CHECK 分别是 `$LT_ROOT/scores` 下两个新目录，均为绝对路径。第一条在训练和选步作业登记后执行。第二条需等新臂和复用对照的复查作业登记完成。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp"
taskset -c 40-43 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$LT_PY" -B \
  -m lt.view_choice --scale "$S3SEL/scale_choices.json" --out "$S4SEL"
taskset -c 40-43 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$LT_PY" -B \
  -m lt.view_choice --scale "$S3SEL/scale_choices.json" \
  --recheck "$S4SEL/view_choices.json" --out "$S4CHECK"
```
