# P17 选格干预实现

[site_routes.py](site_routes.py) 提供纯 CPU 选择器。原 AP192 是每图 576 个 FP32 原分中降序前 192 格，同分时行号小者优先。输入的第二个向量是同图 576 个 FP64 三层信号。固定按 `k = 1, 3, 6, 12, 24, 48, 96`、移除法 `critical, placebo, tail, random`、补入法 `ap, signal` 的顺序生成 56 个 `SITE_{k}_{remove}_{add}` 端点。

## 选择规则

- `critical` 从原 AP192 内取三层信号最高的 `k` 格。
- `placebo` 在原 AP192 里排除这一档的全部 `critical` 格。按 `critical` 的信号降序逐格匹配，比较顺序为 AP 原分绝对差、完整 AP 名次绝对差、候选原行号。从 FP32 原分提升至 FP64 后求差。每个候选至多使用一次，每档重建候选池。
- `tail` 取原 AP192 稳定选序的最后 `k` 格。若 AP 分相同，这段末尾包含同分格中排序靠后的较大行号。
- `random` 给每张图一个固定乱序。将 ASCII 的 `E006/P17/42`、一个零字节和原 AP 全图的 576 个小端 FP32 数串联取 SHA-256，所得 32 字节再分别接基线内每格的小端无符号 16 位原行号取 SHA-256。按摘要、原行号升序取前 `k`。各档前缀嵌套，两个补入法共用，不排除 critical。此对照固定一次乱序，不用于推断跨随机种子的波动。
- `ap` 与 `signal` 分别取原 AP192 之外按 AP 原分或三层信号降序的前 `k` 格。两种补入法均按行号解决同分。同一 `k` 和补入法在四种移除臂间共用补入行。

每个端点选出 192 个不同的原行。`selection_order` 按这些入选行的 AP 原分重排，分数降序、行号升序。同图同集合的选序相同。语言入口沿用 [E006 实现约定 §2](../../IMPLEMENTATION.md)，按原行号升序送入原视觉行及位置，`selection_order` 保留作证据。

## 接入与诊断

在已 source `runtime.sh` 的 E006 进程中，将本目录置于 Python 导入路径。

```python
from site_routes import ARMS, ap192_order, choose, inventory, partition_inputs

ap, signal = partition_inputs('KSDD2', 'dev')
selection_order, diagnostics = choose(ap[0], signal[0])
baseline = ap192_order(ap[0])
assert tuple(selection_order) == tuple(diagnostics) == ARMS
```

`partition_inputs(ds, phase)` 支持签缓存的七个分区，即 KSDD2 `dev` 和三库各自的 `cal`、`test`。两份返回数组均为 `(N, 576)`，原分为 FP32 的只读缓存视图，信号为 FP64。行顺序由签收的查询清单与图级身份字段绑定。每个产品取签收正常库，在正常图和 576 格两个轴上分别按层计算中位数及 MAD，MAD 下限 `1e-8`。复用 `risk.normalized`，再对层 8、16、24 求均值，完全沿用 [P11 utilities](../matched/utilities.py) 的取层、归一化和排序输入。固定正常图的范围及留一特征来自 [reference](../adaptive/normal_support.py)，只从 [cache_maps](../adaptive/cache_maps.py) 打开签收的 `input` 列。选点以这两个向量为唯一逐图输入。

`inventory()` 返回 JSON 可序列化的端点定义，`choose(ap, signal)` 返回按 `ARMS` 排列的字典。每臂选序是 192 个 `int16` 行号。诊断全部为 Python 原生值。

- `removed`、`added` 记录原行号。Critical 和两个补入法按各自选择分的排序给出，placebo 对齐到 critical 的处理顺序，tail 沿用 AP 顺序，random 沿用固定散列顺序。
- `retained_signal_top` 记录按全图三层信号排序的前 1、3、6、12、24、48、96 格中最终入选的数目。键为 JSON 字符串，例如 `"6"`。前六格数除以 6 对应 P11 的 U53。
- `baseline_ap_mass`、`ap_mass`、`removed_ap_mass`、`added_ap_mass` 记录 FP64 原分总量。`ap_cost` 是移除原分减补入原分，在 FP64 下逐项相减后求和。
- `placebo_pairs` 逐对记录 `critical` 行号、`placebo` 行号、`ap_abs_error` 和 `ap_rank_distance`。`placebo_ap_abs_error_sum` 记录配对绝对误差之和。该两项在 critical、tail、random 臂分别取空列表与 `None`。
- `same_set_as` 按 `ARMS` 顺序列出这个端点在同图中集合完全相同的其他端点。

## 本地验证入口

在 E006 目录运行命令。综合验证读取 631 张 KSDD2 开发图的签收地图、签收 AP192 选序和 P11 开发集几何矩阵中的 AP192/U53。先用独立的逐层计算逐元素核对三层信号，再核对 AP192 原选序、U53 和 56 个端点的几何约束。

```bash
source runtime.sh
"$PY" -B "$E6/extension/site_intervention/test_site_routes.py" -v
mkdir -p "$R/extension/site_intervention"
tmux new-session -d -s e006-p17-site-geometry -c "$E6" \
  'source runtime.sh; "$PY" -B "$E6/extension/site_intervention/test_site_routes.py" --dev > "$R/extension/site_intervention/dev-geometry.log" 2>&1'
```

`local-measurement`。2026-12-17 在 gpu41 的 AMD EPYC 7742 上运行，6 项单测通过。开发集 631 张图的三层信号、AP192 选序与 U53 均逐图精确一致。初版三种移除法共 42 臂，产生 26,502 条选序，逐图按 `ARMS` 顺序以小端 `int16` 串接后的 SHA-256 为 `4bfacf132cf6d328036fc0e19df5d2735e085ae6e19d3301727b5039229bc646`。第二次验证的 `choose` 累计墙钟 4.540 秒，约每图 7.20 毫秒，含读缓存与完整断言的验证共 24.911 秒。原始日志和退出码位于 `.tmp/e006/extension/site_intervention/dev-geometry-02.{log,rc}`。

2026-12-17 增补 `random` 后跑通 16 项单测与生产几何回归。开发集 631 图 × 56 臂共 35,336 条，逐图保留 AP192 与 U53 精确一致。选序 SHA-256 为 `9b367ec923b6fddfb7ee62cba2f097eae300c324b4ec7ed0c9a8dc51faa6194a`。选择器耗时 5.032 秒，完整核验耗时 30.957 秒。日志位于同一目录 `{pipeline-tests,pipeline-static,production-geometry,dev-geometry}-04.log`。四次退出码均为 0。

`estimate`。以四种移除的开发集每图 7.975 毫秒估算，17,906 张图只执行 `choose` 约需 143 秒串行墙钟。该量只涵盖 CPU 选序和诊断构建。真实分区适配验收覆盖 KSDD2 `dev`，跨产品分组由构造单测覆盖。

## 生产与签收接口

`site_plan.py static` 只读列出固定分片。待 P16 的 `expanded-normal-full` 签收、全部失败已有对应签收替代并释放 GPU 队列后，`site_plan.py seal` 核对 P16 队列关闭证据、原实验签收、P1/P5/P11 来源及签缓存，运行 CPU 单测和 631 图开发几何回归，再封存上述科学输入。`site_plan.py check` 检查这个封存。队列使用既有 `operations/control.py watch site_intervention`，执行类为 `site_session.Site(experiment)`。

`site_process.py submit PHASE DATASET` 将当前获准阶段送入队列，`accept PHASE DATASET` 从本轮原始行复核并签收，`verify PHASE DATASET` 重验已有签收。失败分片用 `retry KEY` 重新排队，复用相同任务指纹下已验的原始行。`finish` 检查全部阶段后释放本轮队列。阶段键依次为 `smoke KSDD2`、`dev KSDD2`、`normal all`、三库各自的 `cal` 和 `test`。小试完成后，开发和正常响应可分别生产。每个测试分区绑定相应库校准锁定的 120 列阈值。

```python
from site_accept import load_index, load_scores
from site_plan import SCORED, check, tag
from site_routes import ARMS

stamp = check()
query, scores = load_scores('dev', 'KSDD2', stamp)
raw = load_index('dev', 'KSDD2', stamp)
assert scores.shape == (631, len(SCORED))

normal_query, normal_scores = load_scores('normal', 'all', stamp)
assert normal_scores.shape == (876, len(ARMS))
normal_index = load_index('normal', 'all', stamp)
```

原始索引的值可直接传给 `contract6.read_row`，正常行的键为 `dataset/category/held`，其他分区为原图 ID。开发表合并小试的 16 张和其余 615 张，保留原始签收行位置。常规矩阵列序为原 64 项接 56 个 SITE 端点，正常响应表只含 SITE 的 56 列。已签校准文件位于 `run_dir(tag('cal', dataset)) / 'cuts.json'`。

正常响应的信号从 P1 已签的三层整图留一 GPU 地图与 P5 的 `held + 1` 行正常尺度计算。第 16 层 GPU 检索切除查询正常图的全部 2,304 行，按余库顺序以第一张图为模板。重算的原始 AP 分与 P16 逐格核对，选序与 P1 逐行核对。每图 56 个端点分别执行独立 B1 读出。签收检查完整原行和位置、同集实际回答、诊断、回执与物理 GPU 来源。小试两张图及每产品首张正常图另外倒序重跑 56 臂。

`local-measurement`。2026-12-17 的 CPU 验证包含 16 项选择器和流水线单测，并用生产几何入口核对 631 个开发 AP192 选序与 U53，以及小试 16 图在原开发索引中的回执一致性。对应日志见 `.tmp/e006/extension/site_intervention/{pipeline-tests-03,production-geometry-02}.log`。留一 GPU AP 分的逐格核对、实际 B1 读出和真实分片签收属于运行阶段验证。
