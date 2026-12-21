# E001 · 选格与语言侧的逐请求成本

[计时边界](REALTIME.md) · [分段原表](TIME-EXPORT.md) · [重算程序](segment_costs.py) · [回归测试](tests/test_segment_costs.py)

同步分段单独起进程，给出在测量插桩下的成本构成。正式速度判据始终用无分段同步的墙钟。诊断问题是选格实际花了多久，收紧输入和预填充各自变化多少，平均到每个请求能否解释同步测量的总变化。

- 采用主档 672²、每种候选自己配对的 Full，23 个候选和控制、两种投影、三档输出长度。每档 24 类、48 件、142 个问题，每题正反两向，合计每臂 284 请求。覆盖模型加载后的内存 RGB 到最后 ID，预热除外。固定 1 和 8 ID 与自然生成分开。
- `costs.csv` 中 `image_input` 包含预处理、视觉塔和嵌入。每个请求上的 `selector` 合并当次实际执行的特征准备、库传输、检索、风险判定、邻居与残差矩阵或窗口处理、选格。分支缺项按[实际路径](bank/router.py)校验。Full、缩图与预置前缀没有打分开销。另列 `compact`（输入行及位置收紧）、`prefill`、`projection`（含首 ID）、`decode` 和 `residual`（计时残量）。这七项加总应回到同一请求的 `e2e`。
- `first_lm` 是同一次预填充加首次投影，`lm_plus_selection` 另含收紧和选格。两列均与前述列重叠。每臂始终先按请求相加，再求均值、P50、P95。独立的分位数不可相加。`output_ids` 为生成长度，其余列单位毫秒。差值为候选减 Full，图中节省量取相反数，选格列显示其本身成本。
- 配对均值差按全部请求等权。两臂共享[原分层重抽](real_eval/timescore.py)的索引，类别内以实物为单位重抽 2,000 次，同件所有题与正反向一起抽。每次以有效请求数为分母，取双侧 95% 百分位区间。区间反映当前样本构成，不能概括其他硬件、重试次序或跨批时钟波动。解码差还可能包含回答长度差。

## CPU 复算

只读取 `time-main/summary.json` 标识的正式接受记录。所有分段组均须完整，三档长度来自相同进程，逐臂重核原始退出凭据、请求、健康、同卡和双向条件。重新计算单段分位数并逐项对照。墙钟和分段分属独立运行，不把两套时间相减估算某个模块。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
export IVT_FONTS="$IVT_RUNS/provenance/plot-fonts" MPLCONFIGDIR="$IVT_RUNS/tmp/plot-env"
p="$IVT_RUNS/E001/scoring"
taskset -c 98-100 "$PY" -B segment_costs.py "$p/time-main/summary.json" "$main_sha" \
    --output "$p/stage-costs" --fonts "$IVT_FONTS"
```

输出为表、`stage-savings.png` 和 `summary.json`。2026-12-21 在 gpu41 已从已接受的十种方法与控制各取一个正向分段对，核验两臂三种输出长度合计 2,160 次请求的分段集合与总和。这项检查只验证读回与路径。图版另用合成数据核验。

## 主集复算

2026-12-21，gpu41，`local-measurement`。[主集输入](TIME-EXPORT.md#672²-主集的输入和独立复核) · [成本图](results/real-time/stage-costs/stage-savings.png) · [分解与区间](results/real-time/stage-costs/costs.csv) · [摘要](results/real-time/stage-costs/summary.json)

独立核对 9 份分段 Run 及其 736 个已接收进程，78,384 条正式请求和 22,080 条预热请求均通过逐条加总。三种输出长度共用每臂原进程。每种长度、每个配置和投影有 142 题两向、284 次请求，含 24 类 48 件实物。以实物为单位，在类别内重抽 2,000 次，复算 138 行均值、分位数和 3,036 个区间端点均一致。自然生成逐请求的两臂输出 ID 数相同。

图中首个节省项包含预填充和首次词表投影。读出列各从自己的 Full 扣除候选耗时。表中差值采用候选减 Full，图中节省采用相反方向。末位自然回答、72 行时，P61 的合计耗时均值增加 11.71 ms，95% 区间 [10.68, 12.69] ms。取相同预算，DIV 减少 113.12 ms，AP192 减少 107.67 ms，VisionSelector 减少 97.21 ms。分段进程增加了显式同步，正式端到端中位数另见[墙钟测量](results/real-time/qa-main/latency.csv)。
