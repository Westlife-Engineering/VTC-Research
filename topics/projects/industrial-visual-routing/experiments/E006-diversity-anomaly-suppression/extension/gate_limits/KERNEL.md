# P23 二端点切换的 CPU 扫描

`sweep(zc, zt, y, cal, test, lo, hi)` 一次计算一个产品。`zc` 和 `zt` 是一维 FP64 风险，`y` 是一维 int8 标签，0 表示正常、1 表示微小缺陷、2 表示其余阳性。`cal` 和 `test` 是图 × 端点的 FP64 矩阵，两者列顺序一致。`lo` 和 `hi` 是等长 int32 列索引，允许同端点对照和重复对。包装器在需要时将输入转为 C 连续、对齐的数组。

返回 `right, values`。`right` 为两组有限风险的升序唯一值，末尾追加 `+inf`。第 `j` 个状态覆盖 `(right[j-1], right[j]]` 的实数阈值，首段从 `-inf` 起。图在 `z >= t` 时选高端，其他图选低端。在任意阈值 `t` 取 `np.searchsorted(right, t, side="left")` 即可索引。输出为 C 连续的 `(len(lo), len(right), 11)` FP64 数组，列顺序由 `COLUMNS` 暴露。

| 列 | 指标 |
| --- | --- |
| 0 | 本产品当前状态正常校准分的第 `ceil(0.95*n_cal)` 小值 |
| 1–3 | 严格超阈值的微小检出、误报和全阳性检出张数 |
| 4–5 | 图级 AUROC 和 AP |
| 6 | 5% FPR 同分组插值的微小检出张数 |
| 7–8 | 校准阈值减 `1e-6` 后的微小检出和误报张数 |
| 9–10 | 校准阈值加 `1e-6` 后的微小检出和误报张数 |

风险按同值成组，从全高端起步，每越过一个风险值就将该组的校准图和测试图一起切到低端。C++ 对各输入列排序，再归并每个有向对的分数形成有序的同分桶。正常校准用 Fenwick 树查顺序统计量。测试按标签维护分数直方图和 Fenwick 树，由累计计数得到三个阈值的严格报警数。AUROC 用整数计数计算两倍胜场，测试同分记半胜。AP 以每个同分块的末端精度加权。5% FPR 插值使用累计正常数首次严格超过 `floor(0.05*N)` 的同分块，与 P13 一致。只有测试分数变动才重算这三项排序指标。每次调用单线程。输出占用 `88 × 有向对数 × 状态数` 字节，可按对分片调用再沿第一维拼接。见 [C++ 内核](switch_kernel.cpp)、[P13 阈值与指标实现](../transmission/thresholds.py)。

## 构建与验收

在 `gate_limits` 目录运行，或在调用方的 Python 路径中加入该目录后显式调 `switch_kernel.build()`。默认使用 `g++`，可用 `CXX` 指定编译器可执行文件。产物路径随 C++ 源文件 SHA-256 变化，`sweep` 直接加载。

```bash
python -B switch_kernel.py build
python -B test_switch_kernel.py
```

gpu41 实测使用 AMD EPYC 7742、Python 3.10.18、NumPy 1.24.4、`g++ 9.4.0`。编译参数为 `-std=c++17 -O3 -fPIC -shared -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off`。构建产物和日志在工作树根的 `.tmp/e006/extension/gate_limits/` 下。

| 内容 | SHA-256 |
| --- | --- |
| `switch_kernel.cpp` | `c206ae795d654d74a61581e2491e23c890fe3d3eb89e082ea7202e3bde4aa465` |
| `switch-kernel-<源码 SHA-256>.so` | `fea4ebbf9de23b3c3ad2066d9a7f44815474789fdbdcdf7c2a03c54b8658c661` |
| P13 `transmission/thresholds.py` | `b3632fbf18e9d8fddc05799f78654e5faa87f96c7f94c332f644bec0c12f47b6` |

六项测试通过，覆盖 24 组随机输入、校准单独变化、风险和分数同分、极端有限值、严格报警及浮点相邻边界、5% FPR 的整点与同分插值、同端点对照和空对表。边界、阈值与报警计数逐状态等值核对，排序和插值与 P13 比较使用 `rtol=2e-13`、`atol=2e-15`。构建与测试日志为 `kernel-build.log`、`kernel-test.log`。见 [验收脚本](test_switch_kernel.py)。

## 合成输入性能

固定随机种子 23，90 端点，风险为连续合成值。MVTec 和 VisA 行数取项目总数除以各自产品数后四舍五入，KSDD2 用完整产品行数。KSDD2 两档分别采用 0.1 量化分数和连续分数。每档抽取均匀覆盖列索引顺序的 12 个对与 P13 逐状态核对，再校验这 12 个对在全量调用中的输出。耗时为含数组校验和输出写入的墙钟单次测量，日志含进程 CPU 时间。见 [E006 实现参考行数](../../IMPLEMENTATION.md)和 [产品清单](../../layouts6.py)。

| 合成规模 | 校准图 | 测试图 | 状态数 | 12 对内核耗时 | 12 对 P13 耗时 | 8,010 对内核耗时 | 8,010 对输出 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MVTec | 194 | 115 | 310 | 0.0036 s | 0.0662 s | 0.9470 s | 208.4 MiB |
| VisA | 578 | 180 | 759 | 0.0045 s | 0.2076 s | 2.1511 s | 510.2 MiB |
| KSDD2，量化分数 | 1,668 | 1,004 | 2,673 | 0.0080 s | 3.4150 s | 2.5390 s | 1,796.9 MiB |
| KSDD2，连续分数 | 1,668 | 1,004 | 2,673 | 0.0618 s | 3.8869 s | 36.1627 s | 1,796.9 MiB |

本次 tmux 测试的 `kernel-benchmark.log` 记录退出码 0。复测从 `gate_limits` 运行。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
log=../../../../../../../.tmp/e006/extension/gate_limits/kernel-benchmark-repeat.log
timeout 180s python -Bu test_switch_kernel.py --benchmark > "$log" 2>&1
printf 'benchmark_exit=%s\n' "$?" >> "$log"
```
