# β 饱和轨迹上的较紧充分界

此诊断只用 876 张训练正常参考图、28 个产品，固定 λ=4、D⁰、A⁰、C⁰。沿用 [CPU 尺度探查](probe.py)的银行索引、FP32 merger 归一化和同图 Gram。每张图从正常参考中整张移除。CPU 重算的最近邻异常度只用于核对，正式选点使用同张图原 GPU 留一回执中的 A⁰。D⁰ 和 C⁰ 来自 CPU 的同图 merger Gram。五个匹配 GPU 锚为 ST、B1、DY、线性终值 0.2 和 1，分别报告 CPU 与原 GPU 的全序及集合差异。

## 证书

首先对 CPU Gram 的八邻边复算[全边证书](CERTIFICATES.md)，分别以固定和线性充分界运行原 C++ selector。两者必须逐步同序，赢家分数必须与独立按正覆盖截零的 FP32 重放逐步一致。这条路径定义本图的饱和极限。正覆盖候选的剩余 A 为零，无正覆盖候选保留 A⁰。

给定极限路径的第 $t$ 步，令 $w$ 为极限赢家。保存其前缀下各未选格的 $D_{ti}$、$C_{ti}$。记 $L_t$ 为 $w$ 的饱和赢家分数。对任一有限非负系数，原 FP32 优先级

$$
P_t(i;b_t)=D_{ti}+4[A_i-b_tC_{ti}]_+
$$

随 $b_t$ 单调非增。计算保留原乘、减、截零、乘、加的 FP32 顺序。赢家在任意此类系数下的分数至少为 $L_t$。如果每个其余未选格的 $P_t(i;b_t)\le L_t$，且 raster 序号小于 $w$ 的格满足严格小于，则本步必选 $w$。逐步归纳便得到整个顺序。β=0 时已经通过对应比较的候选在所有较大系数下均通过，因此二分不重复计算这些约束。

固定档使用 $b_t=B$。线性档使用冻结的 $b_t=\mathrm{FP32}(B\,[t/191]_{64})$。对每种档位，将有限、非负 FP32 参数的非负整数位序二分到满足该条件的最小网格值。程序核对其紧邻下值至少违反一条约束，再以原 C++ selector 重放这两个参数并分别报全序与集合。下值违反证书时，未饱和的赢家仍可能保持领先。该数是沿极限路径的充分界，实际开始同序的点可以更低，也不从宽扫推断界以下的连续稳定区间。

## 扫描与输出

固定和线性分别实跑 $\{0,0.1,0.25,0.5,1,2,\ldots,2^{30}\}$ 的 35 个档位，从 1 起取二的整数幂。比较目标始终是本图 CPU 极限路径。改变格数是极限选集中未入当前选集的格数，取值 0 到 192。首个分歧步从 1 计，同序留空。网格稳定后缀只描述实测档位。五个 GPU 锚点专门比较同参的 CPU 与原 GPU 结果，线性 0.2 仅属于锚点对照。

- 登记名 `normal-scale-limit-path`。其 Run 目录的 `bounds.csv`、`scan.csv`、`anchors.csv` 分别给逐图两类界、全网格重放和 GPU 锚点。公开 `results/limit_path_{bounds,scan,anchors}.csv` 给总体、各库、各产品汇总。
- 私有 `prefixes.csv` 保存极限路径、原回执 SHA、A⁰ SHA、赢家分数 SHA 和逐步 D/C 数组的组合 SHA。路径为 base64 编码 little-endian int16。D/C 的 SHA-256 按步依序加入每步的 D 向量、C 向量，均为 raster 序 little-endian FP32。已经选过的格以零占位。数组在每张图处理时生成，复核从原证据重算。
- `accepted.json` 绑定原正常回执、原库、输入次序、源码、原 C++ 二进制、NumPy/PyTorch 版本和全部输出 SHA。运行限制为同一 CPU 数值路径和单一参数背景。本诊断观测选点行为，指标无需缺陷标签或语言回答。

## 运行

从 E006 目录启动。每个 worker 只用一个 CPU 线程。`--smoke` 每库取首个产品的首张图，复用现成 C++ selector，打印摘要而不登记。`--verify` 重算完整轨迹及证书，并对照已签收的产物。

```bash
source ./runtime.sh
export PYTHONPATH="$E6/extension/scales:$PYTHONPATH"
"$PY" -B -m unittest -v test_limit_path
"$PY" -B "$E6/extension/scales/limit_path.py" --smoke --workers 3
"$PY" -B "$E6/extension/scales/limit_path.py" --workers 6
"$PY" -B "$E6/extension/scales/limit_path.py" --workers 6 --verify
```
