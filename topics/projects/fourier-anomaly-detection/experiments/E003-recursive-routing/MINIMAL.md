# E003 最简选择器

执行口径见 [PLAN §2、§4](PLAN.md)。以下为实现约定（workspace-inference）。[Python 接口](minimal.py)只接收数值，调用方负责核对支持图、报警校准图和各研究分区的隔离、产品和样本 ID。选择器不读掩码、标签或语言模型分数。

## 风险和选点

对每张支持图，排除它在正常库的全部行，再检索整张图的 merger 行。将逐格最近正常行的余弦距离记作 A。每张支持图取 A 的次大值，按产品汇成一维 FP32 的 `distribution`。两格共享最大值时，次大值等于最大值。查询图用同产品完整支持库计算 A。

- `risk(A, distribution)` 返回次大值在上述分布的中百分位，分子为严格小于的张数加一半同分张数。风险一直保留为 Python float。
- `fixed_r(distribution)` 对分布中每个值计算同一中百分位，再取中位数。留一只发生在检索步骤。重复值按原张数计，固定权重可能偏离 0.5。
- `shuffled_r(risks, seed=42)` 对单库、单产品、单分区按稳定样本 ID 排好的风险做 PCG64 置换。调用方先合并同组全部分片再置换，单独保存种子与分派，按 ID 取回。允许不动点。禁止混排报警校准、A 或 B，禁止用标签分层置换。该诊断需要同组其他图的风险。

`select(A, distance, r, k=192, mode="update")` 使用栅格顺序的一维 A 和方阵 `distance = 1 - clamp(query @ query.T, -1, 1)`，其中 query 是按行单位化的 merger 特征。两项均为 FP32。返回长度 k 的一维 NumPy int64 **决策顺序**。调用方另取升序副本送语言模型，同时保留原始空间位置。输入主网格 576 行，首格固定取 A 最大者。所有并列取原格号较小者。

| 模式 | 首格之后的动作 | 对照 |
|---|---|---|
| `update` | D 取所有已选行到候选格的最小距离。每步对全部剩余格重新计算 A、D 中秩和加权分 | 逐图、固定和产品内置换后的 r |
| `frozen` | 仅计算一次第 2 步的 D 和两项中秩。冻结加权分，按同一规则依次取前 k−1 格 | 逐图和固定 r，与各自更新臂的前两格完全相同 |
| `mean` | 保留同一首格，D 改用每格到全图其他 575 格的均距，包括首格，排除自己。FP64 累加后在剩余格上一次排序 | 逐图 r 的静态部署对照 |

[C++ 内核](minimal.cpp)沿用 [E006 行方向](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/advance.cpp)，更新时读取 `distance[chosen, i]`。保留 A 的有序表，只把 D 下降的格排序后合回，再重算两项中秩。剩余 m 格时，相等分数占据从零起算的闭区间 [a,b]，归一化中秩为 (a+b)/(2(m−1))。只剩一格直接取它。两项同分母，比较时只需用整数 a+b。

为避免浮点误拆并列，令 n 为总格数。两候选加权分的交点必为分母不大于 4n 的有理数，因为两项的整数秩差绝对值都小于 2n。`_weights` 取离 r 最近的这种分数 p/q。若回转为 float 后等于 r，就按整数权重 p 和 q−p 比较。否则从 p/q 朝 r 移动 1/(q(4n+1))，以整数表示所得权重。其他不同交点离 p/q 至少 1/(4nq)，故该移动与 r 位于同一排名区间。此变换只用于比较，记录保留原始 r。

## CPU 验证

在 gpu41 的 E003 目录运行，先加载环境再构建。编译与加载分开，工作进程可在计时前调用 `minimal.native()` 预载。支持 `E003_MINIMAL_SO` 显式指定库路径。

```bash
source env.sh
g++ -std=c++17 -Wall -Wextra -Werror -O3 -fPIC -shared -fno-fast-math -ffp-contract=off minimal.cpp -o "$R/tmp/minimal.new.so"
mv "$R/tmp/minimal.new.so" "$R/build/minimal.so"
"$PY" test_minimal.py -v
```

2026-12-26，local-measurement，基线 `97e377afaa98635fcd0a0c9694c2cdb6bda0baeb` 加本目录未提交实现。gpu41 CPU 上重编结果逐字节一致，[10 项测试](test_minimal.py)通过。独立 Python 参考路径从已选前缀重算距离并对全体剩余格排序，核对三种模式下的完整顺序，包括随机重分、非对称输入、576 选 192 和 72。另测风险边界及 16 格上双中秩差组合的精确交点与相邻浮点值。五格反例里，更新与冻结均先取 0、1，第三步分别取 2、3。该验证只覆盖选择器，未验证模型质量、数据分区或整机耗时。

命令、版本、源码与二进制哈希及输出位于 gpu41 的 `$R/logs/minimal_cpu_01.log`，SHA-256 为 `4b0e53e21716a90dd3222bf61e8c7f5b177e1123e5e3729df2d4018fab83d5e5`。运行根目录由 [env.sh](env.sh) 定义。
