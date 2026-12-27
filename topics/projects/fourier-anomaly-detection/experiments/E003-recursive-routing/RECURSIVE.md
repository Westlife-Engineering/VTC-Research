# 每选一格之后，还剩多高的异常风险？

[实验计划](PLAN.md) · [ag 定义](MINIMAL.md) · [接口与审计](recursive.py) · [选择内核](recursive.cpp) · [合成测试](test_recursive.py)。设计与判别思路为 workspace-inference。三臂使用相同的完整正常支持库、查询异常图、原特征余弦距离、首格和逐步贪心，只改变每步给异常度的权重。

## 干预

以同产品 m 张正常支持图的 merger 留一距离图为参考。查询图和每张参考图各自把所有格的异常距离 A 从大到小排列，同值按原格号从小到大。名次从 1 起算。定义 r(u) 为查询图第 u 大的值在 m 个参考图各自第 u 大值中的中百分位。

第一格固定取全图第一名。第 t 步从 2 到 K，记还没被选走的格中全图名次最靠前者的名次为 j。第 t 步之前只选走了 t−1 格，所以 2 ≤ j ≤ t。即使多个格的 A 相同也按各自名次更新。

| 臂 | 使用的风险权重 | 检验的问题 |
|---|---|---|
| `recur_j` | r(j) | 最高异常候选被选走之后，依据当前剩余格更新权重是否有益 |
| `recur_t` | r(t) | 单凭步数和原图排序，能否重现收益 |
| `recur_2` | r(2) | 全轨冻结风险，核对与原始 ag 每一步是否等价 |

三臂第 2 步相同。若第 2 步先取走第三名，第 3 步 j 仍为 2。再取走第二名，第 4 步 j 直接升至 4。j 不下降，但 r(j) 可以上下变化，也可能多次不变。

每步在所有剩余格中分别对 A 和 D 求升序中秩，D 取到已选格的最近原始余弦距离。若 p 为参考值严格小于查询值的图数的两倍加同值图数，则 r = p/(2m)。两个中秩按相同尺度归一化，故用整数 p 和 2m−p 乘以各自的双中秩相加。最大者入选，并列取较小格号。用于决定 j 的顺序名次和用于打分的中秩须分开。

若 `recur_j` 与 `recur_t` 同幅改善，仍需保留权重随步数变化的解释。若 j 很少前移，或多个 j 对应相同的中百分位，首先检查该图是否实际受到干预。检查相同顺序、相同选集、不同次序、校准后报警翻转时分别记账。每臂沿用独立正常组重新估计报警阈值。

## 接入与回放

[worker](worker.py) 设 `extension="recursive"`，使用 `recursive.arms()` 列出的臂。代码依赖包含本目录的 recursive.py、recursive.cpp、frontend.py、route_arms.py、minimal.py、control.py 和 runio.py。运行资产锁定 `build/recursive_v1.so` 和 `bank/certified.json`。质量阶段可按原协议共用同图同库的 A 和 Gram 矩阵。无样本 ID、标签、掩码或真值输入。

- 质量记录 `maps_sha`、`distance_sha`、`reference_sha` 分别校验 FP32 的 A、距离矩阵和正常支持排序表。表中从第 2 名起按名次逐行存放，同一行按支持图原顺序排列。
- `risk_trace` 在第 2 到第 K 步上记录首末和平均风险、相邻步风险变化次数、分母 2m、实际 j 的不同取值数、最后一步决策前的 j、j 落后 t 的步数、最后使用的名次。无权重的首格不进入均值。
- `prefix_sha` 是前 min(72,K) 个决策格号的小端 int64 字节的 SHA-256。`path_sha` 校验每步的 j、实际使用的名次和 p，按行串联为小端 int32。原始顺序由 worker 保存。回放还需要同一查询的 A、距离矩阵和同产品支持图的留一图，哈希只用于核验。

```python
order, path = recursive.select(a, distance, loo, k=k, mode=arm, trace=True)
assert order.tolist() == record["order"]
assert recursive.summarize(order, path, len(loo)) == record["risk_trace"]
```

[在线计时](online.py) 使用 `recursive.preload(name, arm, pin=True)`，预装紧凑的参考表和 merger 主机张量。每次 `h.pick(p, k)` 创建新的 Fields，重算完整检索，跳过轨迹摘要。支持统计不上传 GPU。两种预算共用同一预装上限，完整表保留第 2 到第 192 名，冻结臂只存第 2 名。每臂的部署有效载荷用 `h.resident_bytes`，请求内实际搬库用 `info["bank_bytes"]`。并行预载多臂产生的额外副本另见计时入口的总载荷。

按计算量估计，动态权重每步至多扫描 m 个参考值，K 为 192 且 m 为 32 时最多扫描 6112 个值，名次不变时复用上次的整数分子。没有增加视觉行数与模型输入长度，相对速度仍须实测。

## CPU 复核

在 E003 目录用 [env.sh](env.sh) 准备环境。首次构建时使用新文件名，已有库核验哈希，避免覆盖在用动态库。

```bash
source env.sh
test ! -e "$R/build/recursive_v1.so"
g++ -std=c++17 -O3 -fPIC -shared -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off recursive.cpp -o "$R/build/recursive_v1.so"
"$PY" test_recursive.py -v
```

2026-12-26，local-measurement，gpu41 CPU，基线 `97e377afaa98635fcd0a0c9694c2cdb6bda0baeb` 加本目录未提交实现。7 项合成测试通过。独立 Python 参考每步按完整前缀重算距离，核对三臂全序和风险分子。另验并列、名次停留与跳跃、相同风险时与 minimal.select 的精确等价、192 和 72 两档的共享前缀、质量和独立计时入口一致。27 个产品的 R00 正常支持表首行与原次高值逐点相同。动态表与冻结表的字节数在 32 张产品为 24448 与 128，在 12 张产品为 9168 与 48。

日志 `$R/logs/recursive_cpu_01.log` 含构建、复核及源码哈希，SHA-256 为 `aa0c96da5d3af9ed1823fd0dfb27bf8ec69eb238ad7cb0baaa4c657eb241ec8e`。动态库重编逐字节一致，SHA-256 为 `3fd615680f9d3e0c8a4a61625ed01c8018038b651106a715b8d44dbbf37de8a1`。未验证真实查询、模型质量或 GPU 时延。
