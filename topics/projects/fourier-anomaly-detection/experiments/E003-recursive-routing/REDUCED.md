# 从 D01 选图到物理缩库

[问题与反例](records/BANK.md) · [选图和留一](REFS.md) · [实现](reduced.py) · [测试](test_reduced.py)。设计说明为 workspace-inference，验证证据见末节。

## 复用与干预

每产品只读已验收的 D01 原库行号排列。按预算截取前缀，再按原库图号升序排列。按此顺序从 R00 的 merger 存档逐图切出 576 行 BF16，用每张图的原始 visual_hash 验证切片并复制到紧凑主机张量。全库还须匹配原始 merger 哈希。图号顺序保留相似度并列时的稳定近邻顺序。子库大小改变搜索矩阵分块，不能假定在线相似度与全库检索后屏蔽部分行逐位相同。

每个风险分布都从 R00 的逐图距离张量同时截取相同的查询和参考图号，屏蔽整张自身，重新取最近距离。保持原计算精度。下表的 32 表示该产品的完整库，实际封顶在原库图数。除 MVTec/toothbrush 有 12 张，其余产品均为 32 张。可把 cover 换成 random，把 4 换成 8 或 16。

| 字符串 | 检索库 | 风险分布 | 作用 |
|---|---|---|---|
| ag_32 | 完整 | 完整 | 自适应贪心原点 |
| ag_cover_4_32 | 4 张 | 完整 | 只缩检索库 |
| ag_cover_32_4 | 完整 | 4 张 | 只换经验分布 |
| ag_cover_4 | 4 张 | 4 张 | 两项同时缩减 |
| merger_32 | 完整 | 完整 | Merger-only 原点 |
| merger_cover_4 | 4 张 | 4 张 | 整体重算分支和轨迹 |

- ag 以风险库每张图的次高留一距离构成经验分布。交叉臂中的完整经验分布仅需每图一个数。图级风险由当前检索库的查询异常度与指定分布得到，再按 [ag 规则](MINIMAL.md) 选格。
- Merger-only 以子库留一图重新拟合 `bank.policy.fit` 的层、风险和低侧统计，按 `e007.features.local_stats` 更新各格 3×3 截断窗口均值和总体标准差。B 路按需搬运新窗口。L 和 U 的十近邻及残差只查当前子库。沿用原始 [route_arms.pick](route_arms.py) 和原生浮点内核。
- 每臂用同样配置处理独立正常报警校准图和相应评估图。下游按产品、按臂重新定报警阈值。切换风险经验分布与最终报警校准分别进行。选格模块不接收查询标签、掩码、样本 ID 或报警分数。

## 接入、去重与成本

`reduced.config()` 核对 D01、R00a1、R00cpu 的来源并返回运行 ID、哈希和相对运行根目录的轻量证据路径。使用 `extension="reduced"` 接入 [worker](worker.py)。`reduced.arms()` 列出 26 个臂，`cross=False` 时省去 12 个交叉对照。全库端点每种路由只列一个。已采用原始 ag 和 merger-only 的比较可单独核对全库等价性，避免将相同端点当作独立证据。

`needs` 不向父 Product 请求完整字段。质量入口 `pick(f, arm, k)` 只用当前图的已准备输入和产品身份，忽略父缓存中的异常度与近邻。各物理子库按产品和有序图号共享主机张量。在一张图内，只有相同引用行与张量哈希的搜索才能给 ag 复用 CPU 异常度和 Gram 矩阵。Merger-only 需要重新检索近邻。检索中间量在每臂结束时释放。质量阶段按实际配置签名和 k 合并重复轨迹，保留每个名义臂的记录。例如 12 张产品的 16 张前缀和全库完全相同。原始 worker 可继续按同图同选集升序复用语言模型结果。

以下为正式计时接入示例，尚未进行 GPU 验证。先在计时区外构造主机子库。每次计时从内存 RGB 重新预处理，调用下列选择器并继续完成位置收集、首步投影、同步及判分。

```python
h = reduced.preload(name, arm, pin=True)
resident = h.resident_bytes
metadata = h.metadata
# 新请求已获得本次 p 后
order, info = h.pick(p, k)
keep = route_arms.canonical(order, p, k)
```

`preload` 返回对象只保留选中行、统计量与轻量元数据。每次 `h.pick` 用新的 [Fields](frontend.py) 走同一检索与路由实现，每次重新搬库，无质量缓存。预装、切片和重估统计的离线代价另列。计时对照不应读取质量阶段的 `search_reused` 或 `route_reused` 路径来抵扣耗时。

| 字段 | 含义 |
|---|---|
| `metadata`、`bank_signature` | 产品、基线、有序图号及图像 ID 哈希、merger 与留一图哈希、可选窗口哈希、锁页状态和字节数。签名由这组元数据计算 |
| `reduced`、`search_reduced`、`risk_reduced` | 是否走本扩展、检索图数和风险图数是否分别小于原库。完整端点走扩展，但两个缩库标记均为假 |
| `search_n`、`risk_n` | 实际检索和风险参考图数 |
| `resident_bytes` | 单产品单臂部署有效载荷，含主机张量和数值统计量。排除 Python 对象、分配器额外空间、离线距离文件与质量阶段其他臂的共享缓存 |
| `bank_bytes` | 本次实际上传的库张量字节。merger 每图为 576 × 3584 × 2 字节，B 分支另传 4608 字节窗口。质量复用时可为零 |
| `maps_sha`、`second` | 质量路径的查询异常图哈希和次高值，供交叉臂检查。计时路径跳过此诊断 |

## 验证边界

2026-12-26，local-measurement，gpu41 CPU，基线 `97e377afaa98635fcd0a0c9694c2cdb6bda0baeb` 加本目录未提交实现。实验目录内执行以下命令。

```bash
source env.sh
"$PY" test_reduced.py -v
"$PY" -c 'import reduced; print(reduced.config()); print(reduced.audit_support())'
```

7 项合成测试通过，覆盖紧凑切片、行序与哈希、2×2 分离、全库恢复及封顶去重、L/B/U 分支、缓存隔离和逐请求计时入口一致性。另对 27 个产品仅读取正常支持索引和留一张量，核对 D01 ID 顺序、子库距离不低于原库、全库留一图以及窗口哈希。未加载真实 merger 特征，未检查实际 GPU 检索、模型输出、报警质量或时间。正式接入须核对实际特征切片哈希、全库回归、独立校准和计时条件。

证据为 gpu41 的 `$R/logs/reduced_cpu_01.log`，SHA-256 为 `ff4ce7d58a386fc0bb2b4b32c076bb0e4547e0969b36a976c723252b2db6f8af`。根目录见 [env.sh](env.sh)。
