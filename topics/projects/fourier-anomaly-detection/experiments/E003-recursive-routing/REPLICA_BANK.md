# R13 · 换一次随机参考图，缩库结论是否保持

[包装层](replica_bank.py) · [合成检查](test_replica_bank.py) · [R03 的物理子库](REDUCED.md) · [D01 选图](refs.py)

## 干预和对照

以下设计解释为 workspace-inference。R13 仅改变用于产品内正常参考图排列的种子。所有方法仍按 R03 的方式将检索和拟合用的支持图同步替换。若相同张数下两次随机身份的结果不同，应报告这种敏感性。两个种子不足以估计所有可能参考子集的波动，也不能用来反选更好的种子。

| R03 原臂 | 新臂 `ARMS` | 恒等臂 `CHECKS` |
|---|---|---|
| ag_random_8 | ag_random_8_s314159 | ag_random_8_s42 |
| merger_random_8 | merger_random_8_s314159 | merger_random_8_s42 |
| ag_random_16 | ag_random_16_s314159 | ag_random_16_s42 |
| merger_random_16 | merger_random_16_s314159 | merger_random_16_s42 |

1. [reduced._Builder.open](reduced.py) 复核 D01、R00a1 和 R00cpu 的来源和哈希、每产品参考 ID 原序、有向留一距离及其全库重建。随后每个产品构造器以 42 和 314159 为种子，分别调用一次 `refs.plan(pairs, ids, "random", seed=seed)` 生成完整排列。种子 42 的排列须逐项匹配 D01 原序列。随机源沿用原函数，输入为种子和原库有序 ID，不依赖查询顺序或其他产品。
2. 两档都取同一排列的前缀，再把实际入库图号按零基原库位置升序排列。因此 8 张入选图都在大档内。R03 逐张读取被选图全部 576 行原始 BF16，核对每张图的 visual_hash，再复制至连续的紧凑物理库。查询在实际子库上重新做相似度计算。
3. 同一组已选图号同时截取有向距离的查询轴与参考轴，排除整张自身。ag 重估每张留一图的次高值分布。merger-only 重拟风险统计及 3×3 局部窗口，分派、近邻与贪心沿用原路径。报警阈值由下游按臂重新校准。
4. 若实际图号集合相同，两个种子可复用物理张量和拟合统计。MVTec/toothbrush 的 16 张上限对应完整的 12 张，两个种子在此构成同一物理干预，不能把它们算成两次独立缩库。完整排列的哈希仍分别记录。

## 接入和审计

`extension="replica_bank"`。配置入口 `config()` 在 `reduced.config()` 原有字段上增加 `reference_seed=314159` 和 `check_seed=42`，无需改变主实验随机种子。`SPECS[arm]` 返回参考种子与对应的 R03 臂名。代码依赖包括本目录的 replica_bank.py、reduced.py、refs.py、frontend.py、route_arms.py、minimal.py、control.py 和 runio.py。物理库、选图凭据和编译内核依赖与 R03 相同。

- `needs(arm)` 返回两个空元组。`pick(f, arm, k)` 通过产品私有构造器及单图私有缓存复用 R03 的选择路径，不读父查询的完整库 A 或近邻。只有真实物理签名与 k 都相同才复用轨迹。复用标记及实际搬库字节按当次调用记录。
- 质量输出比 R03 多 `reference_seed` 和 `reference_order_sha`。后者用 `control.digest` 对该产品完整图号排列的整数列表求哈希。`bank_signature` 按 R03 的部署元数据计算，保留原有可比性。相同物理行在不同种子下可以有相同的物理签名。
- CPU 验签可用 `b = replica_bank._Builder.open(name, False)`，读取 `b.orders[seed]`、`b.hashes[seed]` 和 `b.host(arm).metadata`。与锁页 GPU 质量记录比签名时应取 `digest(dict(metadata, pinned=True))`。恒等臂核对同一图的实际物理签名、异常图哈希、动作、分支、选格次序、原始位置和分数。跨波次的复用顺序及实际搬库字节需分别记账。
- `preload(name, arm, pin=True)` 返回 R03 原生单臂主机对象。在线 `host.pick(p, k)` 每次单独检索，计时区内不重排图号，不保留质量阶段的查询或轨迹。预装多个臂时，各自部署载荷与实际总常驻量按 [online.py](online.py) 分别记录。

## CPU 复核

2026-12-26，gpu41，local-measurement。在 E003 目录执行，复用已有 CPU 内核。合成数据用 576 格、8 维 BF16 行和随机有向留一距离。临时合成库仅在运行目录的 tmp 中创建并随测试清理。

```bash
source env.sh
taskset -c 56-59 "$PY" -B - <<'PY'
from control import R, lock, sha
with lock("timing", shared=True):
    import unittest, test_replica_bank
    for so in ("minimal.so", "e001-bank-0411767661d40dd40a2c1a3d.so"):
        assert (R / "build" / so).is_file()
    for source in ("replica_bank.py", "test_replica_bank.py"):
        print(source, sha(source))
    unittest.main(module=test_replica_bank, verbosity=2)
PY
```

6 项合成测试通过。检查两种子的完整排列、嵌套前缀、实际行序与紧凑存储、每图签名、留一图与重新拟合、seed 42 四臂对独立 R03 路径的逐项等价、seed 314159 的单图缓存隔离和独立主机请求、12 张封顶复用、错误行号与错误哈希拒绝。终端输出未另存。未读取真实支持库、查询缓存或预测，未验证 GPU 检索、真实质量或时延。

| 文件 | SHA-256 |
|---|---|
| replica_bank.py | `f241540fddfbadacf3f75fa8f9e8db64947fe401efbee78d5e09950b74c36272` |
| test_replica_bank.py | `f3e579e243106be6cde427faa253c8446a1f0ed227de00680dca738e657dc04d` |
