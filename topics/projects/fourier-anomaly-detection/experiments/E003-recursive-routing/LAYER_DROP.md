# R30 · 单删中层对简化分派的影响

[决策入口](records/R30.md) · [CPU 重放](layer_drop.py) · [配置生成器](stage_layer_drop.py) · [合成测试](test_layer_drop.py)

检验 P61 的单层删除效应能否迁移到固定低侧 LF 的简化分派。主干预 `no16` 保留 merger、8、24。对照 `no24` 保留 merger、8、16。负对照 `no8` 保留 merger、16、24。每次只删一个通道，保留顺序和全部支持图。下列规则是 workspace-inference，尚无本轮实测结果。

| 门 | 高侧 | 完整母臂 | 删层命名 |
|---|---|---|---|
| PKB | UB | `b6_p_bin` | `r30_no{层}_pkb_ub` |
| 去均值 | UB | `e17_p_no_mean` | `r30_no{层}_nom_ub` |
| PKB | J | `m15_p_lf_j` | `r30_no{层}_pkb_j` |
| 去均值 | J | `c18_p_j` | `r30_no{层}_nom_j` |

`no24/pkb/ub` 已经对应 `b6_h_bin`。G30 逐图验证此角后直接引用 G06 的原行，共 12 个删层组合、11 个新增臂。LF、UB 为 R01 的 `X_RO_2_FO`、`X_OO_8_FO`，J 为 R12 的 `j12_joint`。预算均为 192 个原始格。沿用原动作的优先顺序、选集、实际位置与首分，无新前向。

## 拟合与输入核验

1. 按产品核对 D09 的支持图顺序、库元数据、证书、正常图数组和各层有向距离散列。merger 屏蔽对应图的整块对角。三个中层逐一确认整图对角为正无穷，再用 [support_pairs.pool](support_pairs.py) 逐 patch 取跨图最小距离，每格四行取最大。四图须与原正常留一数组逐项相同。
2. 完整四图用 [simple_gate.learn](simple_gate.py) 重拟合并核对 G17 的全部拟合摘要。单删层后将三张剩余图依次放入该函数的前三槽，只取 `h` 返回值。该路径明确只读取槽 0、1、2，第四空槽不参与标准化、分母或门统计。另用 [gate_replay.prepare](gate_replay.py) 按保留列独立核对位置、尺度与 PKB，并按三张实图独立复算两个门的中位数及 MAD。
3. [map_store.Evidence](map_store.py) 验证 Q09 索引、每图块长度和散列。逐图校验 R01 票据绑定的缓存索引、图像、提示与视觉签名、记录的缓存文件散列、产品与参考数。按原全库 `expand` 重建四图，核对 Q09 和 R01 P61 的场散列。复用已验收的 R01 索引绑定关系，不重新读取 R01 的视觉张量。
4. 逐图复核 R01、G06、R12、G11 的输入、顺序、读出归属和三动作证据。R12 允许与 R01 分片不同，按图号对齐。其余重放按 R01 图序和各自臂序校验，拒绝缺失、重复或角色漂移。重建 G15、G17、G18 并逐字段比对。完整四母臂与已有 no24 角再走本轮共同分派接口比对。G15 的场散列通过所绑定的 G06 门验证。
5. 门计算逐通道标准化后等权平均，按 `simple_gate.raw` 的原浮点运算顺序保留前两格混合值。PKB 再加场均值的 1/16，去均值门省略此项。各自独立重拟标量尺度。按 `classify` 的风险值 ≥ 1.255 走 H，低于此值走 L。每个 PKB 删层门均重建 G02 对应的 `r_no*`。核对原三级分派、双轨前缀差、实际动作、读出归属、选序、位置和分数等全部已有字段，再将 B/U 合为 H。G02 未写入图像 SHA、门分数和场散列，不能直接从 G02 核对这些值。其图像身份通过已验签的 R01、图号、角色和视觉哈希连接，标量分数由两条实现独立重算。去均值门不要求与 PKB 同分支。

## 配对与解释边界

G30 的 `out/` 保存 `fits.json`、`predictions.jsonl`、`summary.json`、`audit.json`。摘要按库和角色记录每个删层组合相对直属母臂的分支转移，含复用角。分支不变时，动作证据必须完全相同。

S30 在 A 和独立正常校准上按 [paired.py](paired.py) 重新定阈，按产品、原组及标签组合做 2,000 次配对重抽。报告各母臂及子臂相对 P61、merger-only、ag、A192、uniform、Full、AP192 的差值，另报子对母、子对相应 G02 原分派、G02 对 P61 以及同背景 no16 对 no24、no8。两类交互的解释如下。

- `*_vs_p61` 的 interaction 是（简化子−简化母）−（原分派删层−P61）。它检测删层效应是否随路由结构改变。误报与召回的有利方向相反。
- `*_mean_action` 的 interaction 是 J 背景下的去均值效应减去 UB 背景下的去均值效应。完整、no16、no24、no8 分列。

I30 用 [impact.py](impact.py) 复核选集、分差、重校准救丢与固定父阈翻转。共享阈值移动可以改变未换支图的报警。删层仅指首门不再使用某中层正常参考场。视觉塔仍使用全部原始层，本轮不测时间、流量或部署收益，不使用 B。

## 命令与验收范围

以下命令为 unverified。先补齐决策记录，按实验的共享计时锁与 CPU 分配执行。配置生成器只生成 G30、S30、S30_design 和 I30，研究登记与执行由 study 入口负责。

```bash
source env.sh
taskset -c 52-55 "$PY" -B - <<'PY'
import control, unittest
with control.lock("timing", shared=True):
    suite = unittest.defaultTestLoader.loadTestsFromName("test_layer_drop")
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
PY
taskset -c 52-55 "$PY" -B stage_layer_drop.py
taskset -c 52-55 "$PY" -B study.py configs/G30.json configs/S30.json configs/I30.json
```

合成测试覆盖被删通道替换不变、两种分支与来源、母臂及 G02 字段漂移、门限、缓存身份和设计去重。当前仅静态实现，未运行测试、生成配置或执行研究。
