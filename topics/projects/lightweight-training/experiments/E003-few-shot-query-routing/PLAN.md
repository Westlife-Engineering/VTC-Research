# E003 · 多张正常图能否帮我们选好待检图的少量 token

[实验入口](README.md) · [选格与位置公式](METHODS.md) · [训练、评测和计时](PROTOCOL.md)

**用同一份训练好的 Adapter 做两组独立实验。一组只换待检图选格，另一组锁死选格、只改位置。最后交叉验证两者。** 即使选格没有进步，位置路线仍然完整执行。

## 比较对象

以同一件工件、同一组问题为单位。待检图走完 448² 视觉塔，取第 16 块特征打分，从原生 merger 的 256 个格子中保留 **K=16**。**K=64** 同步复核。LLM 看到的正常图、文本、图像槽、原始选项及其顺序始终一样。

```text
正常图 A ──┬── 固定的 16 个正常 token ──────────────────────────┐
           └── 正常特征 A ──┐                                   │
正常图 B ───── 正常特征 B ──┼── 对比、选 K 格 ──┐                │
待检图 ─────── H16 ─────────┘                   ↓                ↓
       └────── 原生 merger ─────────────→ 取原向量 → 位置实验与 Adapter → LLM
```

A、B 是同产品同机位的不同正常工件。额外正常图仅供 Router 使用。总 shot 按整条路径读过的不同正常图计算。两图预算互不挪用。先不改变正常侧的表达。

## 哪些旧结果决定了这轮怎么做

| 已有实测（local-measurement） | 这轮要分辨的解释（workspace-inference） |
|---|---|
| [E001 训练交叉][train]在 Wide64 上，192 件可见缺陷的三问全对从原生 3 件到适配后 47 件。用全图训练和用 Wide64 训练均为 47 件，互换救 6 丢 6。 | 训练纳入主基线。共享全图权重先消除对特定选格的训练偏好，最后看专项训练能否改变排名。 |
| [E001 G1][g1] 的 Wide64 已触及 141 件微小缺陷中的 140 件。[仅用八邻域找对应][geo]在另一组 192 件上的最高分格象限命中从 115 降到 98。 | 保留中心内容，比较中心与周围的关系。用答对、答错衡量价值，缺陷覆盖只帮助解释。 |
| [E002 C8][c8] 打乱逐格取用的正常内容后，AD 的同机位优势收窄，原生 Qwen 证据较弱。[O6、O7][o6] 不支持照搬固定间距或严格同位匹配。 | 测多图中哪一个正常部位能解释当前疑点。分开检验多一张图、允许跨图拼接和加入关系信息。 |
| [E001 R4][r4] 仅改坐标，MLP 实际定位 48→31/192，17 件损失中 16 件转为无缺陷。[X1][x1] 换顺序比镜像坐标更影响方向偏好。 | R4 证明位置敏感，原生坐标仍是待超越的基线。固定读取顺序，拆开跨图间距、图内几何与报警倾向。 |
| [E001 Z8][z8] 在 K16 给特征加方向提示，定位 72→83/192，改用入选格自身方向也到 82，后者仍借用了提示长度。 | 比较原坐标、图级偏心和每格位置。必须与打乱坐标、等强度提示对照。Z8 改了向量，不能计为 M-RoPE 增益。 |

## 实验顺序与交付

### 0　先打通一次完整请求

核对[数据和父权重](PROTOCOL.md)，在 48 件上验证原版 Wide 一图、两图选格和 A2-full 权重的 Wide64。跑通一轮小试，产出选格图、同题对照和拆分耗时。完整实验的工时按小试实测估计。执行范围若只覆盖小试，交付后停止。

### 1　固定训练权重，只换选格

两档 K 在同样例上评测。每一行都保留原图坐标和原生 token 顺序。先按[公式](METHODS.md)实现下面几组主对照。

| 编号 | Router 可见的参考与操作 | 用哪组差回答什么 |
|---|---|---|
| B0 | 待检全图 256。另做实际部署预算下的均匀池化和 DIV | 全图提供参照。比较简单压缩和无参考选点 |
| B1 | Global 与 Wide 各做 A、A+B | 固定算法看第二张参考，固定参考看局部或全图搜索 |
| B2 | Wide 只搜 B，LLM 仍收 A。A+A 用于恒等测试 | A+B 与 A、B 分别比较，防止碰巧换到更好的参考 |
| R1 | Wide 将参考分别匹配、逐子块混库、跨图平均 | 看是否需要同一张图同时解释一整格，或多图一致 |
| R2 | **中心内容 + 中心与邻格的相似关系** 分别查 A、B、A+B。A+B 补做只靠外围选参考、中心与外围联合匹配、关系错排 | 和相同参考的 Wide 比较，分开考察中心内容、关系、第二张正常图的作用 |
| R3 | 在 R2 的主关系式上学习每个位置对不同正常图的权重 | 对比最小值、固定权重和同训练量的 Wide，检验可训练的选格能否再进步 |

R2 的主对照事先定为关系式与 Wide、均用 A+B。分别检查每种方法的 A+B 能否同时超过只搜 A 和只搜 B，换一套支持再复核。如果只赢 A，优先检查是不是 B 本来就更合适。再算「关系式从 A 到 A+B 的变化」减去「Wide 同样的变化」，判断关系式能否更好地利用新增参考。单独的正交互也可能来自 Wide 退步。R3 的额外掩码监督及训练单独列账。

### 2　固定选格，只换位置

在 **Wide(A+B)** 上缓存每件的已选索引、原向量、顺序和基线位置。即使第 1 组没有改善，也在相同缓存上进行以下比较。

| 编号 | 唯一干预 | 关键判断 |
|---|---|---|
| P0 | 沿用 E001 原网格 M-RoPE | 主基线。原样重放必须一致 |
| P1 | 固定规则平移输入后缀或调整图内二维坐标 | 模型的报警倾向、具体方向辨认，哪一个随位置改变？ |
| P2 | 保持 M-RoPE，学习坐标向量并加到待检 token 上 | 静态位置提示能否超过原位及等参无位置信息对照？ |
| P3 | 用小 MLP 根据当前选区的稀疏程度调整位置提示 | 相对固定位置映射，按图变化是否有用？ |
| P4 | 直接学习待检图的旋转坐标偏移 | 独立检验可学习 M-RoPE。先通过恒等、梯度与固定偏移重放测试 |

P2、P3 属于特征写入，P1、P4 直接改变旋转位置。四类结果分列。先报告 P0、预定 P1 和 P2，再看条件化与直接学习。新增模块与同起点同曝光的训练对照比较。

### 3　组合后验证收益来自哪里

固定双参考，按下表交叉。第一轮预先指定 R2 关系式和 P2，不因单臂排名取消交叉。共享同一位置头做移植测试，再从同一父权重分别等量训练，分表呈现。若 P1、P3 或 P4 在 dev1 优于 P2，按相同结构另做一组并在 dev2 复查，标为探索对照。

| 选格 | P0 原位 | P2 位置提示 |
|---|---|---|
| Wide | 基线 | 单独改位置 |
| R2 关系式 | 单独改选格 | 两者合用 |

在相同分母上报告两个单项变化及交互差。若位置单独就能解释提升，保留 Wide + 位置作为候选。若二者合用退步，核对方向集中、原正确丢失和误报，再决定是否联合优化。候选补做等步 Wide 专训、第二套支持和训练种子复核。

### 4　什么时候继续深入

- **多参考有效**　先查哪类工件受益，正常纹理误报、细微缺陷、缺件分开看。支持够用时按同一规则扩到四张，比较每多一张的净收益与代价。
- **定位提高，三问没变**　按「无缺陷 → 具体答案」和「错象限 → 对象限」拆开，复查类型损失。只改变报警倾向的路线转做阈值对照。
- **位置强于选格**　保留主基线，进一步比较输入无关、依赖选区和直接调整相位，重点看收益是否随 K、题面顺序或训练种子消失。
- **选格、位置都未改善**　检查模型在缺陷已覆盖时是否仍答错。固定同一位置，用 E001 共享与专项 Adapter 比较证据利用。若连变化方向都无法复现，记录负结果，暂停该分支。
- **收口**　每个新实验先写清它能排除哪个解释及哪种结果会改变决定。按[验收规则](PROTOCOL.md)输出可复核的基线、分项得失、反例和资源成本。封存复核与外部评测另行决定。

## 范围

2027-01-01 · 初版为 Tier 2。后续 Tier 3 授权覆盖 GPU41 的准备、计时、全部计划内开发实验和增量探索。保留上文预设，另记[执行决定](records/DECISIONS.md)。父实验只读，封存复核和外部评测不在本轮范围。

[train]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/records/ADAPTATION-FACTOR.md
[geo]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/records/GEOMETRY.md
[g1]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/REPORT.md#L386-L402
[r4]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/REPORT.md#L501-L522
[x1]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/REPORT.md#L625-L640
[z8]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/REPORT.md#L942-L947
[c8]: https://github.com/Westlife-Engineering/VTC-Research/blob/e067169cfceca102b2476c29748781f6882bb2de/topics/projects/lightweight-training/experiments/E002-model-guided-routing/ROUTING.md
[o6]: https://github.com/Westlife-Engineering/VTC-Research/blob/e067169cfceca102b2476c29748781f6882bb2de/topics/projects/lightweight-training/experiments/E002-model-guided-routing/REPORT-RESUME.md
