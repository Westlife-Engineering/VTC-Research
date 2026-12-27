# DINO78 · 跨相位换动作的稳定性

[分树](../results/phasetransfer/TREE.md) · [结论与口径](../results/phasetransfer/REPORT.md) · [运行记录](../results/phasetransfer/RUNS.md)

从实验根目录用 `./run --cpu --kind analysis`，完整命令、父本顺序和 DINOv2-S/14 版本在各登记。限定原八、T16 与开发，模型仅作证据溯源，全部复用 D71 已算轨迹。读取的开发工件含 231 正常、275 异常，其中 213 微小。不追加模型推理。执行顺序如下。

1. [prepare](prepare.py) 回读 D71a 原始特征和评分、D71b 配对、D64b 原位、D43a 工件次序与 D26b4 头。按 D71 路径复核后落盘各品和各路 NPZ。`mean` 是 M392，数字是原生档。`fit` 该条件重估图判和 VH 标尺，`lock` 固定原位。Q 仅移查询，R 仅移参考，QR 同移。下标 0 原位，1/2、3/4、5/6、7/8 横向镜像填充 ±7/±14/±1/±28，9/10 纵向 ±7，11/12 横向复制填充 ±7。每对先正后负。
2. [study](study.py) 与 [contrast78](contrast78.py) 枚举逐件重放。`main` 汇总 QR/fit 的联合结果和工件重抽区间，`sides` 两方向分列，`by` 分品，`views` 包含角色和端点对照。视图名按源、目标组成，center 是原位，half 是横半格，opposite 是同幅反向，full 和 wide 是整格和两格。half-half 对比同向换平移角色。`arms` 记录固定臂。`exact` 与 `pmf` 以整数动态规划计数。`stability` 中 unique 指两次只复现一次。
3. [factor](factor.py) 做同件总名额固定的双目标交叉。`factor` 为全部条件，`directions` 与 `products` 是 QR/fit 联合的方向和产品，`pieces` 是各条边的得失，`random` 以两份名单及其反方向为整体错配。四次有符号比较的工件内平均为一件的贡献。near14 表示 A 原位、B 半格、C 同向整格、D 反向半格，balanced 翻转 C，28 把 C 的平移加倍，back 交换源与目标。
4. [project](project.py) 固定 672 首判，按 VH 首中心投影换交付。共同分母 1260 精确处理平局。`projection` 是各方案，`local` 分品，`perm` 固定报警和追加配额。own 偏好首格内偏移大，destination 偏好目标格内偏移小，wrong 将目标横纵各错半格，ignore 漏校已知的两档位移，reverse 逆序，margin 按图分降序，low 取低分。仅 gate、none、all 可无未来名额执行。
5. [audit](audit.py)、[check_factor](check_factor.py)、[check_projection](check_projection.py) 分别做小样本穷举与逐件标量回放、配对和置换验证、分数坐标与固定图判核对。分支不改任何共享得分器。

`half` 是微小报警且至少半覆盖，`micro` 仅报警，`pure` 仅位置过半。a、b 切换整份图判和位置，c 仅换位置。`opportunity` 或 `possible` 是目标上替代单赢，`loss` 或 `lose` 以正数表示损失，`net` 为救回减损失，`vs_best` 减去目标集合中较强固定臂相对默认的优势。连续覆盖按件累加，jcover 在不报警时置零。T16 与参考固定，所有区间均为按品工件重抽的条件描述，未重训或重选路线。
