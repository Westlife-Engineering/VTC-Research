# Z9 全局块单独镜像与逐块移除的配对审计

2026-12-28，gpu41，Tier 3，CPU 预验。Z5 已登记对照可重放，Z9 正式评估待登记后核验。只看 dev1、dev2 已开放的 384 件。拆层假设来自 Z5 同一批开发件，所有区间都属探索性诊断。

## 科学问题与事前读法

固定原图、首张正常参考、文本和选项顺序、语言端 M-RoPE，分别镜像待检视觉塔零基第 7、15、23 或 31 块的 patch 旋转位置。四个都是全局注意力块。固定选点 `vp_fixed` 每件只换选中位置的 merger 输出，待检 64、参考 16 个视觉token 进入语言模型。两套权重 m512、e1_map 分列。复算选点 `vp_active` 允许第 16 块输出改变选点、相应语言位置以及 map 侧分数。`active_minus_fixed` 包含上述全部响应，不能解释成独立选点贡献。原图仍走完整视觉塔，本审计不测速度。

首读 `specificity.csv` 的 `pooled,visible,{adapter},vp_fixed,truth,observed,*,forced`，分母 192。对同件真象限 y 令 h、v 是左右、上下镜像。方向响应为

```text
[(H 干预下 h(y) 的值 − v(y) 的值) − (V 干预下 h(y) 的值 − v(y) 的值)] / 2。
```

值依次取具体项 logit、首符号实际选择指示 raw、去空首选指示 forced，或去空且唯一最高的选择指示 unique。并列时 forced 依原菜单第一项，unique 在该方向计零，分母不变。两方向合成同一件观测。正值表示偏好跟随干预，真实问答仍按原题评分。机制主张同时看 logit、raw 和 unique 是否同向，核对两个开发组与权重间的反例。固定锚点另取原图实际选中的具体象限、原图去空首选或原图去空选错的首选，分别记作 raw_prior、forced_prior、forced_wrong。负例只用原图选择锚点。

令 R(S) 为镜像块集合 S 后的指标，Z 是不动，G 是四全局。方向响应的 Z 恒为零。每项先逐件做差。

| effect 示例 | 配对值 | 问题 |
|---|---|---|
| only7 | R({7}) − R(Z) | 单独镜像是否足以诱导方向响应 |
| omit7 | R(G 除 7) − R(Z) | 移除第 7 块镜像后还剩多少 |
| add7 | R(G) − R(G 除 7) | 其余三个都动时额外镜像 7 的边际效应 |
| context7 | add7 − only7 | 边际效应是否依赖共同干预 |
| only31_minus_only7 | only31 − only7 | 六对单层直接差，后层减前层 |
| nonadditive | R(G) − R(Z) − 四个单层效应之和 | 总响应的非加性 |

各层同理。保留 Z5 的 global_only、window_only、all_blocks 与交互等对照。单层效应及 add 都大才支持该层在这两种背景下有影响。单层小而 add 大与依赖其余层相容，单层大而 add 小也可能是冗余或指标饱和。非加性不能分解全部两两作用，选择指示也受离散化和上下界影响。镜像强度和传播深度随层位变化，不能推出网络只在某一块生成空间信息。

`within_product_null` 精确取同产品内置换锚点的期望，保留边际偏好。`excess` 是观测减该期望。`camera_excess` 对真实象限再按产品×机位置换，局限见下表。依 [Z5 评分实现](../lt/vision_position_audit.py) 在同一子集按产品整组有放回重抽 2,000 次，种子 20261228，各臂和方向共用抽样权重，按入样件数求均值的 2.5% 与 97.5% 分位数。dev1、dev2、pooled、pooled 微小缺陷各自在本组内算置换期望。不同锚点条件的分母可不同，单产品不报区间。未做多重比较校正。

`effects.csv` 分方向记录报警、属性与三问、绑定、去空及横纵边际等。before 和 after 是上表差式右项和左项，up/down 数正负变化，仅二值命中直接比较时代表救丢。`moves.csv` 给出原图至各干预的实际与去空转移。`geometry.csv` 复算选点重合、偏离峰值及均值等，两个权重共享视觉输入。真实问答、响应方向和重选几何不能互换。

## 验证链与复现

[审计源码](../lt/vision_subset_audit.py) 仅在独立 CPU 进程扩展查表，退出恢复。读取 [Z9 定义](../lt/vision_subset.py) 并独立生成 16 个计划核对。验证 Z5、Z9 运行登记、源码快照与配置、两套权重、首序 B4 四题、语言位置、逐题首符号与分数、参考、输入和投影哈希。Z9 评估须直接承接同计划 Z9-cache、同方向 Z5-cache-global、同方向两权重 Z5-global 和同权重 Z5-identity。prepare 的 images、预处理、视觉塔 trace、写入和命中次数与 eval 逐件相符。Z5 历史更改过的 2,304 项缓存采用已锁审计表摘要，重新读取原图及每个新增计划的真实缓存。检查每次新干预的图像及像素摘要、视觉塔 32 块调用、目标块、H/V 旋转摘要和独立构造匹配。沿用 Z5 对 BF16 视觉输出与 CPU wide 的复算，允许分数误差 5e−6 和边界并列。

`prefix.csv` 逐计划检查第 16 块输出、重选视觉token 坐标和分数。only23、only31 须与原图完全相同，且两路输入、分数和首符号一致，见 `routes_replay.csv`。omit7、omit15 分别对齐 only15、only7，omit23、omit31 对齐 global。only7、only15 自身没有不同计划的等价前缀，前缀留空。新增计划与原图的输出摘要变化件数一并列出。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P="$LT_ROOT/scores/vision-subset-audit-f330c88c-1a29-487d-9943-8f10273e681e"
export TMPDIR="$P"
timeout 1500 taskset -c 12-15 "$LT_PY" -B -m unittest discover -s tests -p test_vision_subset_audit.py -v >"$P/tests3.log" 2>&1
timeout 1500 taskset -c 12-15 "$LT_PY" -B -m lt.vision_subset_audit --preflight --out "$P-replay" --bootstrap 2000 --seed 20261228 >"$P/replay.log" 2>&1
```

以上为已执行命令，重放务必用新目录。正式 CPU 调用 **unverified**，数组分别装 16 个已登记评估绝对目录，不含 prepare，顺序任意。输出目录必须新建或为空。

```bash
timeout 1500 taskset -c 12-15 "$LT_PY" -B -m lt.vision_subset_audit --runs "${only[@]}" --out "$LT_ROOT/scores/vision-subset-audit-$id1" --bootstrap 2000 --seed 20261228
timeout 1500 taskset -c 12-15 "$LT_PY" -B -m lt.vision_subset_audit --runs "${only[@]}" --omit-runs "${omit[@]}" --out "$LT_ROOT/scores/vision-subset-audit-$id2" --bootstrap 2000 --seed 20261228
```

## CPU 预验结果

**local-measurement**。Z5 来源 `$LT_ROOT/scores/vision-position-audit-20261228T035257Z-gpu41-a17f3ec8-a9ca-44d0-9191-04211f4b6287/summary.json` SHA256 `b0eaa7697067825b68972da5de933bb7daffa4162e798671b69ca3484fea9eae`。本次 `$P-replay/summary.json` SHA256 `f55cb7a2b606c4004706fdf9d1372a53f044f9478173d389b2db66631b628ceb`，内附输入、源码、prepare、各 Run 和输出哈希。`$P/replay.log` 与 `$P/tests3.log` 记录通过，六项单测见 [tests](../tests/test_vision_subset_audit.py)。Z2-WW 与 Z5 原图两权重两路共 6,144 个对应题的首符号和候选分数零差。384 件 CPU 原图 wide 均重现 64/64，分数最大绝对误差 5.96e−7。复验 Z5 已有 29,400 条效应、10,395 条方向响应、1,120 条几何及 2,527 条转移，逐值误差均小于 1e−9，含同种子区间。两方向全局缓存各 376 次写入、8 次命中。

| 已登记 Z5 四全局，固定选点可见 192 件 | m512 | e1_map |
|---|---:|---:|
| 去空方向响应 | .3672 | .3698 |
| 去空仅唯一最高贡献 | .3594 | .3750 |
| 去空扣产品置换期望 | .3118 | .3092 |
| 去空扣产品×机位置换期望，95% 产品区间 | .1237 [.0842, .1675] | .1237 [.0812, .1715] |

来自 `$P-replay/specificity.csv` 的 truth、global_only。对两个锁定清单按 visibility=visible、(category,camera) 分组，各组 loc 去重数大于一才可能贡献非零 camera_excess，见 `$P/camera.log`。这项敏感性检验保留全分母，不同开发组内可变的件数少，不能直接用扣减幅度归因于机位先验。

| 范围 | 可见件 | 有观测的组 | 单件组 | 真象限有变化的组 | 组内对应件数 |
|---|---:|---:|---:|---:|---:|
| dev1 | 96 | 72 | 52 | 11 | 26 |
| dev2 | 96 | 72 | 49 | 16 | 32 |
| 合并 | 192 | 109 | 53 | 41 | 105 |

**workspace-inference**。四全局响应在同产品同机位控制下仍为正，值得检验单层与去一层的方向效应。尚无 Z9 实测证据可支持任何一层的主导性。
