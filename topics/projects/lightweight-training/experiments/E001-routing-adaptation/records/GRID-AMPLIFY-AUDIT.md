# Z10 固定剂量的坐标方向审计

## 设计与可推翻解释

工作层级为 Tier 3 既有开发区的 CPU 核验。只用 dev1、dev2，同一工件、原序四问、B4、正常参考 1 张 16 个视觉token。A2-original 第 192 步，待检 wide 16 或 64 个视觉token，先选后改、送入同一适配器。训练区 route 的坐标线性头和斜率来自 [Z4 前的坐标探针](COORDINATE-PROBE.md)。方法仍依赖训练分布的几何统计与 wide 的选择偏好，不能称为无训练信息。Z8 已在这批开发工件上探索，Z10 结果属于后续机制检验。

首看 K16 的 `native − permute` 和 `native − identity`，分开核实 192 个可见工件的实际定位、去空真象限唯一最高与具体项分差。K64、分开发组、两项具体都唯一最高、实际类型、三问全对和正常或不可见误报提供边界。先看原分母，禁止按报警、预测或方向改变分母。

- `permute` 按已排序的视觉token序号做固定的单环错排，采用 PCG64(20261228+K)。保留所选坐标的集合、均值以及每个接收位置的原始视觉内容和语言端 M-RoPE。若只有相对原样上升、相对错排不升，尚缺精确配对有用的证据。一次固定置换无法代表全部置换，仍可同象限或近似同向。
- `mean` 广播所选坐标均值，`center` 只留各坐标相对均值的偏移。若均值已足够且 `center` 不保留改善，优先检查选点偏心的解释。均值方向由编辑前的所选网格计算，x 或 y 为零归为轴上并单列。可见件按方向对错比较实际和去空跟随。这里的几何量只诊断作用来源，不据此调整模式。
- `turn` 和 `reverse` 区分方向，`random` 采用同一坐标和 Z4 随机基。Z8 的 `grid` 和 Z10 的 `native` 同向，前者的弦长仍由 W1 提示间接决定，后者只用固定斜率范数。该对照同时改变剂量分布及其与图片的相关性。
- 每个接收位置各自投影、单位化并以固定弦长旋转。位置相加不等于实际位移相加，错排也未必保持合成位移。表中 `mean_shift` 为 BF16 输出和输入分别单位化后，差向量跨视觉token均值的模。`mean_gap` 为该均值向量与 native 对应均值向量的距离。`native_cosine` 仅对实际移动的位置求对应位移余弦均值。拟合探针不变只约束两个线性方向，其他位置、语义或证据维度仍可能改变。

## 实现与证据门槛

[审计代码](../lt/grid_amplify_audit.py) 锁定 [Z10 配置](../configs/z10.json) SHA256 `6974dddb28f7036c1025a0ca6903a7eae390fb7da7e94ddbab5443ee773582fd`。引用 `$LT_ROOT/scores/coordinate-cue-audit-20261228T045343Z-gpu41-27eefd7d-82ef-4a9e-a32c-c738b2f3fcff/summary.json`，SHA256 `124e734ce3dbfd3c754e9696f0bd7708c5360174a63b25df1b1aa1498d95f585`。核对关联表哈希，通过 [Z8 审计](../lt/coordinate_cue_audit.py) 复查已登记 A2、W2、Z8 的 8 个父项、原布局、题序、答题协议和 A2 重放。W1、W2 仅服务于历史对照核验，Z10 编辑不读取其输出。

正式入口先核对 4 个已登记作业、父项、权重、快照与输入摘要。逐问对齐 A2 的参考槽、待检原始特征、选点、位置、长度、候选和问题身份。要求每预算 identity 的 1,536 道题首符号和候选分数逐值重放。对所有模式从冻结的 448² 缓存取原始 BF16 merger 输出。独立按像素格中心重建方向，使用 QR 正交基代替算子的对偶投影，以半角公式重建核内球面上的旋转。弦长为斜率 Frobenius 范数的一半，切向量模不超过 1e−12 时保持原样。编辑后 BF16 字节摘要要求相同，另逐个核对方向、理想和实际弦长、相对范数变化及探针变化七列。BF16 的读出残差按 FP64 单位化后测量。

正式输出的 `effects.csv` 采用 `after − before`。实际 `loc_hit` 按完整词表首符号，`loc_strict` 去空并排除并列，`loc_fractional` 对最高并列均分，`joint_strict` 要求类型与位置同时去空唯一，`singles` 为可见性、类型和位置实际全对。阴性看 `vis_alarm`、`type_alarm`、`loc_alarm`，按具体选项判断。按工件与产品各重抽 2,000 次，所有臂共享抽签，保留簇内所有工件，报告配对均差的百分位区间及逐件升降数。仅一个簇时不报区间。多个对照与分层未经多重性修正。

## CPU 预验（2026-12-28，local-measurement）

gpu41，以下数值以 CPU 28–31 的复验为准。已读上述 8 个父项，A2 和 Z8 identity 两个预算各 1,536 题，首符号与分数差异均为 0。Z10 仅离线编辑和独立重建，未经模型前向。6,144 份布局的 BF16 输出摘要全部相符，七列最大绝对重放差 7.92×10⁻¹⁶ 以下。固定弦长 0.11784757。量化后实际弦长与理想值的最大差 0.000726，最大相对模长误差 0.001402，探针两维中最大绝对漂移 0.002674。K16 的 center 中 2/6,144 个视觉token恰好落在均值而保持原样。其余非 identity 模式的所有视觉token均移动。6 项单测通过，涵盖置换、独立重建、摘要或测量篡改、布局漂移、并列以及两种重抽和合成效果表。

| 待检预算 | 选点均值象限对 / 错 / 轴上，限可见 | 错排仍同象限 | 错排与 native 的实际位移余弦 | native / 错排的平均位移模 | 两臂平均位移向量差的模 | native / Z8 grid 的平均弦长 |
|---|---|---:|---:|---:|---:|---:|
| 16 | 89 / 98 / 5 | 28.27% | 0.0906 | 0.04822 / 0.04715 | 0.00694 | 0.11786 / 0.09771 |
| 64 | 68 / 122 / 2 | 22.55% | −0.0713 | 0.02732 / 0.02526 | 0.00774 | 0.11786 / 0.09779 |

除第二列外，先在各件内汇总，再对 384 件平均。K16 比 K64 具有更强的选点均值方向线索。即使错排后该线索仍在，模型也可能通过整体偏移响应。只可结合 mean、center、方向与随机对照解释。

更正与复验（verified）。初稿误记 CPU 28–31，旧包装实际绑定 CPU 12–15。发现后显式限定 CPU 28–31 并重跑全部 6 项测试及 6,144 份布局。复验日志 `verified.log`（SHA256 `732db61a58b60e140136445211f85391822aae77f7107c5d21b6b1fe345580b7`）和 `verified/summary.json`（SHA256 `787c7a1c5ee58dceb3c92fb48ec4b5027cb8a4c10ed8961801d01ebdf9ca3070`）为准。两次 `doses.csv` 字节相同，摘要仅 command 的输出路径不同。

初次原始证据位于 `$LT_ROOT/tmp/grid-amplify-audit-bc2ff637-4f39-43dd-9bfb-9b09a231f064/`，含 `preflight.log`、`tests-final.log`、`result/summary.json` 和 `result/doses.csv`。摘要 SHA256 为 `b8c66515a7212581ddf0827260a0bc05850a9fedc17b6526add85f09bbe837db`，剂量表为 `c482188fd67ae9ba4db21ad31b3125d903af458c19b6951e6043344b96726129`。算子为 `13816d0617fe5404e2b4b05ed02a19c03a8cd18ec79adefed7eee58c42332ac4`，审计脚本为 `6472e5c93f61da3887c29055a5a3cd55b0acf48e2d5fe26a077d70416d9523cd`。重放须使用新目录，日志耗时和命令路径可变。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
Z10=$(mktemp -d "$LT_ROOT/tmp/grid-amplify-audit-XXXXXXXX")
{
  taskset -pc $$
  timeout 1500 taskset -c 28-31 "$LT_PY" -B -m unittest discover -s tests -p test_grid_amplify_audit.py -v
  timeout 1500 taskset -c 28-31 "$LT_PY" -B -m lt.grid_amplify_audit --preflight --out "$Z10/verified" --bootstrap 2000 --seed 20261228
  sha256sum "$Z10"/verified/*
} >"$Z10/verified.log" 2>&1
```

正式审计命令（unverified）需先有四份通过登记的目录。以下变量均为完整目录，输出为新目录。预验未读取任何 Z10 作业或生成 Z10 效果表。

```bash
taskset -c 28-31 timeout 1500 "$LT_PY" -B -m lt.grid_amplify_audit \
  --runs "$Z10_16_0" "$Z10_16_1" "$Z10_64_0" "$Z10_64_1" \
  --out "$LT_ROOT/scores/grid-amplify-audit-$(cat /proc/sys/kernel/random/uuid)" \
  --bootstrap 2000 --seed 20261228
```
