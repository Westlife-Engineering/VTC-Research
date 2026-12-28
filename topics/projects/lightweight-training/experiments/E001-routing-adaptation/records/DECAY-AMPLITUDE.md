# V7c · 末段越界能否用投影过大解释

2026-12-28 · gpu41 · Tier 3 · 开发集事后分析。沿用 [V7 与 V7b](DECAY-EXCHANGE-AUDIT.md) 的 v_peak 和 KK、KD 组合。只读 dev1、dev2 及其指定正常参考的缓存、原预测、布局和 Adapter 快照。每件一个视角，每问 64 个待检、16 个参考视觉token。可见性、类型、方位三问里任一首符号不在该问选项中就记一次工件越界。未调用视觉塔或语言模型，未改判分。

## 同件投影变化

**local-measurement**　[分组表](../results/decay_amplitude.csv)按 KK 在 192 步的原始作答 EE 固定分组。M 是异常分数投影，C 是四处锚点的内容投影，B 是共享 MLP 处理后、叠加两路投影前的待检视觉token。下表为 192 件可见工件，分组后的平均值均先在单件上计算。EE、LE、EL、LL 的第一个字母表示 M 来源，第二个表示 C 来源，E 为 KK，L 为 KD。144 是共享训练前缀的末态。

| 组合 | 原越界 55 件中仍越界 | 原合法 137 件中新越界 | 原越界组 M 范数 | 原越界组 C 范数 | 原越界组相对增量 | 原合法组相对增量 |
|---|---:|---:|---:|---:|---:|---:|
| 144 | 0 | 0 | 13.19 | 14.84 | .275 | .237 |
| EE | 55 | 0 | 15.04 | 16.87 | .312 | .269 |
| LE | 0 | 0 | 16.84 | 16.87 | .348 | .300 |
| EL | 53 | 1 | 15.04 | 14.66 | .309 | .267 |
| LL | 0 | 0 | 16.84 | 14.66 | .344 | .297 |

M 和 B 取 64 个视觉token 对应向量 L2 范数的均方根，C 只在 4 个锚点视觉token 上计算。相对增量是全图 ‖M+C‖F / ‖B‖F。EE 的可见越界组与合法组 M 分别为 15.038 和 15.031，B 分别为 52.20 和 60.86。相对增量的组间差主要伴随分母 B 的差异。全 384 件中，LE 相对 EE 每件的 M 范数及相对增量都增大，越界却从 108 件降至 0 件。EL 的越界总数不变，3 件转合法、3 件新越界。

[越界与量级的排序](../results/decay_amplitude_rank.csv)以 EE 越界为正类。可见组内，越界工件的相对增量超过合法工件的比率在 dev1、dev2 为 .774、.782，M 范数的相同比率为 .579、.477。只比较同组、同可见状态、同产品的配对后，相对增量仍为 .657、.625，M 为 .514、.313。并列计半。匹配仅覆盖 35 件越界和 45 件合法工件，共 67 个可重复用件的异类对，未进一步匹配机位。跨产品差异和配对覆盖变化都可能影响读数。

## 方向和作用范围

**local-measurement**　原越界的 55 个可见件中，LE 对 EE 的 M 余弦平均 .778，总增量余弦 .802。记 U 为 EE 的 M+C，Δ 为替换后的总增量减 U，在 64×3584 个元素上展平。LE 的 Δ 沿 U 的有符号分量和正交分量长度分别为 ‖U‖ 的 −.106 和 .666。EL 的两项为 −.020 和 .131，总增量余弦 .991。原合法组的 LE 总增量余弦为 .803，两组变化相近。

[位移能量](../results/decay_amplitude_energy.csv)把各开发组的 192 件 × 64 个视觉token 放在一起，计算一个公共向量能覆盖多少变化。取所有视觉token 的 Δ 均值，`shared` 为 ‖均值‖² / 平均‖Δ‖²。若各件独立求均值，再对均值的平方范数取平均作分子，得到 `per_image`。LE−EE 在 dev1、dev2 的公共向量分别覆盖 **98.80%、98.59%**，逐件求均值仅升至 99.16%、99.10%。144 相对 EE 也有 91.43%、91.25% 的公共分量。EL−EE 的公共分量只有 3.41%、3.38%，但 C 每件只写入 4 个视觉token，按 64 个视觉token 计的上限为 4/64，不能据此评价两路内容的重要性。

**workspace-inference**　这批结果不支持仅用投影增量过大解释越界。末态 M 的改变接近一段跨工件共享的方向偏移。共享能量占比无法说明这段偏移对作答的贡献，较小的其余分量仍可能决定选项。若继续，宜用一组估计公共位移，在另一组分别保留公共位移、去除公共位移、仅匹配范数，对照完整互换。未执行这些干预。仅限当前 v_peak、当前日程和单次训练，不推断训练路径或越界原因。

## 重放核查与边界

**local-measurement**　[重放程序](../lt/exchange_amplitude.py)先用 dev1、dev2 对应的缓存独立重算。在 384 件上逐一核对支持图、待检图选点、来源、视觉token 哈希、锚点和子块。普通 CPU 路径的 `extra` 与 GPU 字节匹配为 0/384，256 点异常分数最大绝对差约 1.07×10⁻⁶。改从同批开发件 Z3 的 `tile_000` 读取原图完整分数场，用 V1-dev-map 的 `extra_sha256` 独立核验 8 维 M 输入。用已核验的锚点和子块从第 16 块缓存读出向量，按本机 PyTorch 2.4.1 的两次归一化顺序重建 C 输入。归约顺序见本机 `ATen/native/cuda/Reduce.cuh` 的 `set_block_dimension`、`input_vectorized_thread_reduce_impl`、`block_x_reduce` 和 `SharedReduceOps.h` 的 `NormTwoOps`。全部 384 件的 64×1289 输入哈希逐一匹配五组原始布局，五组记录的位置哈希也逐件相同。

**输出边界**　CPU 端每件逐臂复核分解后按原顺序叠加并转换至 BF16，与直接调用 `Comparison.forward` 相同。与 GPU 的整张 `adapted_sha256` 比对，每臂都是 0/384 逐字节一致。GPU 只留了摘要，不能由此计算 CPU 对 GPU 的误差。本文的投影读数仅指已验证输入、已验证权重上的 CPU FP32 计算，所有越界计数均重新读取原 GPU 作答。

在 144、EE、LL 上另将 CPU 线性层和 GELU 改为 FP64，保留基座输出和最终输出两次 BF16 转换。以 FP64 路径为参照，最大相对 Frobenius 差在 M、C 分别小于 1.70×10⁻⁷、2.84×10⁻⁷，B 和最终输出分别小于 6.22×10⁻⁵、6.05×10⁻⁵。该对照仅检验 CPU 计算的精度敏感性。

## 留证和复算

[五项合成测试](../tests/test_exchange_amplitude.py)覆盖归一化、内容掩码和叠加、方向与尺度、同产品配对、共享位移。自查时把 V1 的布局证据和 V7 的评估条件分开。V1 旧配置未显式保存 `micro_eval`，只用其 M 输入哈希，五组实际作答均核验 B4。程序读取固定 V7、V7b 回执，检查 dev1、dev2 清单摘要、工件隔离、题号顺序、选项、快照、原始预测和布局。每臂保留 384 件工件记录，第四道联合题只校验身份，不参与越界定义。CPU 为 AMD EPYC 7742，限制两核和单线程，新增 GPU·h 为 0。

最终目录为 `$LT_ROOT/scores/v7c-20261228T095540Z-gpu41-1619bc73-0993-4093-bd0a-1b3593d40c49`，`summary.json` SHA-256 为 `80f8247776a8aa5a77ab9c58cf05a536ce0f4bd27d513a2bee6e146b3bc2b7fe`。目录内 `analysis.log`、`tests.log` 和 `per_object.csv` 保留原始日志与逐件证据。初版读数在 `$LT_ROOT/scores/v7c-20261228T095318Z-gpu41-9af3c581-288f-46c2-a88a-0647a769c252`，摘要 `56b1284f28ed633ea453bbdf4a75189ad89d0605cf09292293afdd2352f1d7d7`。加入公共位移和双精度复查后，新旧两次共同列完全一致。导出时回读代码和三表 SHA-256，按开发组、可见状态、EE 合法性与 V7b 的四臂逐层核对计数。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -pc 213,214 $$ >/dev/null
out="$LT_ROOT/scores/v7c-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
echo "$out"
mkdir "$out"
"$LT_PY" -B -m unittest discover -s tests -p 'test_exchange_amplitude.py' -v 2>&1 | tee "$out/tests.log"
"$LT_PY" -B -m lt.exchange_amplitude --out "$out" 2>&1 | tee "$out/analysis.log"
for f in "$out"/decay_amplitude*.csv; do cmp "$f" "results/$(basename "$f")"; done
```
