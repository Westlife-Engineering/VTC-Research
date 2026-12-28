# K8-ref　训练区隐藏状态参考的独立核验

2026-12-28，gpu41，Tier 3，CPU 28–31。[配置](../configs/k8-ref.json) · [生成路径](../lt/hidden_reference.py) · [审计器](../lt/hidden_reference_audit.py) · [单测](../tests/test_hidden_reference_audit.py)。CPU 预验和[已登记的 K8-ref](../results/runs/20261228T053341Z-gpu41-a0de8917bdb946f881dd4f993287df3f.json) 独立验收均通过。

## 固定比较

- 仅 tune 原序 384 件训练工件，首张同机位正常参考 16 个视觉token，独立可见性、类型和象限三问组成 B3。无绑定题。A2-wide 第 384 步，冻结 MLP-512。每件依次取 short、core4、open4。short 的待检输入 16 个视觉token。两次长输入各 64 个，采用完全相同的待检选点与语言端位置。全部采集都在原始相同的 16 处。检查层号为零基 0、6、13、27，保存完整张量的是第 13 块输出。
- 两次长输入的文字后缀从首个待检图结束标记起，对核心键加 BF16 的 log(4)，其余 48 个键屏蔽。图像内部的 open4 保留正常因果访问，core4 禁止对额外 48 个键的访问，包括非核心位置自身对自己键的读取。两者保留原始位置和残差连接。独立按 B3 长度和实际核心序号构造字节，负无穷用 `0xff80`，未来位置用 `0xff7f`，核心后缀增益用 `0x3fb1`。保留右填充查询位置。没有复用四题的掩码哈希函数。
- 主比较为相同长度和位置的 open4 减 core4。core4 减 short 度量长度、掩码实现、MLP 与不同算子数值路径引起的合成漂移。短序列和长序列的后缀增益不同，但后缀在因果上不能改变先前的待检视觉token。三道题文字位于图像后，前缀相同，不能把三问视为三份独立样本。同理，某个核心位置之前若没有额外键，开放额外键不应改变这一位置的隐藏状态。
- 令 d 为每个位置先将隐藏向量单位化后再取 open4−core4 的差。`effect` 是跨题、跨位置平均的平方弦长，`rms_effect` 才是其平方根。`common` 先在每道题的 16 处取 d 向量均值，再对均值模长平方取题均值。`spatial` 对每题减去该均值后的残差求能量，应满足 effect = common + spatial。`question_spread` 则减去同位置跨题均值。`shared_fraction` 和 `spatial_fraction` 用全体能量之比，保留零效应位置。共享分量是同一图内各位置的平均改变，不能据此声称跨图通用或能提高答题性能。

## 证据门槛和边界

1. 验收 K4-wide-wide、K6-cross 和 A2-wide 的登记、父项及共用检查点。K4 只取来源凭证，无需开发预测。A2 检查点 SHA256 `ab21f9814845e98d3da57fc3b77cf0af5e1b207d428dcfc2290d48397436c2e2`，CPU 重建四个 FP32 张量的模型哈希 `65c25caf04f75828e6a62e83606c4c6e3180fdddda14c5ddfb5ba4d2f64bc663`。K8 配置 SHA256 `36532f8a19f07f8adcdb8761908e150d042127e3371d257ce4fea5945b7990aa`。只接受通过登记、源码、配置和文件摘要复核的 prepare 产物。
2. 锁定 tune SHA256 `05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d`。按视角和图片摘要验证 448²、h16 与 merger 缓存。从 K6-cross 日志重建原始视觉token，核验池化参考、16 核心、48 供体特征和原始空间索引。用 FP32 在 CPU 重算 wide 分数。预留跨设备切点近并列容差 1e−5，任何索引差都记录。正式 K8 的索引、特征字节和顺序仍须与 K6 精确一致。
3. 从固定题面、词表、原图 16×16 索引重建 B3 长度、起止位置、M-RoPE 与三种掩码。使用已验原始词嵌入和 A2 参数在 CPU 重建整包 BF16 嵌入哈希。正式比对保留匹配数量和生产端短、长输入的锚点实测差。CPU 与 GPU 的 FP32 矩阵乘、激活及 BF16 取整可能不同，跨设备整包摘要只作诊断，无法据此定位每个差值。
4. 正式审计逐件检查三问编号、首件重复通过标识、1,155 个 B3 前向、768 张视觉缓存命中和零写入。核验 `layer14.pt` 文件与内部连续 BF16 张量的 SHA256，轴依次为 384 件、3 模式、3 问、16 位置、3,584 通道。逐件重算第 13 块字节摘要及 FP64 诊断，容差为相对 2e−5 或绝对 2e−8。无可见额外键的位置要求两长输入逐值相同。其余三块只有登记过的每件摘要和诊断，限于摘要格式、取值和能量恒等关系核查。全词表输出亦只存摘要。没有重跑语言模型，未独立重做首件 GPU 前向。

## CPU 预验

**local-measurement**　384 件、1,152 道问题、116 张不同首参考。重建的 16 和 64 选点均与 K6 逐件完全相同。待检序列起点为 41。CPU 两种长度 MLP 在所有核心位置的 BF16 值相同。6,144 个核心位置中有 88 个没有更早的额外键，分布在 57 件上。5 项单测通过，包括 B3 掩码与生成函数独立对照、错误 B4、越界、篡改哈希与能量读数、零向量及违反前缀因果关系的合成反例。CPU 脚本中的模型哈希常量初写缺少两位，按 A2 登记更正并逐张量重算通过。参考池化改用显式二维索引张量，全部 384 件验证通过。

日志 `$LT_ROOT/tmp/hidden-ref-3ae6d02f-52c3-4d29-b6b0-d72ab956166a/{tests,preflight}.log`。同目录 `preflight/summary.json` SHA256 `5c885f123fae64ced2a8cbcafa6b9154854be6e9a8444ff90d76ac7c7ebf86f6`，`preflight/grid.csv` SHA256 `a48dfd567e37ef14fdd933ac582a04a3b05e040dcbf75357ede7a1a93178d5a4`。脚本 SHA256 `88dae7631cbe09cc653bc2d718bec83aaaf9cbcd759dd4da9b803452f5a65499`。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TMP=$(mktemp -d "$LT_ROOT/tmp/hidden-ref-XXXXXXXX")
timeout 1400 taskset -c 28-31 "$LT_PY" -B -m unittest discover -s tests -p test_hidden_reference_audit.py -v
timeout 1400 taskset -c 28-31 "$LT_PY" -B -m lt.hidden_reference_audit --preflight --out "$TMP/preflight"
```

## 正式验收

**local-measurement**　K8-ref 已登记，CPU 独立复核通过。384 件的原始视觉token、16 与 64 选点、参考、B3 题序、位置、掩码和采集位置全部通过核验。布局总摘要与预验一致，SHA256 `c60bf008f9331d72bc763649d87a25035680ad59c81dd1fcf89ba0a6e61b1974`。生成端记录 1,155 次 B3 前向、768 次缓存命中、零写入。第 13 块的 384 份 BF16 切片摘要全部一致，FP64 重算各项诊断的最大绝对差为 9.42×10⁻⁸ 以内。其余三块按上节所述只核验诊断。

| 零基块 | 开放额外键的效应能量 | 长度等合成漂移能量 | 共享能量 | 空间能量 | 空间占比 | 效应 RMS | 漂移 RMS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.00025920 | 0.00000466 | 0.00011929 | 0.00013990 | 53.98% | 0.01610 | 0.00216 |
| 6 | 0.01354829 | 0.00004437 | 0.00577751 | 0.00777078 | 57.36% | 0.11640 | 0.00666 |
| 13 | 0.04875253 | 0.00009528 | 0.01264496 | 0.03610757 | 74.06% | 0.22080 | 0.00976 |
| 27 | 0.21053794 | 0.00181891 | 0.03186005 | 0.17867789 | 84.87% | 0.45884 | 0.04265 |

第 13 块的平均效应能量为平均漂移能量的 511.69 倍。四个检查块分别在 384/384 件上满足效应高于漂移。第 13 块每件三问在全部模式的对应位置上逐值相同。57 件中的 88 个核心位置不可能读取更早的额外键，两长输入在这些位置完全相同，恰好对应 264 个题位零差。其余 6,056 个位置均发生变化。两长输入的输出分数摘要在 384 件上均不同，摘要不能说明首选答案是否改变。该对照支持图内开放额外键会改变核心位置的表示。空间能量占比描述同一图内位置间的变化，不能推出变化可预测、可迁移或有助于判题。

### 数值边界

- 生产端短长两包共有的 16 个核心位置共 22,020,096 个标量，其中 328 件合计 736 个 BF16 标量不同，每件 1–7 个，最大绝对差 0.015625。按 `grid.csv` 的 `embedding_changed` 与 `blocks.csv` 的工件序号对齐，第 13 块在这 328 件上的平均漂移为 0.00009537，另 56 件输入核心逐值相同仍有 0.00009472。输入投影舍入不足以解释全部漂移。主对照复用同一长输入。
- CPU 重建的整包嵌入与 GPU 摘要相同的短输入为 9/1,152，长输入为 0/1,152。整包摘要对单个标量的舍入也敏感。跨设备无法确认投影后嵌入逐值一致，生产端没有保存整包张量供逐值误差分析。

### 复验入口与证据

在实验目录运行，使用新输出路径。原验收目录为 `$LT_ROOT/scores/hidden-reference-audit-6901c1d4-65da-44e4-8d9e-8a3366c617b4`。已复核 `summary.json` 中 `grid.csv`、`blocks.csv`、`layers.csv` 的三个摘要。重放时命令记录含新路径，逐表验收。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
K8_REF="$LT_ROOT/runs/20261228T053341Z-gpu41-a0de8917bdb946f881dd4f993287df3f"
OUTPUT="$LT_ROOT/scores/hidden-reference-audit-$(cat /proc/sys/kernel/random/uuid)"
K8TMP=$(mktemp -d "$LT_ROOT/tmp/hidden-ref-XXXXXXXX")
{ taskset -pc $$; timeout 1400 taskset -c 28-31 "$LT_PY" -B -m lt.hidden_reference_audit --run "$K8_REF" --out "$OUTPUT"; } 2>&1 | tee "$K8TMP/verified.log"
```

| 证据 | SHA256 |
| --- | --- |
| `$K8_REF/evidence.json` | `500558068af685a8f2f58bb4a3997cf9fb110b0a1a5a3248dce4af187edec105` |
| `$K8_REF/hidden.jsonl.gz` | `ba891663d8ff2796b54ddd134cc91ebd998ee0c9afbc60ce03fff6545852eade` |
| `$K8_REF/layer14.pt` | `5800ea2e6a12648880bbea1faf2d149a2f98f21c047df6b1dee437681d8b1df5` |
| 连续 BF16 张量 | `81d85eb69df0c16d0981f1cf7e850fe5c031e42ec869e87ffd449a9784e86a42` |
| 原验收目录 `summary.json` | `e41abf18b67ce25f02c5466b52844c6cd042190b9add5617f5a3e1fe1a7576f4` |
| `$LT_ROOT/tmp/hidden-ref-3ae6d02f-52c3-4d29-b6b0-d72ab956166a/verified.log` | `768a8b3235aec8a98dc2c626666a5a6885d1760394390759c9167cb136c0b239` |
