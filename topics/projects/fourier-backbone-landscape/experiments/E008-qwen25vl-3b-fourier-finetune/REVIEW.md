# E008 阶段审查

2026-12-11 至 12-12 · 独立复核。审查对象为 [PLAN.md](PLAN.md)、[训练实现和证据](TRAINING.md)、[预筛记录](FEASIBILITY-SMOKE.md)。

| 原表述或缺口 | 定位与影响 | 修正后状态 |
|---|---|---|
| 论文使用 global batch 128，v3 附录包含训练像素配置 | v3 PDF p.9 Table 2 只给 batch size。参考文献始于 p.13 的结论之后，训练像素界限来自 v1 附录 A | `verified`。计划将 global batch 记为 E008 解释，来源页与未公开参数已记录。[论文与模型来源](SOURCES.md) |
| 每个参数组均更新，最后一批补齐 | `FourierTrainer.create_optimizer` 配置两档 LR。虚拟行进入 sampler，与真实样本同 shuffle。零监督位置会改变微批构成与预筛速度 | `verified`。计划区分三模块检查、两 LR 组及分散虚拟行。源码在 full update 内按各 rank 的总目标数归一化，跨设备更新仍以实测为准。[训练实现](train.py) |
| 从历史入口直接评测新档 | E001 runner 绑定 AutoDL 路径与 2/3。历史分数也有不同运行配置和生成证据 | `revised-pending-recheck`。E008 入口已有五臂接入、四库文件锁、两个外部 checkpoint 校验和样本 ID 检查。配对聚合用合成数据检查了源图加权、MME 成对计分、bootstrap 下限和拒绝错配。真实挂载、全部生成参数及输出重读待验。[评测入口](evaluate.sh) · [校准脚本](calibrate.py) |
| 将 processed pixel hash 用于训练重叠审计 | trace 的像素值是实际送入视觉塔的预处理张量。不同编码的同源图可具有不同文件哈希，历史 `doc_hash` 也可为常量 | `pending-check`。计划要求运行前按训练源图 ID 和解码 RGB 内容核对，正式 held-out 解释与扩展依赖该验收。校准脚本按任务源图字段分组，processed hash 用于臂间配对。[数据与边界](DATA.md) · [源图分组](evaluation_inputs.py) |
| 示例顺序执行 smoke 与正式训练，写死卡号，默认五步验收 | 最早两版脚本的缺陷可直接使受控数据流入正式命令；首步 warmup LR 可能为零 | `verified`。命令分开，现场选卡，preflight fail-fast。例令八个名义步，逐 rank 确认至少五个无 overflow、真实非零更新之后再作裁决。[试跑与正式命令](PLAN.md#未来正式命令unverified) |
| 导出和重启需要校验 | `config.json.fourier_compression` 承载 ratio 契约。检查点续训需要状态等价，输出 shard 需与 ZeRO 聚合权重比对 | `revised-pending-recheck`。导出检查加入位级 fingerprint，真实全参 checkpoint 续跑及导出未验。[导出检查](verify_training.py) |

静态核对了 JSON、Python AST、shell 语法和 Markdown 相对路径。两个模型的完整缓存散列、评测文件 SHA-256 与源码修订见 [资产总锁](assets.lock.json)。正式训练语料可用性、训练和评测的 split 隔离、非劣阈值确认、整套校准、最终模型导出仍待验。系统预筛的逐步证据与正式训练可行性裁决分别记录。

## 预筛证据抽核

- `verified`。Ccpu03 的旧探针完成两次严格 128 样本边界，8 张卡每次都有结束事件。旧日志缺少 FP32 master 权重差和显式 overflow 字段，作主动结束的部分证据。以最慢 rank 计的两个步耗时约 312.24 和 299.90 秒。
- `verified`。Acpu01 的新探针在 batch 120 下记录三次边界。首步 LR 为零且采样权重无变化。第 2、3 步无 overflow，ViT、merger 和 LLM 的采样 FP32 master 权重均有非零差值。样本是预筛夹具，其中虚拟位置分别为 14、14、10。
- `verified`。Cnone01 在第一步 AdamW 创建持久 FP32 二阶矩时请求 1.73 GiB 失败。Anone01 的 AdamW 状态已创建，下一项 1.39 GiB 的 foreach 平方根中间张量分配失败。两次均无完成边界，定位到本次配置的 optimizer 阶段。

以上定位来自 gpu39 原始 rank 日志或 traceback，样本、资源和完整运行链见 [预筛记录](FEASIBILITY-SMOKE.md)。

## 功耗与微批策略

`verified`。对 [积分实现](gpu_metrics.py) 用常量、线性和三角功率做解析检查，并验证首尾失去采样覆盖或采样间隔大于 3 秒时不返回积分。用 Ccpu04 的真实 telemetry 任取 00:17:49.096–00:18:07.572 +08，逐段独立积分八卡合计约 2.13958 Wh，与脚本结果一致。另取同次热身内 00:22:00–00:23:00，独立插值 NVML 累计能量得到 16.6176 Wh，与脚本的计数器结果一致。同期定时功率积分为 17.1448 Wh，高约 3.17%。两个区间用于代码抽核，更新能耗以完整的逐 rank 窗口为准。两种方法均量测 GPU 板卡，CPU 和内存用电影响需另测。跨机重算保留 gpu39 本地 +08 时区。

`pending-check`。Ccpu04 与微批 2 对照应核对相同卡 UUID、模型与 manifest、程序指纹、CPUAdam、FP16 SDPA、global batch 128、五步调度、同序号的源样本与监督目标数、采样覆盖以及其他进程。Ccpu04 首个 warmup 窗口与 8、9 卡上的小模型诊断共机，CPU 与部分 PCIe 桥共享。正式比较需逐窗报告这种背景，并单列热身和实际非零更新。

### 2026-12-12 00:50 +08 证据复核

- `verified`。Ccpu04 八个 rank 均完成五步，共覆盖 640 个互异清单行 ID，逐步监督目标数为 796、752、745、705、734。第 1 步 LR 为零，采样 master 权重无差值。第 2–5 步三模块均观察到非零 FP32 差值，loss scale 保持 4096，无 overflow。Trainer 写出 5/5 与 `train_runtime` 后，运行中的 shell 读到了改写后启动脚本的残片。原快照长 5555 字节，后一版本在该旧 EOF 偏移处恰为 `ap stop_sampler EXIT`，与 stdout 中的报错及退出码 127 一致。训练边界与启动器退出分别登记。已复核新启动器的完整复合命令可通过 `bash -n`，原子替换后活动 Cmicro2 的 Bash 文件描述符仍对应独立的旧 inode，内容 SHA-256 与其启动快照相同。
- `verified`。Cmicro2 此时有两步、每步八个 rank。两臂在相同八张卡上用相同 checkpoint、manifest SHA-256、ZeRO-3 配置与 CPUAdam、FP16 SDPA、五步调度和全局 batch 128。源码差异是未触发的续跑 RNG 兼容与采样时区留档。根据各 rank 的微批顺序重建全局顺序后，两步的 128 个行 ID 均逐项一致，监督目标数分别为 796 和 752，原始与压缩视觉槽数一致。行在各 rank 间的分配及微批 padding 随策略改变。两臂第 2 步的备用卡显存峰值均不超过 3 MiB。首步是零 LR 热身，Ccpu04 的该窗口与小模型诊断重叠。
- `local-measurement`。第 2 步为此时唯一已配对的有效更新。微批 1→2 将更新窗口从 300.907 秒缩至 210.255 秒（0.4254→0.6088 真实行/秒）。独立从每卡 NVML 能量计数器插值取差，八卡合计 77.9838→59.6907 Wh（0.60925→0.46633 Wh/行），与汇总一致。功率采样积分为 79.8353→61.3563 Wh。平均板卡功率约 933→1022 W。loss 3.9294→3.9298，裁剪前全局范数 189.4522→189.4207，均裁至约 1，无 overflow，三模块采样权重均有变化。此步最大 allocated/reserved 为 3.718/4.449→6.016/6.924 GiB，实际 padding 后序列位置合计 43833→62922。
- `pending-check`。这组证据支持微批 2 作为下一轮候选。当前同源有效配对数为 1，夹具由有限图文模板重复构成，热状态、顺序效应与主机负载未做交叉复跑。板卡 Wh 仍缺主机和冷却能耗，loss 和范数接近不能校准下游质量。五个有效更新、全量语料分布下的显存与吞吐、训练卷以及正式校准均待验。

原始证据为 gpu39 `~/vtc-runs/E008/prescreen-20261211/` 下两臂的 stdout、`probe-rank-*.jsonl`、每臂 `gpu-telemetry.csv`、共机 `pcie-host.jsonl`、输入清单与源码快照。汇总口径见 [预筛记录](FEASIBILITY-SMOKE.md)。

### 最终配对与重叠审计

- `verified`。Cmicro2 最终完成三个同步边界，第二、三步为有效更新。两对有效步骤的全局行 ID 逐项同序，监督目标数为 752、745。按合计窗口独立复算，微批 1→2 为 575.902→414.257 秒、150.167→117.368 GPU 板卡 Wh，等量吞吐提高 39.0%，板卡能耗减少 21.8%。Bdual0/1 各由五个 rank 完成 5/5，退出码均为 0。两组都在第 1、2 步 overflow，loss scale 从 4096 经 2048 降至 1024。第 3 步为零 LR，第 4、5 步各有三模块采样权重实变。并发探针的全局 batch 为 5。
- `verified` 到代码串联，`pending-check` 到完整数据。计划先运行 [精确 RGB 审计](audit_overlap.py) 并人工复核。生成报告时核对数据分片与 manifest；[calibrate.py](calibrate.py) 拒绝有精确命中、行数不符或 manifest SHA-256 不同的报告，将报告哈希写入校准凭证。3/4 和 1/2 启动时要求同一 manifest 的四库校准通过。审计本身会照常写出含命中的报告，正式 2/3 训练前的交集确认属于人工步骤。精确检测依据是解码后的 RGB 尺寸和像素字节。像素完全相同的换容器可检出，有损重编码、EXIF 方向差异、重裁、缩放和源 ID 别名需另核。 [执行与裁决](PLAN.md)
