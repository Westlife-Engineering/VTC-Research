# E001 · P0 准备报告

2026-12-25 · gpu41 · Tier 3 · [数据分母与暴露](P0.md) · [计划](PLAN.md) · [运行入口](RUNBOOK.md) · [运行记录](results/runs.jsonl) · [CPU 测试与源码指纹](results/cpu-checks.json)

**本页保留 P0 结束时的核验记录。** 后续实测与修正见[实验报告](REPORT.md)。截至 P0， P0 清单与处理器已验收，真实权重只在 CPU 读取合成图做模块核验。未运行任何 GPU 作业，未生成开发集或确认集的模型预测，没有召回、像素 AP、速度或最佳档结论。当时按指示暂停，之后收到继续执行授权。

## 冻结了什么

以下为 gpu41 的 `local-measurement`。统计单位是原始图像。A2 不同光照可以对应同一个场景。

| 角色 | 图数 | 独立场景或工件 | 微小异常图 | 用途 |
|---|---:|---:|---:|---|
| 主参考与备用参考 | 33 | 33 | 0 | 每类固定 1 张，另留 2 张 |
| 正常校准 | 398 | 398 | 0 | 只定阈值，Real-IAD 在两个阶段复用同一批 ID |
| 开发 | 926 | 471 | 388 | 首轮仅三类 398 张，完整开发七类 |
| 确认 | 926 | 481 | 383 | 开发选档与证据锁核验后才能推理 |

总计 19,249 张源图完成审计，保留 2,283 张。按文件和解码 RGB 排重，未发现跨角色哈希冲突，已全部回读。A2 取社区镜像，公开集计数、尺寸和标签与[原论文表 IV](https://arxiv.org/html/2503.21622v1#S3.T4)一致，未取得厂商二进制摘要。Real-IAD 图像和标注 ZIP 通过锁定版本 LFS 哈希校验。786 件在 C1 不可见，另记录 6 张全零异常掩码。逐类清单、排除规则和独立组上界见 [P0](P0.md)。

**结论的边界。** Sheet Metal 的 24 张正常图来自 4 个场景，Vial 的 7 张微小图仅来自 1 个场景。Real-IAD 确认侧 192 张正例全部见于 E010，A2 历史暴露未知。可检验本轮独立留出表现，不能称为外部盲测。

## 输入与软件验收

| 项目 | 已核对内容 | 仍待验证 |
|---|---|---|
| 权重 | 15 个文件 SHA-256、5 分片、729 个张量与既有模型锁相符 | GPU BF16 实例化和实际分配 |
| 处理器 | 11 类、6 种原尺寸。每类用正常参考与正常校准图验证 7 个画布，共 77 次。45 组双图核对像素切片、占位、M-RoPE 和 9454 / 2753 两个词元 | GPU 首位投影及计时 |
| 视觉 | BF16 实权重在合成异形网格上通过 8/16/24/32、merger 和 32_pool，对齐到原图。补批次维前后在相同数学内核上，6 种读出的网格分数逐项相同 | SDPA 实际派发、峰值、最大 N 档是否放得下 |
| 语言 | 完整 7B 权重、CPU FP32、随机 4∶1 双图，参考 576 行、查询 256 行，首位投影与生成均通过。输出含句点并正确解析。另用小模型与官方完整前向和贪心 token 对照 | BF16 多预算真实图像问答 |
| 评测和恢复 | CPU 测试覆盖分组、阈值并列、同分像素 AP、加权回退、配对区间、选档和恢复。模拟任务贯穿 P1–P3，验证已验收任务不重复派发、证据被篡改会拒绝恢复 | 真实分数及开销 |

模型为 [Qwen2.5-VL-7B-Instruct 固定修订](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)。[检查脚本](fad/assets.py)锁定 [Transformers 源版本](https://github.com/huggingface/transformers/tree/a22a4378d97d06b7a1d9abad6e0086d30fdea199/src/transformers/models) 的 `qwen2_5_vl/modeling_qwen2_5_vl.py`、`qwen2_5_vl/processing_qwen2_5_vl.py` 和 `qwen2_vl/image_processing_qwen2_vl.py`。三个文件与本机安装版本逐字节相同。实验代码基于仓库 `76ea8a1f94172523a86293e538f0869260c2df47`，未提交实现另存源码快照。

| 轴 | 当前状态 |
|---|---|
| 文献 | `partial`，本次复核课题综述输入与数据部分、A2 表 IV，沿用既有研究计划 |
| 上游代码 | `core-path-verified`，定位见 [PLAN §6](PLAN.md#impl)，本地路径见 [model.py](fad/model.py) 和 [sdpa.py](fad/sdpa.py) |
| 资源 | CPU、权重、数据、评分器可访问。GPU `blocked`，首次检查 8 卡均占用，未持续查询 |
| 执行里程碑 | CPU 模块 `smoke-passed`。正式 GPU P1–P3 `not-run` |
| 最近结果 | P0 数据及处理器 `passed`，GPU `n/a`，0 GPU·h |

## 审阅与修正

独立审阅按源审计记录重新构造角色与 ID，2,283 行逐项一致。复核了数据隔离、处理器、模型与统计判定。第二次独立审阅针对恢复路径和资源风险。下表区分 CPU 重验和待 GPU 验证。

| 原风险与影响 | 证据与处理 | 状态 |
|---|---|---|
| 将 A2 图数直接作独立分母会低估不确定性 | 按场景和光照核验。开发、确认逐组计数后重读全部 RGB 和 GT。原稿异常合计 720，逐类重算为 705 | verified |
| 通用处理器可能忽略图片编号 | [模板路径](fad/model.py)通过 tokenizer 渲染原模板，断言图片顺序、两段编号和首答案位 | verified |
| 只插值有效子格与显式全画布在 FP32 下有约 1.91×10⁻⁶ 偏差 | [restore](fad/geometry.py)改为复制有效边界、插值整幅画布再去补边。初次失败日志保留。P0 数据锁仅使用尺寸计算，不调用还原 | verified |
| 三维 Q/K/V 限制融合 SDPA。若显式保存 16×26048² 个 FP32 分数，单个矩阵约 40.4 GiB（estimate） | [原调用](https://github.com/huggingface/transformers/blob/a22a4378d97d06b7a1d9abad6e0086d30fdea199/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L313-L322)与 Torch 2.4.1 安装头文件 `ATen/native/transformers/sdp_utils_cpp.h::check_tensor_shapes`。仅对视觉实例绑定单例批次维，CPU 实权重等值。实测前不声称节省显存 | CPU verified，CUDA pending-check |
| 语言端无像素 AP，沿用视觉低档判定会永远缺测 | 语言端改为图像 AP 和首位时延，独立复核。视觉仍用原图像素 AP | verified |
| 只验退出码会复用坏分片，部分诊断 OOM 会污染测速 | 验 ID、覆盖、质量与计时一致性后原子发布收据。恢复重算摘要。模拟 OOM 后整组计时缺测且主臂保留 | CPU verified，CUDA pending-check |
| 单库模拟数据缺另一库时汇总报错 | 缺失速度或缺足够微小类时判未决，已重跑模拟流程 | verified |

## 可复查的证据

服务器根目录为 `/home/zengzx/vtc-runs/fad-e001/`。原件仅为同机可访问，未声称异地持久化。

- [数据记录](results/runs/20261225T124457Z-gpu41-b014a9188a9f4e37a4d852e8c20ff879.json)与[处理器记录](results/runs/20261225T125151Z-gpu41-b5daa3b4a68f4b5f8069257bf3937871.json)分别链接命令、源码和日志。完整输入矩阵、处理器张量记录与环境指纹见 [P0 锁](results/p0.lock.json) 中 `files`，对应 `p0/<preflight_run>/check/`。
- `model-prep/{pytest-01.log,pytest-02.log,real_cpu_smoke-02.log,final.sha256}` 保留初次失败与重验。`prep/llm/`、`prep/layout/` 的 `command.sh`、`run.log`、`exit.txt` 分别对应 [完整语言 CPU 核验](tests/full_checkpoint_cpu.py) 与 [视觉实权重等值核验](tests/vision_layout_cpu.py)。
- `stats-prep/benchmark-weighted-exact-bounded.log` 是合成 38,937,600 像素的精算回退测试。点值排序约 9.49 秒，2,000 次加权抽样约 0.39 秒，临时记录峰值约 467 MB。这个测试故意制造直方图偏差，不代表真实数据 AP 或整轮耗时。正式估算从 P1 开始。
- `prep/suite-final.log` 记录 `./run.sh test` 与 `./run.sh check`。共 59 项 CPU 测试通过。模拟实验标识与输出仅作流程测试，不纳入实验计分。完整启动说明见[运行手册](RUNBOOK.md)。
