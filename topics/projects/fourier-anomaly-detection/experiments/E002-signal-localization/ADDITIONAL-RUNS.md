# E002 补充运行、复算与纠错

2026-12-26 · gpu41 · Tier 3 · [整体判断](EXPLORATION.md) · [原运行手册](RUNBOOK.md) · [交接](HANDOFF.md)

以下是已执行操作的追溯说明，包含历史工作树和硬件绑定。不要在已封存目录重放调度命令。B 原始手册、报告和交叉结果记录当时状态，提到的“尚未提交”和 E001 P3 等待项分别以 Git 历史和 [D 对账](LATE-CROSS.md)为准。B 的确认清单、统计与封存摘要沿用原件。

## Run 与输入

在独立分支 `codex/e002-signal-localization` 上执行，启动基线 `663859f59bcea68adee15ee9bace6f707e4e3870`。所有 Run 在首次提交前执行。运行记录的 `git_commit` 指基线，实际代码由各启动快照、`working_tree_hash`、逐文件摘要及 `implementation.patch` 共同定位。日期按北京时间，路径、任务与日志时间戳使用 UTC。

| 代号 | 研究与收据 | Run ID 与登记 | E002 上游 |
|---|---|---|---|
| B | [原 P0–P3](results/evidence.json) | [20261225T171514Z-gpu41-910d0a9139ff494993a56ba1e2add09c](results/runs/20261225T171514Z-gpu41-910d0a9139ff494993a56ba1e2add09c.json) | 无 |
| X | [extension](results/extension/evidence.json) | [20261226T013958Z-gpu41-8945e1bcd3914ec7979717de63f34807](results/runs/20261226T013958Z-gpu41-8945e1bcd3914ec7979717de63f34807.json) | B |
| Y | [frequency](results/frequency/evidence.json) | [20261226T020417Z-gpu41-c4ece5b41ab94652a6b32da78921b055](results/runs/20261226T020417Z-gpu41-c4ece5b41ab94652a6b32da78921b055.json) | B、X |
| U | [mechanism](results/mechanism/evidence.json) | [20261226T023406Z-gpu41-5ae645867473425a97533cad236387b9](results/runs/20261226T023406Z-gpu41-5ae645867473425a97533cad236387b9.json) | B、X |
| V | [sifting](results/sifting/evidence.json) | [20261226T024822Z-gpu41-fdd87aaf7b4c453d87362b28affff4f7](results/runs/20261226T024822Z-gpu41-fdd87aaf7b4c453d87362b28affff4f7.json) | B、X |
| J | [dispersion](results/dispersion/evidence.json) | [20261226T030958Z-gpu41-69f5f7e04d0f4d368032f643417c5db7](results/runs/20261226T030958Z-gpu41-69f5f7e04d0f4d368032f643417c5db7.json) | B、X |
| H | [binding](results/binding/evidence.json) | [20261226T035905Z-gpu41-0aefddc6addb4986847f1c7a06eb0630](results/runs/20261226T035905Z-gpu41-0aefddc6addb4986847f1c7a06eb0630.json) | B、X、Y |
| Z | [postmap](results/postmap/evidence.json) | [20261226T020417Z-gpu41-759d87304a054b03b7ad4b55df099306](results/runs/20261226T020417Z-gpu41-759d87304a054b03b7ad4b55df099306.json) | B、X |
| G | [regrid](results/regrid/evidence.json) | [20261226T030958Z-gpu41-d5f0f74099c743e980c6d5eeff15630a](results/runs/20261226T030958Z-gpu41-d5f0f74099c743e980c6d5eeff15630a.json) | B、X |
| D | [late-cross](results/late-cross/evidence.json) | [20261226T022939Z-gpu41-35025f47a61042f78579df466355ae7f](results/runs/20261226T022939Z-gpu41-35025f47a61042f78579df466355ae7f.json) | B |

X、Z、G 用首轮扩展的 348 张开发图，Y、U、V、J、H 用全开发 926 图。分组、名单与参考嵌套见[原协议](PLAN.md)和[正常库](expansion/BANK.md)。Z、G 读取已通过验收的 E001 模型分数格。D 仅对 B 原先预定的读出做只读关联。E001 依赖代码、数据锁和评分源摘要见 B 及每份登记的 `external_dependencies`、`dataset_revision`。每个 Run 记录单独的环境清单 `meta/pip.freeze` 和 SHA-256。原环境 Python 3.10.18、PyTorch 2.4.1+cu121、NumPy 1.24.4、SciPy 1.10.1、Pillow 10.4.0、pandas 2.0.3。

~~~bash
cd /home/zengzx/VTC-Research-fad-e002/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization
root="$HOME/vtc-runs/fourier-anomaly-detection/E002-signal-localization"
export E001_RUN="$HOME/vtc-runs/fad-e001/campaigns/20261225T133935Z-gpu41-1aa9e82ca9134ec3bf92b1e897e6fa78"
export E002_BASE="$root/20261225T171514Z-gpu41-910d0a9139ff494993a56ba1e2add09c"
export E002_PREV="$root/20261226T013958Z-gpu41-8945e1bcd3914ec7979717de63f34807"
export E002_RUN="$root/20261226T035905Z-gpu41-0aefddc6addb4986847f1c7a06eb0630"
~~~

以上最后一行以 H 为例。每个补充 Run 各自指定 `E002_RUN`，X 没有 `E002_PREV`。实际命令按登记中 `command.scripts` 在本 Run 下定位，含环境、选卡、批数、状态依赖和重试。`logs/步骤-时刻.command`、`.log`、`.exit` 分别为命令、合并输出和退出码。X 的 `logs/build.command` 用 nvcc 11.1.74 编译 `expansion/nearest.cu`，未单录退出码，保留空输出和通过加载、运算及复核的库摘要。每阶段 `lock.json` 的协议正文、代码摘要、测试输出与硬件会话的 `start.json` 确认实际版本。Y 的锁另由 `./run.sh python -m explore.runner lock --tests "$E002_RUN/meta/before.tests"` 建立，锁内时间为 02:21:02 UTC。此前的预检打印值不作为最终锁。

## 实际路径

下表 Python 模块均用 `./run.sh python -m` 前缀，省略对上一步成功的等待。每个命令对应的完整参数以执行端记录为准。X、Y 用 [七卡入口](expansion/runner.py)。后续研究在收到 GPU 0 释放通知后使用[扩展入口](additional/released.py)，单独校验 0 的 UUID 与授权时间。运行期间采用[占位检查](reserve.sh)及[临时 0 卡进程](additional/card0.sh)。归档不包含用户的占位脚本或占位时长。

| Run | 准备与计算 | 评分、分析和补充复核 |
|---|---|---|
| X | `expansion.prepare`，`expansion.runner lock --tests "$E002_RUN/meta/preflight-v2.tests"`，随后 `pilot`、`quality --check`、`quality`、`timer`。1–7 号卡 | `expansion.verify`、`expansion.score`、`expansion.tables`、`expansion.describe`、`expansion.timing`，另有 `expansion.bank_sensitivity` 及 `--replay`。锁中 90 对主比较和 2 对诊断共同导出 |
| Y | `explore.prepare`、`explore.starting_points`、锁定、`explore.runner pilot`、`quality`、`verify-quality`、`timer`、`verify-timer`。1–7 号卡 | `additional.fullscore frequency`、`explore.analysis`，另用 `additional.fusioncheck` 复核原开发结果 |
| U、V、J、H | `explore.prepare` 后用各自包的 `runner lock --tests` 与 `pilot --check`，再按下表调度。J 另有 `dispersion.observations` | `additional.fullscore` 后接研究名，再运行各包的 `analysis`。J 另用 `additional.refinements dispersion` |
| Z、G | `postmap.prepare` 或 `regrid.prepare` 下的 `lock --tests` 和 `import`，各包 `runner quality`、`runner pixels` 分别使用 `--workers 10` 或 `--workers 8`，均为 CPU | 各包 `runner score` 与 `analysis`，另有 `additional.refinements regrid`。只报已有模型输出后的 CPU 操作边界 |
| D | `postmap.prepare confirmation`，然后 `./run.sh cross --stage P3 --input "$E002_RUN/stages/P3/scored" --out "$E002_RUN/stages/P3/cross"` | `postmap.late`、`additional.finalparent`、`additional.weights`。未重新执行模型和信号算子，未向 P3 追加研究方法 |

后四项 GPU 研究按 `additional.released 研究名 阶段 --cards 选卡方式` 执行。每个质量包先盲算并封存响应，像素评分进程单独读取。并发仅用于质量吞吐，分片一直遵循同一份锁。表内物理卡采用 0 起始编号。

| 研究 | 合成与质量 | 独占计时 |
|---|---|---|
| U mechanism | `--cards 0`，364 个质量包 | 1、2、3、4 |
| V sifting | 首两批通过 `cleared` 分别执行 12、15 包，后两批 `freed-y` 分别 20、93 包，最后一批每卡两进程 | 1、2、3、4 |
| J dispersion | `cleared` 在 1、5、6、7 执行 28 包 | 1、2、3、4 |
| H binding | 5、6 合成。质量先在 5、6 执行 24 包，0、5、6、7 执行 180、360、360、168 包，前两批每卡两个查询进程，后三批三个 | `--cards all`，按同档同权限成组 |

每次质量完成后执行 `verify-quality`。计时用 `timer` 和 `verify-timer`，指定卡的调用为 `--cards selected --devices 1,2,3,4`。计时从已解码图到主机拿到图分、窗口和开窗决定，batch 1、单线程、TF32 关闭、FFT 计划缓存 128。每形状预热 5 次，正反各两轮。X 的 97 张和后续的 104 张不能混作同一批。单读出重新计算自身依赖，另列首次与参考预计算。为同一方法在不同比较组重复计时的行只在组内解释。登记的 GPU·h 按设备上工作进程墙钟累计，包含试跑和重试，排除排队、占位和 E001。卡内并发只计一次。主机同时另有工作，未据设备利用率或不同范围的耗时声称加速。

## 复算、封存和保留的修订

八项开发记录分别使用 `additional.audit 研究名` 复核输入和汇总，`additional.resample 研究名` 另用分层抽样权重矩阵重算配对差与可估区间。`additional.export 研究名` 从本地原表生成轻量表并校验摘要，若同名目标存在则只接受一致内容。D 由 `postmap.late` 验收，导出名为 `late-cross`。X 的 `additional.capacity` 仅核查既有峰值和静态编译记录。另用 `additional.visual` 生成离线表和 K16 图。H 的 54 个错配轮换只归入辅助读出。设置此展示角色后，对先前已发布的八份 Run 再导出核验，既有文件逐字节一致。完整回归用 H 的环境与以下命令，日志为 `logs/regression-20261226T044943Z.log` 和 `logs/regression-final-20261226T050126Z.log`。

~~~bash
./run.sh python -m pytest -q --import-mode=importlib -p no:cacheprovider tests expansion/tests explore/tests mechanism/tests postmap/tests sifting/tests dispersion/tests regrid/tests binding/tests additional/tests redistribution/tests
E002_RUN="$E002_BASE" ./run.sh verify_export
~~~

在干净的 Git 检出上，可先执行 `python3 -B additional/verify_handoff.py` 校验本批代码、登记、汇总和分母。这个命令不访问 E001、重产物、网络或 CUDA，也不重算模型或置信区间。为确保与[网格损失审计](results/grid-loss/evidence.json)的代码哈希逐字节一致，`additional/gridloss.py` 和 `additional/tests/test_gridloss.py` 各保留文件末尾的一行空行。

[离线表检查](additional/viewcheck.py)在无网络请求的 Chromium 中覆盖 8 项研究 × 4 档 × 4 个指标视图。核对 3,168 个主表值、44,352 个分类值及各方法的配对数量和区间显示，检查 390、820、1280 像素宽度。X 的 `logs/browser-check-20261226T054228Z.command` 和对应日志记录命令与结果。

629 个 CPU 测试和 B 的 101 份已发布文件校验通过。其中 81 项为移交草稿的合成测试，其真实数据执行仍为 `not-run`。原始证据保留在 gpu41，各补充 Run 用 `./run.sh python -m additional.closeout 研究名` 复核并生成 `archive/<id>/SHA256SUMS`、`register.json`，在仓库根用 `tools/register_run.py --topic fourier-anomaly-detection --experiment E002 --host gpu41 --record <register.json>` 独立登记。原始图、逐图记录、完整日志、二进制与密钥不进入 Git。源表、收据和脚本位置均相对各自 Run 或本实验目录。

| 记录 | 发现与处理 |
|---|---|
| X 初次试跑 | 首轮合成任务运行完后，发现小量级 RGB 范数的归约次序能改变退回零位移时的同分。保留 `stages/synthetic-v1`，在真实图前[修正并重跑全试跑](expansion/STRUCTURES.md)。首次 `additional.audit` 在保存 NumPy 布尔值时失败，`audits/serialization-v1` 留存，修正序列化后复核 |
| Y 开发依据 | 最初按组直接总体平均会改变类别和库的权重。旧表保存在 `audits/profile-v0-group-weighted`，在锁定前按图、组、类、库纠正，核对各侧独有加共同命中与原结果闭合 |
| V 测试记录 | 同一命令先测试再锁定。完整输出保留为 `prelock-20261226T030219Z.full.log`，测试前缀单存为锁引用的 `.log`，另有 `.note`，避免后续追加改变测试凭证 |
| J 与全开发组 | 构造测试路径时误用字典，修正后重跑。原评分先完成预测关联，汇总因第三层拼写退出。保留 `audits/stratum-spelling`，仅在[评分入口](additional/fullscore.py)将 `other_anomaly` 对应为 `other`，核对 179 图、40 组和完整 926 图名单。J 复算与旧逐项结果一致。Y、U 已启动的旧评分等待器在执行前退役，143 与 `.retired` 留档。Y、U、V、J、H 均按同一名单复核 |
| J 光照与 D 权重 | 精确同分曾被误算为反转，[光照复算](DISPERSION.md)保留原表和有理数结果。[权重复核](LATE-CROSS.md)区分覆盖按组、原分和余量按图，另列两种读法。均不改变正式主结果 |
| 统一复核 | X 的工作环境不设 `E002_PREV`，首次跨包回归在测试收集时退出，改用 H 完整环境后通过。页面预览曾把所有异常图的区域总数当成微小图内区域数，现按独立分母读表核验 |
| 待交接 | `redistribution` 只做了准备及 CPU 合成检查，未锁定、未调度或读取真实图评分。清理了重复的临时输入副本，保留 `20261226T042106Z-gpu41-1f47cd0632f648d6baaa594d49686acc/audits/postponed/receipt.json`，不计入已完成 Run |

结果的独立复核覆盖主表、进退、去弱类敏感性、配对点差和证据链。对 H 轮换另核 1,716 行拆解。区分原表复算与独立审阅，后者没有再跑模型、硬件或重抽样。修正中包括 K4 的 H 档对应差由二次舍入的 +7.66 校正为原值直舍的 +7.65，正常协方差损失限定到 K16 同位置情形。
