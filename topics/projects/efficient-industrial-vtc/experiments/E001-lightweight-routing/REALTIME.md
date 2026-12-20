# Real-IAD 自动题双投影计时

[实验计划](PLAN.md#2把投影缩图路由分别计清) · [共同问答协议](../MLLM-EVALUATION.md#3同一读出两种证据) · [计时协议](../../../../../protocols/latency-measurement.md) · [正常库](REALBANK.md)

Tier 3 的 gpu41 单卡独占、RTX 3090、B1，Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5`，BF16 SDPA，TF32 关闭。墙钟自然生成检验单请求时延，固定 1 ID 与 8 ID 检查首位和生成长度。自动题只支持当前任务上的质量与耗时对照，关系题、结构题和同图联合质量仍待精标。命令已通过 CPU 静态检查，运行时证据见各 GPU 作业单。

## 冻结图与问题

| `scope` | 来源与题数 | 输入分辨率 |
| --- | --- | --- |
| `quick` | 冻结的四对不同实物，共 8 张来源图和 24 道自动题 | 672²，另测 1024² 诊断 |
| `cal` | 8 张独立正常校准图，各类首张，按冻结清单中的品类顺序取前八类。每张一次原二元提示，固定生成 8 ID | 672² |
| `main` | Quick 四对优先，其余品类按冻结 `design_pairs.jsonl` 取首对。共 24 类各一对同相机异常和正常实物，所有原自动题，共 142 道 | 672² |

同一冻结设计锁 `23aef23296a2e2b0ec73b70846a14428c8dfc94c66ac2acdbcd7ab59b6cce256` 提供题干、实物、来源 JPEG 和解码 RGB 摘要。`main` 按配对序号对四取余，异常和正常分别在对内前后，四片各有 6 类、12 张图，题量 36、36、35、35。每个测量长度每臂 10 次独立预热，按当前片所覆盖的类别轮转取独立正常校准图，每张只用第一遍二元提示。`cal` 预热图排除计时校准图。正常校准图也按建库协议与有库参照及风险拟合图隔离。[题库接口](real_eval/stimuli.py) · [计时抽样](real_eval/timing.py) · [建库源隔离](realbank/sources.py)

672² Full 实际保留 576 行，两档 192 和 72 行。使用冻结处理器在一张 1024² 校准图经 CPU 验证后，高分辨率诊断的 Full 实际对齐 1036²，N=1369，两档 K=456 和 171。672² 的缩图边长 336、448、532、616 和 672，对应 N=144、256、361、484 和 576。高分辨率只在 quick 路径检查，balanced 的 24×24 选择器和三条有库路径仅支持 672²。1024² 是 Real-IAD 发布方降采样版本。[分辨率与 K](ivt/route.py)

## 作业顺序

CPU 清单可用 `--manifest` 打印，列出正反两向实际的题序和哈希，随后退出。GPU 作业使用 launcher 分配的 `IVT_GPU`、同 UUID 的 `CUDA_VISIBLE_DEVICES` 以及独立 `REAL_OUTPUT`。一个 Python 进程只测一个臂。相同分片、目标臂、读出栏、长度集和计时套件按下列顺序在同一物理 GPU 串行运行。若某方向仅重跑一个臂，保留失败尝试并复跑该方向的相邻配对。

| 次序 | `direction` | `role` |
| --- | --- | --- |
| 1 | `forward` | `full` |
| 2 | `forward` | `candidate` |
| 3 | `reverse` | `candidate` |
| 4 | `reverse` | `full` |

每臂新进程。反向将预热题序与计时题序分别整个反转。`candidate` 参数即 Full 的配对标识。第一轮目标包括 `{uniform,norm,div,vs,balanced,AP192,P61-160510,merger-only}-{3,8}` 与 `resize-{0.5,0.67,0.8,0.9,1}`。`prefix-{3,8}` 预置 GPU 前 K 行索引，完整跑塔、收紧和读出，用固定长度估计延迟余量。诊断的 `1 − P50(prefix)/P50(Full)` 依赖该实现，同时保留收紧耗时和 `0.90 × P50(Full) − P50(prefix)` 的估算路由时间余量。预置前缀只用于计时诊断。三条有库臂的候选作业通过 `--bank-root` 指向同一冻结库，只预加载当前分片所需类别。每题仍在线执行 CPU 至 GPU 的参考特征搬运、检索与选格。[时钟与诊断](real_eval/timing.py) · [有库加载](realbank/asset.py)

下面是 672² quick、末位读出、1/3 前缀诊断的四作业命令。运行前将 `gpu` 设为获配的空闲物理索引，`tag` 设为本次唯一作业名。以相同顺序独立派发 `all`、1/8 档、VisionSelector。1024² 诊断为同一题单另起成对作业。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
"$PY" -B -u -m real_eval.job "$gpu" E001 "${tag}-ff" real_eval.timing quick prefix-3 last forward full --lengths 1 8
"$PY" -B -u -m real_eval.job "$gpu" E001 "${tag}-fc" real_eval.timing quick prefix-3 last forward candidate --lengths 1 8
"$PY" -B -u -m real_eval.job "$gpu" E001 "${tag}-rc" real_eval.timing quick prefix-3 last reverse candidate --lengths 1 8
"$PY" -B -u -m real_eval.job "$gpu" E001 "${tag}-rf" real_eval.timing quick prefix-3 last reverse full --lengths 1 8
```

`--lengths 1 8 0` 为 quick/main 默认，`0` 走自然贪心 EOS，上限为类型和定位 8 ID、二元 32 ID。固定长度达到计数才停。分段必须改用 `--suite segments` 另派四个进程，分段同步改变绝对时间，只对照同套件的 Full。`--edge 1024` 针对高分辨率 quick。`--deadline-unix` 或 `REAL_DEADLINE` 给定最后接收新图或请求的 Unix 时间，以已启动请求为最小计时单元。截止时保留部分原始记录和 `deadline.json`。OOM 停止受影响作业，保留报错与峰值，调整分辨率需重跑整对。[作业入口](real_eval/job.py) · [计时命令](real_eval/timing.py)

## 原始记录与统计

`protocol.json` 保存输入与顺序。`timing.jsonl.gz` 每条记录从内存 RGB 开始，包含预处理、塔、在线选格和搬库、重排、位置、语言 prefill、词表投影以及输出 ID。同一预填充只改变归一化与词表投影的行数。TTFT 在首位 ID 对主机可见时截取，E2E 在最后 ID 可见且 CUDA 同步后截取。峰值按请求重置，另保留初始显存。吞吐用首位之后的 ID 数除以 TTFT 至最后 ID 的观测时间和，同时报告每 ID 毫秒。解码图像、加载、图像与提示校验、输出解析、指纹、健康采样及 BF16 词表旁录在主计时区间之外。`health-{length}.json` 记时钟节流诊断，`summary.json` 绑定 GPU UUID、CPU 亲和性和证据摘要。启动器另有逐秒温度、时钟、功耗和独占记录。[同步边界](real_eval/timing.py) · [宿主读出](ivt/model.py)

CPU 汇总可传 launcher 根目录、确切作业目录或直接 `REAL_OUTPUT`。若存在重复完成的同角色重试，传入获选作业的精确路径以消歧。只把输入顺序、健康状态、时间戳和物理 GPU 对上的相邻两臂纳入配对。缺片、缺向、失配和健康异常保留定位。两向须用相同物理 GPU。按题型、分向和合向报告 E2E/TTFT 的 P50、P95、输出长度、显存和配对区间。2,000 次以类别为层、实物为重抽单位，保留同物全部题及正反轮，并重算比值。主表自然生成末位栏给出 10% 点估计、加速区间与尾延迟检查，自动题不足以完成质量验收。P95 同时保留对象数、绝对毫秒差及区间供判断尾部证据。[统计入口](real_eval/timescore.py)

`projection-requests.jsonl.gz` 按同臂、同方向、同题、同分段方式对齐。墙钟自然输出保存同一题的 BF16 全词表向量，逐题核查最大绝对差、不同词表项数、选项分差、首 ID 与完整回答。固定 1/8 测试核查首向量哈希及选项值。若图像、选集、提示或 M-RoPE 脱钩，记录对齐问题。双列压缩降时及差值继续以各自 Full 为分母。[逐题一致性](real_eval/timescore.py)

等时缩图先单独运行 `cal` 固定 8 ID。每个投影栏按实际同卡计时的完整缩图曲线选绝对 P50 差最小尺度，等距按预定尺度顺序。把结果固定在 `resize-calibration.json` 后，用 main 同题复测获选尺度。表中固定 8 与自然长度分别记录该缩图与目标的差值。同片物理卡一致且 P50 差在目标的 ±5% 才标等时。放宽到不同物理卡时标明跨卡复测。

```bash
CUDA_VISIBLE_DEVICES='' taskset -c 73-75 "$PY" -B -m real_eval.timescore \
  "$IVT_RUNS/E001/real-jobs" --scope cal --freeze-calibration --output "$cal_summary"
CUDA_VISIBLE_DEVICES='' taskset -c 73-75 "$PY" -B -m real_eval.timescore \
  "$IVT_RUNS/E001/real-jobs" --scope main \
  --frozen-calibration "$cal_summary/resize-calibration.json" --output "$main_summary"
```

GPU 输出、逐题回答、原始词表向量和详细监控留执行端，项目汇总记录路径、哈希和证据状态。

## 首次 672 快检后的调度修订

北京时间 2026-12-21 00:33，第一次 672² 快检的 3、7 号卡均出现拒收。前两个前向尝试里，四对固定 1 ID 测量有三对至少一臂触发 NVML 瞬时告警，同批固定 8 ID 和自然输出没有告警。累计热降频与外部电源制动字段增量为零。保留逐请求警告、累计值和原始失败，不推断具体温度原因。证据在 `$IVT_RUNS/E001/time/quick672/units/{0000,0004}.json` 指向的首两次前向配对。

在任何主表、缩图校准和 1024² 计时启动前，指定相同测量单元内所有臂一致的请求间隔，减少持续高负载。672² 的固定 1、固定 8、自然三项在每次预热和测量前分别等待 130、0、90 毫秒。1024² 对应为 240、120、200 毫秒。等待发生在请求开始计时及健康采样前，原 Full 和目标臂各自预热 10 次，禁用图像特征或 KV 复用。间隔计入总资源，延迟仍指内存 RGB 至读出，不能外推到饱和吞吐。672² 快检和该轮失败补测仍按原有零间隔。分段和未插桩测量各自独立配对。出现跨长度健康问题时，可分长度重新派发，原有健康标准不变。每个有效单元只纳入相同长度序列的完整正反轮与成对新进程，保留所有中断、告警和非零退出。

首轮 `cal672` 的末位缩图 0.5 点，正反两向各三次都没有健康配对。多次瞬时告警出现在首次正式预热的前几张。00:41 北京时间，保留该单元的 12 份尝试并停止该轮，未使用任何一次的时延或质量选择尺度。新一轮 `cal672v2` 两列、后续主表、1024² 增量诊断从头执行统一 `--condition`。每个新进程在每臂 10 张预热前，先用预热清单前 8 张做共同的 Full、固定生成 8 ID 的启动检查。路径、样本、投影、长度和调用次数逐对一致。启动时间和告警随 `setup.json` 单独留存，不参与主时间，加载时核对原始记录、图和长度。此后仍按每个长度、每一臂独立执行全部 10 张预热与计时，逐请求及累积拒收条件原样保留。未通过时不取局部片段充数。两套校准禁止拼接，旧快检保持零间隔原流程。

后续无有效配对的换卡清单、主表与定容取数范围见 [TIMEWAVE](TIMEWAVE.md#更换未产出有效方向的测量单元)。评分端回读 `exit.json` 对所有采纳进程逐项检查请求、协议、原始流、各长度健康记录和摘要的字节数与 SHA-256。保留快检、主表每对两侧的退出收据摘要，供[同题质量复验](TIMED-QUALITY.md)和[定容](LATENCY-POWER.md)复算。已冻结的校准表保持原字节格式，退出校验在读取作业时同样执行。
