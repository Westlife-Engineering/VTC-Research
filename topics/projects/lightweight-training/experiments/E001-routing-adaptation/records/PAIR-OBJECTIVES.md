# P3 逐视角三单问和跨视角差值

[题单与共同分母](PAIR-FIELDS.md) · [执行内核](../lt/pair_objectives.py) · [训练入口](../lt/multiview.py) · [CPU 测试](../tests/test_pair_objectives.py)

## 接入

沿用 `lt.multiview.train_pairs(host, rows, c, out, start)`。仍先用 `grouped_pairs` 验收原 vis 清单。仅当配置显式提供 `pair_fields` 时派生 P3。省略此键保留 P1/P2 分支。以下是 GPU 试跑前的参数片段（unverified），`init` 另由现有分派器指向锁定的 A1-m512 末步文件。未改 worker 或已登记配置。

```json
{
  "action": "train",
  "panels": ["pair_train"],
  "start": 0, "stop": null, "stride": 1,
  "arch": "m512", "lr": 0.0001,
  "side": 448, "taps": [16], "slots": [0], "ref_k": [16],
  "routes": ["wide"], "k": 64, "require_cache": true,
  "fields": ["vis", "type", "loc"], "balance": "panel",
  "objects_per_step": 8, "epochs": 1,
  "pair_fields": "strict", "pair_target": "all",
  "pair_mode": "probe", "probe_steps": 3, "probe_terms": ["change"],
  "gamma": 1.0, "beta": 0.3, "pair_schedule": "fixed"
}
```

- 必须给完整 pair_train。不能沿用 P1 探测的 `stop=24`。先从 96 个原批次派生，再探测前三个有效批。strict 每轮 74 步，masked 每轮 96 步。普通 A1 入口不填 `feature`。附加比较支路传 `feature="map"`，由原 `frozen_init` 决定冻结底座和载入比较投影。待检 64、参考 16 个视觉token。
- `pair_mode` 分 probe、task、change、permuted。探测前 3 批不更新，分别累加 Task 和 Change 对可训练投影 `up.weight` 的梯度，记录范数与夹角余弦。取有限非零梯度范数的中位数，推荐系数为 `min(1, beta × Task中位数 / (Change中位数 + 1e-8))`。只在完整探测、两项有效且有权重时进入后续实验。若 hinge 已饱和导致无有效梯度，保留该诊断。
- 同一初值、支路、题单和 `pair_target` 各自做同件 probe。change 与 permuted 都取其 `result.json` 中相同的 `pair_weights={"change":值}`，保留探测父 Run 和来源哈希。内核检查正有限权重及上限，调用方核对是否来自对应同件探测。task 仅更新 Task，可以不传权重。默认不使用 Stable，双正常只做 Task。单轮末步自动保存。
- `stream.json` 同时绑定原训练参数、`pair_fields`、`pair_target`、派生摘要、数据模块和内核文件哈希。续跑用相同快照，传 `resume` 与对应 SHA。旧 P1/P2 核会校验整份 multiview.py 哈希，历史断点续跑必须使用原快照。权重初始化与优化器续跑分开处理。

## 实际目标和证据

每件两图分别前向，各图按当前可用 vis、type、loc 打包为一次独立问题批。缺少合法定位题时只打包两问。单图 Task 是有效题选项交叉熵的均值，乘可见 2、不可见 1、正常 0.5，再对 16 张图取平均。每批 4 可见、4 不可见、8 正常，总权重 16。未对单件再归一。

变化件按实际可见图与不可见图定向。`pair_target="vis"` 仅用 Yes 相对 No 的分差。`"all"` 另将可见图的真实类型、真实象限分别对应该图和不可见图的同一语义选项，减去各自无可见缺陷项的分数。选项按语义对齐，绝不将可见图答案当作阴性图的单问标签。先按字段计算 `max(0, 1 − (可见图分差 − 不可见图分差))`，再对每件有效字段取均值，最后对 4 件变化工件平均。两侧都参与反传。可训练目标为 Task 加权叠加 Change。三问版 vis 与 all 的 Task 相同。

`pair_aux_fields` 对缺定位的互换单元使用共同屏蔽。masked 有 1,512 道有效定位单问、336 对有效定位 Change。**本次目标以工件为辅助损失分母**，覆盖每件可用字段均值；上游制题预案中按各字段单独归一的备选不适用于此实现。permuted 仅交换同批相同方向的变化件右图，双正常不交换。若所有样本的 hinge 都正好在线性段，某些组合下换对前后的总梯度可相同。比较时检查每字段损失、实际可用对及配对身份。

`inputs.jsonl.gz` 每个真实视角一条，含原左工件、实际工件、视角、方向、可见状态、支持与视觉布局。`questions` 按题记录字段、题 ID、目标下标、语义顺序、提示摘要、位置摘要、长度、选项 logits 和可否进入 Change。`change_eligible` 表示该项在目标定义下可用，task 即使可用也以零权重处理。`updates.jsonl` 记录每批视角数、变化件数、每字段可用数与平均 hinge。跨臂复核应按批对比实际问题 ID、多重集和支持，另核对错误配对时右侧来源真的改变。

## CPU 验证

gpu41，现有 E001 环境，CPU 8–11，以下为 local-measurement。工作树基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加增量。沿用训练清单和模拟特征，替代宿主、图像输入和 CUDA 随机状态存取。五项 P3 测试通过。检查翻转选项与换侧、显式整批梯度对逐件累积、masked 错配逐题曝光、配置守卫、真实 Comparison 结构的模拟探测、保存和断点。strict 74 步与首步后恢复的最终小模型参数摘要均为 `b3f6d88c7ed5afafd0ede904e3f199142ad1d1916bcf3d503c87ed97581c1584`，共 1,184 条视角记录、3,552 个唯一题 ID。未验证真实 7B 前向、显存、吞吐或 GPU 训练效果。

```bash
source env.sh
export TMPDIR="$(mktemp -d "$LT_ROOT/tmp/p3-objectives-XXXXXXXX")"
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
timeout 300 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p test_pair_objectives.py -v
```

原始日志在 `$LT_ROOT/tmp/p3-pair-fields-20261227T230805Z/`。obj-v1.log 为上述五测，obj-legacy.log 为 [旧测试](../tests/test_multiview.py) 仅载训练清单的四项回归（语义与梯度方向、加权、批梯度、探测和续跑）。未调用开发题读取和评分。旧核小模型两步恢复摘要仍为 `16f8f3f32edfc8b8886b985e0a140072a1ede1ebf29c9318e57a503a0808bf1c`。

| 文件 | SHA-256 |
| --- | --- |
| lt/multiview.py | `a8c1d84b63bb73a947e2be2b1d626837fb57bf0c01cd116b1c57cb8406f919aa` |
| lt/pair_objectives.py | `89a67c5bf7b7ba6420ed9f13f6172b235065a6d4c74197bdb862fcf1796a11ab` |
| tests/test_pair_objectives.py | `fc632ae4bd9980c7aa8a658a647fca4e53aec6a4a336937de421d80554aa4031` |
| obj-v1.log | `9a7034cb2755c6cef170d1b21e64a8985ef18a41a899ae1cfd125588497cd477` |
| obj-legacy.log | `723708a5991c6c1769b0445800dab44d3888911d37ce698a06d9a58e57b1a3d4` |
