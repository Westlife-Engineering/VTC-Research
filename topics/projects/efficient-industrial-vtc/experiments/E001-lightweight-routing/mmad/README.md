# E001 · MMAD 修订七任务

执行锁 `6c0834a`，gpu41，2026-12-20 UTC+8。质量评测的模型、图像尺寸、选格位置、视觉行数、解码上限与运行边界沿用 [E001 执行锁](../FALLBACK.md)。本目录只准备输入、构造消息和汇总输出。

## 数据身份

- 固定 GitHub `49db95b39b49acd344c7b915d0b422b09d303102` 与 Hugging Face `13e5c0e403fb9c9a09babfab20027bc03736fb97`。题单 `mmad.json` SHA-256 为 `c219c6b0c8794c017519d398374b72522fe18649d0fbac1bc0c563501de08143`，8,366 图、39,670 题。四源中的 MVTec-AD 包含 1,669 个 `DS-MVTec/` 查询和 22 个 `MVTec-AD/` 查询，分别保留原图键。VisA 2,141 图，MVTec-LOCO 1,566 图，GoodsAD 2,968 图。 [官方规则](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/LEADERBOARD.md#main-track-rules) · [固定发布修订](https://huggingface.co/datasets/jiang-cc/MMAD/tree/13e5c0e403fb9c9a09babfab20027bc03736fb97)
- 五个 ZIP 的整文件 SHA-256 均匹配固定发布。全部 8,366 查询和 3,554 张不同路径的第一随机参考通过对应 ZIP 成员的文件大小与 CRC 核查，计算逐文件 SHA-256。0 个字节重复的查询，0 个查询与其参考字节相同。所有参考均是同品类正常训练图。2,968 个 GoodsAD 查询的 `similar_templates` 已核实使用同产品编号，`random_templates[0]` 仅 54 个同产品编号，评测仍固定后者。原 pill 键已由 `MVTec-AD/pill/test/good/008.png` 取代。 [2026-10-22 官方勘误](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/dataset/MMAD/README.md#annotation-corrections-2026-10-22)
- 资产报告为 `~/vtc-runs/efficient-industrial-vtc/mmad/audit/asset_audit.json`，SHA-256 `4f70813fd1f4639ccca238c3b13bf7e6c4ad6bbec6cf1cf709daef7e52a29623`。同目录图像清单 SHA-256 为 `2af14a8e4cbba4d6a4723ec67002193800e883fb63c85320bfa4be465db2debd`。冻结推理清单位于 `~/vtc-runs/efficient-industrial-vtc/mmad/manifest.jsonl`，SHA-256 `7f66fdda6f3d3e8c872dd7f56e6339b00ce26344c823141fe5ae939ec0acd24b`。两份清单与报告均为 `local-measurement`，保存在执行端。

## 推理消息

`from mmad import build_messages`接收打开的正常参考图、打开的待检图和当前题的 `prompt`。固定单条 user 消息，顺序为官方任务和答案格式说明、正常参考说明、参考图、待检图说明、待检图、题目说明、原题及原顺序选项。每题独立调用。Qwen 模板调用传入 `add_generation_prompt=True, add_vision_id=True`。消息构造器只收图像和格式化题目。题单中的答案、任务类型、类别、路径及元数据仅供逐题对齐和评分。 [QwenQuery.generate_answer](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/Transformers/qwen2_5_vl_query.py#L43) · [QwenQuery.get_query](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/Transformers/qwen2_5_vl_query.py#L93)

Transformers 4.49.0 的 `ProcessorMixin.apply_chat_template` 第 1273–1283 行过滤模板参数，第 1361–1366 行仅转发识别到的参数。沿用 Qwen 示例的调用时，`add_vision_id=True` 未传到渲染器。实际渲染有两个按顺序排列的图像占位符，未输出 `Picture 1:` 或 `Picture 2:`。首次冒烟因断言文字编号而失败，后续检查改为核对两个占位符的顺序和对应说明，已通过。 [Transformers 4.49.0 参数筛选](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/processing_utils.py#L1273-L1283) · [模板调用处](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/processing_utils.py#L1361-L1366)

固定修订的 Qwen 示例引用已改名的 `GPT4V.gpt4v` 模块，并向固定修订中实际位于 `GPT4/gpt4v.py` 的方法传入其签名缺少的 `add_question_id=False`。本地直接实现已核对的消息顺序、包装字符串和选项格式。每次请求一题，按 Qwen 示例的 `add_question_id=False` 用无序号的 `Question:`，题面及选项内容、顺序和字母逐项保留。这是对固定修订调用意图的本地实现，直接执行上游示例仍受上述模块导入与参数签名冲突限制。 [gpt4v.py 的指令](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/GPT4/gpt4v.py#L29) · [同修订无序号格式示例](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/GPT4/gpt4o.py#L136)

每行清单是一个图像记录。`id` 是原始查询相对路径，`source` 是合并后的官方来源，`reference` 和 `image` 是绝对路径。题 ID 为 `<image id>#q<1-based ordinal, 3 digits>`，每图内按原顺序。问题的 `options` 含原选项文本，`answer` 为原字母。`Object Structure` 与 `Object Details` 并入 `Object Analysis`，保留 `original_task`。所有题型均按原字母作答，包括异常判别，其选项映射会变化，27 题提供额外备选项。 [官方汇总函数](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/helper/summary.py#L14)

## 固定分母评分

- 主解析采用官方正则匹配的最后一个独立大写 A–E，且该字母必须在本题选项内。缺答或无效均计错，按题 ID 校验唯一性、图像归属和各分片顺序。去首尾空白后只接受一个有效字母作为敏感性分析。单列旧例程的零阈值模糊匹配、A–E 过滤和遍历时删元素造成的后续漏计，保留删项与漏计分母。 [parse_answer](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/GPT4/gpt4v.py#L172) · [旧汇总过滤](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/helper/summary.py#L45)
- 异常判别按题单字母判对，按官方路径 `good` 为正常组。每个来源等权平均正常、异常的正确率。其余单项在每个来源内按题计正确率。各任务等权平均四来源，再等权平均七项。共有 8,297 道异常判别题，69 张图无此题。4 道题的 `No.` 标注与官方路径异常组不一致，保留其题单正确字母，另按选项语义重分层报告。冲突 ID 见资产报告。 [官方正常组与汇总口径](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/helper/summary.py#L56)
- 逐题报错转对、对转错、净变化和 Full 原对保留率。全题同时正确按全部有题图、路径正常 3,290 图和路径异常 5,076 图分列。按同图同时具备两种题的图计联合正确、仅一类正确、全错。题型内多题须全部正确才计该类正确。
- 缺陷定位与物体分析同图交集为 0，计分和区间均为空。另报异常判别与物体分析 3,250 图、异常判别与缺陷定位 4,854 图、缺陷定位与缺陷分析 4,624 图、物体分类与物体分析 3,155 图。各项是 MMAD 题型组合。Real-IAD 的缺陷与正常结构主指标仍缺数据。
- 按图像聚类、来源与品类分层，成对重抽 2,000 次（种子 42），取置信区间 2.5% 和 97.5% 分位。每次重抽重新计算同一来源内的指标，再等权平均四来源。七项平均只使用七个单任务。报告上述图级诊断与任务组合的区间，并记录所需分母非空的有效重抽次数。

## GPU 作业完成后汇总

输入为每臂每分片一个 JSONL 或 gzip JSONL。同一分片按冻结的图像与题目顺序输出，允许按图跨分片。每行至少保存 `id`、`image_id`、`raw_response`，另保留原生成 ID 及运行记录。评分按 ID 对齐，汇总 JSON 记录文件哈希、覆盖、四源七任务、原例程审计与成对差异。

```bash
mmad_run="$HOME/vtc-runs/efficient-industrial-vtc/mmad"
mmad_code="topics/projects/efficient-industrial-vtc/experiments/E001-lightweight-routing"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$mmad_code" python3 -m mmad.score \
  --manifest "$mmad_run/manifest.jsonl" \
  --arm Full "$mmad_run"/predictions/full-*.jsonl.gz \
  --arm Uniform_1_3 "$mmad_run"/predictions/uniform-1-3-*.jsonl.gz \
  --baseline Full --resamples 2000 --seed 42 --output "$mmad_run/scores.json"
```

已在系统 Python 3.8 与 NumPy 1.17.4 验证完整清单和消息构造，并用合成记录核查解析、固定分母、官方旧过滤差异、分片对齐和成对区间。上例仅给独立评分器的参数形式，示例预测路径未用于生产。实际作业按 [复验入口](../RUNBOOK.md) 从 96 个已核验作业读取。
