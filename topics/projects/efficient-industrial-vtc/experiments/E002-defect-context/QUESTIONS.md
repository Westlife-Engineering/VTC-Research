# Real-IAD 设计组题单与原图记录

E001 和 E002 使用同一份自动题清单。选图、制题和换图在读取模型预测前冻结。2026-12-20 在 CPU 合成样本上核查出题和原图留档，E002 的 39 项测试全部通过。实际样本量由冻结命令的 `summary.json` 确认。见[共用评估协议 §1–2](../MLLM-EVALUATION.md)和 [E002 计划 §1](PLAN.md)。

## 来源与真值

- 发布数据为 `Real-IAD/Real-IAD` revision `6713deac4c5fb286c2139b2d674258a25af5ddde` 的 `realiad_1024` JPEG/PNG 和 `realiad_jsons.zip`。发布图是 1024² 降采样视角。题单留存这版图片的原始字节，按源 JPEG SHA-256、解码 RGB SHA-256 和对应 PNG SHA-256 逐文件复核。原始高分辨率从 `realiad_raw` 发布。`primary-paper` 所据为 Wang 等，CVPR 2024 正式版，PDF 第 5 页（印刷页 22887），§3.2–3.3、图 3。发布目录与网页于 2026-12-20 核对。[正式论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Wang_Real-IAD_A_Real-World_Multi-View_Dataset_for_Benchmarking_Versatile_Industrial_Anomaly_CVPR_2024_paper.pdf#page=5) · [发布目录](https://huggingface.co/datasets/Real-IAD/Real-IAD/tree/6713deac4c5fb286c2139b2d674258a25af5ddde) · [项目网页 Dataset Organization](https://realiad4ad.github.io/Real-IAD/#:~:text=Dataset%20Organization)
- `type` 菜单由发布方目录码表冻结为 `AK` Pit、`BX` Deformation、`CH` Abrasion、`HS` Scratch、`PS` Damage、`QS` Missing parts、`YW` Foreign objects、`ZW` Contamination，另列 `No visible defect`。可见异常须有配准且非空的本视角掩码、统一的逐视角/目录代码及同组唯一缺陷类型。标签冲突仅排除类型题，逐项记录 `unresolved-defect-code`。自动标签的分母依据上述可核规则。类别的视觉可区分性由 Full、纯文本和换图结果检查。[项目网页码表](https://realiad4ad.github.io/Real-IAD/#:~:text=The%20correspondence%20between%20the%20code)
- `location` 使用源图坐标，将非零掩码像素计入左上、右上、左下、右下。唯一区域达到全部前景的 60% 时出题（含恰好 60%）。四个计数和区域不合格原因都留在题单旁。`binary` 使用 E006 的固定 Yes/No 题面。已核正常图的三题真值取 `No` 或 `No visible defect`。共享规则也接受明确标为 OK 且同视角无掩码的不可见异常图，保留 `visibility=invisible`。设计配对实际只用 `visible` 与 `normal`。阈值 60% 和微小面积小于 0.25% 来自本项目协议，标作 `workspace-inference`。像素前景标准据官方代码 `utils/eval_helper.py` 第 264–274 行，commit `98c28ffbe95b380d17a3777d77219152368c19e9`。[共同评估协议 §1、§3](../MLLM-EVALUATION.md) · [官方前景判定](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/utils/eval_helper.py#L264-L274)

## 分组与校准

`workspace-inference`。种子 42，由冻结的 `catalog-design.jsonl`、`catalog-calibration.jsonl` 及 `splits.json` 的设计清单出样。每个配对由同品类、同机位、不同物理组的 1 张可见缺陷图和 1 张正常图组成。同一物理组含正常和异常实物时排除。每类至多 4 对，优先避开 S0 设计 512 图对应的物理组，在可配范围内平衡机位和缺陷面积层，然后按种子哈希排列。每类可实现的配对数先由匹配容量确定。优先顺序不足时允许与 S0 共享物理组，重叠逐组列明。

- **快速检查**　从 96 对设计目标中嵌套选 4 对，优先取四类各 1 对。快检的 8 图与扩样为同一题单，按 `quick_images.jsonl` 的视角 ID 过滤，重叠不重复计算。
- **精标准备**　目标 16 对、32 件，优先与自动题和 S0 设计按物理组避开，分别登记重叠。标注者只接收匿名图号与原图。每件独立登记双人的结构答案、证据区域与唯一参照，异常图进一步登记缺陷和部件关系。当前每件状态为 `pending`。结构、关系和同图联合正确率缺少真值，`summary.json` 将联合指标登记为 `missing-structure-ground-truth`。
- **正常校准**　目标 24 类各 10 个物理组，机位尽量平衡。每件固定一个真实正常视角，将同一图原字节重复用于 3 个二元请求。校准组与设计、精标和 S0 设计按物理组互斥。校准选图阶段只登记原图和请求，阈值由后续 Full 的二元读出据共同协议计算。

实际缺额按品类随 `summary.json` 公开，选择器都使用同一套设计图、配对和题号。

## 运行和接口

在本实验目录运行。`REAL_DATA` 指有效的 Real-IAD 数据冻结记录目录，`QUESTION_RUN` 指新输出目录，必须与源资产分开。gpu41 在 2026-12-20 执行，使用 E003 的 `real-s0/data`，生成 `~/vtc-runs/efficient-industrial-vtc/E002/real-design`。记录见同级 `design-freeze.log`，`summary.json` 的 SHA-256 为 `23aef23296a2e2b0ec73b70846a14428c8dfc94c66ac2acdbcd7ab59b6cce256`。

实际设计组包含 96 对不同实物，24 类各 4 对。192 个二元题、192 个类型题和 182 个位置题共 566 题。10 个视角没有唯一且占比至少 60% 的象限。交换图片可用 556 题，纯文本可用 566 题，重排可用全部 374 道选择题。对换图同时按原图答案与新图答案计分。8 图检查组有 24 题。240 件独立正常实物各登记 3 次校准请求。32 件待精标实物覆盖 16 类，与自动题和 S0 设计验证均无实物重叠。

一件正常的 plastic_nut 与 S0 设计验证共用实物。去掉该类所有 S0 设计实物后只剩 3 件正常件可配，故按既定配额优先级保留并标记重叠。该点不作为独立证据，封存复核组仍完全分离。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 taskset -c 73-75 \
  "$HOME/vtc-envs/block-local-official/s2prune/bin/python" -m diagnostics.cohort \
  --catalog "$REAL_DATA/catalog-design.jsonl" --output "$QUESTION_RUN"
```

CLI 从目录内的 `lock.json` 校验数据 revision、划分种子和三个输入文件的 SHA-256，再读取 `catalog-design.jsonl` 与同级 `catalog-calibration.jsonl`。`splits.json` 仅消费 `design` 字段。所有输出路径均相对本题单运行目录。先将源文件核验和题单写完，再发布新目录。

| 文件 | 使用方与字段 |
| --- | --- |
| `design_images.jsonl`、`quick_images.jsonl` | `view_id`、`group_id`、`category`、`camera`、`role`、`visibility`、`native_image`、`native_mask`、`height`、`width`、标签和归档哈希。正常图 `native_mask=null`，干预侧按同尺寸构造全零掩码。 |
| `design_pairs.jsonl`、`quick_pairs.jsonl` | `pair_id`、`category`、`camera`、`visible_view_id`、`normal_view_id`、两侧 `group_id` 和缺陷面积层。 |
| `questions.jsonl`、`question_gaps.jsonl` | 答案侧用 `question_id` 联结。题目字段有 `view_id`、`kind` (`binary`、`type`、`location`)、`prompt`、`options`（字母到显示文本）、`option_ids`（字母到概念）、`answer` 和 `semantic_answer`。二元题的选项映射为空，`answer` 为 `Yes` 或 `No`。 |
| `model_requests.jsonl` | 单图推理只读四个字段 `question_id`、`kind`、`prompt`、`native_image`。原图文件基名是无语义摘要，视觉模型只接收解码图像。鲁棒性与干预算子的离线数据只在构造诊断时使用。 |
| `controls.jsonl`、`control_requests.jsonl`、`control_gaps.jsonl` | 按 `(question_id, variant)` 联结。`text-only` 的图路径为 `null`。`swapped-image` 保持源题面和选项顺序，换成同品类同机位且题型真值不同的配对图，在源菜单中重映射正确字母。配对侧缺少有效同类题时记缺口。`reordered-options` 用题型与种子固定的非零循环位移更换每个正确字母，同时保持全部菜单内容和整体字母均衡。二元题沿用自由 Yes/No 格式。 |
| `manual_pending.jsonl`、`manual_requests.jsonl` | 待核档有原图、来源、重叠与 `reviewers_required=2`。盲审请求只有随机排序的 `annotation_id`、`native_image`。 |
| `calibration_images.jsonl`、`calibration_requests.jsonl` | 每张原图一条真值档及 `repeats=3`。请求按 `native_image` 关联原图，三次 `question_id` 互异，`repeat` 是从 1 开始的序号。 |
| `summary.json` | 输入和程序 SHA-256、实际分母、每类机位和大小分布、正确字母分布、对照缺口、重叠的 `group_id` 与输出文件哈希。 |

选择题按 `question_id` 和种子排列，在快速批次中先平衡答案字母，然后在全设计批次继续以最少使用次数分配，同一题型字母计数极差至多 1。题模板固定为问题、多行英文选项和单字母指令。结构、关系、同图联合复核与正式验收依赖后续独立标注和一次性复核协议。
