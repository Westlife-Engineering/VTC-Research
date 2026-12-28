# A2-Q2 固定正确字母的干扰项对照

2026-12-28，gpu41，Tier 3 本地 CPU。**使用真值生成离线干预，严禁进入部署、路由、参考选择或样本筛选。** 只在锁定 dev1、dev2 原题上生成，不写新清单，无需模型输出。用于检验 [曝光复核](EXPOSURE-OVERLAP.md) 发现的菜单敏感性。每题为独立 B1 请求，同一件的各版本应固定图像、支持、权重和视觉token布局。

## 接口和对照

[lt.distractors](../lt/distractors.py) 的 `LOCKS` 给出输入清单 SHA256，调用者应先核验完整文件。纯函数 `variants(row)` 检查原始设计题模板、身份和真值。单件无法验证所属文件。返回 8 个 `(version, field, q)` 三元组，版本优先，版内按 type、loc 排列。记录字段用 `field + "__" + version`。q 保留标准题目字段，附 `parent_question_id`、`variant`，包含原序在内全部使用独立 `question_id`。模型只读 prompt 和字母表。

|版本|相对原序的处理|正确字母|“无可见缺陷”的位置|
|---|---|---|---|
|original|原题面与选项|不变|不变|
|concrete|错误具体项全部移位|不变|不变|
|all_wrong|所有错误项全部移位|不变|仅可见件变化|
|swap|原序正确项和一个错误具体项对换|必变|仅阴性件变化|

以父题号、固定域 `lt-distractors-v1`、42 和不同用途标记计算 SHA256。concrete 按哈希排序错误具体项，遇到未移动项则换下一次编号，直到全部移动。all_wrong 在可见件的 concrete 上仅再交换无可见缺陷和一个已移动具体项，以最少附加变动构成对照，未穷举所有错误项排列。正常和不可见件以无可见缺陷为真值，concrete 和 all_wrong 的提示及答案完全相同、题号不同，作为重复性检查，不能算作独立干预。swap 从 original 重新开始。各次交换都在许可位置中按独立哈希选取。

workspace-inference。比较 original 与 concrete 可检查正确和否定项位置固定时，模型是否仍受错误具体项次序影响。比较 concrete 与 all_wrong 可见件时，还伴随交换对象的移动。swap 同时改变正确字母与一个干扰项位置。按工件对照救丢、首选语义及屏蔽否定后的具体排名。分别比较同一步数新件与重复组差值在各版本的变化，避免只看一臂。此设计不能区分语义本身和文本中的绝对 token 位置，也不能把某个排列的敏感性推广到所有题面。

## CPU 核验

local-measurement。每组 192 件，含可见 96、正常 48、不可见 48。共 3,072 个唯一题号。两组 concrete 的类型、位置在可见件各移动 7、3 项，阴性各移动 8、4 项。all_wrong 各移动 8、4 项，swap 均移动 2 项。原序与前两种重排的正确字母次数范围均为类型 21–22、位置 38–39。swap 未强制拉平，dev1 分别为 18–25、27–44，dev2 为 17–31、26–45。完整分布按面板、可见性、题型和版本保存。

本地 Qwen2.5-VL-7B 处理器版本 `cc594898137f460bfe9f0759e9844b3ce807cfb5`，使用 [host.template](../lt/host.py) 单参考模板。含两个图像占位符的分词长度分别为 99 和 84。四版同题的 token 频次表和字母编码一致，每个候选字母恰好追加一个 token。按 16 参考与 64 待检视觉token替换占位，推算总长 177 和 162。未验证 GPU 推理。

按原清单和接口顺序逐题串接 `question_id + LF` 的 SHA256 为

- dev1 `fc847d45e8ea05a2ef6326ad3d92c1baf23c66a382665227439eee62b29b99c2`
- dev2 `9c9ddaaac1ca63a19a982d4a0288d1bb972856d3d52c6042049aeec3e18d8055`

证据位于 `$LT_ROOT/scores/distractors-6a0fa69d-d6fa-4594-8442-3fc15101c83b`。`summary.json` 的 SHA256 为 `08d9b1a3cc0e67c5e250ad458e4d72de2cd3b60ef92bf6b4e5bc8e680c9d1f7e`。[三项单测](../tests/test_distractors.py) 通过，见 `tests.log`、`summary.log`、`replay.log`。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$LT_ROOT/scores/distractors-$(cat /proc/sys/kernel/random/uuid)"
mkdir "$TMPDIR"
export HF_HOME="$TMPDIR/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
timeout 60 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p test_distractors.py -v
timeout 150 taskset -c 8-11 "$LT_PY" -B -m lt.distractors --out "$TMPDIR/summary.json"
timeout 150 taskset -c 8-11 env PYTHONHASHSEED=230 "$LT_PY" -B -m lt.distractors --out "$TMPDIR/replay.json"
cmp "$TMPDIR/summary.json" "$TMPDIR/replay.json"
```
