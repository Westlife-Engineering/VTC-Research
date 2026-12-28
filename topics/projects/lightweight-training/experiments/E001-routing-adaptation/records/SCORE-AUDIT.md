# B1 原模型 · 首批预测独立复核

2026-12-28 · gpu41 · Tier 3 · [评分口径](SCORE.md) · [复核代码](../lt/score_audit.py)

**核验通过。** 直接读取四个已成功退出的进程产物，独立重算首 token、位置编码、配对得失和无效回答，不导入 `lt.score` 或新建正式评分 Run。下述统计均为 `local-measurement`，仅支持 Real-IAD 自定义开发题 dev1。

## Global 与代表路由

每臂同一批 192 件、768 题，1-shot 按产品和机位固定参考。可见性召回、定位及类型答对都以 96 张可见图为分母。正常误报为 48 张正常图中回答 Yes 的次数，另 48 张不可见图不进入这四列。括号依次表示从 Global 换成该方法后，同一题错转对和对转错的数量。

| 路由 | 可见召回 | 正常误报 | 可见定位（救 / 丢） | 可见类型（救 / 丢） |
|---|---:|---:|---:|---:|
| Global | 60 | 15 | 13 | 7 |
| Partition | 50 | 7 | 6（0 / 7） | 6（0 / 1） |
| DIV | 47 | 6 | 7（0 / 6） | 8（1 / 0） |
| Pool | 28 | 4 | 4（0 / 9） | 5（1 / 3） |
| Merger | 60 | 10 | 12（2 / 3） | 8（2 / 1） |
| Detail | 57 | 11 | 13（3 / 3） | 10（4 / 1） |
| Detail Repeat | 46 | 6 | 6（1 / 8） | 7（2 / 2） |
| Residual | 90 | 43 | 21（15 / 7） | 14（10 / 3） |
| Full，异预算 | 36 | 1 | 5（0 / 8） | 4（0 / 3） |

- **区分报警和辨认。** Detail 救回的 4 道类型题中，2 道由错误的具体类型改对，2 道由无缺陷改对。Residual 救回的 15 道定位、10 道类型全由无缺陷改对。其正常可见性题有 43 次 Yes、2 次 No、3 次无效，直接用总题数减答对数会把无效也算成误报。
- **首 token 与限定候选。** 16 臂中有 14 臂逐题一致。Residual 有 73 次无效，含 55 个换行，限定候选多答对 18 题，可见类型会从 14 升至 19。Enhance Shuffle 有 4 次无效，限定候选多答对 3 题。全部有效首 token 均对应最优候选分数。
- **解释边界（workspace-inference）。** Residual 的定位净增伴随大幅误报和格式回退。Detail 的类型净增只有 3 件，需独立开发件与选项换序复查。这里不对方法显著性、速度或外部泛化作判断。

## 输入、布局与权重

- 从 dev1 题单重建每题的模板、答案字母及语义顺序，逐一核对工件、视角、参考、字段、题 ID、标签、题干摘要及选项。12,288 次回答的首 token ID 解码、序列长度与重建的三轴位置编码摘要全部匹配。每臂各题型正确数与原进程 `result.json` 一致。原始预测只含首 token ID 和选项 logits，无法从中重算全词表 argmax，取值路径见冻结源码 `lt/learn.py:evaluate`。
- 共 3,072 个布局。Full 送入 256 个待检视觉token，其余各 64 个。参考均为 16 个，无额外视觉token。各槽索引有序且唯一，覆盖和分组符合算子约定。Partition 在每个 2×2 区域各保留一个，Detail 四个变体共享布局。按记录的来源和缓存重建参考及 13 个路由的张量，所有特征摘要均一致。另 3 个表达变体核对了 Global 锚点、匹配邻域和置换关系，未复算归一化后的向量。未重跑视觉编码器和选点排序。
- 宿主固定 Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5`，448²、BF16、SDPA。15 个模型目录文件按 `provenance/model.json` 重新读取并校验 SHA-256，含 5 个权重分片。四个进程均未加载 Adapter。冻结的 `lt/host.py:images/pack` 仅传待检图与固定支持的视觉特征及当前问题，`lt/learn.py:evaluate` 在模型作答后才读答案判分。静态核查未见真值、掩码或路径作为输入。题面或选项本身的统计偏差仍要另查。
- 开发工件与 warm、route、tune、dev2 的查询和支持分离。4 个 A1 训练流各 768 件，均与 warm 三题及第一张参考相符。各自 `inputs.jsonl.gz` 实际槽位与特征记录的串接摘要一致。未据此推断历史训练曝光情况。

## 证据定位

根目录为 `~/vtc-runs/lightweight-training/E001-routing-adaptation/`。四个 Run 在 `runs/20261227T212247Z-gpu41-<后缀>/`，各有 `config.json`、`request.json`、`exit.json`、`stdout.log`、`result.json`、`layouts.jsonl.gz` 和 `pred.jsonl`。

| Label | GPU | Run 后缀 |
|---|---:|---|
| B1-raw-0 | 3 | `ce7a4fbf140a43b69812c2e502ff1730` |
| B1-raw-1 | 4 | `6e16e5a159a84cc7a692063540989655` |
| B1-raw-2 | 6 | `a22788f233c94793bb1623f8d7be1f1a` |
| B1-raw-3 | 7 | `49c8bb4d4f2e49eb9a26abd2fcbefa43` |

基线 `67c791f3f5a24d0a0986d26682d841d947ef2040`。冻结源码目录 `provenance/src-bdb372b79ae24b928c695acddf8d3ad5/` 的 `sha256.json` 摘要为 `7959bf59fae46ae6b4e8929fd25219b1175674dca9d022819970c4bb88c1e852`。Real-IAD 修订 `6713deac4c5fb286c2139b2d674258a25af5ddde`，`manifests/dev1.jsonl` 摘要为 `688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc`。

复核仅用 CPU，0 GPU·h。证据目录 `logs/score-audit-20261227T212604Z-gpu41-f2be605a-ea04-4965-baad-1793c9a96f92/` 记录代码、环境和摘要。`audit-01.log` 记录复算参考均值时嵌套列表被当成多维索引，显式构造索引张量后 `audit-02.log` 通过。`audit-03.log` 增核实际训练输入、Detail 均值向量和救回来源，并列出四组原始预测及布局的 SHA-256，日志摘要为 `710b60d7462a97098827e7071056068611f51ac0a8b1376e57a8536b9810637d`。权重重读记录见 `weights.log`。在实验目录执行以下命令复查。

```bash
source env.sh
E="$LT_ROOT/logs/score-audit-20261227T212604Z-gpu41-f2be605a-ea04-4965-baad-1793c9a96f92"
timeout 300 taskset --cpu-list 16 ionice -c 3 sha256sum -c "$E/checksums.txt"
timeout 500 taskset --cpu-list 16-19 "$LT_PY" -u -m lt.score_audit
```
