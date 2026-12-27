# R106　官方训练来源的正常留出图

2026-12-27 · gpu41 · Tier 3 · 已冻结。预期分母来自 [E003 原样本锁](configs/split/lock.json) 的 `datasets.*.unused_dev` 和[原分组说明](SPLIT.md)。[实际分母](configs/split/normal_dev.json)与预期相符，原锁未变。这里只生成诊断样本表，不判分、不拆分测试池、不改变独立正常校准集。

## 来源与可解释范围

[工业 E003 的 split](../../../industrial-visual-routing/experiments/E003-industrial-quality/defects.py#L242) 先隔离跨官方划分的近重复组，在官方 train 的纯正常组内按产品做哈希划分。原 dev 内再由 [E005 partition](../../../industrial-visual-routing/experiments/E005-divprune-anomaly-routing/protocol.py#L51) 取支持库。按 [split_pool.normal_development](split_pool.py#L226) 排除正常缩图和时延预热组，保留余下全部单例正常组。目标为 VisA 1,313 张和 MVTec AD 228 张，共 1,541 张，不按分数选取。MVTec toothbrush 的可用 dev 全在支持库中，保留零行，不从校准或其他产品补足。

“未使用”只指原 E003 冻结的各项样本用途。源文件、近重复关系和样本元数据已经核验。无法据此断言没有历史曝光、属于新批次或与其他工作独立。官方 train 内的剩余正常图可用来检查冻结报警线下的误报差是否也出现在同来源正常图中。比较时按共同产品匹配分母，单列缺项。来源、产品组成和选型历史均可能影响观察结果，不能据此识别拍摄条件的因果效应。不得用于重新估计支持统计或校准阈值。

## 核对与产物

[生成器](reserve_normal.py) 绑定原 `lock.json` 的 SHA-256、历史 E005 程序和工业 E003 资产锁、源 JSON 哈希、原始验证回执及分组程序。对官方 test 元数据仅核验来源划分及排除身份、组、文件和 RGB 哈希冲突，不检查其标签、图像、掩码或分数。无需读取 A、B、时延测试清单或任何模型输出。图像内容验证继承原 `source_check.json`，本次不重新解码。实际读图时仍需遵守输入校验要求。

仅将官方 train 的 dev 行送入 E005 分组函数。复算支持、缩图、预热的名单及次序，与三份已锁 JSONL 逐字节核对。要求训练开发组全为正常单例且每行恰属一个角色，出现重复或跨组冲突即拒绝。余图按原库顺序和 E005 查询顺序输出，保留原字段与绝对路径，`split=dev`、`role=normal_dev`、`group_label=normal`、`label=0`、`tiny=false`、`mask=null`。不复制图片。

- 运行端 `$R/manifests/normal_dev.jsonl` 保存逐图清单，不进入 Git。
- 轻量锁 `configs/split/normal_dev.json` 最后发布。按 `files["normal_dev.jsonl"]` 读取 `sha256`、`rows`、`bytes`、`groups`、`dataset_rows`。每库的 `datasets[库].products[产品]` 给出 `dev`、`support`、`scale`、`latency_warm` 和 `normal_dev` 图数。另有 `missing`、`excluded`、`split_lock_sha256` 及代码和来源哈希。执行方要先冻结并校验新增锁哈希及旧锁引用，再校验逐图文件。此模块不更改原启动白名单。
- 两个目标路径在发布前一并检查。仅允许完全相同的重试，拒绝冲突文件及目标软链接，临时文件和硬链接发布沿用原 `split_pool.publish`。旧清单与原锁不变。

## 命令

以下命令在 E003 的原环境执行。合成 4 测通过，见 `$R/logs/reserve-01.log`。冻结回执 `$R/logs/reserve-freeze-01.log` 的清单 SHA-256 为 `1fd7648005d5e05c85adf771a8b2f9a7f5e66b663b32c71aa59297658636b67c`，新增锁为 `66779ac596ad2470e7298de29e22f85803a0e6c4f55645945d152cf5686b843b`。

```bash
CUDA_VISIBLE_DEVICES='' "$PY" -B -m unittest -v test_reserve_normal
CUDA_VISIBLE_DEVICES='' "$PY" -B reserve_normal.py freeze
```
