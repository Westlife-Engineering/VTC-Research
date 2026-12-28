# E001 · Real-IAD 真实题单与双视角对照

2026-12-28 · gpu41 · Tier 3 CPU 数据制备 · [采样协议](../DATA.md) · [评分边界](SCORE.md) · [生成](../lt/data_build.py) · [扩充与配对](../lt/data_extra.py) · [复核](../lt/data_audit.py)

## 题单怎么用

数量为 local-measurement。每个名称对应 gpu41 的 `/home/zengzx/vtc-runs/lightweight-training/E001-routing-adaptation/manifests/<名称>.jsonl`。八个主清单的待检工件互斥。按工件抽样，表中正常、可见和不可见均按**照片**计。微小沿用 [E002 的判定](../../../../efficient-industrial-vtc/experiments/E002-defect-context/diagnostics/cohort.py#L78)，即可见前景严格少于图像面积的 0.25%。最后一列是与旧 S0 设计清单的重合工件数。

| 用途 | 工件 | 待检照片 | 正常 | 可见 | 其中微小 | 不可见 | 1 / 2-shot 不同参考照片 | 旧设计重合 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| warm 预热 | 768 | 768 | 192 | 384 | 289 | 192 | 120 / 240 | 0 |
| route 路由监督 | 768 | 768 | 192 | 384 | 295 | 192 | 120 / 240 | 0 |
| tune 专项短调 | 384 | 384 | 96 | 192 | 144 | 96 | 116 / 232 | 0 |
| dev1 开发 | 192 | 192 | 48 | 96 | 68 | 48 | 95 / 190 | 81 |
| dev2 开发 | 192 | 192 | 48 | 96 | 73 | 48 | 100 / 200 | 75 |
| dev3 开发 | 384 | 384 | 96 | 192 | 122 | 96 | 116 / 232 | 160 |
| pair_train 配对监督 | 768 | 1,536 | 768 | 384 | 287 | 384 | 95 / 190 | 0 |
| pair_dev 配对开发 | 144 | 288 | 144 | 72 | 49 | 72 | 33 / 66 | 64 |

- `smoke` 复用 warm 前 8 件。另按 [种子 42 与产品名的哈希](../lt/data_folds.py)将 dev3 的 24 个已见产品分成互斥两组。dev3a 有 197 件，dev3b 有 187 件，各含 12 个产品，保持母清单题序和选项。三个子集均不能与各自母清单叠加计数。未留出训练产品，不能据此声称新品泛化。
- [读取接口](../lt/data.py) `load_rows(path)` 每件一条记录。单视角的 `image` 和 `supports[:shot]` 用 `load_image(uri)` 打开，按文件摘要验证原始 JPEG 后转 RGB。支持在前，待检图在后。掩码、路径、类别码及题目答案仅供审计。每次模型请求只传照片和当前题的 `prompt`。每个视觉槽使用的视觉token 数及实际 shot 由具体运行记录。
- 每张单视角图有三道独立单问 `vis/type/loc`，分别为二选一、九选一、五选一，另存 `binding` 五选一。各主清单每题型正确字母计数极差至多 1。训练与开发分用两套英文题干。选项按 `letters` 排列，`target` 从 0 开始，`question_id` 固定，`option_ids` 和 `options` 分别将字母映射到语义码和展示文本。可见性用 Yes / No，其余阴性为 `no-visible-defect`。联合题交叉两类和两个象限再加无可见缺陷，同一题面及选项次序的阳性和阴性数量相等。全答无可见缺陷即可在类型、位置和联合题各得 50%，须单列阳性表现。dev1 没有异物 YW 阳性，dev2、dev3 各有 3 和 4 件。
- 首批只留所有单问均有真值的视角。可见视角按原生 PNG 灰度大于 0 取前景，最多的象限须占至少 60%。排除缺陷码冲突组。不可见视角须为异常件的显式 OK、无 PNG，并重读同一实物另一视角的非空原始掩码。优先均衡产品、机位和前景面积分层，抽样分界为 1,048 像素。它与表中的微小判定分开。抽样改变了类别比例和难度分布，仅用于内部诊断。

## 双视角只问可见性

`pair_train` 覆盖 23 个产品，`pair_dev` 覆盖 13 个产品。每 8 件同产品、同一有向机位组合、同一问法及选项次序，组成一个 `bundle_id`。两件左可见右不可见，两件方向相反，四件两图均为正常。左右仅指两次独立前向的顺序。每个异常组合内两机位阳性率一致，配套正常件用于监测误报。全答 No 的逐图准确率为 75%，应同时报告异常件两图全对、正常件误报、可见召回及不可见误报。

每件的 `left` 和 `right` 各为一条单图结构，只有 `questions.vis`。关系 `change` 或 `stable` 以同件为单位。单独换成 `permuted_group_id` 所指工件的右图，即得到同品、同有向机位、同选项和同答案关系的异件对照。每张右图复用一次。异件双正常只作对照，不据此强制跨件分布稳定。位置证据不足时保留可见性，位置为 null。二者不使用绑定题或双图联合推理。

## 来源、隔离和复查

[历史数据锁](../../../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/results/DATA.md) 固定 Real-IAD 1024 修订 `6713deac4c5fb286c2139b2d674258a25af5ddde`。在 `~/vtc-runs/efficient-industrial-vtc/E003/real-s0/data/` 复核 lock.json 的 SHA-256 `3635c7f0c9255b3b1e0087c3b65d452e2e3b167b0387df11bfd7a6947b6a9abf`、归档验证回执、catalog、design、splits 和 sources 输入摘要。沿用官方 train/test 重划分后的监督池。所有角色按工件、原文件 SHA-256 和带尺寸 RGB 摘要复核隔离。只提取 train、design 和 bank 的必要原件，未重新通读全部归档。当前所有查询和支持均剔除原 S0 训练清单 4,096 件。

按 `SHA-256("42/<category>/<group_id>")` 对五视角正常件排序。训练用 train，开发用 bank，各产品从各自池取前两件，按待检机位取对应照片。1-shot 只用第一件，2-shot 加第二件，跨分片和题型固定。五机位累计可使用 5 或 10 张正常照片。每个主清单仅含已见产品。旧 S0 设计曾见的开发件已在表中列明，历史其他开发曝光未全量重建。

跨库仅查历史摘要。[MMAD 图像清单](../../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/mmad/README.md) 含 8,366 张查询、3,554 张默认参考，核原文件 SHA-256，未读题单、答案或图像。[Fourier E003](../../../../fourier-anomaly-detection/experiments/E003-recursive-routing/SPLIT.md) 六份互斥清单共 14,633 张，核原文件和无尺寸前缀的像素 SHA-256。未读取 B 的实际图像或预测。以上范围未见冲突。MMAD 摘要没有 RGB 指纹，母库未覆盖部分、近似重编码及未知同源关系仍不能排除。

## 重放与纠正记录

基线提交 `67c791f3f5a24d0a0986d26682d841d947ef2040`，分支 `gpu41/lightweight-training-e001`。CPU 8–13，GPU·h 为 0。生成首版使用 e007-train，Python 3.10.18 与 Pillow 12.3.0。后续重放、扩充与核验使用 block-local-official/s2prune，Python 3.10.18、Pillow 10.4.0、NumPy 1.24.4。以下步骤已在实验目录验证。重放写入新临时目录，将 `D` 指向该目录即可复查。

```bash
source env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=20261228
D=$(mktemp -d "$TMPDIR/data-XXXXXX")
timeout 500 taskset -c 8-13 "$LT_PY" -u -m lt.data_build --output "$D" --route
timeout 500 taskset -c 8-13 "$LT_PY" -u -m lt.data_extra --output "$D" --dev-bundles 18
timeout 40 taskset -c 8-13 "$LT_PY" -u -m lt.data_folds "$D"
for file in "$D"/*.jsonl
do
    cmp "$file" "$LT_ROOT/manifests/${file##*/}"
done
timeout 1600 taskset -c 8-13 "$LT_PY" -u -m lt.data_audit "$LT_ROOT/manifests"
timeout 60 taskset -c 8-13 "$LT_PY" -m unittest discover -s tests -p 'test_data*.py' -v
```

- `build-v1.log` 记录最初四组及冒烟，`build-v2.log` 复验后增加 route。核验结果见 `audit-v1.log` 和 `audit-v2.log`。两个环境对首批清单的 SHA-256 一致。
- `build-v3.log` 初试保留 12 组开发配对，原 96 件 pair_dev 与对应 dev3 归档在 `v3/`。扩至 18 组后，顺序抽样先占用了部分有不可见视角的异常件，`build-v4.log` 报数量不足。改为按产品轮转和稳定哈希先留 96 个有不可见视角的工件，再抽其余单视角题。最终采用 `build-v5.log` 的 144 件配对和独立 384 件 dev3。训练配对在两次生成中完全一致。
- `audit-v5.log` 在导出分布时因不可判象限的空键与字符串无法混合排序而失败。只改聚合表空键为 `unavailable`，逐图标签保持原状。训练对和开发对分别有 24、6 个象限不可判的可见视角。
- `replay-v5.log` 以全新目录和固定 Python 哈希种子重建 11 份 JSONL，逐字节一致。`verify-v6.log` 记录 6 项单测及 [评分接口](../lt/score_io.py) 核对。所有单视角清单通过 1-shot 与 2-shot 校验。配对清单核对逐图 vis 及配对条件，不代表训练器已运行或通过任务评测。
- `audit-v6.log` 核验 3,600 件、4,512 张待检图、12,576 道题和 96 件正常支持的 480 张照片。对 4,992 张实际使用的 JPEG 逐个核对文件与解码 RGB 摘要，并重新读取有前景的待检图 PNG，按旧 [E002 labels](../../../../efficient-industrial-vtc/experiments/E002-defect-context/diagnostics/questions.py) 对照适用的单问真值。另枚举同品异件的 521,307 个照片对，Pillow BOX 缩至 96² 灰度的最小 RMSE 为 2.245/255。
- `near-v6.log` 记录近重复查。参考[工业 E003 阈值](../../../../industrial-visual-routing/experiments/E003-industrial-quality/PLAN.md)，初筛 RMSE 小于等于 3/255 的 14 对，使用 bifocal 环境 Python 3.12.11、OpenCV 4.11.0 重算面积插值缩图及 DCT 感知哈希。最小 RMSE 2.215/255，无一达到 1.5/255 的合并线。14 对包含 5 对跨训练和开发查询、1 对跨训练查询和开发支持，保留逐对记录。该检查只覆盖已用照片，无法证明来源独立或不存在其他近重。
- 本次为制题者自查。日志按 UTC 时间回填 Run ID，原始命令、父子关系、输入及输出摘要、环境与源码快照索引在上述目录的 `data-receipt.json`，SHA-256 为 `1d2eeaaa6b837daf928f498ef3e7b7f3c3042181ebf83408abf69539e343f928`。未提交运行端原件、清单和日志。

### 冻结摘要

| 清单 | 字节 | SHA-256 |
|---|---:|---|
| `dev1.jsonl` | 797,540 | `688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc` |
| `dev2.jsonl` | 797,210 | `b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6` |
| `dev3.jsonl` | 1,596,452 | `d0f132cca52e31e98efb92e9e7e920115dc8ca23d79cd09868eca5888200d165` |
| `dev3a.jsonl` | 819,391 | `4450a008502a31f02a4a5119239c9e2fe22728b466c7f9ba6d2bde72d998aac4` |
| `dev3b.jsonl` | 777,061 | `ec590d862509bb5e9442198867b0a6c9d0da2412ba0533b2244553bd5352e00b` |
| `pair_dev.jsonl` | 610,815 | `8ec4e2380bd348fce11e36f89cd14ad683faf211541e9e5f8008444ea340289d` |
| `pair_train.jsonl` | 3,251,430 | `eb83eda4d0e3ab8315c72212f82f7b744234e6d45cbc590f37e90c8c17a1a150` |
| `route.jsonl` | 3,147,699 | `0d34b6ea2ae1b87f2a7548a88be6148354255776f19f73f456517dc433c0e43a` |
| `smoke.jsonl` | 32,768 | `944a56475ab1129beb5940417bed5254476589c6446cdb743d12337bfadb695a` |
| `tune.jsonl` | 1,574,327 | `05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d` |
| `warm.jsonl` | 3,149,564 | `4556302aed5a38f9cdbd1a5b3267716c6e4ef7b5e4e697242a3dbd722f3c6632` |
