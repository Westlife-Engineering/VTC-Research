# E009 · MMAD 三任务复验

本目录是 [MMAD 补测计划](../PLAN.md)的独立入口。命令以本目录为工作目录，模型只从 gpu41 已有目录本地加载。运行身份和输出路径见 [resolved.json](resolved.json)。前轮六项分类器的参考库、阈值、逐图分数和标签均不进入本轮。

## 固定版本和预检

- 工作树基线为 [2e2b5bd](https://github.com/Westlife-Engineering/VTC-Research/tree/2e2b5bd0a32663b6896b92e909953d432af0bb07)。[E001 的 MMAD 包](https://github.com/Westlife-Engineering/VTC-Research/tree/c44f9d0a329554699c62da10532c73555bbc0fcf/topics/projects/efficient-industrial-vtc/experiments/E001-lightweight-routing/mmad) 经 GitHub 同步。[data.py](data.py) 的 `_protocol` 对照该提交的三个源码文件，复核参考顺序、包装提示与解析。[固定数据](https://huggingface.co/datasets/jiang-cc/MMAD/tree/13e5c0e403fb9c9a09babfab20027bc03736fb97)及[评测源码](https://github.com/jam-cc/MMAD/tree/49db95b39b49acd344c7b915d0b422b09d303102)沿用 E001 修订。mmad.json、上轮 MMAD 题单、资产报告和图像清单 SHA-256 见 `data-lock.json`。保留 DS-MVTec 和 MVTec-AD 原查询键，统计时合并来源。
- 先在原始 conversation 中编号，再按原始类型取题。全量清单带原始选项、答案和有序题号。图像仅送 RGB、PIL 双三次直缩到 672²。零参考移除正常参考提示与图片，其余文本不变。模型逐题只见图片和题面。Transformers 4.49.0 调用沿用 `add_vision_id=True`，该版不渲染文字编号。先比对每个输入的图像占位顺序和展开后的 token，再校验首层。
- 使用 [E008 锁](../../E008-qwen25vl-3b-fourier-finetune/models.lock.json)逐文件验 Vanilla 与 Fourier。复用 [E009 spectral.load_upstream](../spectral.py) 核实官方 Fourier 源文件。对 [Fourier-Compressor](https://github.com/whyisverysmart/Fourier-Compressor/tree/3e30ffa8dd24fde54f1326cacf217529344f6a16) 的 `integrations/qwen_vl/helpers.py::compress_one_image` 逐图调用，2/3、正交归一。以原版处理器生成网格，按需分别展开占位，未套用统一裁剪的全局处理器补丁。O-F 只把微调模型原样参考行交给语言模型，C-F 则使用同一视觉输出的压缩版本。用官方 `compress_visual_output` 独立核对压缩输出及更新后的 32×32 patch 网格。
- [E001 分类与生成宿主](https://github.com/Westlife-Engineering/VTC-Research/blob/c44f9d0a329554699c62da10532c73555bbc0fcf/topics/projects/efficient-industrial-vtc/experiments/E001-lightweight-routing/ivt/model.py)的 `Host.answer` 从 28 层改成 36 层，宽度从 3584 改成 2048。复用 [E007](../../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007) 的 `vision.masked_forward`、`features.normalize` 和 `select.trajectory`。DivPrune 取 λ=0、k=256，与 E001 diversity 计算一致。[S2Prune](https://github.com/yuanyuanjia71-spec/S2Prune/tree/de3e6d497bc03e286c29fd79a3e443d76864a140) 的既有 SDPA 改动保存在 `S2Prune.diff`。相同视觉输出可在同一待检图的多个问题之间复用。每题每配置新建文本输入和 KV 缓存。
- [VisionSelector 3B 发布权重](https://huggingface.co/JulietChoo/VisionSelector-Qwen2.5-VL-3B/tree/ac2d08a1957b6154bd8bd77c273e55055d71d7d6)和[作者打分源码](https://github.com/JulietChoo/VisionSelector/tree/0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1/qwen-evaluation/token_compression)见 [selector-lock.json](selector-lock.json)，2026-12-22 核对。使用同 revision 镜像，按索引只下载包含全部视觉张量与打分头的首分片，整片校验 LFS SHA-256。另一个只含语言权重的分片仅记录发布哈希。390 个视觉张量与宿主逐字节相同。保持 BF16 的 Q/K 投影、矩阵乘、缩放及对键取均值，沿用 torch.topk 并列处理和恢复原序。省略硬选之后仅用于软选择的 64 次二分状态。两张合成图均出现边界同分，打分、硬选索引、保留行和位置与作者源码一致。
- [engine.py](engine.py) 独立按图构造位置。D、S 从 24×24 原始三轴坐标聚集，文本坐标保持不变。F 采用 16×16 重建坐标，O-F 参考仍为 24×24。预检逐题用 `get_rope_index` 对照，从第一层 hook 核对行、旋转嵌入及长度，检查 36 层缓存和有限 logits。原题按四源各取首个含判别的正常图和首个三题齐全的异常图。每图首题再做一次独立视觉重算，比较首步完整 logits 哈希、生成 ID、位置和选点。

## 复验命令

服务器现有运行目录的原件不可覆盖。新复验时分配独立路径，将固定发布资产按锁定位到新运行的 selector 子目录。历史 `resolved.json` 留在本次工作树，另一个复验副本通过 resolve 生成自己的配置。所有运行入口均保留断言。

```bash
P=$HOME/vtc-envs/block-local-official/s2prune/bin/python
A=$HOME/VTC-Research-routing/.tmp/ivr/analysis/bin/python
B=$HOME/vtc-runs/fourier-industrial-ad/E009/mmad/20261222T100645Z-gpu41-f9eefbb838724ae3b3d77a774a971c47
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
(cd .. && "$P" -c 'import inputs; inputs.assets(inputs.json.load(open("resolved.json")))')
"$P" data.py --run "$B"
"$P" run.py resolve --root "$B"
bash evaluate.sh check
# 在 selector/ 按 download-command.txt 和 selector-lock.json 准备固定分片与元数据
host=$HOME/vtc-assets/models-by-rev/Qwen/Qwen2.5-VL-3B-Instruct@66285546d2b8
official=$HOME/vtc-runs/efficient-industrial-vtc/visionselector/official-code
"$P" selector_assets.py --assets "$B/selector" --host "$host" --official-source "$official"
# GPU 7 为本次单独验收时的空闲卡，实际使用 UUID
CUDA_VISIBLE_DEVICES=GPU-3393c1d2-8347-32b3-7ef9-e81bbf8a0192 "$P" selector_smoke.py \
    --assets "$B/selector" --host "$host" --official-source "$official" > "$B/selector/smoke-gpu7.json"
bash snapshot.sh
bash evaluate.sh smoke --devices 0 1 --fourier 1 --suffix smoke-all
bash evaluate.sh validate smoke-all smoke-all
"$P" estimate.py
bash evaluate.sh run --devices 0 1 2 3 4 5 6 7 --fourier 3
bash evaluate.sh score
"$P" closeout.py
```

`monitor.py` 只读已落盘的块数，不读取模型答案。每个模型组按清单相同顺序领取 12 图一块，保留每题 3 或 8 个配置。每个进程单独加载一种权重。一组完成后释放模型，确认设备空闲再切到另一组剩余块。中断后须先确认所有本轮 worker 已退出，再重启同一 run 命令。已完成块跳过，未写完的临时块保留，按原 ID 重新计算该块。对外的顺序文件仅在每个配置和原题顺序一致、映射与预算通过时收录。

## 证据目录

- `manifest.jsonl`、`smoke.jsonl`、`data-lock.json`、`data-receipt.json` 分别记录正式清单、预检清单、版本和逐文件重检结果。参考取 random_templates[0]。原始字母计分，路径决定分层。
- `smoke-all/`、`validated.json`、`selector/asset-check.json`、`selector/smoke-gpu7.json` 覆盖 11 组和官方打分对照。首个独立 Fourier 检查在 `smoke-f1/`。合并 CPU 测试曾因旧实验导入路径优先而加载同名模块，`cpu-final.log` 记录失败。将本目录提到首位后，`cpu-recheck.log` 中 19 项均通过，随后复做两条模型路径的联合预检。
- `blocks/` 保存物理分块、进程命令、日志和显存回执。`predictions/<配置>.jsonl` 是同一批作答的有序整理。逐题保留原始生成 ID、文本、解析、停止条件、图像及特征哈希、选点、实际两图边界和行数、缓存长度与状态。SHA-256 见 `accepted.json`。用原图 ID 与题号连接清单。原始图像、问题和逐题生成留在 gpu41。
- `source/`、`source.sha256`、`new-files.diff`、`e007.sha256`、`S2Prune.diff`、`pip-freeze.txt`、`analysis-freeze.txt` 记录源码及依赖。分析环境没有 pip，用 importlib.metadata 导出包版本。统计和绘图可独立执行，见 [evaluate.sh](evaluate.sh) 的 score 段。已验收目录重绘只需运行 `"$A" figures.py --results-dir ../results/mmad`。

## 官方独立重评分

[official.py](official.py) 从固定修订的原始 `mmad.json` 按原键和原序号重建答案，读取父运行的原始回答。调用 [GPT4Query.parse_answer](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/GPT4/gpt4v.py#L172) 前先校验源码 SHA-256。第一次不传选项，要求存在唯一且在该题选项内的字母。再传入原始选项字典，核对[官方 Qwen 取末项](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/Transformers/qwen2_5_vl_query.py#L84)的结果。另用锚定开头的格式检查。三者有冲突或无法明确解析时停止核查，避免触发模糊匹配和官方遍历时删除记录的路径。该守卫仅用于本轮验证，不能用于从其他评测中剔除难题。

用发布版 [caculate_accuracy_mmad](https://github.com/jam-cc/MMAD/blob/49db95b39b49acd344c7b915d0b422b09d303102/evaluation/examples/helper/summary.py#L14) 原函数逐配置汇总，检查每来源分母与正确数。只读三个任务和平均分。最后对照 E001 逐题解析与分数。官方示例的导入路径和消息构造问题不影响本次离线评分。

重评分不加载模型。使用分析环境与 [official.json](official.json) 指定的 seaborn 0.13.2 wheel 和父运行推理环境的 tqdm 4.70.1。父运行另一次 pip 索引请求超时，重评分使用直接从 PyPI 获取并校验的 wheel。原始上游源码保留在 `~/vtc-runs/efficient-industrial-vtc/mmad/upstream/<revision>/evaluation/examples/`。重评分目录为 `~/vtc-runs/fourier-industrial-ad/E009/mmad/20261222T122928Z-gpu41-9f8db710532c40b583e36534c51abe9d/`，含逐配置官方输入及原版 CSV。新重评分需另分配子运行 ID，修改独立副本的 official.json，保留父 ID。

```bash
S=$(dirname "$B")/$(python3 -c 'import json;print(json.load(open("official.json"))["run_id"])')
mkdir -p "$S"
curl -fL https://files.pythonhosted.org/packages/83/11/00d3c3dfc25ad54e731d91449895a79e4bf2384dc3ac01809010ba88f6d5/seaborn-0.13.2-py3-none-any.whl -o "$S/seaborn-0.13.2-py3-none-any.whl"
cp -r "$(dirname "$P")/../lib/python3.10/site-packages/tqdm" "$S/"
cp official.py official.json "$S/"
sha256sum official.py official.json > "$S/source.sha256"
MPLBACKEND=Agg MPLCONFIGDIR="$B/mpl" "$A" official.py > "$S/rescore.log" 2>&1
"$P" official_record.py
```

实际收尾时在初次 score 后单独运行了 [formats.py](formats.py) 和官方重评分，再将格式计数与 CSV 换行规范化并入 evaluate.sh。原始评分程序、模型入口和统计口径未改。先登记父运行，再登记 score-only 子运行。使用根目录 tools/register_run.py 的 `--topic fourier-backbone-landscape --experiment E009 --record` 分别指向两目录的 registration.json。
