# E007 评测与诊断

2026-12-10 · Tier 2 静态规格。训练与升级条件见 [PLAN.md](PLAN.md)，数据排除和清单见 [DATA.md](DATA.md)，运行参数由 [recipe.json](recipe.json) 提供。E007 入口、命令和模型行为均为 `unverified`。

## 评测顺序和比较矩阵

两个阶段均使用 gpu39。开始首轮前冻结标准五臂、两个缩放探针、训练配方与权重导出步、任务、输入、原生评分器和统计口径，保存配置哈希。OCRBench 和 GQA 的答案、分数及逐题诊断均不用于挑选预算、超参、算子或 checkpoint。

1. 首轮只评 OCRBench v1 test 全 1,000 题。先取得 `vanilla-576`、`f256-direct`、`f64-direct`，并在相同题上运行两档 direct 缩放探针。配对每档标准 direct 与 vanilla 参照，再配对同预算标准 direct 和缩放探针，记录输入及实际视觉槽、得分变化和空答案。
2. 两档训练产物通过重载验收后，按标准五臂评 OCRBench 和 GQA。首轮 OCRBench 的 `vanilla-576` 与两个标准 direct 若已验收且与冻结配置一致，可在正式汇总中引用原 attempt，保留哈希、验收和来源定位。配置或输入发生不一致时，先核实原因并按同一冻结协议重跑该臂。GQA 首次运行五臂。两个缩放探针留作首轮诊断。

### 标准五臂

| 评测臂 | 训练产物 | 每图送入 LLM 的视觉槽数 |
| --- | --- | --- |
| `vanilla-576` | 官方 LLaVA-1.5 13B 原始 projector，推理走原生图像编码 | 576 |
| `f64-direct` | 同一官方底座和原始 projector，推理启用 Fourier | 64（`reserve=8`） |
| `f256-direct` | 同一官方底座和原始 projector，推理启用 Fourier | 256（`reserve=16`） |
| `f64-adapted` | 同一官方底座，以新建 LoRA 和原始 projector 独立训练，加载 64 档导出的 LoRA 与 projector | 64（`reserve=8`） |
| `f256-adapted` | 同一官方底座，以新建 LoRA 和原始 projector 独立训练，加载 256 档导出的 LoRA 与 projector | 256（`reserve=16`） |

五臂固定 `liuhaotian/llava-v1.5-13b@901a44b9113dea67b976e71f58d4e372cf9de81a`。已查原始配置和三分片索引，底座含 `mm_projector`，视觉塔取 `openai/clip-vit-large-patch14-336@ce19dc912ca5cd21c8a653c79e251e808ccabcd1`。校验 [assets.lock.json](assets.lock.json) 的分片、索引、配置及 tokenizer 文件，记录实际加载的视觉塔和 projector 张量指纹、处理器配置指纹。保留底座的独立 embedding 和 LM head（`tie_word_embeddings=false`）。[官方底座配置](https://huggingface.co/liuhaotian/llava-v1.5-13b/blob/901a44b9113dea67b976e71f58d4e372cf9de81a/config.json) · [原始分片索引](https://huggingface.co/liuhaotian/llava-v1.5-13b/blob/901a44b9113dea67b976e71f58d4e372cf9de81a/pytorch_model.bin.index.json)

`vanilla-576 → f{64,256}-direct` 衡量该底座直接启用压缩时的变化。`f{64,256}-direct → f{64,256}-adapted` 分别衡量同一预算下联合更新 projector 与 LoRA 的收益，包含额外指令数据暴露和权重更新。两档训练共用锁定的数据、顺序、监督及更新步数。

### 首轮缩放探针

| 探针臂 | 配对参照 | 唯一变化 |
| --- | --- | --- |
| `f64-direct-scaled` | `f64-direct` | 官方 Fourier 输出进入原始 projector 前乘以 `8/24` |
| `f256-direct-scaled` | `f256-direct` | 官方 Fourier 输出进入原始 projector 前乘以 `16/24` |

探针保留 DCT、频带裁剪、iDCT 以及返回 FP16 的标准路径，在 projector 输入处施加固定系数。对正交二维 DCT 下的常量输入，保留 DC 后在较小网格 iDCT 的均值按 `24/reserve` 放大，探针考察补偿该尺度变化对同预算直推的影响。系数只由网格尺寸计算。冒烟在固定输入上核对缩放前后特征的 dtype、幅度及实际视觉槽数。 [官方压缩算子](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/compress.py#L36)

## 加载与接入

- E007 薄适配器用 `train.py::load_model(base, clip, tokens, recipe, bundle=None, training=False, scaled=False)` 提供 tokenizer、模型和处理器，向原生 Simple `Llava` 构造返回三者及上下文长度。构造期间临时桥接 `lmms_eval.models.simple.llava.load_pretrained_model`，保留 `llava` 模型名、`TaskManager(model_name="llava")`、原生任务、模板和日志。传 `device="cuda:0", device_map="auto", tie_weights=False`，让原生单进程分支跳过整模 `.to()`，实际设备由共用加载器的 `device_map={"": 0}` 确定。逐题追踪复用 E002 的 Collator 回调对齐，预算、权重和缓存按 E007 13B 实载配置检查。 [原生构造](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/models/simple/llava.py#L54) · [E002 追踪](../E002-llava-fourier-budget-sweep/llava_entry.py#L70)
- 原生 `generate_until()` 保留图像处理、模板、Collator、解码和答案还原。在拦截模型生成前保存已有的绑定方法，调用 `train.py::generate_tokens(model, prompt, images, generate_fn=generate, **kwargs)`，让 helper 调用真实模型原有的生成入口。helper 接受无 padding 的单题输入，以位置全有效的布尔 mask 及 FP16 autocast 执行生成。核对 `trace.jsonl` 中的 mask 指纹对应传给真实模型的全有效掩码。适配臂保留活跃 PEFT adapter 的生成委托。 [共用生成函数](train.py#L272) · [原生生成调用](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/models/simple/llava.py#L384) · [PEFT 生成委托](https://github.com/huggingface/peft/blob/v0.10.0/src/peft/peft_model.py#L1179)
- 每臂独立进程。实例化前应用 `apply_llava_compat()`，并在压缩臂插入与官方一致的 Fourier 路径。原生 `LlavaMetaForCausalLM.encode_images` 走视觉塔和 projector，Fourier 在两者之间压缩 24×24 CLIP patch 特征，DCT/iDCT 在 FP32 计算，输出回到 FP16。`scaled=True` 只接受两个无 bundle 的 direct 探针。记录实际路径、系数、视觉塔输出、projector 输出及预填充长度。 [LLaVA 图像路径](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py#L137) · [Fourier 补丁](https://github.com/whyisverysmart/Fourier-Compressor/blob/3e30ffa8dd24fde54f1326cacf217529344f6a16/fourier_compressor/integrations/llava/monkey_patch.py#L3) · [E002 兼容补丁](../E002-llava-fourier-budget-sweep/llava_compat.py#L137)
- gpu39 首轮每进程使用一张 RTX 2080 Ti，batch 1。冻结 LLM 的目标 Linear 用 bitsandbytes NF4 双重量化，FP16 compute，SDPA 和 FP16 autocast。projector、视觉塔与 LM head 排除量化替换，projector 和已加载的 LoRA 参数保持 FP32。保存实际量化替换/排除清单、参数和计算 dtype、`hf_device_map`、卡 UUID、峰值显存与宿主 RAM。注意 GQA 首次取图会构建整套测试图的 RGB 映射。拟用 PyTorch `2.5.1+cu118`、torchvision `0.20.1+cu118`、Transformers `4.40.2`、Accelerate `0.30.1`、datasets `3.6.0`、PEFT `0.10.0`、bitsandbytes `0.43.3`。按资产锁校验 LLaVA `c121f0432da27facab705978f83c4ada465e46fd`、Fourier `3e30ffa8dd24fde54f1326cacf217529344f6a16`、lmms-eval `9a895c4424b71c65745cf260c6a6b25b25c3e428`，保存实际 `pip freeze`、驱动与 CUDA runtime、源码差异及补丁哈希。 [Transformers 量化替换](https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/quantizers/quantizer_bnb_4bit.py#L255) · [GQA 取图代码](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/tasks/gqa/utils.py#L7) · [E002 环境依赖](../E002-llava-fourier-budget-sweep/requirements-common.txt)
- 适配臂读 `manifest.json`，核对 `budget`、`base_revision`、`recipe_sha256`、`assets_sha256` 与 `files` 的相对路径及 SHA-256。正式评测只接收同预算且通过重载验收的 `mode=train`、`step=256`（`recipe.training.export_update`）bundle。`bench.py` 对照冻结训练输入清单核对 `data_sha256` 并随 attempt 记录。全量汇总前再确认两个适配臂的 `data_sha256` 相同。加载 `projector.safetensors` 时核对 `model.get_model().mm_projector` 的键、shape、dtype 和有限性，严格加载并逐张量回读。以未合并、唯一启用的 FP32 PEFT adapter 加载 `adapter/adapter_config.json` 和 `adapter/adapter_model.safetensors`，核对实际展开的 LoRA 层及 A/B 张量的键、shape、dtype 和内容。PEFT 成功返回后也要对归一化键及张量逐项回读。直推臂拒绝 bundle。LLaVA builder 的发布 LoRA 路径会自动合并权重，E007 由共用加载器独立恢复训练产物。 [LLaVA builder](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/builder.py#L48) · [PEFT 加载](https://github.com/huggingface/peft/blob/v0.10.0/src/peft/peft_model.py#L287) · [PEFT state dict](https://github.com/huggingface/peft/blob/v0.10.0/src/peft/utils/save_and_load.py#L189)
- `train.py --verify` 使用训练导出前的 `eval()` 快照和同一输入，在新进程对比 prompt 预填充及一步缓存解码的两份 logits（`atol=rtol=1e-3`）、两步贪心 token IDs。探针生成最少两步，要求 logits 有限，KV 为 40 层且最终缓存长度等于已展开 prompt 长度加一。评测冒烟在独立的原生适配器上复核路径和长度。固定其余模块，分别关闭 LoRA 或换回底座 projector，检查选定探针上的对应层输出差值，验证两个更新均进入前向。正式推理启用该档已验收的两类产物。 [E007 训练探针](train.py#L281) · [LLaVA 生成](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/language_model/llava_llama.py#L97) · [PEFT 生成委托](https://github.com/huggingface/peft/blob/v0.10.0/src/peft/peft_model.py#L1179)

## 样本、生成与评分

| 任务 | 锁定 split 与覆盖 | 生成与原生评分 |
| --- | --- | --- |
| OCRBench v1 | `echo840/OCRBench@92a54bd1384387c178d5a07140a2d85e0a3d12e1`，`test`，1,000 题。按 `question_type` 精确匹配 `Scene Text-centric VQA`（200 题）及 `Irregular Text Recognition`（50 题）。 | 原生题面去首尾空白，无额外前后缀，上限 128 新 token。按原生 `ocrbench_process_results` 逐题评分，保留 HME100k 特殊空格和大小写分支，全量累计正确题数除以 1,000。子集使用实际题数作分母。 [OCRBench YAML](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/tasks/ocrbench/ocrbench.yaml) · [评分器](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/tasks/ocrbench/utils.py#L35) |
| GQA | `lmms-lab/GQA@a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8`，题库 `testdev_balanced_instructions/testdev`、图像 `testdev_balanced_images/testdev`，按 `imageId` 查图，12,578 题。 | 原生短答后缀 `\nAnswer the question using a single word or phrase.`，上限 16 新 token。原生 `exact_match` 忽略大小写与标点，汇报题均准确率。 [GQA YAML](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/tasks/gqa/gqa.yaml) |

- 两库共三个 parquet，文件名和 SHA-256 复用 [E002 数据锁](../E002-llava-fourier-budget-sweep/datasets.lock.json)。锁定原生任务 YAML、`utils.py` 和适配器文件哈希，使用专用 Arrow 缓存及离线环境变量。用指定模型名读回所需 split，检查 Arrow 路径含目标 revision、每个 ID 的图像映射与标签。GQA 须在首次 `doc_to_visual` 后检查动态加载的图像集和题库两者，E002 的 `offline_tasks.py::check_revision` 已提供此路径检查。 [E002 native audit](../E002-llava-fourier-budget-sweep/offline_tasks.py#L101)
- 所有臂固定 `vicuna_v1`、0-shot、seed 42、单图 RGB、按 CLIP 图像均值方形补边后送入 336×336 CLIP。用共用加载器的慢 tokenizer、`legacy=false`、`pad_token_id=unk_token_id=0`、EOS=2。原生适配器按 token ID 计算 mask，E007 共用生成入口按单题无 padding 的实际位置重建全有效 mask，包括正文 unk；可记录含 unk 的样本数量。使用 `do_sample=False`、`temperature=0`、`top_p=1.0`、`num_beams=1`、`use_cache=True`。原生 `generate_until` 在生成前加入一个图像占位符并包装对话，使用 EOS 停止，跳过特殊 token 解码文本。记录生效的解码参数、EOS/pad、实际新 token 数、首步 EOS 和达到上限的次数。空答案保留在分母。 [原生提示与生成](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/models/simple/llava.py#L345) · [vanilla tokenizer](https://huggingface.co/liuhaotian/llava-v1.5-13b/blob/901a44b9113dea67b976e71f58d4e372cf9de81a/tokenizer_config.json) · [vanilla 生成配置](https://huggingface.co/liuhaotian/llava-v1.5-13b/blob/901a44b9113dea67b976e71f58d4e372cf9de81a/generation_config.json)
- 逐题记录 `(task, split, doc_id)`、源题与图像标识、原图尺寸、RGB 及处理后张量指纹、prompt IDs 和 attention mask 指纹、生成参数及视觉槽计数。检查每图 ViT 输出 576，projector 输出为该臂的 `B`，首次送入 decoder 的实际嵌入长度为 `L_raw−1+B`（`L_raw` 含唯一图占位符，扣除 padding）。原生 Collator 以 prompt 长度调整推理顺序并还原答案顺序，跟踪通过包装取图的回调携带原始 `doc_id`。评分前按原始 ID 对齐 sample 与 trace，全量 ID 为 `0..N−1`，单次记录中 ID 唯一。冒烟 ID 对照预登记清单。 [E002 ID 与 shape 追踪](../E002-llava-fourier-budget-sweep/llava_entry.py#L70)
- 读取 `*_results.json`、`*_samples_<task>.jsonl` 和 `trace.jsonl` 对账原生样本数、逐题标签及打分。用 [E002 `quality.answer()`](../E002-llava-fourier-budget-sweep/quality.py#L23) 读取 `filtered_resps`，以锁定 split 回读参考答案和类别。按 task 的 `process_results` 逐题复算。OCRBench 聚合器有模块级可变累加值，每次任务在独立进程执行，CPU 校验可直接加总冻结的逐题 0/1。配对时再校验题面、参考、图像及预处理指纹、prompt 和解码参数。 [原生日志格式](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/loggers/evaluation_tracker.py#L259) · [E002 样本对账](../E002-llava-fourier-budget-sweep/quality.py#L38)

## 恢复与退化诊断

- 首轮每档比较 vanilla→标准 direct 及标准 direct→缩放探针，使用全量 OCRBench 的原生分、净差、错转对、对转错和按图配对区间，附原始题数、分子分母及空答案。标准 direct 仍进入后续五臂，两个探针的结果用于解释幅度变化。
- 后续两库各档均对齐全量同一批题。设 `V`、`D`、`A` 是 vanilla-576、本档标准 direct 和 adapted 的题均正确率。主指标为净恢复率 `R=(A−D)/(V−D)`，同时报告三臂正确数和题数、初始损失 `V−D`、净改善 `A−D`、剩余差距 `V−A`（均换算为 pp）。分母 `V−D≤0`，或其 95% 配对区间触及零时，`R` 记为 `NA`，注明无正压缩差距或近零不稳定，仍列出三项差值及区间。稳定的 `R` 可为负或超过 100%，按原值报告。
- 按源图组有放回 bootstrap 10,000 次（seed 42），每次从固定排序的图组集合抽取相同数量的组，保留抽中组的所有题，取题均正确率。在同一组重采样上计算各臂、配对差和 `R`，使用 2.5 和 97.5 百分位。若净恢复率的重采样出现非正分母，记录次数与比例，区间标为不稳定并保留差值区间。GQA 以 `imageId` 分组，OCRBench 优先使用核实的父图或源图 ID，待核身份使用尺寸与解码 RGB 指纹并披露覆盖。区间描述固定训练产物在配对样本上的变异。
- 逐题表保留源图、聚类键、题面、原始参考、输出和原生 0/1，汇总八种 `(V,D,A)` 组合及 `D→A` 的错转对、对转错。题级恢复另列 `V=1,D=0` 中 `A=1` 的比例，回退另列 `V=D=1` 中 `A=0` 的比例，分别写明分子、分母和空分母 `NA`。OCRBench 按原生 `question_type` 出诊断，明确列出 `Scene Text-centric VQA`（200）及 `Irregular Text Recognition`（50），并给出全量原生分。
- 并列披露按题和按源图的可核无新增重叠、命中或疑似重叠、来源未确认的覆盖。可核无新增重叠子集用同一主统计补报，并绑定冻结的原始 ID、类别、源图分组与数据指纹。全量主结果保留全部题，并说明新增训练曝光排除的实际覆盖和公开底座历史曝光的边界。 [训练数据排除口径](DATA.md) · [评测比较协议](../../../../../protocols/benchmark-evaluation.md)

## gpu39 评测入口

以下命令为 `unverified`，从 E007 目录执行。`bench.py` 使用原生 lmms-eval CLI，读同目录 `recipe.json` 和资产锁。`$E007_PY` 是目标环境的 Python，`$VTC_ASSETS_HOME` 为资产根，`$E007_RUN` 为仓外逻辑 Run 根，`$E007_FREE_GPU_UUID` 是 gpu39 运行时分配的空闲卡。适配臂通过 `E007_RELOAD_LOG` 核验对应正式 Run 的 `reload.log` 末行所记步数及 bundle manifest 指纹，通过环境变量 `E007_BUNDLE` 和 `E007_TRAIN_MANIFEST` 接收各自验收通过的 bundle 及共用 `dataset_manifest.json`。下例保留 `$E007_F64_BUNDLE`、`$E007_F256_BUNDLE` 与 `$E007_DATASET_MANIFEST` 作为上游路径。`$E007_SUBSET_MANIFEST` 为冻结的评测覆盖和分组清单。固定 `--verbosity DEBUG` 使 [CLI 异常](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/9a895c4424b71c65745cf260c6a6b25b25c3e428/lmms_eval/__main__.py#L364) 向上传播。CPU [score.py](score.py) 复用 [E002 原生结果校验](../E002-llava-fourier-budget-sweep/quality.py) 做验收与配对。首轮父图表尚未冻结，先按原始尺寸及 RGB 指纹聚类，正式恢复报告用训练数据审计锁定的源图组。

```bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=backend:native,expandable_segments:True
export E007_PY="$HOME/vtc-envs/e007-llava-13b-finetune/env/bin/python"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export VTC_ASSETS_HOME="$HOME/vtc-assets"

run_eval() (
  arm=$1 task=$2 attempt=$3
  shift 3
  unset E007_BUNDLE E007_TRAIN_MANIFEST E007_RELOAD_LOG
  case "$arm" in
    f64-adapted) export E007_BUNDLE="$E007_F64_BUNDLE" E007_RELOAD_LOG="$E007_F64_RUN/reload.log" ;;
    f256-adapted) export E007_BUNDLE="$E007_F256_BUNDLE" E007_RELOAD_LOG="$E007_F256_RUN/reload.log" ;;
  esac
  if [[ -n "${E007_BUNDLE:-}" ]]; then
    export E007_TRAIN_MANIFEST="$E007_DATASET_MANIFEST"
  fi
  CUDA_VISIBLE_DEVICES="$E007_FREE_GPU_UUID" "$E007_PY" bench.py \
    --verbosity DEBUG --model llava --model_args "arm=$arm" --tasks "$task" \
    --batch_size 1 --num_fewshot 0 --seed 42 --log_samples --output_path "$attempt" "$@"
)

score_eval() {
  CUDA_VISIBLE_DEVICES="" "$E007_PY" score.py "$@"
}
```

### 首轮 OCRBench 冒烟

`--limit 3` 仅用于已冻结原生前缀 ID `0,1,2`，核实输入、槽数、掩码及适配器调用路径。先看五臂验收，再决定执行全量。

```bash
for arm in vanilla-576 f256-direct f64-direct f256-direct-scaled f64-direct-scaled; do
  attempt="$E007_RUN/smoke/$arm/ocrbench"
  run_eval "$arm" ocrbench "$attempt" --limit 3 || exit
  score_eval verify --attempt "$attempt" --expected-count 3 || exit
done
```

### 首轮 OCRBench 全量与配对

```bash
for arm in vanilla-576 f256-direct f64-direct f256-direct-scaled f64-direct-scaled; do
  case "$arm" in
    *-scaled) scope=probe ;;
    *) scope=full ;;
  esac
  attempt="$E007_RUN/$scope/$arm/ocrbench"
  run_eval "$arm" ocrbench "$attempt" || exit
  score_eval verify --attempt "$attempt" || exit
done

for budget in 64 256; do
  score_eval pair --task ocrbench \
    --reference "$E007_RUN/full/vanilla-576/ocrbench" \
    --candidate "$E007_RUN/full/f${budget}-direct/ocrbench" \
    --output "$E007_RUN/paired/direct/f$budget/ocrbench" || exit
  score_eval pair --task ocrbench \
    --reference "$E007_RUN/full/f${budget}-direct/ocrbench" \
    --candidate "$E007_RUN/probe/f${budget}-direct-scaled/ocrbench" \
    --output "$E007_RUN/paired/scaling/f$budget/ocrbench" || exit
done
```

### 后续标准臂冒烟

训练重载通过后，冒烟覆盖新增的任务与产物，使用每个任务相同的预冻结前缀。首轮已验收的 OCRBench 标准臂沿用原记录。

```bash
for task in ocrbench gqa; do
  for arm in vanilla-576 f64-direct f256-direct f64-adapted f256-adapted; do
    case "$task:$arm" in
      ocrbench:vanilla-576|ocrbench:f64-direct|ocrbench:f256-direct) continue ;;
    esac
    attempt="$E007_RUN/smoke/$arm/$task"
    run_eval "$arm" "$task" "$attempt" --limit 3 || exit
    score_eval verify --attempt "$attempt" --expected-count 3 || exit
  done
done
```

### 后续两库全量与恢复诊断

先验收新增臂的冒烟。全量阶段通过 `verify` 复用首轮三个 OCRBench 标准臂，新增七个标准评测单元。复用须匹配冻结的权重、任务、生成、预处理和追踪签名，验收证据指向首轮原 attempt。

```bash
for task in ocrbench gqa; do
  for arm in vanilla-576 f64-direct f256-direct f64-adapted f256-adapted; do
    attempt="$E007_RUN/full/$arm/$task"
    case "$task:$arm" in
      ocrbench:vanilla-576|ocrbench:f64-direct|ocrbench:f256-direct)
        score_eval verify --attempt "$attempt" || exit
        continue ;;
    esac
    run_eval "$arm" "$task" "$attempt" || exit
    score_eval verify --attempt "$attempt" || exit
  done
  for budget in 64 256; do
    score_eval recovery --task "$task" \
      --dense-reference "$E007_RUN/full/vanilla-576/$task" \
      --reference "$E007_RUN/full/f${budget}-direct/$task" \
      --candidate "$E007_RUN/full/f${budget}-adapted/$task" \
      --subset-manifest "$E007_SUBSET_MANIFEST" \
      --output "$E007_RUN/paired/f$budget/$task" || exit
  done
done
```

| 入口 | 仓外产物及验收 |
| --- | --- |
| `bench.py` | `--output_path` 下保存 `e007.json`、原生结果与样本、`trace.jsonl`。每次运行另保留命令、环境与日志，配置或 Run 记录可追踪实际模型、bundle、任务、预处理、量化设备、生成及样本身份。 |
| `score.py verify` | 核对数据、臂、运行范围、原生评分及追踪，按上游公式核对总分与逐题分一致，通过后原子写入 `acceptance.json`。冒烟核对确切前缀；未指定 `--expected-count` 时按此任务全量验证。 |
| `score.py pair` | 从两份已验收 attempt 读取配对题，在 `paired/direct/f{64,256}/ocrbench` 保存标准压缩比较，在 `paired/scaling/f{64,256}/ocrbench` 保存探针比较。 |
| `score.py recovery` | 从三份已验收 attempt 读取全量及冻结子集，绑定原始证据哈希，在 `paired/f{64,256}/<task>` 保存逐题结果、净恢复率、配对区间与覆盖。 |

重试沿用逻辑 Run ID，在同一臂和任务下另建独立 attempt，保留失败日志、峰值显存和故障阶段。说明重试采用的设备和配置，禁止覆盖已存结果。评分器更改登记为关联冻结预测及父 Run 的 score-only Run。[复现与产物协议](../../../../../protocols/reproducibility.md)

## 静态状态

| 核查项 | 当前状态 |
| --- | --- |
| 原生加载、Fourier 插点、评测和逐题追踪 | `core-path-verified`（上游及 E002 关键路径静态已查）。E007 共用加载器、重载探针和评测入口的实际运行均待验收；`score.py` 已编写，原生输出联调待验。 |
| 已锁模型、数据与 scorer | `requirements-listed`；所需文件、版本、任务入口已列，gpu39 的实际资产、环境和资源就绪情况待核。 |
| E007 执行里程碑 / 最近一次结果 | `not-run` / `n/a`；E002 历史结果支持复用评测接入，13B 单卡质量、显存和 bundle 重载仍需本实验实测。 |
