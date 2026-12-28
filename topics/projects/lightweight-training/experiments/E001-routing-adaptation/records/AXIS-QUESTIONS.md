# DScale7 · 等量三问下的半幅定位和原题改写

2026-12-28 · gpu41 · Tier 3 · [预注册](AXIS-EVAL.md) · [训练配置](../configs/axis-fork.json) · [题面与真值](../lt/axis_questions.py) · [训练和审计](../lt/axis_fork.py) · [共用训练循环](../lt/view_fork.py)

**四臂均沿用原图、原路由和原参考。** 每张图仍答三题。左右、上下两个问题的真值都可以由已见的主象限推得，新增标注为零。以下数据为 train 清单、原序训练记录和本地分词器的 CPU 核验（local-measurement）。曝光量按计划重建，新后缀的实际训练状态须另查注册记录。本检查没有启动 GPU、选步或评测。

## 题面与真值

按 [data_build.labels 与 mask_counts](../lt/data_build.py) 的左上、右上、左下、右下顺序，逐图核对掩码总量与标签。1,152 张可见图的主象限至少占缺陷面积的 60%，该象限所在的水平半幅和垂直半幅各自必然超过 50%。独立按两侧像素和复核这个严格多数。576 张正常图和 576 张同件异常但本图不可见的图均无本视角掩码，两轴都答 No visible defect。此推导限于原训练池，不能用于没有多数保证的样本。

|题目|英文题干|可选项|
|---|---|---|
|左右|Which half of the inspection image, left or right, contains more than half of the visible defect area, if any?|Left half、Right half、No visible defect|
|上下|Which half of the inspection image, upper or lower, contains more than half of the visible defect area, if any?|Upper half、Lower half、No visible defect|
|改写可见性|Does the inspection image show a visible defect?|原题 Yes、No 及逐图顺序|
|改写象限|Which quadrant of the inspection image contains most of the visible defect area, if any?|原题四象限和无可见缺陷及逐图顺序|

沿用原指令 “Answer with one option letter only.”。每问单独使用同一对图和自身题面。模型输入不含文件名、题号、掩码、答案、真值类别或另外两问。新题号按种子 42、版本 DScale7-v1、view_id 和真实任务生成。未替换的问题保留原题号与全部内容。训练字段 vis、type、loc 仅指定原来三个位置，实际任务由候选记录中的 semantic_field 指定。

## 顺序、菜单和答案

设计函数只接收长度和窗口大小。用种子 42、版本、用途和原定曝光位置的 SHA-256 排序，每 96 步每条路由各 256 件，其中 128 件先问左右，128 件先问上下。第二轴为另一方向。每个位置和方向另行按位置哈希排序，将三选项的六种排列轮流分配，路由间起点相差两位。每个窗口、路由、位置、方向内每种排列出现 21 或 22 次，跨路由合并后各 64 次。各臂相同图的第一轴或第二轴逐字相同。两种单轴替换臂里，每个方向每种排列均出现 192 次，双轴臂各 384 次。每个排列均出现三种语义答案。未根据答案反调菜单。

|臂|方向|左 / 右 / 无，或上 / 下 / 无|正确字母 A / B / C|六种菜单内无可见缺陷的最少至最多次数|
|---|---|---|---|---|
|coarse_first|左右|279 / 291 / 582|391 / 362 / 399|92–101|
|coarse_first|上下|300 / 282 / 570|389 / 393 / 370|86–105|
|coarse_last|左右|288 / 294 / 570|396 / 368 / 388|84–108|
|coarse_last|上下|319 / 251 / 582|379 / 371 / 402|93–100|
|factored|左右|567 / 585 / 1,152|787 / 730 / 787|180–207|
|factored|上下|619 / 533 / 1,152|768 / 764 / 772|179–205|

reword 与原三问的字母计数及选项顺序逐图相同。可见性的 A/B 为 1,144/1,160。类型的 A–I 为 248/266/258/254/262/247/259/247/263。象限的 A–E 为 462/469/443/445/485。分别有 2、2,292、120 种含菜单的题面。象限的左上、右上、左下、右下、无为 314/305/253/280/1,152。第一问改半幅后，1,533 张图的正确字母变化，第三问改半幅后有 1,863 张变化。原题和新题的选项宽度不同，不能将相同字母解释为相同语义。

## 三问曝光和混杂

用 DScale3 replay 作原三问对照。每架构先继承 3,072 张图、9,216 题，后缀重放其中 2,304 张图一次，共 6,912 题次。下表前三列增量相对继承部分。题面字符串包括选项，按字符串全局去重。题号按图与实际问法区分，语义按图与任务区分。每臂完整轨迹均为 5,376 件次、16,128 题次，独立工件仍为 3,072 件。

|臂和题序|新增题干 / 题面字符串|新增题号|新增图与任务组合|完整题号 / 语义数|后缀每件三问长度|后缀未补齐总长度|
|---|---|---:|---:|---|---|---:|
|replay，可见性、类型、象限|0 / 0|0|0|9,216 / 9,216|136、177、157|1,082,880|
|coarse_first，第一轴、类型、象限|2 / 12|2,304|2,304|11,520 / 11,520|159、177、157|1,135,872|
|coarse_last，可见性、类型、第二轴|2 / 12|2,304|2,304|11,520 / 11,520|136、177、159|1,087,488|
|factored，第一轴、类型、第二轴|2 / 12|4,608|4,608|13,824 / 13,824|159、177、159|1,140,480|
|reword，改写可见性、类型、改写象限|2 / 122|4,608|0|13,824 / 9,216|136、177、162|1,094,400|

每问含 64 个待检视觉token 和 16 个参考视觉token，后缀累计 442,368 和 110,592 个。按每件三个请求补至最长题的长度，每臂后缀都是 1,223,424 个位置。分词器逐题核对追加每个选项字母只有一个新 token。CPU 重建时用原序日志的视觉槽和新题实测长度。新训练时仍须逐件重新核对视觉槽。

**workspace-inference**　factored 与 reword 的两问都换了题干，候选数分别为 3/9/3 和 2/9/5，半幅题同时要求识别无可见缺陷。两轴同时正确才可还原象限。coarse_first 保留完整象限并重复其中一个方向，coarse_last 只重复一个位置方向。三问平均 CE 的每问系数相同，梯度、类别频率、选项位置、文本长度和可恢复信息不尽相同。菜单等频也没有使正确字母严格等频。不能由这些比较单独归因于空间分解，不能将改问法计作新标签或独立工件。

## 锁与验收

见 [PLAN](../PLAN.md) 的模型与数据版本及 [DScale4 父运行和快照](VIEW-FORK.md#每个作业如何锁定输入)。两个架构沿用各自原序 384 步完整快照，恢复权重、AdamW、调度器及随机状态，学习率 0.0001，8 件一步，三问先按件平均。固定第一参考和 Global、DIV、Pool 的原序循环，新增 288 步，保留第 480、576、672 步。训练数据仅允许 a2_original_3072 和 scale_replay_2304 的原行。工作进程先做配置全字段核验，拒绝跨协议入口。完整行按原键顺序紧凑 JSONL 计算 SHA-256。

|对象|SHA-256|
|---|---|
|原序前缀|7c2b8f19c8626349275c6ccc2756e0d34f2f80576ec721fb2b87fdd9934f024a|
|重放后缀|cd73ab2a6cc753b001183fc8e5f1e64d0c1a34961a7efea594ed2b0d2c092573|
|顺序和两轴菜单|782f7103d975536ab294860081e03fa6d7544da037fe5a4803e7f00a16bbd349|
|coarse_first 变换后|401a1016d13298f61058d80d212227f7511383feb104e3b1b9589960bb98d3ad|
|coarse_last 变换后|911f199dba0d58fb641d37ddd3a402306a8d8d755ebd2e58e754709c60001d42|
|factored 变换后|0e1e6a515aa837e1d8d7492d340dd65eb43d3d808ee2af1c2693a5fdc10f61f9|
|reword 变换后|3dde258fdd2de6dc16d5cc977e6fd358f804f8230874529e6a02243a15e387d6|

每段保存 fork.json、stream.json、inputs.jsonl.gz、candidates.jsonl.gz、updates.jsonl、fork_delta.json 和快照。候选记录含槽位、语义字段、真实题号、选项语义顺序、候选 token、正确字母和下标、语义答案及题面摘要。每件与父训练同图的路由、参考、两个视觉槽的特征摘要、锚点和来源必须一致。每个未变题检查原长度，改写与轴题检查上表分词长度。登记后调用 `lt.axis_fork.audit(job)`，回溯各段收据、源码快照、恢复链、优化器二阶矩、更新量、逐件题号与损失，返回摘要、证据、更新、完整曝光和后缀曝光。SL1 计数按真实任务修正，保留原题曝光，避免把 vis 或 loc 的存储槽误计为任务。

## CPU 检查与复验

基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加工作树增量。训练配置 SHA-256 `53f82f65e87ccdec53384b375d4b55fc299ee581079eaef6b01601148effc58f`。检查时按调度默认值和实际配置合并，动态源码路径、摘要及提交以占位符代入。未调用调度、登记或外部评测。真实父状态在 CPU 核验权重、AdamW、调度器及已保存 GPU 随机状态的形状，真实 CUDA 恢复仍由训练进程验证。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=$(mktemp -d "$LT_ROOT/tmp/axis-XXXXXX")
timeout 1430 taskset -c 24-27 "$LT_PY" -B -m lt.axis_questions > "$D/inventory.json"
DSCALE7_CHECK_TRAIN=1 timeout 1430 taskset -c 24-27 "$LT_PY" -B -m unittest discover -s tests -p 'test_axis_[fq]*.py' -v > "$D/final.log" 2>&1
```

实际目录 `$LT_ROOT/tmp/axis-37XriG`。inventory.json SHA-256 `d9d9fa82f9d798094479e7b3036d48f59577eb53ad1ceb6fde89952ccc52ed72`。原 DScale4 训练文件 SHA-256 `8fa959d800c2ab97a57b7abc2e9b3e698755ae9a0d0de35725b737bbe1ca576d` 的备份为该目录下 view_fork.py。抽取共用循环后 SHA-256 `84375cec14823492680d9d56caad93e24b9947541d576da94b49e8a1f0a3568d`。使用同一 CPU 限制运行 `"$LT_PY" -B "$D/test_view.py"`，仅把原测试的合成临时目录指向该目录。DScale4 两项合成和一项八组合原始输入测试均通过，view.log SHA-256 `543e014eb3cb2ad145302ce6120802c9649991c20f8eb5b0678f5467de8c36fc`。

[题面测试](../tests/test_axis_questions.py)与[训练测试](../tests/test_axis_fork.py)共七项通过，final.log SHA-256 `4c5fb9d2152f90c5442dc370f1fc4e839208c214bd2d67c4a57214c16c803296`。覆盖真值边界、跨臂菜单逐图复用、四臂双架构的实际清单与快照、跨入口拒绝、CPU 微型模型训练及模拟收据审计。合成中断恢复与连续训练末快照逐项一致，错误恢复、跨臂恢复、错误语义、题号、候选 token、目标、长度和视觉槽均被拒绝。首次预检 preflight.log 中测试未汇总视觉变化计数导致 changed_queries 缺项，修正测试汇总后 train.log 七项通过，再加入新题长度锁和错误长度测试，最终以 final.log 为准。

|检查版本|SHA-256|
|---|---|
|lt/axis_questions.py|90202d6f0068471a1476a6b326feacdbe92592b16373f53c04bfd6b7d56ec381|
|lt/axis_fork.py|be6183e7baf21f10fc90c87c95db325e95a99d4a04dec013886ca283fc64ffe1|
|tests/test_axis_questions.py|55805b7bbdad0600fa05133ea39789d9d70b9faab5e5b48350547b79a9d0b3fb|
|tests/test_axis_fork.py|d1cfff58f528ccef28e45feb873e16e6e98301c501e3ae9e2fd2fb074cf3757d|
