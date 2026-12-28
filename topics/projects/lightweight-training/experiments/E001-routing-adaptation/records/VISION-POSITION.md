# Z5 · 只反射视觉塔指定块的旋转位置

2026-12-28，gpu41，Tier 3 CPU 准备。 [配置](../configs/z5-smoke.json) · [读取器](../lt/vision_position.py) · [测试](../tests/test_vision_position.py) · [原宿主](../lt/host.py) · [X2 像素镜像](PIXEL-AUDIT.md) · [Z2 分块](TILE-AUDIT.md)

## 假设与范围

**primary-paper**　Cui 等，*Where Do Vision-Language Models Get Left and Right? Position-Code Counterfactuals in Qwen2.5-VL, Qwen3-VL and InternVL3*，arXiv:2611.14060v1，2026-11-10 预印本，2026-12-28 查阅。[§3.2，PDF 与印刷页 4–5](https://arxiv.org/pdf/2611.14060v1#page=4) 描述在合并排序前反射视觉塔 patch 坐标，固定像素并分层干预。[§4.4，PDF 与印刷页 10](https://arxiv.org/pdf/2611.14060v1#page=10) 的 Qwen2.5-VL-7B 左右关系实验中，327 道原图与真镜像均答对的题目上，宽度坐标反射后的回答翻转率为全局四块 95.4%、窗口 28 块 6.7%、全部块 95.4%。该比例来自经过筛选的关系判断题。E001 在两图、缺陷定位、含无缺陷选项及视觉token 压缩条件下进行独立诊断。

**workspace-inference**　Z2 分块改变了跨块注意力范围和局部坐标，两个因素都可能影响定位。Z5 保持整图、窗口边界和参考输入，逐轴比较四个全局块、28 个窗口块和全部块。优先在原选点、原 map、原视觉token 位置和传入顺序固定时只换待检视觉内容。真实缺陷位置随原像素保持不变。可对照 X2 的真像素镜像响应，同时比较同轴和另轴，并检查原来答错、正常及不可见工件是否也跟随。若全局块的同轴响应接近全部块且大于窗口块，支持全局块的旋转位置对该读数有较大影响。该对照无法确定信息最早写入哪一层，也无法分辨最后一个块和其余全局块。重新计算 wide 选点或偏离场时需要分开解释。

## 原位干预

- 固定宿主为 Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5`，PyTorch 2.4.1+cu121，Transformers 4.49.0，BF16 SDPA。实际安装文件 `transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py` 的 SHA-256 为 `076a9b98955abe003ad90f9240372996bbc72d9f24e303346f23b77735106cd7`。定位符为 `Qwen2_5_VisionTransformerPretrainedModel.rot_pos_emb/get_window_index/forward`、`Qwen2_5_VLVisionBlock.forward`、`Qwen2_5_VLVisionSdpaAttention.forward` 及 `apply_rotary_pos_emb_vision`。
- 沿用 `Host.rgb`、`Host.visual`、原处理器和权重。448² 单图经过视觉塔时含 32×32 个 14² patch。先按 2×2 子块和 112² 窗口重新排列，原宿主给各块同一份 1024×80 的 cos、sin。将窗口序号和 2×2 内部偏移还原为每个 patch 的原坐标 (y,x)，H 对应 (y,31−x)，V 对应 (31−y,x)。只从镜像坐标收集原 cos、sin 供指定块使用。镜像也覆盖 2×2 内部偏移，不能简单反转 16×16 的合并网格。
- 仅在单独准备进程的一次视觉前向期间，`_Patch.run` 用实例前置钩子读取实际像素张量、观察 32 个块收到的关键字参数。仅选中的块获得替换的位置对。原输入张量、注意力计算、全图和窗口分段、合并顺序都保留。句柄由 `ExitStack` 逐个登记释放，注册失败或前向异常后仍能清理。没有类级修改，评测不挂钩。
- 每次预计算独立构造 32² 网格，先改坐标，再做 2×2 和窗口重排，要求得到的原始与干预 cos、sin 分别和实际使用值逐元素、逐类型相同。检查全局注意力界限为 0 和 1024，窗口为 0 到 1024 步长 64。第 16 块输出取自零起编号 15 之后，`Host.visual` 反转窗口排列一次，最终 merger 已自行恢复原始网格。`h16` 形状为 [256,4,1280]，`z` 为 [256,3584]。
- 真实参考始终为首张同机位正常图，只读其原始缓存。该模块不调用语言端坐标生成和打包。若下游改选点，M-RoPE 的取值集合也可能随所选格点变化，固定选点对照需要逐题核对实际位置摘要。

| 计划 | 作用 | 原缓存与额外成本 |
|---|---|---|
| identity | 评测常规对照，完全不挂钩 | 每件原图及参考共 2 次读取 |
| zero | 准备阶段所有块传入恒等重排的位置对，核对与原缓存逐字节相同 | 每件 2 次读取及 1 次重算，零写入 |
| global_h、global_v | 仅零起编号 7、15、23、31 的块 | 每件 2 次原缓存读取，加一次变换缓存命中或重算 |
| window_h、window_v | 其余 28 块 | 同上 |
| all_h、all_v | 全部 32 块 | 同上 |

## 接入与缓存

`validate(c)` 接受 dev1 前 8 件预检或 dev1、dev2 全量准备，评测使用两组原题四问、同机位单参考、448²、层 16、参考 16 个视觉token、待检 K16 或 K64。使用 `VisionPositionHost(host,c["vision_position"],prepare=c["action"]=="prepare")` 包装实例。沿用 `worker.prepare` 及评测的 `host.images(row,[0],must_hit=True)`。返回的 `Routes` 以变换待检图为 `.q`，`.native` 提供原图的独立 `Routes`，两者共享 `.refs[0]`。下游可独立取 `.native.route("wide",64)` 产生的原索引、`.native.wide` 的原全场和 `.q["z"]` 的变换内容。默认在变换对上调用 `.route` 将重新选点。

`preprocess.json` 中 `host.trace(row)` 描述两种待检图及参考的身份、缓存键、轴和块。实际读取后 `vision_trace.json` 中 `host.position_trace` 逐件给出原待检、参考与变换待检的特征 SHA-256、缓存状态和塔内记录。塔内记录含 RGB、实际 BF16 像素张量、两套位置的 cos 与 sin、实际经过的块、替换的块、注意力边界和直接复算标志。identity 的 tower 为空。变换评测每件命中 3 次，`position_calls` 和写入都应为零。

原缓存键与路径保持原样。变换缓存独占 `$LT_ROOT/cache/vision-448/vision-position-v1/<id>.pt`，在原键上加入版本、计划、轴、块、网格、窗口、重排摘要和安装源码摘要。以同目录临时文件和硬链接发布，竞争时核对现有内容。评测缺失即拒绝，预检前 8 件可在全量准备中直接重用。zero 不发布。**estimate**　单份 BF16 张量净大小 2×(256×3584 + 256×4×1280) = 4,456,448 字节，384 件六套共 9.5625 GiB，另有元数据和序列化开销。准备前 `df -h /home` 显示 299 GiB 可用，`free -h` 报告内存可用 348 GiB。未在 CPU 任务写入正式变换缓存。

## CPU 复验

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
LT_Z5_REPLAY=1 timeout 1450 taskset -c 20-23 "$LT_PY" -B -m unittest discover -s tests -p 'test_vision_position.py' -v
```

**local-measurement**　上述命令在 gpu41 的 CPU 20–23 上通过 8 项测试。使用实际处理器、已安装的视觉塔 forward、视觉 RoPE 和 Q/K 旋转函数。以无权重观察模块替代完整注意力和 MLP，核对各块实际收到的位置、像素排列、两轴互斥、恒等重算和同一实例抛错后恢复。另在临时目录验证变换缓存复用、原缓存不变、重复发布与篡改拒绝。真实图像的只读测试比较已登记 [X5-000](../results/runs/20261228T015049Z-gpu41-4203accbf9284b9486a79d5549665570.json) 的 384 张待检和 118 张独立参考，原始视觉token 与参考池化摘要全部一致，768 次命中、零前向、零写入。原图 `position_trace` 按 `json.dumps(...,sort_keys=True)` 的 SHA-256 为 `abc1ccc0cae90cd51bc70e109b98918382b651b9ba184c0547fa7ae68e339cad`。完整 GPU 权重的零干预重放、变换缓存和下游评分在本次 CPU 验证范围内为 `unverified`。

| 路径 | SHA-256 |
|---|---|
| configs/z5-smoke.json | `c8059b00d02aef9301f2ebc7b47ea7a2ebda7d14a98022e5b359c9e1726b9565` |
| lt/vision_position.py | `4ff50d4794447d5d8f6629ce1f0b6615575db3f14ac21364f8bf769de56f96f3` |
| tests/test_vision_position.py | `79ae001d8b0a001644a30b8dd1d51b26c67e6cffad39504f5c0e7d3f9446dbf4` |
| lt/host.py | `89a41af7800ed88d7cbb5b14749cf7c77fe789ee1c4259fbce7be88e56e6de8f` |
| lt/pixel_mirror.py | `1579f4857451d91dc22f8d692cc1153b3605bd2207569b7a9fc259ccce71768c` |
| lt/resolution.py | `720c5321b08b515a09838a9742885a20b8bb9403bcc9789229bf3d7fe74c941f` |

## 读取路径

2026-12-28 · [双路构造](../lt/vision_position_slots.py)和[测试](../tests/test_vision_position_slots.py)。每个变换包含两条路径。vp_fixed 按原图 wide 在相同网格上选 64 个待检视觉token，读出原图 map，最后只替换选中位置的视觉塔输出。vp_active 从同一变换图同时重算选点、map 和实际输入向量。两者共用未变正常参考。两条 identity 都须与 Z2-WW 对上；其余改变需先排除身份路径漂移。合成 CPU 测试在有无 map、16 与 64 下核对固定与活动输入、身份路径和错误配置拒绝，三项通过，复验命令和日志见[角色核对](CONTROL-SCORE.md)。正式统计口径见[评分说明](VISION-POSITION-AUDIT.md)。

## Z5 视觉塔 GPU 预检

2026-12-28 · gpu41 · local-measurement，7 项通过。按 [Z5-smoke](../configs/z5-smoke.json) 顺序，7 份 evidence.json 的 SHA-256 十六进制串直接相连再摘要为 `d0541fe34f302843484bf3e7b138e304ee4bfa1adea63981a877d893b46446ea`。逐项核对 images.jsonl、vision_trace.json 和 preprocess.json。8 件各 7 种前向的像素摘要、原位置、张量边界、原待检及参考特征摘要相同。每次可见 32 块，变更块恰等于计划列表。零变更时位置和 h16、z 都完全一致，无新增缓存。6 组变更时两个特征各 8 件均变化，写入 48 份缓存。这一结果只证明干预生效，未判断定位变化。下步按 [Z5-cache](../configs/z5-cache.json) 复用并补全开发缓存。

## Z5 六种非恒等位置的完整视觉缓存

2026-12-28 · gpu41，local-measurement。按[配置](../configs/z5-cache.json)次序六份 evidence.json 的 SHA-256 十六进制串直接相连再摘要为 `c95cc5345d7fa2ae34a5104d0c10ce6f52e7b6745154fdbb9b6fff6873347c12`。每份 384 件逐件核对预处理、视觉塔跟踪与图像摘要，8 次变换命中和预检逐项相等，376 次重新编码写缓存，原图与参考各命中 384 次。跨方向和层组的原图、原始旋转位置、像素、序列长度与参考一致。逐图核验改动层和非恒等旋转，2,304 份改动后的待检 z 摘要互异。继续 [MLP](../configs/z5-m512.json) 与 [map](../configs/z5-e1_map.json) 的固定和重选路径。
