# 更换正常参考的独立清单

**范围**　只替换 dev1、dev2 的正常参考，保留原请求顺序、工件、视角、待检图、题干、选项、正确语义、正确字母和问题 ID。每组仍为 192 件、768 问。以下为 gpu41 CPU 制题和核验结果（local-measurement）。四份草稿均未替换原清单，未在本次核验中训练或调用视觉语言模型。

## 使用与比较

令 A、B 为 seed 42 下第一、第二件正常工件的同机位照片，C、D 为 seed 2027 下的对应照片。新清单版本为 `lt-reference-v1`，`seed` 是支持抽样种子，`question_seed=42` 保留母题种子。支持逆序清单沿用原抽样并写 `support_order=reversed`。支持字段的四份有序列表保持一致，分别是工件 ID、视角 ID、图像 URI 和原文件 SHA-256。

| 面板 | 第一个槽位 | 前两个槽位 | 主要读数 |
| --- | --- | --- | --- |
| 原 dev1 / dev2 | A | A+B | 原始基线与加一张不同参考 |
| dev1_refswap / dev2_refswap | B | B+A | 只换成第二张，或在同一组图上交换呈现顺序 |
| dev1_ref2027 / dev2_ref2027 | C | C+D | 按独立种子重抽一组参考 |

- 单张用 `slots=[0]`、`ref_k=[16]`，两张用 `slots=[0,1]`、`ref_k=[8,8]`。保持查询预算及总参考预算不变。两张参考各池化到 2×4，单张为 4×4。总视觉token 数相同，提示中图像标记、文本长度与参考位置仍会变化。A+B 与 A 比较会同时改变图像内容、单张池化分辨率和输入格式。
- 同一请求的 qid 跨不同支持清单复用。同一个 Run 内不要合并多个版本的同一开发组。可合并相同版本的 dev1 和 dev2，分组计分。使用对应清单和真实 shot 数校验预测。新参考若尚未进缓存，须按相同图像口径准备，不得退回原图代替。
- 锁定权重、路由、预算、模板和评分器。主结果分开报告 A、B、A+B、B+A、C、C+D，保留每组全分母，另列 A 与 C 确实不同的子集及两组正常参考完全不相交的子集。按工件配对报告原正确保留、新增正确、丢失正确、可见召回、正常与不可见误报、可见定位及去除无缺陷后的象限排序。两个种子各自给分，不能逐题挑图、按开发结果挑种子、混用支持或将重复查询当成新增样本。
- A+B 与 B+A 的参考集合完全相同。现有 wide 和 global 分别在每个位置取两张支持的最小偏离，理论上与顺序无关。实测应核对查询选点、支持槽位对调、M-RoPE 及权重。若查询选点也变化，先检查匹配、并列和数值差异，再解释顺序效应。

## 身份、抽样与重合

通过旧角色索引只取 24 种已见产品的 bank，另按训练角色核实训练参考图的 RGB 摘要。每产品 32 个 bank 工件，合计 768 件。每件 C1 至 C5 五个机位齐全且采集时间一致，工件和视角官方标记均为 OK，明确正常、无掩码，无文件名冲突标记。按 SHA-256 的 UTF-8 输入 `{seed}/{category}/{group_id}` 从小到大选前两件，每个产品跨机位、题型和两个开发组固定，取其同机位照片。原 seed 42 的全部支持与母清单一致。2027 不排斥旧工件，也不按图片内容选图。

| 原槽位 | 新槽位 | 同一参考工件的产品 |
| --- | --- | --- |
| A | C | end_cap、woodstick |
| A | D | pcb、tape |
| B | C | fire_hood、sim_card_set、vcpill |
| B | D | 无 |

两次抽样的 48 件中重合 7 件，17 个产品前两件完全不同。并集 89 件对应 445 张照片，两组开发请求合用到 439 张。以下按具体查询工件计数，照片数是在单个开发组内跨请求去重。换序时 A 与 B 在所有请求上均不相同，A+B 与 B+A 两张都共享。

| 组别 | 单张 / 两张去重照片 | A=C | A≠C | 两组共享一张 | 两组全异 |
| --- | --- | --- | --- | --- | --- |
| dev1 | 95 / 190 | 16 | 176 | 56 | 136 |
| dev2 | 100 / 200 | 16 | 176 | 53 | 139 |

跨机位每个产品单种子共可用五张或十张照片。这里的 1-shot、2-shot 均按单次请求定义，同一参考图在不同工件和题型之间重复使用。两个种子的结果存在工件、产品和参考重合，不宜当作两次独立样本。

## 补充格式对照建议

可另设 A+A，仅用一张不同的正常照片，在两个槽位分别给相同图片的 8 个视觉token，固定查询预算，与 A+B 共用双图提示。A+A 对 A 检查重复、池化和多槽格式的合并影响，A+B 对 A+A 检查在同一格式下引入第二张不同正常参考的影响。若要进一步隔离读图效果，还需锁定查询选点与附加特征。合成 CPU 检查覆盖重复 A 与单 A 的 wide、global 选点，不能替代真实输入的验证。该建议未生成清单，正式 2-shot 校验要求两张不同照片，重复图如实施须标为一个独立参考、两个槽位并单设审计。

## 图像隔离与近重

- 核对 warm、tune、route、pair_train、[A2 的新增训练件](TRAIN-EXTENSION.md)、两开发组、训练参考和上面 445 张 bank 参考，共 6,829 张不同照片。训练与开发查询、训练支持和 bank 按工件隔离。原文件 SHA-256 和带尺寸 RGB SHA-256 逐张吻合，未见不同视角重复。沿用[原数据核验](DATA.md)的全 bank 与 MMAD 原文件摘要比对，未重读 MMAD。本次只取既有 Fourier 文件和像素摘要复核 bank 照片。
- 至少一端为选中 bank 图片的同产品不同工件共 121,760 对。Pillow BOX 96² 灰度缩图最低 RMSE 为 2.727/255。4 对在 3/255 以内，均来自 terminalblock，另一端为 pair_train 和 A2 新增查询各两张。OpenCV 面积插值复核最低 2.692/255，高于原定 1.5/255 合并线。
- 其中 A2 新增 `terminalblock/NG/AK/S0108` 的 C3 与种子 2027 的 `terminalblock/OK/S0491` 的 C3 出现 63 位灰度感知哈希相同。两图采集日期、工件 ID、文件与解码摘要均不同。OpenCV 缩图 RMSE 为 2.750/255，原尺寸 RGB RMSE 为 5.653/255，78.25% 像素至少一个通道有变化，4.01% 像素至少一个通道差超过 10。该例列作近重风险，未按此筛选或替换参考。以上核验不能排除背景、工艺或拍摄条件相关性。

## 重放与证据

gpu41 工作树基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加未提交增量。[实现](../lt/reference_panels.py)、[测试](../tests/test_reference_panels.py)。归档 `/home/zengzx/vtc-runs/lightweight-training/E001-routing-adaptation/scores/reference-v1/`。脚本依赖同时冻结的 A2 训练草稿用于交叉排重。命令在 E001 目录执行，默认在已有目录逐字节检查，也可给三条脚本命令传同一新 `--archive reference-v1-<后缀>`。

```bash
source env.sh
timeout 300 taskset -c 8-13 "$LT_PY" -B -u -m lt.reference_panels generate
timeout 1500 taskset -c 8-13 "$LT_PY" -B -u -m lt.reference_panels screen
timeout 300 taskset -c 8-13 "$HOME/vtc-envs/block-local-official/bifocal/bin/python" \
    -B -u -m lt.reference_panels review
timeout 300 taskset -c 8-13 "$LT_PY" -B -m unittest discover -s tests -p test_reference_panels.py -v
```

| 相对归档路径 | SHA-256 |
| --- | --- |
| draft/dev1_refswap.jsonl | `aa4a020563617198f7ae91ca42fb3af6c9a308140138c5c9e68cadbea01279bb` |
| draft/dev2_refswap.jsonl | `6f5bd6f53388215e43ca8a4aa204387a69a2bce93ef071e2a37b6669a6e14845` |
| draft/dev1_ref2027.jsonl | `82047858ed21bde2a95b6276ad41e99d63ad29a9b12e3db122f719569e314945` |
| draft/dev2_ref2027.jsonl | `73fd36f7e83a27565210916e1a584c996049844a06a84be256484fab40bcde97` |
| generate.json | `c7877d54bc8a6f5006fd9b902405c5f0a886d38909e35813845164c3786af4ff` |
| screen.json | `01bb66577ecd413aea596cc8606cc98b732489c029ae6bf616455eb83d66c403` |
| review.json | `bc9d66fd0839e1c3207c309829e4e6888dff7fb58b8a7d18a2d29bcf057fcdad` |

- `count.log`、`preflight.log` 和 `generate.log` 为初查与生成。首次 `screen.log` 因母清单只有训练支持原文件摘要、缺少其 RGB 摘要而停止。`missing-rgb.log` 确认缺少 240 张，改从锁定目录的训练角色读出对应 RGB 摘要。`generate-final.log` 的两种 Python 哈希种子重放四份清单逐字节一致，1-shot 与 2-shot 均通过评分器读取。初版 `generate-initial.json` 与最终摘要仅源码哈希不同。
- `screen-final.log`、`review.log` 和 `collisions.log` 分别记录像素筛查、近重复核与感知哈希碰撞的原图比较。`check.log` 对照母清单题目和支持映射。`20261227T222417Z.tests.log` 六项测试通过。本次为制题者自查。
