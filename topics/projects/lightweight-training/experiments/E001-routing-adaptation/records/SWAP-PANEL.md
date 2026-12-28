# O5 固定题面的实图配对

2026-12-28，gpu41，Tier 3 CPU。以下计数均为 local-measurement。仅用[已锁定清单](DATA.md)中已开放的 dev1、dev2、dev3a。未读 dev3b、封存数据、预测或图像，未修改正式清单或运行模型。本次继承原图文件与像素锁并核对清单内摘要，不重复解码。

## 输入与问题

在 [swap_panel.py](../lt/swap_panel.py) 中先锁原文件摘要、角色和题目语义。保留全部 581 件原顺序、图像、元数据、支持字段及两张正常参考的身份。推理按原 per-camera、seed 42 的第一张正常参考，合计 24 件参考的 118 张照片。每次 B1 单独送出一道题，正常参考与待检各一张。仅将原始英文题干、统一菜单和原应答要求送给模型，不能传入来源、真值、遮罩或身份。每张待检图各问 vis、type、loc，先后两序独立请求，无绑定。每序各字段在整个清单中只有一份题面。

| 字段 | 正序语义，字母从 A 开始 | 全倒序时保持原位 |
|---|---|---|
| vis | Yes, No | 无 |
| type | AK, BX, CH, HS, 无可见缺陷, PS, QS, YW, ZW | E 为无可见缺陷 |
| loc | 左上、右上、无可见缺陷、左下、右下 | C 为无可见缺陷 |

实际英文见归档 `summary.json` 的 `prompts`，由 [score_io.NAMES](../lt/score_io.py) 取完整英文。倒序后重新渲染字母，正确位置满足两序从零计的索引之和等于选项数减一。可见缺陷的类型和象限字母必变。否定项位于奇数长度菜单中央，**两序都选否定仍可能受固定字母偏好影响**。建议另报可见件具体选项排序与实际首选，按两序分别报与同时正确计数，禁止事后按图挑顺序。

`version="lt-swap-v1"`，增加 `source_panel` 和 `option_order`（forward 或 reverse）。`questions` 按上述三问顺序，保留 `parent_question_id` 与语义真值。新 ID 为 [data_build.key](../lt/data_build.py) 对版本、含 o5 前缀且不含扩展名的清单名、原 view_id 及字段求稳定摘要。共 1,743 个原单问和 3,486 个唯一新 ID。两序重复观测的统计单位仍是工件。

## 可配对范围

按同产品、机位、第一张参考和逐字相同题面，枚举真值不同的无序图对。vis 按可见与非可见配，类型与位置限两图均可见。后两列再限定另一属性相同。各序有完全相同的工件对。下表仅描述可用对数，未比较模型。

| 清单 | 正常 / 可见 / 不可见 | vis | type | loc | 同位置异类型 | 同类型异位置 |
|---|---|---:|---:|---:|---:|---:|
| dev1 | 48 / 96 / 48 | 69 | 18 | 17 | 7 | 6 |
| dev2 | 48 / 96 / 48 | 73 | 18 | 16 | 6 | 4 |
| dev3a | 46 / 107 / 44 | 149 | 76 | 67 | 28 | 19 |
| 含跨清单对 | 142 / 299 / 140 | 775 | 278 | 255 | 95 | 72 |

含跨清单对时，vis、type、loc 分别覆盖 540、230、231 个不同工件。多个对可能共享工件，不得将各对视为独立样本。另列原面板内的配对可检查跨清单构成差异。相同语义常数无法同时答对一对中两张图，答对仍可能使用背景、光照等线索。不能据此证明利用了缺陷区域或具有新产品泛化能力。

## 核验入口与重放

归档为 GPU41 的 `$LT_ROOT/scores/swap-panel-v1/`，六份清单在 `draft/`。`summary.json` 的 SHA-256 为 `2a047c25b8c955823573b543db4908787a7ffcba672bb546d7a68e73af1d2d60`，其中 `inputs`、`outputs`、`sources` 分别锁定来源、生成物和模块。清单字节摘要亦在 `lt.swap_panel.OUTPUTS`。独立发布前可调用 `verify(root/"manifests", root/"scores/swap-panel-v1/draft")`，发布后可将第二个路径也设为正式目录。该函数只校验这六份与三份母清单，不执行发布。

| 清单 | SHA-256 |
|---|---|
| o5_dev1.jsonl | `eb2502d6cb4feb2c603526890befb142b196b326d8caa464e566fbc560cc5026` |
| o5_dev1_rev.jsonl | `eac081030d24af9de8b149c0efcae81c8808234d6c2cc7fa505f16c747296ed9` |
| o5_dev2.jsonl | `bfcddf1b88300a2cac55073274f8c611ad8a35b98c29108f1e11f21b68b6213d` |
| o5_dev2_rev.jsonl | `5fb0c122fff62ddc1ea3422399dcfb30e87490c539011cd933b5b81bb1757965` |
| o5_dev3a.jsonl | `2d9c6e9e6efd70a0b68570d84fc639d0f4e5985425add375d1f6e5bfd2c46fc3` |
| o5_dev3a_rev.jsonl | `a8a1fb27f14fad292114e413cb7fea0eed0a8d5c636db3df92964536939e5d9d` |

在 E001 目录按以下命令生成新的隔离草稿。自查日志为 `preflight.log`、`build.log`、`test.log`、`replay.log`、`check-input.log` 和 `check.log`。[四项测试](../tests/test_swap_panel.py)通过。使用 PYTHONHASHSEED=11 在旁目录 `swap-panel-v1-replay` 重放，六份 JSONL 及汇总逐字节一致。配对枚举复用 [exposure_audit.matched](../lt/exposure_audit.py)。

```bash
source env.sh
a="$LT_ROOT/scores/swap-panel-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$a"
export TMPDIR="$a"
timeout 120 taskset -c 8-11 "$LT_PY" -B -u -m lt.swap_panel --out "$a" >"$a/build.log" 2>&1
timeout 120 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests \
    -p test_swap_panel.py -v >"$a/test.log" 2>&1
```

## 运行目录核验

[swap_release](../lt/swap_release.py) 复验所有题号与题面，核对现有清单及父项后发布到 GPU41 本次运行目录。命令 `"$LT_PY" -B -m lt.swap_release`，证据 `$LT_ROOT/logs/o5-release-1.log`。部署只取首张参考。原序和反序共享无缺陷选项的字母位置，报警方面仍需对照校准及位移。
