# Z2 配对与缓存审计

2026-12-28，gpu41，Tier 3 本地 CPU 预检。配套 [分块方法](TILE-VIEWS.md)、[审计脚本](../lt/tile_audit.py) 和 [单测](../tests/test_tile_audit.py)。此记录只含历史对照与 CPU 核验，不含新模型读数。

## 重放契约

八个 Z2 评估目录需已登记通过。WW、WT、TW、TT 的首字母表示待检图，次字母表示正常参考。每组 m512 与 e1_map，路由顺序 wide、pool。dev1、dev2 各 192 件，B4 同件四问，448 像素、同机位首参考 16 个视觉token、待检 64 个视觉token。按配置、登记与证据摘要，复核权重哈希、原始开发题和题序、实际首 token、各选项分数、输入布局、全图 M-RoPE、处理路径和缓存命中。要求每次评估 768 次命中，零写入、零分块编码。

|WW 对照|历史记录|核对内容|
|---|---|---|
|m512 wide|[V0-m512](../results/runs/20261227T232421Z-gpu41-70017a0f48ad4a04b430154baf6ca4b1.json)|两组|
|e1_map wide|[V0-e1_map](../results/runs/20261227T232422Z-gpu41-84c6615955d741b3be48bfd9bb098a4c.json)|两组|
|m512 pool|[B1-m512](../results/runs/20261227T212737Z-gpu41-7d8bcd2e5e174828acdb0ca14c208d80.json)、[D2-m512](../results/runs/20261227T213154Z-gpu41-5943ca42cc6e445fa6a4bf53ca8383bc.json)|分别 dev1、dev2|
|e1_map pool|无同协议历史记录|核查固定 2×2 均值和组内 wide 偏离均值|

前三项各以 1,536 题比对同 ID 的原始首 token 和候选分数，逐项精确相等。失败时停止正式汇总。`replay_exact` 仅适用于这三项。输入布局和哈希漂移直接报错。

## 缓存与几何

- `cache.csv` 按真实图像视角保存原文件、缩放后 RGB、处理器张量、W/T 缓存键、z 和 h16 摘要。重新解码原图，逐字节检查 RGB 切拼，分别处理四块再拼回，与整图展平张量逐值相等。比较相同坐标与三个错误象限排列下的平均余弦，后者保留块内坐标原样。相同坐标未胜出是异常提示，重复纹理或上下文变化也可能造成。缓存只保留拼回特征，无法单凭其反证四块原始输出曾被错误排列。独立的无参数前向验证见 [TILE-VIEWS](TILE-VIEWS.md)。
- `match.csv` 从缓存 h16 在 CPU 重做归一化和全图匹配，逐个子块取最佳相似度再按合并位置取最大偏离。核对 wide 选点、pool 各 2×2 组偏离均值、两模型入模 BF16 特征摘要和参考 4×4 分组。允许 GPU 与 CPU 分数绝对误差至 5e−6，选中最小分与未选最大分之差须至少 −1e−5。保留前 64 重合数及边界间隔；跨模型原始索引与来源必须完全相同。
- `selection.csv` 报直接对照的重合点数与完全相同件数。`geometry.csv` 报峰值（前两高均值）、全图平均偏离、每个子块最佳参考匹配落在同象限的比例，以及可见时 wide 入选点落在真象限的比例。同象限最佳匹配不等于真实对应正确。

## 读数边界

`effects.csv` 按开发组及全部、正常、不可见、可见、微小分列，微小为 0 < mask_pixels × 400 < 1024²。报警为首选 Yes，真实答对和三问全对按原始首选。可见具体排名屏蔽无可见缺陷，报告并列按菜单首项、严格唯一最高与真值相对最强具体竞争项的分差。共同分母按工件配对，有放回重抽 2,000 次，给出百分位区间。没有校正多重比较或参考复用相关性。

- `query_given_W` 为 TW−WW，`query_given_T` 为 TT−WT。`ref_given_W` 为 WT−WW，`ref_given_T` 为 TT−TW。`both` 为 TT−WW。`matched_minus_mixed` 为 (WW+TT−WT−TW)/2。正值表示两侧编码方式一致时指标较高，误报上升仍为代价。`up/down` 在直接二值命中上是救丢件数，在交互量和连续量上仅是逐件差的符号计数。
- workspace-inference。先看 m512 pool，固定布局下只换参考时原始待检特征不变，只换待检时参考不变。e1_map pool 还改变比较注入信号。wide 的响应混合改选点与改表示。`wide_minus_pool` 给出同一对照的路由间差值，因聚合也改变，无法识别纯改选点贡献。若需进一步区分，应额外固定 WW 的 wide 索引并交叉替换缓存。切块边界与真值象限对齐，不能把定位变化直接解释成匹配改善。

## 预检和调用

local-measurement。目录 `$LT_ROOT/scores/tile-audit-2b19b1ff-bc68-4f0f-bfb2-34bd486e7f56`。`tests.log` 四项通过。`preflight.py` 复核四份历史 B4 后主动传空 Z2 集合，正确拒绝缺臂，见 `preflight.log`。`ww-preflight.py` 首次临时核验遗漏 json 导入，补齐后在 V0-e1_map 两组各取首尾一件，四件前 64 均全部重合，偏离最大误差 4.18e−7 以内，见 `ww-check.log`。组均值在此处只与 CPU 参考实现比较。文件哈希见 `checksums.txt`。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$LT_ROOT/scores/tile-audit-2b19b1ff-bc68-4f0f-bfb2-34bd486e7f56"
export HF_HOME="$TMPDIR/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
timeout 120 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p test_tile_audit.py -v
timeout 80 taskset -c 8-11 "$LT_PY" -B "$TMPDIR/preflight.py"
timeout 60 taskset -c 8-11 "$LT_PY" -B "$TMPDIR/ww-preflight.py"
```

正式审计待执行（unverified）。`jobs` 为八个评估 Run 目录的 Bash 数组，顺序任意。输出位置为新建或空的 scores 子目录。`summary.json` 保留模型、来源和各表摘要。

```bash
out="$LT_ROOT/scores/tile-audit-$(cat /proc/sys/kernel/random/uuid)"
timeout 1500 taskset -c 8-11 "$LT_PY" -B -m lt.tile_audit \
  --runs "${jobs[@]}" --out "$out" --bootstrap 2000 --seed 20261228
```

## Z2 正式核验

2026-12-28 · gpu41 · local-measurement。S1-Z2-m512、S2-Z2-m512、S1-Z2-e1_map、S2-Z2-e1_map 注册通过。[MLP 答题](../results/z2_m512.csv)、[map 答题](../results/z2_e1_map.csv)、[配对效应](../results/tile_effects.csv)、[空间检查](../results/tile_geometry.csv)。上节命令按 [Z2](../configs/z2.json) 的 8 个评估目录执行，绑核 16–18。输出 `$LT_ROOT/scores/tile-audit-20261228T015819Z-gpu41-2b0b9381-aa44-49fc-a6a5-2f0374d96aa0`，summary.json SHA-256 `9bfa263d755fc49462abed1280a402cd2c2cb2e5ebd06091b4f0af544cde8e0c`。4,608 道历史端点题的首选与候选分数完全重放。502 张图的整图与拼回缓存、1,536 次原始特征与位置复核通过。wide 的 64 个点均在 CPU 重算中复现，偏离最大绝对差 7.153e−7。原始特征与位置复核保证复用了相应缓存；切块也改变塔内全注意力范围、边界与坐标，不能把退化单归于视觉位置。

| 待检与参考 | MLP wide 实际 / 去空 | MLP pool 实际 / 去空 | map wide 实际 / 去空 | map pool 实际 / 去空 |
|---|---:|---:|---:|---:|
| WW | 48 / 111 | 26 / 92 | 53 / 117 | 23 / 91 |
| WT | 41 / 108 | 20 / 84 | 44 / 107 | 13 / 86 |
| TW | 5 / 33 | 2 / 40 | 6 / 34 | 0 / 40 |
| TT | 9 / 43 | 9 / 39 | 9 / 41 | 6 / 37 |

192 件可见定位。TW 比 WW，在 MLP 固定池化上，dev1、dev2 去空真方向相对最强具体对手的平均分差变化 −.927 [−1.156,−.684]、−.786 [−1.061,−.504]。两组分别少选对 28、24 件。可见件 wide 的真象限选点占比平均变化 −.003、−.008，分块两侧都做时为 +.001、+.002。两侧都做时，最佳匹配同象限比例相对 WW 回升 .009、.011，仍然没有恢复定位。即使固定语言端位置布局，待检图分块仍会大幅改变方位判断。下一步 Z3 在原网格上交叉选点、merger 内容和偏离场。
