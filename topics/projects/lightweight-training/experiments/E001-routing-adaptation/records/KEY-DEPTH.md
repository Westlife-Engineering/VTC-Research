# K4　额外图内上下文能在哪段传播到回答

2026-12-28，Tier 3，gpu41 CPU 预检。[算子](../lt/key_depth.py) · [逐层核验](../lt/depth_trace.py) · [评分判据](KEY-DEPTH-AUDIT.md) · [K2 对照](KEY-GAIN.md)

## 设计与边界

**workspace-inference**　固定 448²、首张正常参考 16 个视觉token、待检 64 个视觉token、M-RoPE 位置和实际顺序。分别用 wide 或 DIV 的 16 个原始选点定义核心，要求在 64 个中恰好各出现一次，并在适配前核对向量逐元素相等。后缀从待检图结束标记开始，对待检图只允许读取核心，含其他文本和参考的因果访问均保持原样。后缀倍率 4 表示在核心键的注意力分数加上经 FP32 再转 BF16 的 log(4)。图内查询没有加成。除因果限制外，关闭额外键时连这些位置自身也不能在图内读自己的键。

| `depth-v1` | 图内可读额外键的层号，从 0 开始 | 后缀倍率 | 同长度重放 |
|---|---|---:|---|
| core1 | 无 | 1 | K1 both |
| open1 | 0–27 | 1 | K1 tail |
| core4 | 无 | 4 | — |
| open4 | 0–27 | 4 | K1 compensate |
| early4 | 0–13 | 4 | — |
| late4 | 14–27 | 4 | — |

观察 open4−core4 是否改善可见件去空定位，核对实际定位、报警及相对 open1−core1 的交互。若 core4 与真实 16 的 K2 tail4 出现数值漂移，单列为等长屏蔽与物理删除的差别。两者在实数因果图上输出通路相同，浮点实现的序列长度和归约顺序仍可不同。额外 48 个视觉token 的查询、残差及计算始终保留，不能据此报告加速。倍率也不能直接换算为归一化后份额。

early4 和 late4 同为 14 层开放，开放后的图内状态保留到后续层。一次图内更新最早在下一层才进入后缀，因此最后一层单独开放对本次首符号没有传播机会。后半开放时，额外 48 个位置仍带有自身输入和先前读到的核心信息。时间段差异同时包含传播深度、状态历史、非线性交互，无法唯一定位方位计算发生在哪一层。

## 实现和查验

`Row(c,host,routes,row).run(name,slots,packed)` 在同一批四问间核对原嵌入和位置。按 `c["routes"]` 有序逐臂调用，名称为 `wide__core1` 或 `div__core1` 等，可取任意非空且不重复的有序子集。每次语言前向局部启用 TorchFunctionMode，按实际 `self_attn.layer_idx` 切换传给原生 SDPA 的加性掩码。对 28 个实例临时装入前后钩子，核查每层恰好调用一次、传入稠密因果掩码、BF16、28 头和头宽 128，不拆分注意力或重算 softmax。异常同样解挂。实际权重沿用 A2 的 wide 或 full，推理不训练。

`Row.save(out)` 每件写一条 `depth.jsonl`，含四题 ID、各臂有效长度、待检半开区间、全词表分数摘要、三份掩码摘要、实际层号和逐层采用的名称。摘要取实际传参张量的连续字节，同一对象跨层共用。日志可核查调度和参数，无法直接给出内核内部的注意力概率。布局 `key_depth` 保存核心原索引、后缀可读集合、内外倍率与开放层号。

[独立脚本](../lt/depth_trace.py)仅接受完整六臂已通过的登记。沿 [K2](../configs/k2.json) 锁定 K1 两份父项，核验登记、证据、快照和权重。依据题面分词、参考长度和原索引重建位置与 BF16 字节，逐层核对实际切换。未来键恒为有限最小值，屏蔽的非未来键为负无穷，右侧填充查询沿用 K1。每个同长度端点要求四题首符号 ID、解码、所有候选分数和输入逐项相同。K1 未留全词表摘要，全词表不能追溯比较。输出 `calls` 每批每层计一次，`replay` 每个端点每道题计一次。

## CPU 证据与复核

**local-measurement**　[算子六项](../tests/test_key_depth.py)与[核验四项](../tests/test_depth_trace.py)通过。合成输入包含不同长度的右侧填充、非核心扰动及错误层号。用本机 Qwen2_5_VLSdpaAttention 的缩小版 28 层逐个核对 early4 与直接指定的各层输出。两套权重、两种路由、384 件 K1 输入、两个倍率、每倍率三份掩码合计 9,216 次 SHA-256 比较均相同，含复用的稠密掩码。覆盖检查依赖已登记 K1 输入，原始目录为 `$LT_ROOT/runs/<K2 各 16 预算 job 的 parents>`。CPU 预检仅向终端输出，按下述命令可复跑。算子 SHA-256 为 `d86109ce266bf2be0a06a3d6e8fc83b3a99e1a7ca1c295b5d72577ae15790384`。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
timeout 1450 taskset -c 16-19 "$LT_PY" -B -m unittest discover -s tests -p test_key_depth.py -v
LT_K4_K1_GRID=1 timeout 1450 taskset -c 16-19 "$LT_PY" -B -m unittest discover -s tests -p test_depth_trace.py -v
```

[K4 预检](../configs/k4-smoke.json)为 wide 权重 × 两条路由，各取 dev1 首 8 件。正式四份各取 dev1 和 dev2 合计 384 件。登记后只读检查入口如下，CPU 实施时尚未用 K4 正式结果验证这两条命令（unverified）。

```bash
timeout 1450 taskset -c 16-19 "$LT_PY" -B -m lt.depth_trace --smoke
timeout 1450 taskset -c 16-19 "$LT_PY" -B -m lt.depth_trace
```

## K4 初步运行核对

2026-12-28 · local-measurement。按 `configs/k4-smoke.json` 的 dev1 前 8 件，wide 为 `20261228T034217Z-gpu41-4c5eca30d13740cdb94c21c428ccb234`，DIV 为 `20261228T034217Z-gpu41-d92c7893cfc54cdba4b9f8064966c84f`。均完成六个条件，每种路由的 1,344 次 SDPA 掩码与独立重建相同，复用 K1 的三个端点各合计核对 96 道题的候选与首符号。复验 `"$LT_PY" -B -m lt.depth_trace --smoke`。仅验收执行路径，转入[开发双组](../configs/k4.json)。
