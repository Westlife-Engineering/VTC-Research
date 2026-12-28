# V7d · 从训练工件估计投影均值与尺度

2026-12-28 · gpu41 · Tier 3 · [程序](../lt/projection_mean.py) · [五项测试](../tests/test_projection_mean.py) · [V7c 观察](DECAY-AMPLITUDE.md) · [V6 父权重](PROJECTION-DECAY.md)

**local-measurement**　只用 `tune.jsonl` 的 384 个训练工件，每件指定一个正常参考，quad 保留 64 个待检、16 个参考视觉token。384 × 64 = 24,576 个待检视觉token 等权，各计一次。未用开发集、复查或封存数据估计参数，未按作答、可见性或损失筛选。沿用 v_peak 两个 192 步终点的异常分数投影 M，包含上下两层偏置与 GELU。内容投影、基座、参考视觉token 不计入均值。令 A 和 B 分别为 KK、KD 的 M 输出，用 CPU FP32 投影、FP64 累积。

| 量 | 计算方式 | 训练集读数 | 保存 |
|---|---|---:|---|
| 公共位移 d | 平均 B 减平均 A | L2 范数 10.59520245 | `mean.pt` |
| 尺度比 s | √(Σ‖B‖² / Σ‖A‖²) | 1.118423403766493 | `summary.json` |
| KD 固定输出 t | 平均 B | L2 范数 16.53420258 | `target.pt` |

**核查边界**　按 [V3 混排](../lt/tune_extension.py)恢复索引，只解析混排日志中对应 tune 子集的记录。以工件、视角、支持图、题号、步号逐一核对。384 件的待检和参考视觉token 特征哈希、选点、来源、四处锚点和子块均匹配原训练输入。缓存重算的已选异常分数最大绝对差为 6.56×10⁻⁷。原日志未保存完整 256 点分数场，含内容向量的 `extra` 哈希匹配 0/384，不能据此确定 8 维 M 输入每个元素的误差。三项均为已核对布局下的 **CPU 估计值**。第二次从训练缓存重算，8 维输入、逐件记录、d、s、t 与首轮均完全相同。此处只验证参数构造，未验证它们影响作答的方式。

## 使用与复算

`lt.projection_mean.load()` 返回 `(d, s)`，`load_target()` 返回 t。向量均为 CPU FP32，形状 `(3584,)`，s 为 Python float。每次读取核对回执、训练清单、V3 原始输入和证据、两个 V6 快照以及对应向量的 SHA-256。三轮单进程读取每次约 0.052–0.062 秒，另计首次导入约 1.19 秒。仅为工具读入检查，未计模型推理时延。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -pc 213,214 $$ >/dev/null
"$LT_PY" -B -m unittest discover -s tests -p 'test_projection_mean.py' -v
"$LT_PY" -B -m lt.projection_mean
```

首次构造命令 `"$LT_PY" -B -m lt.projection_mean --write` 仅在摘要冻结前执行一次。现用上方无参数命令重算并比较，不改写已锁文件。新增 GPU·h 为 0。目录 `$LT_ROOT/scores/v7d-mean/` 中的 `summary.json` 固定所有输入和产物摘要，SHA-256 为 `0936069ecf29cb9f0b8ec594190ee9fa37b1f17e17c2a8f05ace642d845ea429`。训练输入清单 SHA-256 为 `05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d`。缓存标识和 SHA-256 在 `cache.json`，实际 8 维投影输入在 `profiles.pt`。

`build.log` 和 `verify.log` 记录构造和第二次复算，`tests.log`、`load.log` 记录测试和读入，`source.log` 记录三项父运行核对和源码指纹，SHA-256 为 `17aa96885f6d1af3cdd851cf44761fc2c0319779a087e9fa4ba634e79dee2ea1`。初版的 `LOCK` 为 `pending`，生成回执后只替换该占位值。已据此回验 `builder_sha256`，锁定后脚本 SHA-256 为 `067fd9b7e751d9c9d843ccc8a1e8ceae760415019ccbc0b350612f791d70689c`。
