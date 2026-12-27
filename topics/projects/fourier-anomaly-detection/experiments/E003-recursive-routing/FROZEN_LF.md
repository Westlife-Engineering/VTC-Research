# R57 · 低侧 LF 的两条距离更新与普通覆盖

[实现](frozen_lf.cpp) · [绑定](frozen_lf.py) · [合成测试](test_frozen_lf.py) · [原有轨迹](TRACKS.md) · [R46](RESIDUAL_TRACK.md)

本模块仅实现 24×24 格网上 LF 的 2×2×2 消融。门、残差向量与相似度的构建、高侧、实际 LM 读出及配对分析均由外层负责。下述为实现约定与检验设计（workspace-inference）。

## 三个独立开关

`select(gram, anomaly, residual, *, freeze_base, freeze_rank, cover, k=192)` 返回 `np.int64[k]` 的零基决策顺序。送 LM 前另取按原格号升序的副本并保留原位置。输入依次为普通相似度 G、异常度 A、十邻居残差方向相似度 E。两矩阵均为 576×576，向量长 576。接受对齐、C 连续、有限 FP32 数组或各返回一份数组的零参函数。三个开关均为 Python bool。正式预算沿用 PLAN 的 192，72 只作独立压力复核。内核允许 1 至 576 的整数以便检查前缀与末位。

| 开关 | True | False |
|---|---|---|
| freeze_base | 在首格后保存普通距离 B，后续从该向量取值 | B 按本臂已选集合更新 |
| freeze_rank | 在首格后保存残差距离 Z，后续按该向量确定秩 | Z 按本臂已选集合更新 |
| cover | G 的普通八邻域覆盖，固定系数 0.1 | 关闭覆盖更新与扣分 |

- [E001 Track](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/trajectory.cpp) 直接包含 [E006 first_diversity 和 ScaleMap](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/extension/cross_routes.cpp)。与 [tracks.py](tracks.py) 一致，FP32 取 1−G 与 1−E，无额外夹紧。首格前各向量由对应矩阵的非自身入向列最小距离给出。选出首格 s 后，普通和残差向量分别取 s 行。递推臂在随后每次选择后逐元素取与新行的最小值。
- 始终在未选格上将 B 的升序值按 Z 的升序名次赋给各格得到 D。并列按格号升序。若当前剩余 Z 全同，则直接取各格自己的 B。得分为 D + 2 × max(0, A − β × C)，最高分并列取较小格号。开启覆盖时 C 为已选八邻居 j 的 max(0, G[j,i]) × A[j] 的最大值，初值 0。残差覆盖始终关闭。
- `advance(1)` 已包含对第一格的更新。保存这时的两条向量，逐步推进前只还原指定向量。已选格永久退出，覆盖始终使用本臂自身的历史。八臂首格相同，相同覆盖设定下四臂前两格相同。双更新加覆盖应逐项复现 LF，双更新不覆盖应复现 `r46_no_cover`。
- **双冻结且关闭覆盖，仍须逐步重排。** 一个格在 B 和 Z 上的名次可以不同，删去它会同时删除一个供值和一个受值位置，其他格的映射值可能改变。合成例 `test_deletion_reassigns_remaining_values` 区分了这一行为和直接锁死第二步分数。双冻结保留了残差计算、首格作用和活动集反馈，不能据此推断所有递推或正常参照都可删。
- 本实现允许 Track 对随后会恢复的向量作冗余更新。双冻结也不减少实际底层检索，不提供节时证据。临界值处仍按原 FP32 逻辑。若开关改变了优先序但最终选集相同，须单列轨迹变化，只有实际 LM 输入各项一致时才能复用同图读出。

## 构建及独立核对

下列命令为未运行示例（unverified），供主调度者在 E003 首次构建和测试时使用。编译精度标志与 [bank.native](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/native.py) 相同，隐藏旧入口，单独导出 `frozen_lf_select`。登记需将 `frozen_lf.cpp`、两份上游 C++ 源文件的身份和 `build/frozen_lf_v1.so` 的实际哈希对应起来。绑定只加载预建库。

```bash
source env.sh
"$PY" -B - <<'PY'
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from control import lock
from frozen_lf import SO

with lock("timing", shared=True, wait=True):
    with tempfile.TemporaryDirectory(dir=SO.parent) as tmp:
        dest = Path(tmp) / SO.name
        subprocess.run(["g++", "-std=c++17", "-O3", "-fPIC", "-shared", "-fvisibility=hidden",
                        "-fno-fast-math", "-ffp-contract=off",
                        "-I", os.environ["E1"]+"/bank", "-I", os.environ["E6"]+"/extension",
                        "frozen_lf.cpp", "-o", str(dest)], check=True)
        os.link(dest, SO)
    subprocess.run([sys.executable, "-B", "-m", "unittest", "-v", "test_frozen_lf"], check=True)
PY
```

`os.link` 保留任何已存在的目标文件。独立 NumPy 参考按整个已选前缀或仅首行重算距离，验证全部八角、原生轨迹、并列回退、删格后重排、方向、覆盖和预算。测试没有研究样本。后续外层仍需逐图核对真实父臂、门、输入和读出。高侧分数保持时，固定父阈下其报警必须不变，重校准下的变化只解释为共享阈值效应。
