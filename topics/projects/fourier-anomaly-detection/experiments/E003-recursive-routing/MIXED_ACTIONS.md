# G21 · 固定二分门，分侧缩小动作参考库

在开发 A 和独立正常校准集上补齐两个动作库因素的交叉。每个上限 `c ∈ {8, 16}` 单独比较。小库直接沿用 R14 的实际图号及物理检索，支持不足上限时仍用该产品已有的支持图。

| 固定门 | 两侧全库 | 仅 L 小库 | 仅 H 小库 | 两侧小库 |
|---|---|---|---|---|
| 原始 p 门 | `b6_p_bin` | `r21_r{c}_orig_l` | `r21_r{c}_orig_h` | `r14_r{c}_ofs` |
| 同上限小库门 | `r14_r{c}_ssf` | `r21_r{c}_small_l` | `r21_r{c}_small_h` | `r14_r{c}_sss` |

同一行内，若原分支与后缀指定侧相等，整条动作证据来自最右父臂，反之来自最左父臂。两条新臂恰好对调这两个父来源各一次。L 保留 LOW_FIXED，H 保留 UP_BASE。选择仅依赖已定分支与后缀。校准图使用完全相同的规则。由下游分别重算各臂报警线，未改选格侧也可能因报警线变化而改变报警。本次重放不估计新时延、传输量或在线可部署性。

## 接口和追溯

`study.py` 调用 `mixed_actions.py <study.json>`。配置取 `name=G21`、`kind=replay`、`parents=pred=["G06","G14"]`、`samples=["A","calibration"]`。臂列表用模块的 `ARMS`，顺序依次为上限 8、16，门 orig、small，缩小侧 l、h。输出列表用 `OUTPUTS`。实现依赖 `binary_inputs.py`、`binary_gate.py`、`switches.py`、`gate_replay.py`、`paired.py` 及 study 公共代码。

- `study.info` 核验父运行票据和预测文件散列，`study.path_for` 核验父汇总。核对共同的 R01、G06 来源、样本哈希、完整父臂集合和两流逐图顺序。G14 的 support 仅存在于父级拟合记录，G21 仅读两个角色的清单与父输出。
- 每图核对图号、角色、图像散列、完整提示签名、192 个唯一格、分数与 Yes/No 差值。每对固定门要求 `branch/signals/maps_sha/action/x/steps` 一致，并复核门限方向。相同选格集合的读出及覆盖证据必须一致，同一物理动作还须有相同的顺序与 `readout_arm`。全库动作在 G06 和 G14 均直接来自 R01。不同物理动作若恰好选中同一集合，可以有不同的贪心顺序。
- `out/predictions.jsonl` 沿用 `binary_inputs.SOURCE` 字段。每行的 `gate_arm` 指向全动作父臂，`parent_arm` 指向实际复用的父行。原始物理动作由 `action_source/source_arm` 定位，原读出由 `readout_source/readout_arm` 定位。R14 行若带 `@R01/` 前缀，按原样保留并归属 R01。
- `out/summary.json` 记录分派、动作和读出来源计数、核对对数及零次新前向。`out/audit.json` 记录父票据、清单和输出散列。全量契约为 12,221 图每图 8 臂，已有两角均不重复输出。

## 合成验收

在 E003 目录执行以下小测试。锁忙则跳过，避免与计时互扰。测试用内存样例穷举三道门的分支组合、两种角色、门限相等、不同顺序同集合、来源复用及错配拦截，模拟注册信息，不读取实验样本。

```bash
source env.sh
taskset -c 52-55 "$PY" -B - <<'PY'
import control, unittest
try:
    with control.lock("timing", shared=True):
        suite = unittest.defaultTestLoader.loadTestsFromName("test_mixed_actions")
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise SystemExit(1)
except BlockingIOError:
    print("timing busy, skipped")
PY
```
