# I1 部署核验与跨路比较

2026-12-28，gpu41，Tier 3。本轮仅 CPU 预验。依据 [I1 判据](RECEIVER.md) 与 [训练审计](RECEIVER-AUDIT.md)。[部署审计器](../lt/receiver_eval_audit.py) 接受 16 份通过登记的正式评估目录，或单独预验三份小试和已登记的裸宿主。预验不产生 I1 质量分数。正式路径和真实适配效果尚待验证。

## 先验收，再比较

1. 正式标签 `I1-dev-{k}-{arch}-{objective}`。固定 8 个训练条件，各在 K16 和 K64 载入同一份第 96 步增量。K16 跑 wide、global、DIV，K64 另有待检 Full 256。所有参考保持首张 16 个视觉token，四问原序、B4、单件单图。两份开发合计 384 件，56 个 I1 部署条件，共 86,016 道题。先检查登记、父项链接、配置白名单、快照与文件摘要。接收端、挂钩、宿主和路由源码按已审版本锁定，通用评估核查调用和答题记录函数。公用评估新增无关的 `key_depth` 分支，I1 配置禁用该分支。当前支持完整 0→96 训练，出现续训需核对分段后再用。
2. 自动上溯 8 个训练和 3 个小试。复用 [receiver_audit](../lt/receiver_audit.py) 检查 warm 全体 768 件的模拟视图、预算、位置、标签和教师、梯度、AdamW 轨迹与快照。用已锁定的小试指纹核验宿主冻结。预验只对小试前 16 件做训练步骤核验。跨线程重算小试两项二阶矩的 FP64 和曾出现末位差，例如 MLP 上投影第 1 步的 9.221710019396717×10⁻⁵ 和 9.221710019396718×10⁻⁵，仅对这类汇总用相对容差 1e−12。原权重、RNG 和证据哈希仍须完全一致。
3. 独立重载检查点，按参数键和值的字节摘要重建模型哈希，核对父项和部署实际载入的哈希。MLP-512 的 3,674,112 个参数只改待检视觉token，Q12/V11 的 3,670,016 个参数覆盖文本、参考和待检，少 4,096 个，约 0.11%。Q16/V16 有 5,046,272 个，比较时另报容量差。训练曝光和目标相同仍不能把全部差异归给语言层位置。模块结构、初始化和 dropout 等也不同。
4. Q/V 每个分支分别计算有效更新矩阵 `2BA` 的 Frobenius 范数，使用两个秩维 Gram 矩阵求迹，要求 28 层共 56 支均非零。MLP 则在固定合成输入上要求残差非零，两类范数单位不同。核对 [receiver_worker.run](../lt/receiver_worker.py) 临时安装并激活挂钩、评估模式与冻结宿主。其运行时断言要求每布局调用 56 次，K16 每作业 64,512 次，K64 每作业 86,016 次。这是源码断言推算，未单独落盘每次调用值。还须检查同路由的不同模型候选分数确有变化，见 `responses.csv` 的整组分数摘要、实际首符号变化数与最大差。首符号不变仍可能有分数变化。缺少逐层运行轨迹，无法独立重做语言模型前向或推断所有位置均实际改变。
5. 对照为已登记 VS1-16-none 和 VS1-64-none。同路由的视觉输入逐件核对选点、来源、参考和待检 BF16 特征字节、题面、候选顺序、M-RoPE、预算、首符号与正确数。重读两种缓存，验证 VS1 的 [8,16,24] 与 I1 的 [16] 在 h16 和 merger 输出完全相同，再按日志索引重建待检特征与参考均值。验证跨预算选点包含关系。该步骤不重跑设备上的浮点选点排序。VS1 仅能提供两预算 wide、DIV 和一档 Full 五个匹配端点。global 只在 I1 内比较，分数变化参照 MLP Task，不能据此给出相对裸宿主的效果。

## 读表规则

首看 `effects.csv` 中 pooled、wide64，分别看全件 `singles`、可见件 `joint_strict`、`visible_vs_both` 的 AUROC，以及 normal、invisible 各自 `vis_alarm`。三问全对按原始全词表首符号。去空唯一联合要求具体类型和象限同时严格最高，并列判未命中，另报并列均分敏感性和真实选择。AUROC 用 Yes−No 分数，同分算半。误报和遗漏按实际输出统计。dev1、dev2 单列，微小缺陷沿用可见且掩码像素数乘 400 小于 1024²。绑定题只作未直接受训的附加读数。

|kind|比较|
|---|---|
|weights|同路、同预算固定目标，MLP→Q12/V11、MLP→Q16/V16 与小秩→大秩。固定家族做 Task→KL、Task→Joint、KL→Joint。另列匹配裸宿主→各适配。|
|deployment|固定模型，Full→各 K64，K64→同路 K16，同预算 global 或 DIV→wide。|
|interaction|同一权重对照在目标部署上的差，减去在参照部署上的差。例为 wide64 的 Q12/V11−MLP 减去 Full 的 Q12/V11−MLP。|
|objective_interaction|同路同预算，KL 或 Joint 的 Q12/V11−MLP 减去 Task 的 Q12/V11−MLP。|

直接比较的 `start/end` 对应 `before/after`。交互中的 `start` 为 `reference_after − reference_before`，`end` 为 `after − before`。全部 `delta = end − start`。`up/down` 为逐件变化的正负数，只有直接比较的命中指标才是救与丢，AUROC 不报这两个数。按工件和产品分别配对重抽 2,000 次，保留簇内全部工件，用同次重抽的差做百分位区间。AUROC 跳过缺类重抽并给出有效次数。只一个簇不报区间。所有结果源自被反复使用的开发组，跨路与跨目标读数作探索性解释，未校正多重比较。训练预算最小 29，K16 属外推，不能单凭该档推断普适性。

## CPU 预验与复查命令

**local-measurement**。小试依据 `$LT_ROOT/scores/receiver-audit-smoke-20261228T050456Z-gpu41-adcd0d2d-2aae-4656-9952-319e0f186a4f/summary.json`，SHA256 `1153e37bbfd91fc04da93981be34a4a7e243e28f7e3a3bd39bba294726940643`。两种小试 Q/V 的 56 支更新全部非零，Q12/V11 范数范围 0.001292–0.003683，Q16/V16 为 0.001579–0.004258。warm 查询、warm 首参考、开发查询、开发首参考分别为 768、120、384、118，按工件及图片摘要核对互斥。两种缓存的 502 张图逐项一致。裸宿主五个对照的同图输入与答题身份通过。

早期调试曾沿用旧 CPU 12–15 绑定，已停止该进程，以下证据全部由显式 CPU 28–31 重跑产生，空 CUDA。[6 项单测](../tests/test_receiver_eval_audit.py)通过，含零分支、同分、配对交互和完整模拟报表。证据目录为 `$LT_ROOT/tmp/receiver-eval-07cd9296-fc3a-4aa5-b13f-ba1cf75476ca`。日志 `tests-final.log` 与 `final.log`。摘要 `final/summary.json` SHA256 为 `571658d704287af6180346a5d115ef715d78672e845b7d4b1540d4164c1ee615`，`final/cache.csv` 为 `a00e217057959560909823ab9d1da27b2752b82c87b55acfb8f4e92350bec15b`，脚本为 `239e6d22fef6f0c2c15730453abfd21062df6f5c8d65890d6281a72e52d0d3ce`。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -pc 28-31 $$
I1TMP=$(mktemp -d "$LT_ROOT/tmp/receiver-eval-XXXXXXXX")
timeout 1500 taskset -c 28-31 "$LT_PY" -B -m unittest discover -s tests -p test_receiver_eval_audit.py -v >"$I1TMP/tests-final.log" 2>&1
timeout 1500 taskset -c 28-31 "$LT_PY" -B -m lt.receiver_eval_audit --preflight --out "$I1TMP/final" >"$I1TMP/final.log" 2>&1
```

正式入口 **unverified**。数组含来自 `configs/i1-dev-{16,64}.json` 的全部 16 个已登记作业绝对路径，顺序任意。预验以计划字段和合成配置测试，未运行正式评分。

```bash
timeout 1500 taskset -c 28-31 "$LT_PY" -B -m lt.receiver_eval_audit \
  --runs "${runs[@]}" --out "$LT_ROOT/scores/receiver-eval-$(cat /proc/sys/kernel/random/uuid)" \
  --bootstrap 2000 --seed 20261228
```
