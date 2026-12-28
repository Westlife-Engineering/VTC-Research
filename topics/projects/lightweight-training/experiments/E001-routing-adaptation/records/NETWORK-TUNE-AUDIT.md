# VS4 · 登记后交叉核验

2026-12-28 · gpu41 · Tier 3 CPU。[判据](NETWORK-TUNE.md) · [预热基表](../results/network_interaction.csv) · [程序](../lt/network_tune.py) · [测试](../tests/test_network_tune.py)

## 首先看实际定位与具体象限

**workspace-inference**　先读 primary.csv 中 pooled、16 个待检视觉token、diagonal 的 loc_hit、loc_strict。固定参考 16 个视觉token，每臂在短调预算上部署。令 WW、WD、DW、DD 首字母为短调选法，次字母为部署，W 为 wide，D 为 DIV。相同预算下先算各自专训部署的 WW−DD，再算 t320 减 m512。该差同时改变短调和部署。正值表示该指标的 wide 相对优势在 t320 更大。原始值分别在 counts.csv，直接路由差在 effects.csv 中 reference 留空的记录。若两网络内的路由差同号，交互有差也不能叫排名翻转。

- fixed_wide 为 WW−WD，fixed_div 为 DW−DD，分别保持权重切换部署。interaction 为前者减后者，也等于 train_at_wide（WW−DW）减 train_at_div（WD−DD）。warm 为 A1 相同预热权重下的部署差，diagonal_change 为 diagonal 减 warm。k 为 16-64 时再做小预算减大预算，短调端同时改变训练预算与部署预算。
- primary.csv 限 16 档 t320 相对 m512 的两项定位指标，包含以上所有对照。effects.csv 扩展至各档与网络宽度。reference 有值时 before、after 分别是 m512 与所列网络的上述差值，delta 取后减前。up 和 down 是增加或减少的工件数，只有两端为二元直接命中时可读作救丢。交互中单件可贡献超过一单位。
- 可见组的 loc_hit 用真实首符号，loc_strict 要求删去无缺陷后真象限分数严格高于另外三项。逐件核验恒等式 `loc_hit = loc_strict − unique_blank − unique_invalid + tied_hit`。后三项依次是真象限唯一排首而实际答无缺陷、唯一排首而实际首符号无效、实际命中且真象限与其他具体项并列。loc_blank 是所有无缺陷回答。这里的无缺陷选项属于定位题，不能视为独立可见性题的报警门。
- singles 是可见性、类型、位置三问真实全对。joint_strict 是去空后类型和位置都唯一正确。vis_alarm 只认实际 Yes，按可见、正常、不可见分别统计。可见性 AUROC 取 Yes 减 No，正负等分计半，分别对正常、不可见、合并阴性。B4 每件原序四题，绑定题只验输入和回答。两组各 192 件，合并 192 可见、96 正常、96 不可见。合并重算 AUROC，每次按产品整块重抽，两个组同产品和各臂共享重数。区间为 95% 百分位，不含重训或筛选不确定性。仅原序、已知开发工件、单次训练。

## 核验边界

- 脚本仅接受 12 个新增 VS4 开发评估登记，通过固定登记号追溯 VS1 与 VS3 的四网络共八个作业、VS2 的四个 m512 作业。验登记、证据清单、源码和配置快照。只比较 wide 和 DIV。旧作业还含其他路线，验完整批次计数，未把无适配端点或其他路线纳入对照。
- 沿用 [network_rank](../lt/network_rank.py) 核四份 A1 的 warm 768 件、96 步、等序训练流及权重。验短调的 A1 文件摘要与第 0 步实际模型摘要，tune 384 件每件三问，8 件一步，48 步学习率 1e−4，逐步交叉熵与更新记录，终点文件摘要和部署实际权重。核对逐件顺序、问题、首参考、索引、来源、输入长度与适配前特征，剔除损失后同预算同选法要求训练记录相同。旧训练流未留全位置张量。模型、配置与日志追溯不等于重跑梯度。
- m512 的 wide 专训分别复用 [M2](../configs/m2.json) 与 [C1](../configs/e1-c1.json)，DIV 来自 [VS2](../configs/vs2.json)。原 C1 训练 pack 快照少了 extra 记录分支，logits 少了可选 mass 分支，M2 与 VS2 对 mass 分支的断言有变化。此处均未启用相应输入。保留各快照摘要，限制 Adapter、Text、model_hash 定义一致，评估另要求 pack 与 logits 定义相同。旧部署还留有第 8、24 块特征，新部署只要求第 16 块。直接验实际 wide 和 DIV 输入，不由配置名称推定一致。
- 逐件按两份清单原顺序核对预测、题目、选项、目标、全词表首符号和候选，复算部署 M-RoPE 和长度，并核首参考和原始视觉token 摘要。使用已落盘记录，不重新编码、不读掩码。summary.json 的 runs、warm、training、trace、source 和 outputs 保留回查路径或摘要。

## 已完成的预检

**local-measurement**　下列测试在 gpu41 通过，共 4 项合成或静态测试和 1 项历史复核。预检只读 VS1、VS2、VS3 的上述登记和训练父项，核验 24 个比较端点、1,536 份待检布局、118 张参考及 6,144 份逐题位置。短调 4 种同预算同选法输入组成的摘要为 `0bfe7e0f6a4a97806ed899725348f56e8e9f3ea0bcfabead3e41e8b1eb0448a9`。按默认重抽复现预热基表的 108 项比较和区间，基表 SHA-256 为 `1fe4c7da217a69d023d092ef7029ef4912e841d6dd7ea994135ae9b79a4ecb1e`。

旧预热 16 档合并可见 192 件，按 t320 减 m512 的 wide−DIV 交互换算净件数，实际定位 −17 = 去空唯一 −1 − 唯一但答无缺陷 17 − 唯一但无效 0 + 并列答对 1。全部定位题无缺陷回答交互 +20 件。此为逐件交互求和，不能解释成同 17 件直接改答。此分解未读 VS4 结果。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
LT_VS4_HISTORY=1 timeout 1450 taskset -c 24-27 "$LT_PY" -B -m unittest discover -s tests -p test_network_tune.py -v
```

**正式命令待验证（unverified）**　12 个 VS4 开发评估均登记后执行。只接受两个开发组的完整矩阵。正式结果尚未生成。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mapfile -t RUNS < <(taskset -c 24-27 "$LT_PY" -B - <<'PY'
from lt.network_tune import expected,REUSED
from lt.records import labels
print(*labels(*(k for k in expected() if k not in REUSED)),sep="\n")
PY
)
OUT="$LT_ROOT/scores/network-tune-$(cat /proc/sys/kernel/random/uuid)"
timeout 1450 taskset -c 24-27 "$LT_PY" -B -m lt.network_tune \
  --runs "${RUNS[@]}" --out "$OUT" --bootstrap 2000 --seed 20261228
```
