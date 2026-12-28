# Z11　分块内容修正的部署验收

2026-12-28，gpu41，Tier 3 CPU。[训练区诊断](CONTEXT-RESIDUAL.md) · [部署配置](../configs/z11.json) · [生产算子](../lt/residual_deploy.py) · [验收](../lt/residual_deploy_audit.py) · [测试](../tests/test_residual_deploy_audit.py)。CPU 闭环预验通过，正式八份 Z11 部署验收未执行。预验不读取 Z11 预测，不对新处理报告答题质量。

## 主比较与反证

同一张 448² 待检图分为四块独立编码，网格拼回原始顺序。固定 TW 的 64 个 wide 待检视觉token，单张整图正常参考 16 个视觉token。原始问题、字母顺序、M-RoPE、参考、选点和 map 全部保持。两份冻结权重分别为 m512、e1_map。每份四个作业，每个作业三个处理，均为 dev1、dev2 共 384 件 B4。不同作业不允许改变模型、精度、缓存键或题面。

|差值，均为前项减后项|要区分的现象|
|---|---|
|pure − template|只加入在扣除标量后拟合的剩余方向，保留同一 FP32 基线。|
|pure − pure_angle|将逐格角度固定为 pure，用模板方向替换，检查方向作用。|
|pure − pure_misplace|在原块内平移修正，检验同格对应。错位后角度允许变化。|
|scalar − template|三层等比例收缩对真实答题的作用。|
|ridge − scalar|有标量时再加剩余方向的增量。|
|fixed − legacy|沿用 Z7 的逐格角度和原始模板，改变方向。|
|center − spatial|沿用同一角度，先对修正后的完整差场扣除空间均值，与 Z7 的去均值版本比较。|
|center_interaction|(center − spatial) − (fixed − legacy)，衡量去均值改变了多少剩余方向的效果。|

`template` 和 `legacy` 的计算精度及聚合顺序不同，单列两者之差。另列 scalar 与其同角度对照、pure 与未编辑 tile、pure 与同位置整图向量、整图向量与 tile 的差。`whole_content` 来自 Z3，沿用 TW 的选择及 map，只换待检内容。`WW` 为两图均整图编码的历史描述，选点也可能变化。Z11 的 pure 来自观察训练区反例后的探索，不能把重建余弦的改善解释为实际定位改善。

**判读顺序**　合并面板先看可见件 192 件的实际定位、去空唯一定位和类型、两属性均唯一最高及实际三问全对。正常、不可见各 96 件分别看 vis、type、loc 误报。实际为全词表首符号，三问为 vis/type/loc。去空仅排除无缺陷答案，仍对所有可见件计分，最高分并列不算唯一。另留具体答案按原选项顺序打平、并列分摊、真值对最强具体对手与无缺陷的分差。定位转移区分由空到正确、由空到错误、错误纠正与丢失。若实际改善主要来自减少答空且两阴性误报增加，或同角度与错位对照同样有效，削弱内容修复解释。检查 dev1 和 dev2 方向，保留负结果。

## 验收边界

1. [Z7 训练支持](CONTEXT-FIELD.md) 的包摘要、缓存键及 120 对特征由训练模块重放。按每产品连续五个机位独立构造排除列表，每折恰好其余 115 张。复用已锁拟合函数，从原特征恢复全部 24 个模型，逐项核对输入均值、模板、三个标量、投影和 ridge 权重。检查训练支持与开发查询、开发参考无工件及原图摘要交叉。模型选择依赖产品身份。
2. 自动沿已验收 Z7 索引追溯八份登记、Z2 及 Z3 原始请求，检查旧摘要、冻结检查点、原始题面和答案。正式验收只接收八个已登记通过的 Z11 目录。核查配置快照、父项、预处理追踪、排除产品及实际模型摘要、缓存 768 次命中且无写入、三分支的输入来源与题目身份、首符号解码、所有候选与预算。两份权重看到的编辑后特征必须一致。对 tile、legacy、spatial，分别要求与 Z7 的 identity、aligned、spatial 原视觉向量、适配后摘要（若记录）及四问首符号和候选分逐项一致，每份权重每端点 1,536 题，共 9,216 题。作业内布局编号由各自的臂数与顺序核验。
3. 独立使用块网格算术、块内循环平移、切空间方向重建 12 种 CPU 输入。生产推理依赖 GPU 运算顺序，CPU 与 GPU 的 BF16 摘要差异、角度和范数日志差值只用于诊断。GPU 自身仍须满足有限数、每格范数相对误差小于 .005、旧端点和冻结布局一致。新分支没有记录逐元素 GPU 张量，向量哈希不同时，余弦和范数接近也无法单独证明方向一致。
4. 对同件全臂共同按产品重抽 2,000 次，给未校正 95% 百分位区间。固定训练状态和既有开发面板，不能估计重新训练波动。两权重效应之差使用共同抽样。多指标、多处理及反复使用的开发集只作机制诊断。
5. `primary.csv` 为八项主比较。完整 `effects.csv` 列出两权重及 e1_map 效应减 m512 效应，后者的 before/after 是两套效应。交互的 before/after 分别为 fixed−legacy 和 center−spatial。up/down 计同件变化的正负方向。另存 `levels.csv`、`transitions.csv` 与 `changes.csv`，支持从每个可见件的定位题 ID 回溯原始回答。预验仅保存 `states.csv`、`dose.csv`、`diagnostics.csv` 及其摘要。

## CPU 预验结果

**local-measurement**　24 个产品排除状态复算后全部张量相等。Z7 和历史整图对照共 240 个重合均值复算通过。输入为 384 张已登记 TW 布局，各 12 份重建。tile、legacy、spatial 三项原始视觉特征 CPU 摘要各有 384/384 与旧部署吻合。平均角度相对原始 TW，末列为逐位置与指定配对的余弦差绝对值最大值。

|CPU 处理|平均角度|同角度参照|最大差|
|---|---:|---|---:|
|legacy|18.73505°| | |
|spatial|18.73509°|legacy|.000374|
|fixed|18.73504°|legacy|.000525|
|center|18.73504°|legacy|.000634|
|template|18.73504°| | |
|pure|21.92897°| | |
|pure_angle|21.92895°|pure|.000577|
|pure_misplace|22.01231°| | |
|scalar|35.26156°| | |
|scalar_angle|35.26164°|scalar|.000575|
|ridge|37.34251°| | |

全表最大范数相对误差 .001349 以内。7 项 CPU 测试通过，涵盖状态泄漏、错误分支与摘要、布局篡改、历史候选漂移、独立重建、交互符号和答空转移。预验把未观测的新响应临时映射到历史原题作同值测试，只用 32 次重抽，不发布这些估计。

证据位于 `$LT_ROOT/scores/`，原始登记目录由各 summary 追踪。

|来源|SHA-256|
|---|---|
|`residual-deploy-audit-c44b823d-b38b-4496-ad8a-0410414d4695/summary.json`|`17c7cf33916883a4c68863ee8609b8d427aabe0e1bf431384171ba865cdd367b`|
|`context-template-audit-20261228T052455Z-gpu41-5d55eb05-600e-4c39-b523-b6c03b274c22/summary.json`|`3893761a761d07feb942bc34fe2dea5eb8ebdba210970cf921088bda82635fec`|
|`context-residual-37883e29-64cd-405d-a544-c8d403b020b7/summary.json`|`f55bf7cd09af477080bcddb0c8b86f819aecac0753793c836486532925b5dfeb`|
|`configs/z11.json`|`fd219165d6feb800f791d0b8c6c40ea379a48471cf6aae6359ead6a1e53f720b`|
|`lt/residual_deploy.py`|`f9c19167b70ca58e8474ae0c4f8fde2e5c77873f35047a3d7da90edda70ea646`|
|`lt/residual_deploy_audit.py`|`a7beb60a6a1773c09c25b3525811e19fd12c6aab3965637c2741231e6a7bccd8`|

在 E001 实验目录复验。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
timeout 1430 taskset -c 16-19 "$LT_PY" -B -m unittest discover -s tests -p test_residual_deploy_audit.py -v
out="$LT_ROOT/scores/residual-deploy-audit-$(cat /proc/sys/kernel/random/uuid)"
timeout 1430 taskset -c 16-19 "$LT_PY" -B -m lt.residual_deploy_audit \
  --preflight --out "$out" --bootstrap 2000 --seed 20261228
```

正式命令 **unverified**。RUNS 为八份 Z11 已登记通过的绝对目录，顺序任意，不需额外提供 Z7 路径。

```bash
out="$LT_ROOT/scores/residual-deploy-audit-$(cat /proc/sys/kernel/random/uuid)"
timeout 1430 taskset -c 16-19 "$LT_PY" -B -m lt.residual_deploy_audit \
  --runs "${RUNS[@]}" --out "$out" --bootstrap 2000 --seed 20261228
```

