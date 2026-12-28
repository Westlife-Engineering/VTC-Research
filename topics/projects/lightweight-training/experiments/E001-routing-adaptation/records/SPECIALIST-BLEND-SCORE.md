# A13d · 均值权重与专训权重的配对评分

2026-12-28 12:08 UTC · gpu41 · Tier 3 · 本页记录 CPU 评分约定与合成测试。真实评分命令在撰写时为 `unverified`，未打开真实预测。沿用 [A13d 预案](SPECIALIST-BLEND.md)、[配置](../configs/a13-blend.json)和 [A13 部署核验](../lt/specialist_routes.py)。[评分器](../lt/specialist_blend_score.py)只有一个参数 `--out`，须指定全新目录。

## 读数与边界

**workspace-inference**　检验一套均值权重是否可兼顾两种部署。按 MLP-512、Transformer-320 和专项学习率 base（10⁻⁴）、slow（5×10⁻⁵）分别报告，不跨网络、学习率或步数挑选。聚合前保留同件、同问题、同部署的配对。对每个可见件 i，令 M 为均值权重，W、D 为各自专训 192 步的权重，H 为可见性、类型、方位三问的全词表贪心首符号均正确的指示量。单件差为

```text
dᵢ = [(Hᵢ(M, wide) − Hᵢ(W, wide)) + (Hᵢ(M, DIV) − Hᵢ(D, DIV))] / 2
```

主读数为合并 dev1、dev2 的 192 件可见工件上 dᵢ 的均值。按产品名配对重抽 24 个产品块，每次保留该产品跨两组的全部适用工件和两个部署。重复 2,000 次，种子 20261228，取 2.5% 与 97.5% 分位。两路合计 384 个配对结果，重抽单位仍为产品。未校正多重比较，区间跨零不足以证明等效。另分组报告，两组各 96 件可见、48 件正常、48 件异常但当前视角不可见。无新训练，不能据此推断训练或部署加速。

| 输出 | 含义 |
|---|---|
| `primary.csv` | 四行主读数。固定 `pooled / singles / visible / specialist / both`。比例为小数，乘 100 得百分点差 |
| `effects.csv` | `before` 是同路专训 specialist、异路专训 opposite 或同网络预热末点 start。部署始终相同。`after` 是均值权重。`delta` 为后减前。`route` 取 wide、div 或同件等权 both |
| `counts.csv` | 各实际权重在两个部署下的分项读数、分母、区间及二值计数。两个网络各一个共享起点、四个固定专训、两个中点，共 28 个部署组合 |
| `dominance.csv` | 每份专训权重固定不换，分别在 wide 和 DIV 比可见三问全对。两列仍为中点减该份专训。两值严格为负时 `fixed_ahead_both=1`，严格为正时 `mean_ahead_both=1`。平局不计，标志只描述点估计 |
| `endpoints.csv`、`summary.json` | 14 个实际部署作业的模型、父作业、输入文件摘要，均值权重的两个来源按 wide、DIV 顺序列出。汇总保留训练回执、模板与布局、预测和配置摘要、源码摘要、实际命令与五张表的 SHA-256 |

- `up/down` 按工件计二值指标升降。两路等权时，若同件一条改对、一条改错，该件的平均值不变。`pair_up/pair_down` 在 `pairs` 个工件与部署组合中仍各计一次。`vis_alarm` 在可见件为召回，在正常和不可见件分别为误报，误报升高表示变差。
- `ce` 是前三问候选菜单交叉熵按题等权平均，越小越好。另报 `vis_ce/type_ce/loc_ce`。绑定独列 `binding_hit`，不计入三问。类型、方位的 `*_hit` 取真实首符号。`*_strict` 仅对可见件去掉空选项后要求目标严格高于其他具体候选，`joint_strict` 要求两者均满足。仅对可逐件分解的指标做两路等权，未把 AUROC 当成逐件得分。

## 入口与验收

运行人应在八个固定专训和四个中点部署均已验收登记后，从实验目录执行。以下真实评分命令尚未在本次评分器编写中运行。

```bash
source ./env.sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 32-33 timeout 800 "$LT_PY" -B -m lt.specialist_blend_score --out "$LT_ROOT/scores/a13d-blend"
```

- 以 `specialist_routes.prepare(None)` 和 `collect` 重验两份起点、八份固定末点及其 dev1、dev2 预测。训练回执 `$LT_ROOT/scores/a13-training/summary.json` 的 SHA-256 为 `568a0bac38321ca97375d56e0eb18fabc7fde76cb19e42ed9894c29af7b67a33`。不接选步入口或复查、封存数据。
- [中点实现](../lt/specialist_blend.py)的 `validate` 在 CPU 上逐参数重建 FP64 等权均值并转为 FP32。将两个来源与固定臂的文件、模型和作业记录逐项核对，检查实际模型摘要、运行配置、源码快照、注册与原始证据。配置中的 `init` 只指向 wide 输入，最终权重由两份输入合成，按实际模型摘要验收。
- 逐作业用 [selector_audit.ingest](../lt/selector_audit.py) 和 `specialist_routes.observe` 重读四问 B4。待检图和正常参考各 16 个视觉token。每个中点均须与固定对照的 768 组待检图布局、3,072 个问题位置、参考特征和文本模板摘要对齐。核对题号、首符号、候选顺序和真值。每次运行最后打印输出目录和 `summary.json` 摘要。

**local-measurement**　基线 `67c791f3f5a24d0a0986d26682d841d947ef2040`，CPU 32–33。[八项合成测试](../tests/test_specialist_blend_score.py)通过，含独立计算配对重抽、同件相反变化、异路参照、双路胜负、错误父作业或步数、重复工件、回执与布局漂移、无选步入口和模拟命令行。模拟测试替换了真实作业读取与输出，不验证真实权重、预测或任务质量。

```bash
source ./env.sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 32-33 timeout 800 "$LT_PY" -B -m unittest discover -s tests -p test_specialist_blend_score.py -v
```

- 日志 `$LT_ROOT/scores/a13d-score-test/test2.log`，SHA-256 `afbf183c9f0af362ad014fb14ebfa3692f071a145bbce3921c0adeb39e7882f5`。
- 评分器 `8d732dc1842be1272dd67b19c1b9e63cbcf439ee668d7b3a69b7d2d74f782c9d`，测试 `f6e3ab1f9132491d14186d7cb38a425c0ae16040e1455d247aac304716c94ad9`。
- 预案 `47c840638bf1f882641c734e1224418d8ca474757f5af96f81ef3e0a54f5dbe9`，配置 `eb3c289c46f2b5e8ba4448554594160e64a8a04f5cf6fe0ca0fb676752e070ec`。
