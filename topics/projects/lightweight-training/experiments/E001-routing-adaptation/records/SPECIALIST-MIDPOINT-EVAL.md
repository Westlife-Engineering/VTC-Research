# A13g · 专项从半程继续到末步，开发组实际答对更多吗

2026-12-28 12:35 UTC · gpu41 · Tier 3。已见 [A13f](SPECIALIST-RETENTION.md) 的训练锚点与选步组变化，也已见 [A13](SPECIALIST-RESULTS.md) 末步开发作答。第 96 步的开发作答尚未生成。这里的半程指同一训练轨迹的第 96 步，直接读取快照，和 [A13d](SPECIALIST-BLEND.md) 的两套参数平均分开。沿用[专项预案](SPECIALIST-EVAL.md)、[开发部署口径](SPECIALIST-ROUTES.md)及 [PLAN](../PLAN.md)，不增加选步机会，不改阈值，不读取训练域复查或封存数据。

## 先看哪一个差

**主读数**。在 dev1 和 dev2 合并的 192 个可见工件上，逐件比较第 192 步减第 96 步的三问全对率。使用全词表贪心首符号，可见性、类别、位置三题同时正确才计入，题外符号算错。MLP-512 与 Transformer-320，各自用 wide、DIV 专训并按同一路由部署，按恒定学习率 10⁻⁴（base）、5×10⁻⁵（slow）分列，共八项。分别列两组和双向改对、改错。如果两个开发组方向相反，或合并区间含零，保留不确定性。开发组已多次使用，本轮只检查相同题面的训练阶段差。

**补充读数**。分别报告可见召回、正常与异常件当前视角不可见两种误报。全体三问菜单 CE 按件等权，另列分题、去空后两个属性各自和联合严格胜出率（并列算失败）、可见件去空后的类别与位置条件 CE、绑定、可见性 AUROC。绑定单列，不参与三问全对与三问 CE。正例为可见，负例合并两态或分列，按 Yes 减 No 的 logit 排序，同分计半。用同样指标保留另八个专训路由与部署路由交换的对照。召回损失与误报下降分别解释，未调整报警。训练暴露从 768 件增至 1,536 件，不能把变化拆成步数、数据次序或特定工件的单独作用。

**区间**。dev1、dev2 各 192 件，各含可见 96、正常 48、不可见 48。合并时同一产品跨两组整块抽样，24 个产品共享抽样次数，各步与各臂配对。分组也按各自产品重抽。沿用 2,000 次、种子 20261228，报告 2.5% 和 97.5% 分位。区间不含重新训练、换训练种子或重新选择的变异，未作多重比较校正。

## 固定输入与验收

- 直接取八条已验收训练的第 96 步。训练收据为 `$LT_ROOT/scores/a13-training/summary.json`，SHA-256 `568a0bac38321ca97375d56e0eb18fabc7fde76cb19e42ed9894c29af7b67a33`。复用末步 [a13-dev-fixed](../configs/a13-dev-fixed.json) 对应八份作业，父收据为 `$LT_ROOT/scores/a13-routes-20261228T122441Z-ae34a7cb-5e53-4fa1-b3c3-347af8a3e647/summary.json`，SHA-256 `d2fb76e41d175afa254f527e54320a5ce4101d21de3d7ec0e702bd0bc2a700f9`。
- [半程配置](../configs/a13-midpoint.json) 单批八项，各项同时部署 wide、DIV。与末步同用普通 eval 入口，448²，待检图压缩后 16 个视觉token，正常参考池化后 16 个视觉token，每件四问同批。沿用 Real-IAD 自定义 design 清单及固定正常参考。核对缓存命中、母作业、实际权重、题面、菜单、答案、首符号、布局和位置。与末步按产品和状态对账 `counts.csv`。仅全部通过后输出。
- [评分实现](../lt/specialist_midpoint.py)与[合成测试](../tests/test_specialist_midpoint.py)。`primary.csv` 为合并后的八项主读数。`effects.csv` 含组别、训练和部署路由、步间差与区间。二值的 `up/down` 为同件 0→1 和 1→0 次数，误报对应新增与消除。`counts.csv` 分列各步绝对值，`endpoints.csv` 定位到运行与权重，`summary.json` 保存输入、输出和代码摘要。

在实验目录执行。以下为实施前命令，正式评分在半程作业全部验收前为 `unverified`。运行配置由调度器另行执行。已有配置可用 `--preflight` 重验。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 34-35 timeout 1200 "$LT_PY" -B -m unittest discover -s tests -p test_specialist_midpoint.py -v
taskset -c 34-35 timeout 1200 "$LT_PY" -B -m lt.specialist_midpoint --write-configs
taskset -c 34-35 timeout 1200 "$LT_PY" -B -m lt.specialist_midpoint --preflight
OUT="$LT_ROOT/scores/a13-midpoint-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
taskset -c 34-35 timeout 1200 "$LT_PY" -B -m lt.specialist_midpoint --out "$OUT"
```
