# A10 与 A10d 复查的独立核算

2026-12-28 · gpu41 · Tier 3 · 仅 CPU 50–51。复核[结果末两节](GRADIENT-RESULTS.md)和[主比较](NULL-GRADIENT-EVAL.md)、[A10d 修订](GRADIENT-TRANSFER.md)。**verified**，所核数字、配对与分母一致。

## 来源与方法 · local-measurement

核对原文末尾两份 summary.json 的 SHA-256、输出清单及项目内[端点表](../results/gradient_recheck_metrics.csv)、[配对表](../results/gradient_recheck_comparisons.csv)、[罕见项表](../results/gradient_transfer_recheck.csv)。按复查目录 sources.csv 回查 14 个运行的配置、证据、退出状态、结果、布局和预测。选步只核对冻结收据所列步数及检查点摘要。未读取其他面板，未重算选步或复核跨面板去重，未加载权重。

- 仅用 [a6_recheck](SELECTION-DATA.md) 的 576 件，含可见 288、正常 144、当前视角不可见 144。14 个端点各 1,728 问，逐问核对工件、视角、题号、题面摘要、答案顺序、参考和路由。待检 64、参考 16 个视觉token，解压后布局逐字节一致。
- 独立用首个回答 ID 判对错，用候选分数重算菜单 CE 和可见件去空条件 CE，保留漏报。按产品汇总同件差与分母，再依种子 20261228 对 24 产品配对重抽 2,000 次，重算每次比值的 95% 分位区间。所核数值与源表绝对差均小于 10⁻¹²。

## 结论边界 · workspace-inference

按 MLP-512、Transformer-320 顺序，仅改负例相对原 CE，固定 384 步可见三问改对 / 改错为 15 / 5、15 / 4。各自选步后为 12 / 20、9 / 17，两网均净少 8 件，区间均跨零。**翻转限于点估计**，288 对 384 步混有训练量差异。去空双属性每题条件 CE 在两种规则下均升高，固定步增加 .0674、.0861，选步后增加 .1089、.1560。

A10d 只取 384 步的六个端点。279 件常见真值上，去掉空项和真值后每件比较 2 × 5 对，平分计半，罕见错误项胜率差为 −.1129、−.0384，匹配范数后为 −.1047、−.0471。罕见真值仅 3 个产品的 9 件（异物 4、变形 5），两网原生类型均从 0/9 到 0/9。不能由错误项排序推断召回变化。

## 核算留痕 · local-measurement

gpu41 临时目录 `$LT_ROOT/tmp/a10-independent-Dgyu60vI`。脚本和日志 SHA-256 依次为 `8c863459c70dd9cfc17eb41c6537d3d4bf0c83af8434ffb54cc7844f8122e507`、`5a783bc25d01af9446e78c7e155706ecb28639396f7e8cc49c9ab71d887cc80d`。在 E001 目录复核。

```bash
source ./env.sh
s="$LT_ROOT/tmp/a10-independent-Dgyu60vI"
taskset -c 50-51 "$LT_PY" -B "$s/check.py" | cmp - "$s/check.log"
```
