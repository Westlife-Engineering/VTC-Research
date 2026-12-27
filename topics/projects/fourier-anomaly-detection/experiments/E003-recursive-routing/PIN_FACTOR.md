# G87 · 提名层与补查层分别缩库

[预设](records/R87.md) · [回放](pin_factor.py) · [配对设计](stage_pin_factor.py) · [合成检查](test_pin_factor.py) · [两格补查定义](PIN_GATE.md)

本页为 Tier 2 静态实现说明。结果与运行状态以已登记回执为准。全程保留完整 merger 库、192 个真实原格、LF 和 UB 的首分协议。只在已有逐格距离和同图真实动作间重放，不读取 B。

## 设计和单位

group 的第一位控制第 8 和 24 层的参考库，第二位控制第 16 层。f 代表全库，t 代表所有原参考图逐格四行中保留一行的 [typical](ROW_SUBSET.md)。支持查询排除自身整张图。第 16 层的来源不参与基础场 B=A+d8+d24 的提名。程序对两个补查库逐图核对这一点，包括提名的格号和顺序。

| group | full 全查后取峰 | pin 固定提名两格 | base 不补 | shift 错位 288 格 |
|---|---|---|---|---|
| ff | r64_all_ub | r84_b_pin | r64_no16_ub | r84_b_shift |
| ft | r87_ft_full | r87_ft_pin | 同 ff | 未设 |
| tf | r87_tf_full | r87_tf_pin | 同 tt | 未设 |
| tt | r66_typical_uen_mad | r87_tt_pin | r87_t_base | r87_tt_shift |

八个主角和四个对照有五个原臂逐行核验，仅七个新增臂写预测，预期 7 × 12,221 = 85,547 条。所有池化使用 FP64 两峰之和。每臂每产品以相同正常支持的留一场重拟 median + 1.255 × 1.4826 × MAD，等于截断走高。G66 的 UEN 分数按最高和次高各乘 8，核对时分数、中位数、MAD、cut 同时乘 8。最终独立正常报警线仍采用各产品各臂经验 95% 界，严格大于报警。

## 数据核验和文件

`pin_factor.config()` 用于 study.py。预测父为 R01、G06、G60、G64、G66、G84，另有 D09、Q09、D22、Q22。沿用 G84 已登记来源、Q09 原场与 R01 签名检验，核对 Q22 所绑定的 D22 目录、原图顺序、行索引哈希和每次排除后的可用行数。支持按 G64 与 G66 核对完整场、典型行场。逐查询只对接同图同产品的 Q09 和 Q22，merger 场必须逐元相等。压缩后并不强制 pin 分数上升，基础峰位置也可能随之改变。

- `fits.json` 按产品列四种混合场的留一指纹和十二个门的拟合统计。原 G84 七臂读出整行复算，另核对两项 G64 和一项 G66 读出。五个本设计复用角的计数列于 summary。
- `predictions.jsonl` 保存新臂分派、实际 R01 选格、位置、读出和来源。maps_sha 对应当前四层组合的完整证据，base_sha 只覆盖基础通道，supplement_sha 仅覆盖使用的 16 层值。supplement_ids 在 full 为 null，base 为空表，pin 与 shift 各含一个有序二元组。
- `geometry.csv` 与 `dispatch.csv` 使用 [G84 字段](PIN_GATE.md)。group 下 full 的参照门为该组合自身全查，base 为同提名库的不补查版本。比较固定门限和重拟后的分派。上界只用作原始分数的数学核查，不增加拟合臂。
- `changes.csv` 记录主立方体 28 对及 16 对控制。arm 减 reference，固定门限用 reference 的 cut。high、reference_high 为重拟高侧数，fixed_high 为固定参照门限的候选高侧数，fixed_up/down、refit_up/down、up/down 分别为固定、重拟增量和最终翻转。canceled 表示两步抵消。nominee、full、used 分别指 B 的两格、该组合全查的两格、实际得分采用的基础两格。shift 的 used 仍在原 B 坐标。各前缀的 common 按格计交集，changed、same_order、changed_flip 按图计集合变化、同序、集合变化且最终换支。
- 三张表均按 dataset、product、role、size 分层。product 为 * 的行已汇总同库，勿与产品行再加。除明确的比例和均值，数值均按图累加。summary.json 和 audit.json 分别记录覆盖及审计哈希。

## 冻结参照格后的分数分解

以 E 表示第 16 层贡献场。base 取全零，shift 取 E(i+288)，其余取原位。令 I 为参照使用的两格，J 为候选使用的两格。用下标 0 和 1 分别标参照与候选，方括号表示在相应两个格上求和。每个图对逐项核等。

```
base_on_old = (B1 − B0)[I]
d16_on_old  = (E1 − E0)[I]
reselect    = (B1 + E1)[J] − (B1 + E1)[I]
score_delta = base_on_old + d16_on_old + reselect
```

这是先换场、再改选格的有序分解。reselect 可为负。跨 shift 或 base 时 d16_on_old 也包括错位或补查开关效应。比较相同库的 pin 与 full 才对应 G84 的同场移峰项，注意方向。诊断涉及额外格的值，不能作为在线少查的工作量证据。

`stage_pin_factor.py` 生成 G87、S87 和 I87 配置。六个 2×2 面均保留，参照水平为 f、f、full。S87 按 [配对协议](STATS.md) 进行 2,000 次组重抽与删产品分析，I87 核查固定父报警线、重校准、选集和读出。预留依次为 1.5、3 和 0.2 GB。本设计不会测定新路径的常驻内存、上传或延迟。
